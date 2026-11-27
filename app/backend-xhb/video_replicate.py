"""Independent source-video replication / character-scene replacement module.

This module deliberately does not write into the normal project store or reuse
the basic-video UI. It uses the bundled H3 reference-video path, forces a
two-pass sampler for every segment, and keeps its own queue, files and state.
"""
from __future__ import annotations

import json
import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from collections import deque
from itertools import accumulate
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .config import (
    DATA_DIR,
    COMFY_ROOT,
    FEIHOU_REMAKE_FALLBACK_PATH,
    FEIHOU_REMAKE_SKILL_PATH,
    FEIHOU_SCENE_FALLBACK_PATH,
    FEIHOU_SCENE_SKILL_PATH,
    FEIHOU_REMAKE_WORKFLOW_PATH,
    FFMPEG,
    FFPROBE,
    atomic_json_write,
    read_resource_text,
)
from .h3_pipeline import dimensions, first_pass_mp, normalize_h3, sampling_sizes
from .h3_timing import (
    H3_CHAIN_CONTEXT_FRAMES,
    H3_FPS,
    h3_frame_ceiling,
)
from .jobs import JobCancelled, job_manager
from .runtime_limits import video_gate


router = APIRouter(prefix="/api/video-replicate", tags=["video-replicate"])

ROOT = DATA_DIR / "video_replicate"
PROJECTS = ROOT / "projects"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
CHARACTER_MODES = {"character_swap", "dual_character_swap"}
MODES = CHARACTER_MODES | {"scene_swap"}
ARCHIVE_ROOT = "shuziren-video-replicate"
ARCHIVE_MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
MAX_ARCHIVE_BYTES = 100 * 1024 ** 3
MAX_ARCHIVE_MEMBERS = 10001
MAX_ARCHIVE_PROJECT_BYTES = 32 * 1024 ** 2
MAX_ARCHIVE_MEDIA_BYTES = 4 * 1024 ** 3
ARCHIVE_PRIVATE_FIELD = re.compile(
    r"(?:api[_-]?key|(?:access|refresh|auth)[_-]?token|password|cookies?|"
    r"credentials?|activation[_-]?code|machine[_-]?id|license(?:[_-].*)?|licensing)",
    re.I,
)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RESOLUTION_MP = {
    "540p · 0.5档": .5,
    "610p · 0.6档": .6,
    "640p · 0.7档": .7,
    "670p · 0.8档": .8,
    "720p · 0.9档": .9,
    "770p · 0.98档": .98,
    "830p · 1.2档": 1.2,
    "930p · 1.5档": 1.5,
    "1020p · 1.8档": 1.8,
    "1080p · 2.0档": 2.,
}
DEFAULT_RESOLUTION = "540p · 0.5档"
REMAKE_SWAP_LORA = "H3/viggle_remake_swap_comfyui_rank128.safetensors"
FEIHOU_PROMPT_REVISION = 4
PROMPT_FORMAT_ATTEMPTS = 4
CHARACTER_WINDOW_FRAMES = 124
CHARACTER_GROUP_FRAMES = 15 * H3_FPS
# The scene branch now analyzes one continuous context group instead of each
# short display segment independently.
SCENE_PROMPT_REVISION = 8
SCENE_SOURCE_UI_TERMS = (
    r"(?:platform ui|app/search|dark app|end card|search card|app screen|"
    r"phone screenshot|search bar|screen recording|douyin|tiktok|抖音)"
)
SCENE_SOURCE_UI_ACTIVE_TERMS = (
    rf"(?<!no )(?<!without )(?<!exclude ){SCENE_SOURCE_UI_TERMS}"
)
SCENE_SOURCE_UI_PROMPT = re.compile(SCENE_SOURCE_UI_TERMS, re.I)
SCENE_SOURCE_UI_INSTRUCTION = re.compile(
    rf"(?is)(?:^|(?<=[.!?])|(?<=\n))[ \t]*("
    rf"[^.!?\n]*\b(?:preserve|retain|keep|show|display|continue|include|transition|cut)\b"
    rf"[^.!?\n]*{SCENE_SOURCE_UI_ACTIVE_TERMS}[^.!?\n]*[.!?])",
)
SCENE_SOURCE_UI_REVERSE_INSTRUCTION = re.compile(
    rf"(?is)(?:^|(?<=[.!?])|(?<=\n))[ \t]*("
    rf"[^.!?\n]*{SCENE_SOURCE_UI_ACTIVE_TERMS}"
    rf"[^.!?\n]*\b(?:preserved|retained|kept|shown|displayed|included|continues)\b"
    rf"[^.!?\n]*[.!?])",
)
LEGACY_RESOLUTION_MP = {"540p": .7, "720p": .9, "900p": 1.5, "1080p": 2.}
LEGACY_RESOLUTION_LABELS = {
    "540p": "640p · 0.7档",
    "720p": "720p · 0.9档",
    "900p": "930p · 1.5档",
    "1080p": "1080p · 2.0档",
}
_PROJECT_LOCKS: dict[str, threading.RLock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()
LOGGER = logging.getLogger(__name__)


def _project_lock(project_id: str) -> threading.RLock:
    with _PROJECT_LOCKS_GUARD:
        return _PROJECT_LOCKS.setdefault(str(project_id), threading.RLock())


def _resolution_mp(value: Any) -> float | None:
    label = str(value or "")
    return RESOLUTION_MP.get(label, LEGACY_RESOLUTION_MP.get(label))


def _ensure_dirs() -> None:
    for path in (ROOT, PROJECTS):
        path.mkdir(parents=True, exist_ok=True)


def _project_dir(project_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", str(project_id)):
        raise HTTPException(status_code=404, detail="视频复刻项目不存在")
    return PROJECTS / project_id


def _project_path(project_id: str) -> Path:
    return _project_dir(project_id) / "project.json"


def _safe_project_file(project_id: str, value: Any) -> Path:
    """Only serve files physically contained in this replication project."""
    folder = _project_dir(project_id).resolve()
    path = Path(str(value or "")).resolve()
    if folder not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return path


def _project_video(project_id: str, value: Any) -> Path | None:
    if not value:
        return None
    try:
        path = _safe_project_file(project_id, value)
    except (HTTPException, OSError, ValueError):
        return None
    return path if path.suffix.lower() in VIDEO_EXTENSIONS else None


def _clean_archive_metadata(value):
    if isinstance(value, dict):
        return {
            key: _clean_archive_metadata(item)
            for key, item in value.items()
            if not ARCHIVE_PRIVATE_FIELD.fullmatch(str(key))
            and not str(key).lower().endswith(("_api_key", "_password", "_cookie", "_token"))
        }
    if isinstance(value, list):
        return [_clean_archive_metadata(item) for item in value]
    return value


def _portable_archive_project(project: dict[str, Any], folder: Path) -> dict[str, Any]:
    root = folder.resolve()

    def portable_path(value: str) -> str:
        try:
            return Path(value).resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            return ""

    def walk(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if (str(key).endswith("_path") or key == "context_video") and isinstance(item, str):
                    result[key] = portable_path(item) if item else ""
                else:
                    result[key] = walk(item)
            return result
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk(_clean_archive_metadata(project))


def _archive_export_name(value: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value or "视频复刻项目")).strip(" .")
    return (name[:80] or "视频复刻项目") + ".vrzr"


def _write_project_archive(project_id: str, destination: Path) -> None:
    project = _reconcile_stale_project(_load(project_id))
    if project.get("status") in {"queued", "running", "cancelling"}:
        raise HTTPException(status_code=409, detail="视频复刻仍在运行或正在停止，请完全停止后再导出项目")
    folder = _project_dir(project_id)
    portable = _portable_archive_project(project, folder)
    root = folder.resolve()
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        archive.writestr(
            f"{ARCHIVE_ROOT}/project.json",
            json.dumps(portable, ensure_ascii=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        for path in sorted(folder.rglob("*")):
            if (
                not path.is_file()
                or path.name == "project.json"
                or path.is_symlink()
                or root not in path.resolve().parents
                or path.suffix.lower() not in ARCHIVE_MEDIA_EXTENSIONS
                or ARCHIVE_PRIVATE_FIELD.search(path.stem)
            ):
                continue
            archive.write(path, f"{ARCHIVE_ROOT}/{path.relative_to(folder).as_posix()}")


def _validate_project_archive(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    if (
        len(infos) > MAX_ARCHIVE_MEMBERS
        or sum(item.file_size for item in infos) > MAX_ARCHIVE_BYTES
        or len({item.filename.casefold() for item in infos}) != len(infos)
    ):
        raise ValueError("项目包过大或包含重复文件")
    seen_project = False
    for item in infos:
        member = PurePosixPath(item.filename)
        if (
            "\\" in item.filename
            or member.is_absolute()
            or ".." in member.parts
            or ":" in item.filename
            or ((item.external_attr >> 16) & 0o170000) == 0o120000
        ):
            raise ValueError("项目包包含非法路径")
        if item.is_dir():
            continue
        if item.filename == f"{ARCHIVE_ROOT}/project.json":
            seen_project = True
            if item.file_size > MAX_ARCHIVE_PROJECT_BYTES:
                raise ValueError("项目清单不能超过32MB")
            continue
        if (
            not member.parts
            or member.parts[0] != ARCHIVE_ROOT
            or len(member.parts) < 2
            or member.suffix.lower() not in ARCHIVE_MEDIA_EXTENSIONS
            or item.file_size > MAX_ARCHIVE_MEDIA_BYTES
        ):
            raise ValueError("项目包包含不支持或过大的文件")
    if not seen_project:
        raise ValueError("项目包缺少 project.json")
    return infos


def _unique_import_name(name: Any) -> str:
    existing = set()
    if PROJECTS.is_dir():
        for path in PROJECTS.glob("*/project.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                existing.add(str(value.get("name") or ""))
            except (OSError, ValueError, TypeError):
                continue
    base = str(name or "导入的视频复刻项目").strip()[:60] or "导入的视频复刻项目"
    candidate = base
    number = 2
    while candidate in existing:
        suffix = f" {number}"
        candidate = base[:60 - len(suffix)] + suffix
        number += 1
    return candidate


def _import_project_archive(source: Path) -> dict[str, Any]:
    _ensure_dirs()
    with zipfile.ZipFile(source) as archive:
        infos = _validate_project_archive(archive)
        raw = json.loads(archive.read(f"{ARCHIVE_ROOT}/project.json"))
        if _clean_archive_metadata(raw) != raw:
            raise ValueError("项目包含授权或账号字段，已拒绝导入")

        project_id = uuid.uuid4().hex[:12]
        while (PROJECTS / project_id).exists():
            project_id = uuid.uuid4().hex[:12]
        project_name = _unique_import_name(raw.get("name"))
        staging = PROJECTS / f".import-{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            extracted = {}
            for item in infos:
                if item.is_dir() or item.filename == f"{ARCHIVE_ROOT}/project.json":
                    continue
                member = PurePosixPath(item.filename)
                relative = PurePosixPath(*member.parts[1:]).as_posix()
                local = staging / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source_file, local.open("xb") as target_file:
                    shutil.copyfileobj(source_file, target_file, 1 << 20)
                extracted[relative] = str(PROJECTS / project_id / relative)

            def rewrite_paths(value):
                if isinstance(value, dict):
                    result = {}
                    for key, item in value.items():
                        if (str(key).endswith("_path") or key == "context_video") and isinstance(item, str):
                            result[key] = extracted.get(item, "") if item else ""
                        else:
                            result[key] = rewrite_paths(item)
                    return result
                if isinstance(value, list):
                    return [rewrite_paths(item) for item in value]
                return value

            project = rewrite_paths(raw)
            if str(project.get("mode") or "") not in MODES:
                raise ValueError("视频复刻模式无效")
            try:
                segment_seconds = int(round(float(project.get("segment_seconds") or 12)))
            except (TypeError, ValueError) as exc:
                raise ValueError("分段时长无效") from exc
            if not 4 <= segment_seconds <= 15:
                raise ValueError("分段时长必须是 4–15 秒")
            project["id"] = project_id
            project["name"] = project_name
            project["segment_seconds"] = segment_seconds
            project["context_epoch"] = int(project.get("context_epoch") or 0) + 1
            project["status"] = "idle"
            project["error"] = ""
            project["two_pass"] = True
            project["generation"] = {
                "status": "idle", "progress": 0, "message": "已导入项目", "job_id": "",
            }
            project.pop("internal_queue", None)
            project.pop("quality_warning", None)
            for segment in project.get("segments") or []:
                if segment.get("status") in {"queued", "running", "cancelling"}:
                    segment["status"] = "pending"
                    segment["error"] = ""
                if segment.get("status") == "done" and not segment.get("result_path"):
                    segment["status"] = "pending"
                    segment["error"] = "导入时缺少分段结果，请重新生成"
            project["created_at"] = float(project.get("created_at") or time.time())
            project["updated_at"] = time.time()
            atomic_json_write(staging / "project.json", project)
            final_folder = PROJECTS / project_id
            staging.rename(final_folder)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return _public(_load(project_id))


def _save(project: dict[str, Any]) -> dict[str, Any]:
    project["updated_at"] = time.time()
    project_id = str(project["id"])
    with _project_lock(project_id):
        for attempt in range(5):
            try:
                atomic_json_write(_project_path(project_id), project)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
    return project


def _load(project_id: str) -> dict[str, Any]:
    with _project_lock(project_id):
        path = _project_path(project_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="视频复刻项目不存在")
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=f"视频复刻项目文件损坏：{exc}") from exc
    project.setdefault("segments", [])
    if str(project.get("mode") or "") not in MODES:
        project["mode"] = "character_swap"
    project.setdefault("segment_seconds", 12)
    project.setdefault("aspect", "16:9")
    raw_resolution = str(project.get("resolution") or "")
    if raw_resolution in LEGACY_RESOLUTION_LABELS:
        # Old four-option projects keep their exact prior output size.
        project["resolution"] = LEGACY_RESOLUTION_LABELS[raw_resolution]
    elif raw_resolution not in RESOLUTION_MP:
        project["resolution"] = DEFAULT_RESOLUTION
    project.setdefault("first_steps", 6)
    project.setdefault("second_steps", 4)
    project.setdefault("context_epoch", 0)
    project.setdefault("status", "idle")
    project.setdefault("result_path", "")
    project["two_pass"] = True
    return project


def _file_version(path: Path | None) -> int:
    try:
        return path.stat().st_mtime_ns if path and path.is_file() else 0
    except OSError:
        return 0


def _public(project: dict[str, Any]) -> dict[str, Any]:
    result = dict(project)
    result.pop("quality_warning", None)
    source = Path(str(project.get("source_path") or ""))
    character = Path(str(project.get("character_path") or ""))
    character_2 = Path(str(project.get("character_2_path") or ""))
    scene = Path(str(project.get("scene_path") or ""))
    final_path = Path(str(project.get("result_path") or ""))
    result["source_url"] = (f"/api/video-replicate/projects/{project['id']}/file/source"
                            f"?v={_file_version(source)}") if source.is_file() else None
    result["character_url"] = (f"/api/video-replicate/projects/{project['id']}/file/character"
                               f"?v={_file_version(character)}") if character.is_file() else None
    result["character_2_url"] = (f"/api/video-replicate/projects/{project['id']}/file/character_2"
                                 f"?v={_file_version(character_2)}") if character_2.is_file() else None
    result["scene_url"] = (f"/api/video-replicate/projects/{project['id']}/file/scene"
                           f"?v={_file_version(scene)}") if scene.is_file() else None
    result["result_url"] = (f"/api/video-replicate/projects/{project['id']}/file/result"
                            f"?v={_file_version(final_path)}") if final_path.is_file() else None
    rows = []
    for item in project.get("segments") or []:
        row = dict(item)
        output = Path(str(item.get("result_path") or ""))
        row["result_url"] = (f"/api/video-replicate/projects/{project['id']}/file/segment/{item['index']}"
                             f"?v={_file_version(output)}") if output.is_file() else None
        rows.append(row)
    result["segments"] = rows
    result["two_pass"] = True
    result["context_continuity"] = True
    result["dynamic_enhance"] = bool(project.get("dynamic_enhance"))
    result["dynamic_enhance_available"] = (
        COMFY_ROOT / "models" / "loras" / "H3" / "FeiHou_H3_Remix_Enhancer_v1.safetensors"
    ).is_file()
    result["first_steps"] = 6
    result["second_steps"] = 6 if int(project.get("second_steps") or 4) == 6 else 4
    try:
        config = _fixed_h3(project)
        result["sampling_first_mp"] = first_pass_mp(config)
        result["sampling_final_mp"] = config["final_mp"]
        sizes = sampling_sizes(config, str(project.get("aspect") or "16:9"))
        final_size = sizes["final"]
        if project.get("mode") in CHARACTER_MODES:
            first_scale = 1.5
            first_size = [
                max(32, round((int(final_size[0]) / first_scale) / 32) * 32),
                max(32, round((int(final_size[1]) / first_scale) / 32) * 32),
            ]
            result["sampling_first_mp"] = round(
                first_size[0] * first_size[1] / (1024 * 1024), 3
            )
        else:
            first_size = sizes["first"]
        result["sampling_first_size"] = list(first_size)
        result["sampling_final_size"] = list(final_size)
    except (TypeError, ValueError):
        result["sampling_first_mp"] = None
        result["sampling_final_mp"] = None
        result["sampling_first_size"] = None
        result["sampling_final_size"] = None
    return result


def _probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [str(FFPROBE), "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise HTTPException(status_code=400, detail=f"视频无法读取：{(result.stderr or '')[:180]}")
    payload = json.loads(result.stdout or "{}")
    streams = payload.get("streams") or []
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    if not video:
        raise HTTPException(status_code=400, detail="文件里没有视频画面")
    num, _, den = str(video.get("r_frame_rate") or "0/1").partition("/")
    try:
        fps = float(num) / max(float(den or 1), 1.0)
    except (TypeError, ValueError, ZeroDivisionError):
        fps = 24.0
    duration = float(video.get("duration") or (payload.get("format") or {}).get("duration") or 0)
    if duration <= 0:
        raise HTTPException(status_code=400, detail="视频时长无效")
    return {
        "duration": round(duration, 3),
        "fps": round(fps, 3),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "has_audio": any(item.get("codec_type") == "audio" for item in streams),
    }


async def _store_upload(upload: UploadFile, destination: Path, allowed: set[str]) -> None:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型：{suffix or '未知'}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    total = 0
    try:
        with temporary.open("wb") as handle:
            while chunk := await upload.read(1 << 20):
                total += len(chunk)
                if total > 4 * (1 << 30):
                    raise HTTPException(status_code=400, detail="单个文件不能超过 4GB")
                handle.write(chunk)
        if total <= 0:
            raise HTTPException(status_code=400, detail="上传文件为空")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _plan_segments(duration: float, target_seconds: int) -> list[dict[str, Any]]:
    """Cut source sequentially by the chosen duration, then fix only the tail."""
    if duration < 4:
        raise ValueError("源视频至少需要 4 秒")
    target = max(4, min(15, int(target_seconds)))
    chunks: list[float] = []
    remaining = float(duration)
    while remaining > target + 0.000001:
        take = min(float(target), remaining - 4.0)
        if take < 4 - 0.000001:
            break
        chunks.append(round(take, 3))
        remaining = round(remaining - take, 3)
    chunks.append(round(remaining, 3))
    rows: list[dict[str, Any]] = []
    cursor = 0.0
    for index, length in enumerate(chunks, start=1):
        rows.append({
            "index": index,
            "start": round(cursor, 3),
            "end": round(cursor + length, 3),
            "duration": round(length, 3),
            "source_path": "",
            "result_path": "",
            "status": "pending",
            "error": "",
        })
        cursor += length
    return rows


def _run(command: list[str], timeout: int = 3600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=NO_WINDOW,
    )


def _source_head_frames(item: dict[str, Any], limit_frames: int = 15 * H3_FPS) -> int:
    # Reserve context within the 15-second source-reference limit.
    head = min(
        H3_CHAIN_CONTEXT_FRAMES,
        round(float(item["start"]) * H3_FPS),
        max(0, limit_frames - _segment_visible_frames(item)),
    )
    return head if head >= 2 else 0


def _prepare_source_segment(project: dict[str, Any], item: dict[str, Any], *,
                            limit_frames: int = 15 * H3_FPS, prefix: str = "source") -> None:
    source = Path(str(project.get("source_path") or ""))
    info = project.get("source_info") or {}
    source_seconds = float(info.get("duration") or 0)
    head = _source_head_frames(item, limit_frames)
    start_frame = round(float(item["start"]) * H3_FPS) - head
    source_start = start_frame / H3_FPS
    generation_frames = h3_frame_ceiling(_segment_visible_frames(item) + head)
    source_duration = min(source_seconds - source_start, generation_frames / H3_FPS,
                          limit_frames / H3_FPS)
    if (
        item.get("source_start_frame") == start_frame
        and item.get("generation_frames") == generation_frames
        and Path(str(item.get("source_path") or "")).is_file()
    ):
        return
    item["source_start_frame"] = start_frame
    item["source_start"] = round(source_start, 3)
    item["source_duration"] = round(source_duration, 3)
    item["generation_frames"] = generation_frames
    item["generation_duration"] = round(generation_frames / H3_FPS, 3)
    segment_dir = _project_dir(str(project["id"])) / "segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    if prefix == "context_source" and start_frame == 0 and _segment_visible_frames(item) == round(source_seconds * H3_FPS):
        item["source_path"] = str(source)
        return
    destination = segment_dir / f"{prefix}_{item['index']:03d}.mp4"
    temporary = destination.with_suffix(".part.mp4")
    result = _run([
        str(FFMPEG), "-y", "-v", "error", "-ss", f"{source_start:.6f}",
        "-i", str(source), "-t", f"{source_duration:.6f}",
        "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(temporary),
    ])
    if result.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"源视频第 {item['index']} 段裁切失败：{(result.stderr or '')[-200:]}")
    temporary.replace(destination)
    item["source_path"] = str(destination)


def _split_source(project: dict[str, Any]) -> None:
    if not Path(str(project.get("source_path") or "")).is_file():
        raise RuntimeError("请先上传源视频")
    info = project.get("source_info") or {}
    rows = _plan_segments(float(info.get("duration") or 0), int(project.get("segment_seconds") or 12))
    for item in rows:
        _prepare_source_segment(project, item)
    project["segments"] = rows
    project["result_path"] = ""


def _reference_inputs(project: dict[str, Any]) -> tuple[list[Path], str]:
    mode = str(project.get("mode") or "character_swap")
    if mode in CHARACTER_MODES:
        image = Path(str(project.get("character_path") or ""))
        if not image.is_file():
            raise RuntimeError("人物替换模式需要先上传替换人物图")
        images = [image]
        if mode == "dual_character_swap":
            second = Path(str(project.get("character_2_path") or ""))
            if not second.is_file():
                raise RuntimeError("请先上传人物 B 的目标参考图")
            images.append(second)
        return images, read_resource_text(FEIHOU_REMAKE_FALLBACK_PATH)
    if mode == "scene_swap":
        image = Path(str(project.get("scene_path") or ""))
        if not image.is_file():
            raise RuntimeError("场景替换模式需要先上传目标场景图")
        return [image], read_resource_text(FEIHOU_SCENE_FALLBACK_PATH)
    raise RuntimeError("视频复刻模式无效")


def _overlap_cut_offset(
    previous: Path, previous_end: int, following: Path, following_head: int,
    overlap: int | None = None,
) -> int:
    """Choose a cut on the shared source clock without blending moving subjects."""
    import cv2

    before = cv2.VideoCapture(str(previous))
    after = cv2.VideoCapture(str(following))
    try:
        overlap = following_head if overlap is None else overlap
        before.set(cv2.CAP_PROP_POS_FRAMES, previous_end - overlap - 1)
        after.set(cv2.CAP_PROP_POS_FRAMES, following_head - overlap)
        best_score = float("inf")
        best_offset = 0
        for offset in range(overlap, -1, -1):
            ok_before, a = before.read()
            ok_after, b = after.read()
            if not (ok_before and ok_after):
                break
            a = cv2.resize(a, (180, 320), interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, (180, 320), interpolation=cv2.INTER_AREA)
            score = cv2.absdiff(a, b).mean()
            if score <= best_score:
                best_score, best_offset = score, offset
        return best_offset
    finally:
        before.release()
        after.release()


def _overlap_color_shift(
    previous: Path, previous_start: int, following: Path, following_start: int, count: int,
) -> tuple[float, float, float] | None:
    """Estimate a small YCrCb shift from matching background at the same source times."""
    import cv2
    import numpy as np

    before, after = cv2.VideoCapture(str(previous)), cv2.VideoCapture(str(following))
    shifts = []
    try:
        before.set(cv2.CAP_PROP_POS_FRAMES, previous_start)
        after.set(cv2.CAP_PROP_POS_FRAMES, following_start)
        for index in range(count):
            ok_a, a = before.read()
            ok_b, b = after.read()
            if not (ok_a and ok_b):
                break
            if index % 3:
                continue
            a, b = (cv2.cvtColor(cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2YCrCb).astype(np.float32) for frame in (a, b))
            # Exclude the subject area and estimate agreement across independent edge patches.
            delta = (a - b).reshape(6, 16, 6, 16, 3).transpose(0, 2, 1, 3, 4)
            mask = np.ones((6, 6), dtype=bool)
            mask[1:-1, 1:-1] = False
            border = delta[mask]
            means = np.median(border, axis=(1, 2))
            variation = np.median(np.abs(border - means[:, None, None, :]), axis=(1, 2))
            usable = means[(variation[:, 0] < 3.) & (variation[:, 1:].max(axis=1) < 2.)]
            if len(usable) < len(means) // 2:
                continue
            shift = np.median(usable, axis=0)
            agrees = (np.abs(usable - shift) <= [4., 2., 2.]).all(axis=1)
            if int(agrees.sum()) * 3 >= 2 * len(means):
                shifts.append(shift)
        if len(shifts) < 3:
            return None
        shift = np.median(shifts, axis=0)
        if (np.median(np.abs(shifts - shift), axis=0) > [3., 1.5, 1.5]).any():
            return None
        if (np.abs(shift) > [16., 8., 8.]).any():
            return None
        return tuple(float(component) for component in shift)
    finally:
        before.release()
        after.release()


def _join_exposure_curve(
    original: Path, cut: int, previous: Path, previous_end: int,
    following: Path, following_start: int, remaining: int,
    shift: tuple[float, float, float] | None,
) -> list[tuple[int, int, int]] | None:
    """Estimate excess dimming on the source clock. An empty curve protects a source transition."""
    import cv2
    import numpy as np

    lead, sample = 4, 22
    if min(cut, previous_end) < lead or remaining < sample or not original.is_file():
        return None
    size = 96
    try:
        probe = subprocess.run([
            str(FFMPEG), "-v", "error", "-ss", f"{(cut - lead) / H3_FPS:.8f}",
            "-i", str(original), "-map", "0:v:0", "-an",
            "-vf", f"fps={H3_FPS},scale={size}:{size}:flags=area",
            "-frames:v", str(lead + sample), "-c:v", "rawvideo", "-threads", "1",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ], capture_output=True, timeout=20, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if probe.returncode != 0 or len(probe.stdout) != (lead + sample) * size * size * 3:
        return None
    reference = np.frombuffer(probe.stdout, dtype=np.uint8).reshape(-1, size, size, 3)
    # Preserve original cuts, flashes and strong intentional exposure changes.
    if np.abs(np.diff(reference.astype(np.float32), axis=0)).mean(axis=(1, 2, 3)).max() > 18.0:
        return []
    def tiles(frames: Any) -> Any:
        gray = cv2.cvtColor(frames.reshape(-1, size, 3), cv2.COLOR_BGR2GRAY)
        return gray.reshape(-1, 6, 16, 6, 16).mean(axis=(2, 4))

    source_tiles = tiles(reference)
    source_change = source_tiles[lead:] - source_tiles[:lead].mean(axis=0)
    if np.abs(source_change.mean(axis=(1, 2))).max() > 10.0:
        return []
    if shift is None or abs(shift[0]) > 8.0 or max(abs(shift[1]), abs(shift[2])) > 3.0:
        return None
    generated = []
    for path, start, count in ((previous, previous_end - lead, lead), (following, following_start, sample)):
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                return None
            for _ in range(count):
                ok, frame = capture.read()
                if not ok:
                    return None
                generated.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
        finally:
            capture.release()

    output_tiles = tiles(np.asarray(generated))
    residual = source_change - (output_tiles[lead:] - output_tiles[:lead].mean(axis=0))
    levels = []
    for interval in (residual[:3], residual[3:10], residual[12:]):
        patches = np.median(interval, axis=0)
        coherent = np.count_nonzero(patches > .4) >= patches.size / 2
        levels.append(max(0., float(np.clip(patches, -6., 6.).mean())) if coherent else 0.)
    if max(levels) < .65:
        # A matched overlap with the same exposure change as the source needs no grading.
        source_step = source_tiles[lead] - source_tiles[lead - 1]
        output_step = output_tiles[lead] - output_tiles[lead - 1]
        if max(map(abs, shift)) <= 1.0 and abs((output_step - source_step).mean()) < 1.0:
            return []
        return None
    # Keep the measured drift over the head, then ease it away within two seconds.
    end = min(2 * H3_FPS, remaining - 1)
    offsets = np.arange(end + 1)
    luma = np.interp(offsets, [0, 6, 18, end], [*levels, 0.]) * (219 / 255)
    chroma_weight = np.maximum(0., 1. - offsets / H3_CHAIN_CONTEXT_FRAMES) * (224 / 255)
    _, cr, cb = shift
    return [(round(y), round(cb * weight), round(cr * weight)) for y, weight in zip(luma, chroma_weight)]


def _join_exposure_filter(curve: list[tuple[int, int, int]], index: int) -> str:
    target = f"lutyuv@replicate_{index}"
    previous = (0, 0, 0)
    commands = []
    for frame, offsets in enumerate(curve):
        # Schedule halfway between frames to avoid rounding at a PTS boundary.
        seconds = max(0., (frame - .5) / H3_FPS)
        for channel, old, offset in zip("yuv", previous, offsets):
            if offset != old:
                commands.append(f"{seconds:.6f} {target} {channel} val{offset:+d}")
        previous = offsets
    return f",sendcmd=c='{';'.join(commands)}',{target}=y=val:u=val:v=val" if commands else ""


def _concat_overlapping_results(
    project: dict[str, Any], rows: list[dict[str, Any]], paths: list[Path], destination: Path,
    *, windows: list[tuple[Path, int, int]] | None = None,
    output_boundaries: list[int] | None = None,
    overlap_shifts: dict[int, tuple[float, float, float]] | None = None,
    handled_joins: set[int] | None = None,
) -> Path:
    from .comfy import _release_metadata

    original = Path(str(project.get("source_path") or ""))
    source_audio = original.is_file() and bool((project.get("source_info") or {}).get("has_audio"))
    command = [str(FFMPEG), "-y", "-v", "error", "-filter_complex_threads", "2"]
    filters: list[str] = []
    video: list[str] = []
    audio: list[str] = []
    cursor = 0
    if output_boundaries is not None:
        output_boundaries.clear()
    if handled_joins is not None:
        handled_joins.clear()
    clock = f"settb=1/{H3_FPS},setpts=N"
    if windows is None:
        windows = []
        for item, preview in zip(rows, paths):
            sampled = preview.with_suffix(".overlap.mp4")
            path = sampled if sampled.is_file() else preview
            head = _source_head_frames(item) if path == sampled else 0
            windows.append((path, head, _segment_visible_frames(item)))
    cuts = [0]
    shifts = [None]
    overlaps = [0]
    for (prev_path, prev_head, prev_frames), (path, head, _) in zip(windows, windows[1:]):
        overlap = min(head, H3_CHAIN_CONTEXT_FRAMES, prev_frames - 1)
        overlaps.append(overlap)
        cuts.append(_overlap_cut_offset(prev_path, prev_head + prev_frames, path, head, overlap) if overlap else 0)
        shifts.append(
            _overlap_color_shift(prev_path, prev_head + prev_frames - overlap, path, head - overlap, overlap)
            if (overlap_shifts is not None or handled_joins is not None) and overlap >= 9 else None
        )
    cuts.append(0)
    for index, (path, head, visible) in enumerate(windows):
        start = head - cuts[index]
        end = head + visible - cuts[index + 1]
        frames = end - start
        exposure_filter = ""
        if handled_joins is not None and overlaps[index] >= 9:
            prev_path, prev_head, prev_frames = windows[index - 1]
            curve = _join_exposure_curve(
                original, cursor, prev_path, prev_head + prev_frames - cuts[index],
                path, start, frames, shifts[index],
            )
            if curve is not None:
                exposure_filter = _join_exposure_filter(curve, index)
                handled_joins.add(cursor)
        command.extend(["-i", str(path)])
        next_video = f"[v{index}]"
        filters.append(
            f"[{index}:v]trim=start_frame={start}:end_frame={end},"
            f"{clock},setsar=1{exposure_filter}{next_video}"
        )
        video.append(next_video)
        if not source_audio:
            label = f"[a{index}]"
            length = f"{frames / H3_FPS:.6f}"
            if _probe_video(path).get("has_audio"):
                filters.append(
                    f"[{index}:a]atrim=start={start / H3_FPS:.6f}:duration={length},"
                    f"asetpts=PTS-STARTPTS,apad=whole_dur={length}{label}"
                )
            else:
                filters.append(f"anullsrc=r=48000:cl=stereo:d={length}{label}")
            audio.append(label)
        if overlap_shifts is not None and shifts[index] is not None:
            overlap_shifts[cursor] = shifts[index]
        cursor += frames
        if output_boundaries is not None:
            output_boundaries.append(cursor)
    filters.append("".join(video) + f"concat=n={len(video)}:v=1:a=0,{clock}[picture]")
    if source_audio:
        command.extend(["-i", str(original)])
        audio_map = f"{len(windows)}:a:0"
    else:
        audio_map = "[sound]"
        filters.append("".join(audio) + f"concat=n={len(audio)}:v=0:a=1{audio_map}")
    with tempfile.TemporaryDirectory(prefix="replicate-join-") as folder:
        graph = Path(folder) / "filters.txt"
        graph.write_text(";".join(filters), encoding="utf-8")
        result = _run([
            *command, "-/filter_complex", str(graph), "-map", "[picture]", "-map", audio_map,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{cursor / H3_FPS:.6f}",
            "-movflags", "+faststart", *_release_metadata(), str(destination),
        ])
    if result.returncode != 0 or not destination.is_file():
        raise RuntimeError(f"复刻成片拼接失败：{(result.stderr or '')[-300:]}")
    actual = _video_frame_count(destination)
    if actual != cursor:
        raise RuntimeError(f"复刻成片帧数不一致：应有 {cursor} 帧，实际 {actual} 帧")
    return destination


def _concat_results(project: dict[str, Any]) -> Path | None:
    from .comfy import concat_native_av_segments

    rows = project.get("segments") or []
    paths = [Path(str(item.get("result_path") or "")) for item in rows]
    if not rows or not all(path.is_file() for path in paths):
        return None
    project_id = str(project["id"])
    destination = _project_dir(project_id) / f"result_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    contexts = [
        _project_video(project_id, item.get("context_video"))
        if item.get("context_start_frame") is not None else None
        for item in rows
    ]
    if any(contexts):
        windows: list[tuple[Path, int, int]] = []
        for item, preview, sampled in zip(rows, paths, contexts):
            if sampled is None:
                path, head = preview, 0
            else:
                path = sampled
                head = round(float(item["start"]) * H3_FPS) - int(item["context_start_frame"])
            visible = _segment_visible_frames(item)
            if windows and windows[-1][0] == path and windows[-1][1] + windows[-1][2] == head:
                _, first, count = windows[-1]
                windows[-1] = (path, first, count + visible)
            else:
                windows.append((path, head, visible))
        path, head, frames = windows[0]
        if len(windows) == 1 and head == 0 and _video_frame_count(path) == frames:
            shutil.copy2(path, destination)
            _mux_source_audio(project, destination, frames)
            return destination
        output_boundaries: list[int] = []
        overlap_shifts = {} if project.get("mode") in CHARACTER_MODES else None
        handled_joins: set[int] = set()
        result = _concat_overlapping_results(
            project, rows, paths, destination, windows=windows,
            output_boundaries=output_boundaries, overlap_shifts=overlap_shifts, handled_joins=handled_joins,
        )
        remaining = [boundary for boundary in output_boundaries if boundary not in handled_joins]
        _stabilize_result_colors(result, remaining, overlap_shifts=overlap_shifts)
        return result
    if project.get("mode") == "scene_swap" and any(
        path.with_suffix(".overlap.mp4").is_file() for path in paths
    ):
        output_boundaries = []
        result = _concat_overlapping_results(
            project, rows, paths, destination,
            output_boundaries=output_boundaries,
        )
        _stabilize_result_colors(result, output_boundaries)
        return result
    if len(paths) == 1:
        shutil.copy2(paths[0], destination)
    else:
        destination = concat_native_av_segments(paths, destination)
    boundaries = list(accumulate(_segment_visible_frames(item) for item in rows))
    expected_frames = boundaries[-1]
    _mux_source_audio(project, destination, expected_frames)
    actual_frames = _video_frame_count(destination)
    if actual_frames != expected_frames:
        raise RuntimeError(
            f"复刻成片帧数不一致：应有 {expected_frames} 帧，实际 {actual_frames} 帧"
        )
    _stabilize_result_colors(destination, boundaries)
    return destination


def _mux_source_audio(project: dict[str, Any], destination: Path, frames: int) -> None:
    source = Path(str(project.get("source_path") or ""))
    if not (source.is_file() and (project.get("source_info") or {}).get("has_audio")):
        return
    mixed = destination.with_name(destination.stem + ".source-audio.mp4")
    result = _run([
        str(FFMPEG), "-y", "-v", "error", "-i", str(destination), "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
        "-b:a", "192k", "-t", f"{frames / H3_FPS:.6f}",
        "-movflags", "+faststart", str(mixed),
    ])
    if result.returncode != 0 or not mixed.is_file():
        mixed.unlink(missing_ok=True)
        raise RuntimeError(f"复刻原声合成失败：{(result.stderr or '')[-220:]}")
    mixed.replace(destination)


def _stabilize_result_colors(
    destination: Path, boundaries: list[int], *,
    overlap_shifts: dict[int, tuple[float, float, float]] | None = None,
) -> None:
    if len(boundaries) <= 1:
        return
    stable = destination.with_name(destination.stem + ".seam-stable.mp4")
    try:
        raw_deltas = _join_color_deltas(destination, boundaries)
        # Do not pay for a full re-encode when every join is already within the
        # normal frame-to-frame colour range.
        if not raw_deltas or max(raw_deltas.values()) < 0.10:
            LOGGER.info("Replicate join colour correction skipped: no visible seam")
            return
        _stabilize_join_colors(destination, stable, boundaries=boundaries,
                               expected_frames=boundaries[-1], crf=12, overlap_shifts=overlap_shifts)
        stable_deltas = _join_color_deltas(stable, boundaries)
        if set(raw_deltas) != set(stable_deltas):
            LOGGER.info("Replicate join colour correction skipped: metric mismatch")
            return
        improved = any(
            raw >= 0.10 and stable_delta <= raw * 0.85 and raw - stable_delta >= 0.015
            for boundary, raw in raw_deltas.items()
            if (stable_delta := stable_deltas[boundary]) is not None
        )
        regressed = any(
            stable_deltas[boundary] > raw + max(0.010, raw * 0.10)
            for boundary, raw in raw_deltas.items()
        )
        raw_mean = sum(raw_deltas.values()) / len(raw_deltas)
        stable_mean = sum(stable_deltas.values()) / len(stable_deltas)
        if improved and not regressed and stable_mean < raw_mean:
            stable.replace(destination)
            LOGGER.info(
                "Replicate join colour correction applied: %.3f -> %.3f",
                raw_mean,
                stable_mean,
            )
        else:
            LOGGER.info(
                "Replicate join colour correction rejected: raw=%s stable=%s",
                raw_deltas,
                stable_deltas,
            )
    except Exception as exc:
        LOGGER.warning("Replicate join colour stabilization failed: %s", exc)
    finally:
        stable.unlink(missing_ok=True)


def _fixed_h3(project: dict[str, Any]) -> dict[str, Any]:
    # This module intentionally exposes no one-pass option.
    resolution = str(project.get("resolution") or "540p")
    final_mp = _resolution_mp(resolution)
    if final_mp is None:
        raise ValueError("视频复刻双采最低使用 540p · 0.5档")
    second_steps = 6 if int(project.get("second_steps") or 4) == 6 else 4
    return normalize_h3({
        "two_pass": True,
        "first_steps": 6,
        "second_steps": second_steps,
        "final_mp": final_mp,
        "drama": False,
        "action": False,
    })


def _context_dir(project: dict[str, Any]) -> str:
    source = Path(project["source_path"]).stat()
    material = "|".join(str(value) for value in (
        project.get("mode"), project.get("context_epoch", 0),
        f"{source.st_size}:{source.st_mtime_ns}", project.get("segment_seconds", 12),
        project.get("aspect", "16:9"), project.get("resolution", "540p"),
        project.get("second_steps", 4),
    ))
    key = hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]
    return f"h3_context/video_replicate/{project['id']}/{key}"


def _reference_video_decode_size(project: dict[str, Any]) -> tuple[int, int]:
    """Cap only oversized motion references; never upscale a smaller source."""
    info = project.get("source_info") or {}
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    target = dimensions(.9, str(project.get("aspect") or "16:9"))
    if width > 0 and height > 0 and min(width, height) <= min(target):
        return 0, 0
    return target


def _contact_sheet(project: dict[str, Any], segment: dict[str, Any]) -> Path:
    source = Path(str(segment.get("source_path") or ""))
    destination = (
        _project_dir(str(project["id"]))
        / "analysis"
        / f"segment_{int(segment['index']):03d}_contact_v2.png"
    )
    if (destination.is_file()
            and source.is_file()
            and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns):
        return destination
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise RuntimeError(f"人物替换分析组件不可用：{exc}") from exc
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("人物替换分析无法读取当前分段")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        capture.release()
        raise RuntimeError("人物替换分析无法读取分段帧数")
    indexes = np.linspace(0, total - 1, num=12, dtype=int)
    tile_width, tile_height = 160, 284
    cells = []
    try:
        for index in indexes:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("人物替换分析抽取整段画面失败")
            height, width = frame.shape[:2]
            scale = min(tile_width / width, tile_height / height)
            resized = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            canvas = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
            top = (tile_height - resized.shape[0]) // 2
            left = (tile_width - resized.shape[1]) // 2
            canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            cells.append(canvas)
    finally:
        capture.release()
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        np.hstack(cells[index:index + 4])
        for index in range(0, 12, 4)
    ]
    if not cv2.imwrite(str(destination), np.vstack(rows)):
        raise RuntimeError("保存人物替换分析拼图失败")
    return destination


def _valid_h3_prompt(text: str) -> bool:
    headings = (
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    )
    positions = [text.find(heading) for heading in headings]
    return all(position >= 0 for position in positions) and positions == sorted(positions)


def _dual_prompt_has_bindings(text: str) -> bool:
    definitions = text.split("summary:", 1)[0]
    parts = re.split(r"<Subject\s+(\d+)>", definitions, flags=re.I)
    subjects = zip(parts[1::2], parts[2::2])
    return {number for number, body in subjects if re.search(rf"<Picture\s+{number}>", body, re.I)} == {"1", "2"}


def _clean_h3_prompt(text: str) -> str:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", value)
        value = re.sub(r"\s*```\s*$", "", value)
    value = value.strip()
    if not value.startswith("subject_definitions:"):
        start = value.find("subject_definitions:")
        if start >= 0:
            value = value[start:]
    return value if _valid_h3_prompt(value) else ""


def _sanitize_scene_source_ui_prompt(text: str) -> str:
    """Drop positive instructions that would recreate source platform overlays."""
    value = SCENE_SOURCE_UI_INSTRUCTION.sub("", str(text or ""))
    value = SCENE_SOURCE_UI_REVERSE_INSTRUCTION.sub("", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _skill_prompt(
    project: dict[str, Any],
    segment: dict[str, Any],
    _fallback: str,
) -> str:
    mode = str(project.get("mode") or "")
    dual = mode == "dual_character_swap"
    revision = SCENE_PROMPT_REVISION if mode == "scene_swap" else FEIHOU_PROMPT_REVISION
    cached = str(segment.get("feihou_prompt") or "").strip()
    if (
        _valid_h3_prompt(cached)
        and int(segment.get("feihou_prompt_revision") or 0) >= revision
        and (not dual or _dual_prompt_has_bindings(cached))
    ):
        if mode == "scene_swap":
            sanitized = _sanitize_scene_source_ui_prompt(cached)
            if sanitized != cached and _valid_h3_prompt(sanitized):
                segment["feihou_prompt"] = sanitized
                segment["feihou_prompt_revision"] = revision
                cached = sanitized
        return cached
    if mode in CHARACTER_MODES:
        image = Path(str(project.get("character_path") or ""))
        skill_path = FEIHOU_REMAKE_SKILL_PATH
        image_label = "目标人物参考图"
        action_label = "H3 Remake 人物替换"
    elif mode == "scene_swap":
        image = Path(str(project.get("scene_path") or ""))
        skill_path = FEIHOU_SCENE_SKILL_PATH
        image_label = "目标场景参考图"
        action_label = "H3 Remake 场景替换"
    else:
        raise RuntimeError("视频复刻模式无效")
    if not image.is_file():
        raise RuntimeError(f"{image_label}文件不存在，请重新上传")
    try:
        sheet = _contact_sheet(project, segment)
        from .ai_service import ai_service

        try:
            system = read_resource_text(skill_path)
        except Exception:
            if not skill_path.is_file():
                raise
            system = skill_path.read_text(encoding="utf-8")
        extra = str(project.get("prompt") or "").strip()
        user = (
            f"当前源视频分段为第 {segment['index']} 段，"
            f"参考时长 {float(segment['generation_duration']):.3f} 秒。\n"
            f"第一张图是 <Picture 1> {image_label}；第二张图是从 <Video 1> "
            "当前分段从头到尾均匀抽取的 12 帧拼图，覆盖整个分段。\n"
            f"请为当前分段生成可直接用于 {action_label} 的六段式提示词。"
        )
        if extra:
            user += f"\n用户补充要求：{extra[:4000]}"
        vision_images = [image, sheet]
        if dual:
            second = Path(str(project.get("character_2_path") or ""))
            vision_images = [image, second, sheet]
            target_a = project.get("character_1_description") or ""
            target_b = project.get("character_2_description") or ""
            system += (
                "\n本任务同时替换两个角色。允许并要求在 subject_definitions 中分别使用 "
                "<Subject 1> 对应 <Picture 1>，<Subject 2> 对应 <Picture 2>。"
                "这两张是两个不同人物的目标参考照。全段按原片身份连续绑定；"
                "即使交叉或换位，人物的对应关系也保持不变。"
            )
            user = (
                f"当前是双人替换第 {segment['index']} 段。前两张分别是人物 A、人物 B 的目标参考图，"
                f"第三张是 <Video 1> 当前分段抽帧。原片人物 A 是「{target_a}」，替换为 <Picture 1>。"
                f"原片人物 B 是「{target_b}」，替换为 <Picture 2>。"
                "保持两人的原片动作、说话顺序、构图及场景，按同一身份跨镜头和换位。"
                "请输出六段式提示词，并分别定义两个人物。"
            )
            if extra:
                user += f"\n用户补充要求：{extra[:4000]}"
        retry_rule = (
            "\n\n上一次返回未通过六段式结构校验。严格只输出最终正文："
            "必须以 subject_definitions: 开始，随后依次且各出现一次 "
            "summary:、retention_analysis:、detailed_description:、"
            "overall_soundscape:、non_diegetic_music:。"
            "不要输出 JSON、Markdown 代码块、解释、前言、总结或省略字段。"
        )
        if mode == "scene_swap":
            retry_rule += (
                "\n场景替换额外规则：源视频里的抖音/平台 UI、账号名、搜索栏、"
                "手机截图、黑色 App/搜索卡、字幕贴纸和水印都不是剧情切镜。"
                "不得在提示词中要求保留、重现或过渡到这些内容；只保留真实人物动作、"
                "场景内容、镜头和剧情切换。成片必须明确无平台 UI、搜索卡和账号文字。"
            )
        last_error: Exception | None = None
        for attempt in range(PROMPT_FORMAT_ATTEMPTS):
            try:
                raw = ai_service.chat(
                    system,
                    user if attempt == 0 else user + retry_rule,
                    temperature=min(0.24, 0.12 + attempt * 0.03),
                    images=vision_images,
                    vision=True,
                    max_tokens=6000 + attempt * 2000,
                    no_thinking=True,
                )
                generated = _clean_h3_prompt(raw)
                if generated and (not dual or _dual_prompt_has_bindings(generated)):
                    if mode == "scene_swap":
                        sanitized = _sanitize_scene_source_ui_prompt(generated)
                        if sanitized != generated and _valid_h3_prompt(sanitized):
                            LOGGER.warning(
                                "Video replicate scene prompt removed source UI/end-card instruction"
                            )
                            generated = sanitized
                    segment["feihou_prompt"] = generated
                    segment["feihou_prompt_revision"] = revision
                    return generated
                last_error = ValueError(
                    "提示词缺少双人图卡绑定或六段式字段"
                    if dual else "返回内容缺少六段式字段或顺序不正确"
                )
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"API 连续 {PROMPT_FORMAT_ATTEMPTS} 次未返回有效的六段式 H3 格式："
            f"{last_error}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"视频复刻第 {segment.get('index', '?')} 段提示词分析失败：{exc}"
        ) from exc


def _feihou_markdown(
    project: dict[str, Any],
    segment: dict[str, Any],
    prompt: str,
    *,
    context_frames: int = 0,
) -> str:
    duration = (context_frames / H3_FPS if context_frames else
                float(segment.get("generation_duration") or segment.get("duration") or 4))
    frames = int(segment.get("generation_frames") or round(duration * H3_FPS))
    minutes, rest = divmod(duration, 60)
    end = f"{int(minutes):02d}:{rest:06.3f}"
    aspect = str(project.get("aspect") or "16:9")
    scene_replace = str(project.get("mode") or "") == "scene_swap"
    dual = project.get("mode") == "dual_character_swap"
    lines = [
        "# 视频复刻 · " + ("场景替换" if scene_replace else "人物替换"),
        "@fps 24",
        f"@aspect {aspect}",
        "@mode off" if scene_replace else "@mode swap",
        (
            f"@segment context,window={CHARACTER_WINDOW_FRAMES},overlap={H3_CHAIN_CONTEXT_FRAMES},chunk=30"
            if context_frames else
            f"@segment context,window=192,overlap={H3_CHAIN_CONTEXT_FRAMES},chunk=30"
            if project.get("dynamic_enhance") else
            f"@segment chain,length={frames},overlap=22"
        ),
    ]
    if not scene_replace:
        lines.extend([
            "@characters",
            "1 = 原片人物 A → 图卡 1" if dual else "1 = 原视频中的主角 → 图卡 1",
        ])
    if dual:
        lines.append("2 = 原片人物 B → 图卡 2")
    lines.extend([
        "",
        "===== FEIHOU_SHOT 01 =====",
        f"@range 00:00.000-{end}",
        "@pictures 1,2" if dual else "@pictures 1",
        "@sound source",
        "@face_blur off" if scene_replace or dual else "@face_blur auto",
    ])
    splits = _source_shot_splits(segment) if not context_frames else []
    if splits:
        lines.append(_split_directive(splits))
    lines.append(_clean_h3_prompt(prompt) or prompt)
    return "\n".join(lines)


def _feihou_available() -> bool:
    nodes = COMFY_ROOT / "custom_nodes"
    lora = (
        COMFY_ROOT / "models" / "loras" / "H3"
        / "viggle_remake_swap_comfyui_rank128.safetensors"
    )
    template_ready = (
        Path(str(FEIHOU_REMAKE_WORKFLOW_PATH) + ".enc").is_file()
        or FEIHOU_REMAKE_WORKFLOW_PATH.is_file()
    )
    return (
        template_ready
        and lora.is_file()
        and (nodes / "ComfyUI-FeiHou-Easy-H3").is_dir()
        and (nodes / "ComfyUI-FeiHou-Toolbox").is_dir()
    )


def _trim_replicate_result(
    source: Path,
    destination: Path,
    *,
    visible_duration: float,
    global_start: float,
    head_frames: int,
) -> Path:
    frame_start = max(0, int(head_frames))
    global_first = round(float(global_start) * H3_FPS)
    global_last = round((float(global_start) + float(visible_duration)) * H3_FPS)
    frames = max(1, global_last - global_first)
    destination.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        f"[0:v]select='between(n,{frame_start},{frame_start + frames - 1})',"
        "setpts=PTS-STARTPTS[v]"
    )
    command = [
        str(FFMPEG), "-y", "-v", "error", "-i", str(source),
        "-filter_complex", filters, "-map", "[v]",
    ]
    if bool(_probe_video(source).get("has_audio")):
        start = frame_start / H3_FPS
        end = (frame_start + frames) / H3_FPS
        filters += (
            f";[0:a]atrim=start={start:.6f}:end={end:.6f},"
            "asetpts=PTS-STARTPTS[a]"
        )
        command[7] = filters
        command.extend(["-map", "[a]", "-c:a", "aac", "-b:a", "192k"])
    command.extend([
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", "24", "-movflags", "+faststart",
        str(destination),
    ])
    result = _run(command, timeout=900)
    if result.returncode != 0 or not destination.is_file():
        raise RuntimeError(f"复刻成片精确裁帧失败：{(result.stderr or '')[-300:]}")
    return destination


def _segment_visible_frames(item: dict[str, Any]) -> int:
    start = round(float(item.get("start") or 0) * H3_FPS)
    end = round(float(item.get("end") or 0) * H3_FPS)
    return max(1, end - start)


def _video_frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            str(FFPROBE), "-v", "error", "-count_frames",
            "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(f"视频帧数读取失败：{(result.stderr or '')[:200]}")
    text = str(result.stdout or "").strip().splitlines()
    if text and text[0].isdigit():
        return int(text[0])
    info = _probe_video(path)
    return max(1, round(float(info["duration"]) * float(info["fps"])))


def _save_segment_result(
    project_id: str, job_id: str, item: dict[str, Any], sampled: Path,
    *, head_frames: int, keep_overlap: bool,
) -> None:
    index = int(item["index"])
    destination = _project_dir(project_id) / "segments" / f"result_{index:03d}_{job_id}.mp4"
    _trim_replicate_result(
        sampled, destination,
        visible_duration=float(item["duration"]),
        global_start=float(item["start"]),
        head_frames=head_frames,
    )
    expected = _segment_visible_frames(item)
    actual = _video_frame_count(destination)
    if actual != expected:
        raise RuntimeError(f"第 {index} 段帧数不足：应有 {expected} 帧，实际 {actual} 帧")
    if keep_overlap:
        shutil.copy2(sampled, destination.with_suffix(".overlap.mp4"))
    item.update(result_path=str(destination), status="done", error="",
                frames=actual, expected_frames=expected)


def _queue_time_text(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, float(seconds)), 60)
    return f"{int(minutes):02d}:{rest:06.3f}"


def _source_shot_splits(segment: dict[str, Any]) -> list[float]:
    """Detect hard cuts inside one outer task and snap a very short tail to 0.5 s."""
    source = Path(str(segment.get("source_path") or ""))
    if not source.is_file():
        return []
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    duration = max(0.0, float(segment.get("duration") or 0))
    source_start = max(0.0, float(segment.get("source_start") or 0))
    if duration <= 1.0:
        return []
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        return []
    fps = float(capture.get(cv2.CAP_PROP_FPS) or H3_FPS)
    if fps <= 0:
        capture.release()
        return []
    first_frame = max(0, int(round((float(segment.get("start") or 0) - source_start) * fps)))
    last_frame = max(first_frame + 1, int(round(
        (float(segment.get("end") or 0) - source_start) * fps
    )))
    histograms = []
    times: list[float] = []
    index = 0
    try:
        while index < last_frame:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= first_frame:
                small = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
                hist = cv2.calcHist(
                    [small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]
                )
                cv2.normalize(hist, hist)
                histograms.append(hist)
                times.append(source_start + index / fps)
            index += 1
    finally:
        capture.release()
    if len(histograms) < 4:
        return []

    def distance(left: int, right: int) -> float:
        return 0.5 * float(np.abs(histograms[left] - histograms[right]).sum())

    jumps = [distance(i, i + 1) for i in range(len(histograms) - 1)]
    median = float(np.median(jumps)) if jumps else 0.0
    threshold = max(0.5, 3 * median)
    cuts: list[float] = []
    for position, jump in enumerate(jumps):
        cut = position + 1
        if jump < threshold:
            continue
        if cut + 1 < len(histograms) and distance(cut - 1, cut + 1) < 0.5 * jump:
            continue
        if cut >= 2 and distance(cut - 2, cut) < 0.5 * jump:
            continue
        offset = float(times[cut]) - float(segment.get("start") or 0)
        if duration - offset < 0.6:
            if duration - offset < 0.08:
                continue
            offset = duration - 0.6
        if 0.5 <= offset <= duration - 0.6:
            cuts.append(round(offset, 3))
    result: list[float] = []
    for value in sorted(set(cuts)):
        if not result or value - result[-1] >= 0.5:
            result.append(value)
    return result


def _split_directive(values: list[float], rebase: float = 0.0) -> str:
    points = [float(value) + float(rebase) for value in values]
    return "@split " + ", ".join(_queue_time_text(value) for value in points)


def _stabilize_join_colors(
    source: Path,
    destination: Path,
    *,
    boundaries: list[int],
    expected_frames: int,
    crf: int = 16,
    overlap_shifts: dict[int, tuple[float, float, float]] | None = None,
) -> Path:
    """Match each block's border color to the previous block before joining."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise RuntimeError(f"接缝颜色稳定组件不可用：{exc}") from exc
    if not boundaries or boundaries[-1] != expected_frames:
        raise RuntimeError("接缝颜色稳定参数无效")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("接缝颜色稳定无法读取内部排队成片")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or H3_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("接缝颜色稳定无法读取视频尺寸")

    temporary = destination.with_name(destination.stem + ".color-tmp.mp4")
    command = [
        str(FFMPEG), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.8f}", "-i", "-",
        "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(max(0, min(28, int(crf)))),
        "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", str(temporary),
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, creationflags=NO_WINDOW,
    )
    if process.stdin is None:
        capture.release()
        raise RuntimeError("接缝颜色稳定无法启动编码器")

    mask = np.ones((height, width), dtype=bool)
    top = max(1, int(height * 0.10))
    bottom = min(height - 1, int(height * 0.90))
    left = max(1, int(width * 0.08))
    right = min(width - 1, int(width * 0.92))
    mask[top:bottom, left:right] = False

    def sample_stats(frames: list[Any]) -> tuple[Any, Any]:
        values = []
        for frame in frames:
            ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            values.append(ycc[mask].astype(np.float32))
        sample = np.concatenate(values, axis=0)
        return sample.mean(axis=0), sample.std(axis=0)

    def correct(
        frame: Any,
        transform: tuple[Any, Any, Any, Any] | None,
        weight: float,
        shift: tuple[float, float, float] | None,
    ) -> Any:
        if (transform is None and shift is None) or weight <= 0:
            return frame
        if shift is not None:
            y, cr, cb = shift
            bgr = np.asarray([y + 1.773 * cb, y - .714 * cr - .344 * cb, y + 1.403 * cr], dtype=np.float32)
            return np.clip(np.rint(frame.astype(np.float32) + bgr * weight), 0, 255).astype(np.uint8)
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        source_mean, source_std, target_mean, target_std = transform
        scale = np.clip(target_std / np.maximum(source_std, 1.0), 0.78, 1.25)
        scale = 1.0 + (scale - 1.0) * 0.82
        offset = target_mean - source_mean * scale
        corrected = ycc * scale.reshape(1, 1, 3) + offset.reshape(1, 1, 3)
        blended = ycc + (corrected - ycc) * float(weight)
        return cv2.cvtColor(
            np.clip(blended, 0, 255).astype(np.uint8),
            cv2.COLOR_YCrCb2BGR,
        )

    previous_tail: list[Any] = []
    cursor = 0
    try:
        for boundary in boundaries:
            count = int(boundary) - cursor
            if count <= 0:
                continue
            shift = (overlap_shifts or {}).get(cursor)
            sample_count = min(24 if shift is not None else 12, count)
            head: list[Any] = []
            for _ in range(sample_count):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("内部排队成片帧数不足，无法做接缝颜色稳定")
                head.append(frame)
            transform = None
            if previous_tail and head:
                source_mean, source_std = sample_stats(head[:12])
                target_mean, target_std = sample_stats(previous_tail)
                transform = (source_mean, source_std, target_mean, target_std)
                if shift is not None:
                    # Keep the established correction if the aligned estimate makes
                    # a larger color step on the actual frames at this cut.
                    previous_mean, _ = sample_stats(previous_tail[-1:])
                    first_mean, _ = sample_stats(head[:1])
                    expected = np.asarray(shift)
                    # The low-resolution overlap estimate can round off a small
                    # channel shift. Refine against the cut within that tolerance.
                    shift = tuple(np.clip(previous_mean - first_mean, expected - .75, expected + .75))
                    weights = [1., 2., 2.]
                    aligned, _ = sample_stats([correct(head[0], None, 1., shift)])
                    legacy, _ = sample_stats([correct(head[0], transform, 1., None)])
                    if np.abs(aligned - previous_mean).dot(weights) >= np.abs(legacy - previous_mean).dot(weights):
                        shift = None
            tail = deque(maxlen=12)
            fade_frames = min(24 if shift is not None else 12, len(head))
            for index, frame in enumerate(head):
                ratio = min(1.0, index / max(1, fade_frames - 1))
                weight = 1.0 - ratio * ratio * (3.0 - 2.0 * ratio)
                stable = correct(frame, transform, weight, shift)
                process.stdin.write(stable.tobytes())
                tail.append(stable)
            for _ in range(count - sample_count):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("内部排队成片帧数不足，无法做接缝颜色稳定")
                process.stdin.write(frame.tobytes())
                tail.append(frame)
            previous_tail = list(tail)
            cursor = int(boundary)
        process.stdin.close()
        error = process.stderr.read() if process.stderr is not None else b""
        if process.stderr is not None:
            process.stderr.close()
        code = process.wait(timeout=900)
        if code != 0 or not temporary.is_file():
            raise RuntimeError(f"接缝颜色稳定编码失败：{error.decode('utf-8', errors='replace')[-300:]}")
        if _video_frame_count(temporary) != expected_frames:
            raise RuntimeError("接缝颜色稳定后帧数不一致")
        temporary.replace(destination)
        return destination
    finally:
        capture.release()
        if process.poll() is None:
            process.kill()
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def _join_color_deltas(path: Path, boundaries: list[int]) -> dict[int, float]:
    try:
        import cv2
        import numpy as np
    except Exception:
        return {}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {}
    means: list[Any] = []
    mask = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if mask is None:
                mask = np.ones(frame.shape[:2], dtype=bool)
                height, width = mask.shape
                top, bottom = max(1, int(height * .10)), min(height - 1, int(height * .90))
                left, right = max(1, int(width * .08)), min(width - 1, int(width * .92))
                mask[top:bottom, left:right] = False
            ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            means.append(ycc[mask].mean(axis=0))
    finally:
        capture.release()
    values: dict[int, float] = {}
    weights = np.asarray([1.0, 2.0, 2.0], dtype=np.float32)
    for boundary in dict.fromkeys(int(value) for value in boundaries):
        if not 0 < boundary < len(means):
            continue
        values[boundary] = float(
            np.abs(means[boundary] - means[boundary - 1]).dot(weights) / 5.0
        )
    return values


def _join_color_delta(path: Path, boundaries: list[int]) -> float:
    values = _join_color_deltas(path, boundaries)
    return sum(values.values()) / len(values) if values else 0.0


def _character_groups(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for item in rows:
        group = groups[-1] if groups else []
        if not group or item["start"] != group[-1]["end"] or (
            _segment_visible_frames({"start": group[0]["start"], "end": item["end"]})
            > CHARACTER_GROUP_FRAMES
        ):
            groups.append([item])
        else:
            group.append(item)
    return groups


def _run_character_windows(
    project: dict[str, Any], job_id: str, selected: set[int] | None,
) -> Path | None:
    from .comfy import comfy_client

    project_id = str(project["id"])
    scene_context = str(project.get("mode") or "") == "scene_swap"
    queue_mode = "scene_context" if scene_context else "character_context"
    operation = "背景替换" if scene_context else "人物替换"
    rows = [item for item in project["segments"] if selected is None or int(item["index"]) in selected]
    groups = _character_groups(rows)
    previous_by_end = {round(float(item["end"]) * H3_FPS): item for item in project["segments"]}
    images, fallback_prompt = _reference_inputs(project)
    aspect = str(project.get("aspect") or "16:9")
    sizes = sampling_sizes(_fixed_h3(project), aspect)
    duration_limit = CHARACTER_GROUP_FRAMES + H3_CHAIN_CONTEXT_FRAMES
    fingerprint = hashlib.sha256(json.dumps([
        project.get("context_epoch"), aspect, project["resolution"], project.get("dynamic_enhance"),
        [[(item["index"], item["start"], item["end"]) for item in group] for group in groups],
    ]).encode("utf-8")).hexdigest()

    queue = project.get("internal_queue") or {}
    resume = (selected is None and queue.get("mode") == queue_mode
              and queue.get("fingerprint") == fingerprint and not queue.get("completed"))
    completed = int(queue.get("done_blocks") or 0) if resume else 0
    queue = {
        "mode": queue_mode, "fingerprint": fingerprint, "total_blocks": len(groups),
        "current_block": 1, "resume_block": 1, "done_blocks": 0,
    }
    if selected is None:
        project["internal_queue"] = queue
        for group in groups[completed:]:
            for item in group:
                item.update(status="pending", error="")
        _save(project)

    segment_total = max(1, len(project["segments"]))

    for number, group in enumerate(groups, start=1):
        if job_manager.stopped(job_id):
            raise JobCancelled("用户已停止视频复刻")
        queue.update(current_block=number, resume_block=number)
        if number <= completed and all(
            item.get("status") == "done" and Path(item.get("result_path") or "").is_file()
            and _project_video(project_id, item.get("context_video")) is not None
            for item in group
        ):
            queue["done_blocks"] = number
            continue
        # Rebuilding an earlier group invalidates the handoff to later groups.
        if number <= completed:
            completed = number - 1
            for later in groups[number - 1:]:
                for item in later:
                    item.update(status="pending", error="")
        label = str(group[0]["index"]) if len(group) == 1 else f"{group[0]['index']}–{group[-1]['index']}"
        for item in group:
            item.update(status="running", error="")
        ready = sum(item.get("status") == "done" for item in project["segments"])

        def report(message: str, units: float) -> None:
            percent = round((ready + units) / segment_total * 96, 1)
            project["generation"].update(message=message, progress=percent)
            job_manager.progress(job_id, percent, message)
            _save(project)

        report(f"正在准备{operation}第 {label} 段", 0)

        start = float(group[0]["start"])
        end = float(group[-1]["end"])
        span = {"index": group[0]["index"], "start": start, "end": end, "duration": end - start}
        _prepare_source_segment(project, span, limit_frames=duration_limit, prefix="context_source")
        lead = _source_head_frames(span, duration_limit)
        frame_count = _segment_visible_frames(span) + lead
        source_start = int(span["source_start_frame"])
        continuation = None
        # Use the already sampled pictures at the same source times as the new hidden head.
        previous = previous_by_end.get(source_start + lead)
        if lead and previous and previous.get("status") == "done":
            previous_video = _project_video(project_id, previous.get("context_video"))
            previous_start = previous.get("context_start_frame")
            if previous_start is None or previous_video is None:
                previous_video = _project_video(project_id, previous.get("result_path"))
                previous_start = round(float(previous["start"]) * H3_FPS)
            previous_offset = source_start - int(previous_start)
            if previous_offset >= 0 and previous_video is not None:
                continuation = (previous_video, previous_offset, lead)
        prompt = _skill_prompt(project, span, fallback_prompt)
        if job_manager.stopped(job_id):
            raise JobCancelled("用户已停止视频复刻")
        raw, prompt_id = comfy_client.generate_feihou_remake_video(
            index=int(span["index"]), prompt=prompt,
            markdown=_feihou_markdown(project, span, prompt, context_frames=frame_count),
            reference_image=images[0], reference_video=Path(str(span["source_path"])),
            duration=min(15.0, frame_count / H3_FPS), generation_frames=h3_frame_ceiling(frame_count),
            width=int(sizes["final"][0]), height=int(sizes["final"][1]), aspect=aspect,
            seed=int(time.time_ns() % 1125899906842624),
            owner_job_id=job_id, owner_project_id=project_id,
            dynamic_enhance=bool(project.get("dynamic_enhance")),
            second_reference_image=images[1] if len(images) == 2 else None,
            global_stream=bool(project.get("global_stream")),
            scene_replace=scene_context,
            continuation=continuation,
            first_steps=6 if scene_context else None,
            second_steps=(
                6 if int(project.get("second_steps") or 4) == 6 else 4
            ) if scene_context else None,
            stop_requested=lambda: job_manager.stopped(job_id),
            on_sampling_progress=lambda message, fraction: report(
                f"第 {label} 段 · {message}", len(group) * 0.9 * fraction,
            ),
        )
        actual = _video_frame_count(raw)
        if actual != frame_count:
            raise RuntimeError(
                f"{operation}第 {label} 段帧数不一致：应有 {frame_count} 帧，实际 {actual} 帧"
            )
        sampled = _project_dir(project_id) / "segments" / f"context_{number:03d}_{job_id}.mp4"
        shutil.copy2(raw, sampled)
        report(f"正在导出第 {label} 段预览", len(group) * 0.9)
        for position, item in enumerate(group, start=1):
            _save_segment_result(
                project_id, job_id, item, sampled,
                head_frames=round(float(item["start"]) * H3_FPS) - source_start, keep_overlap=False,
            )
            item.update(context_video=str(sampled), context_start_frame=source_start, prompt_id=prompt_id)
            project["queue_completed"] = ready + position
            report(f"已导出第 {item['index']} 段", len(group) * 0.9 + position * 0.1)
        queue["done_blocks"] = number
        _save(project)

    if job_manager.stopped(job_id):
        raise JobCancelled("用户已停止视频复刻")
    result = _concat_results(project)
    if selected is None:
        queue["completed"] = True
        _save(project)
    return result


def run_work(project_id: str, indexes: list[int] | None = None) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        from .comfy import comfy_client

        project = _load(project_id)
        if not Path(str(project.get("source_path") or "")).is_file():
            raise ValueError("请先上传要复刻的源视频")
        if str(project.get("mode") or "character_swap") not in MODES:
            raise ValueError("视频复刻模式无效")
        scene_swap = project.get("mode") == "scene_swap"
        selected = set(int(value) for value in (indexes or []))
        saved = project.get("segments") or []
        source_duration = float((project.get("source_info") or {}).get("duration") or 0)
        expected = _plan_segments(source_duration, int(project.get("segment_seconds") or 12))
        # A fresh project has no saved segments yet. Validate its requested
        # segment indexes against the planned layout, then split the source.
        available = (
            {int(row.get("index") or 0) for row in saved}
            if saved else {int(row["index"]) for row in expected}
        )
        if selected and not selected.issubset(available):
            raise ValueError("复刻分段编号无效")
        layout_matches = (
            len(saved) == len(expected)
            and all(abs(float(row.get("duration") or 0) - float(want["duration"])) < 0.002
                    for row, want in zip(saved, expected))
        )
        has_result = any(
            row.get("status") == "done"
            or Path(str(row.get("result_path") or "")).is_file()
            for row in saved
        )
        feihou_ready = _feihou_available()
        if project.get("mode") == "dual_character_swap" and not feihou_ready:
            raise RuntimeError("双人替换需要视频复刻节点，请先连接本地生成引擎")
        legacy_scene = scene_swap and not any(item.get("context_video") for item in saved)
        if (not saved
                or any(not Path(str(row.get("source_path") or "")).is_file() for row in saved)
                or (not layout_matches and not has_result)):
            _split_source(project)
            selected = {int(row["index"]) for row in project["segments"]} if indexes is None else selected
        elif indexes is None:
            for row in saved:
                output = Path(str(row.get("result_path") or ""))
                if (row.get("status") != "done" or not output.is_file()
                        or (legacy_scene and not output.with_suffix(".overlap.mp4").is_file())):
                    selected.add(int(row["index"]))
        if indexes is None and scene_swap and feihou_ready and legacy_scene:
            # Existing background projects migrate to the continuous scene
            # context path on their next full run; reruns of an already migrated
            # project still touch only failed or explicitly selected segments.
            selected = {int(row["index"]) for row in project["segments"]}
        project["status"] = "running"
        project["error"] = ""
        project["generation"] = {"status": "running", "progress": 0, "message": "准备复刻", "job_id": job_id}
        _save(project)
        try:
            total = max(1, len(selected))
            remake = not scene_swap and feihou_ready
            scene_context = scene_swap and feihou_ready
            chain = indexes is None and not (remake or scene_context or scene_swap)
            context_dir = _context_dir(project) if not (remake or scene_context or scene_swap) else ""
            with video_gate.slot():
                final_path: Path | None = None
                if remake or scene_context:
                    final_path = _run_character_windows(project, job_id, selected if indexes is not None else None)
                    selected = set()
                selected_position = 0
                for item in project.get("segments") or []:
                    if int(item["index"]) not in selected:
                        continue
                    selected_position += 1
                    if job_manager.stopped(job_id):
                        raise JobCancelled("用户已停止视频复刻")
                    images, fallback_prompt = _reference_inputs(project)
                    _prepare_source_segment(project, item)
                    head = _source_head_frames(item)
                    use_context = chain and (int(item["index"]) == 1 or head == H3_CHAIN_CONTEXT_FRAMES)
                    job_manager.progress(
                        job_id,
                        max(1, project["generation"].get("progress", 0)),
                        f"正在调用 API 分析第 {item['index']} 段参考素材",
                    )
                    prompt = _skill_prompt(project, item, fallback_prompt)
                    item["status"] = "running"
                    item["error"] = ""
                    project["generation"]["message"] = f"正在复刻第 {item['index']}/{len(project['segments'])} 段"
                    project["generation"]["progress"] = round(
                        (selected_position - 1) / total * 92, 1
                    )
                    _save(project)
                    output, prompt_id = comfy_client.generate_replicate_video(
                        index=int(item["index"]),
                        prompt=prompt,
                        reference_image=images[0],
                        reference_video=Path(str(item["source_path"])),
                        reference_video_size=_reference_video_decode_size(project),
                        duration=float(item["generation_duration"]),
                        aspect=str(project.get("aspect") or "16:9"),
                        resolution=str(project.get("resolution") or "540p"),
                        seed=int(time.time_ns() % (2 ** 63 - 1)),
                        context_dir=context_dir,
                        chain=use_context,
                        drive_video_audio=bool((project.get("source_info") or {}).get("has_audio")),
                        scene_swap=scene_swap,
                        steps=8,
                        lora_strength=1.0,
                        video_quality="balanced",
                        h3=_fixed_h3(project),
                        owner_job_id=job_id,
                        owner_project_id=project_id,
                        progress=lambda message: job_manager.progress(
                            job_id, max(1, project["generation"].get("progress", 0)), message),
                        stop_requested=lambda: job_manager.stopped(job_id),
                    )
                    _save_segment_result(
                        project_id, job_id, item, Path(output),
                        head_frames=0 if use_context else head, keep_overlap=scene_swap,
                    )
                    item["prompt_id"] = prompt_id
                    project["generation"]["progress"] = round(
                        selected_position / total * 92, 1
                    )
                    _save(project)
            if job_manager.stopped(job_id):
                raise JobCancelled("用户已停止视频复刻")
            if not (remake or scene_context):
                final_path = _concat_results(project)
            if job_manager.stopped(job_id):
                raise JobCancelled("用户已停止视频复刻")
            project = _load(project_id)
            if str((project.get("generation") or {}).get("job_id") or "") != job_id:
                raise JobCancelled("复刻任务已切换")
            project["result_path"] = str(final_path or "")
            project["status"] = "done"
            project["generation"] = {"status": "done", "progress": 100,
                                     "message": "视频复刻完成", "job_id": job_id}
            _save(project)
            return {"result": str(final_path or "")}
        except Exception as exc:
            project = _load(project_id)
            current_job = str((project.get("generation") or {}).get("job_id") or "")
            if current_job and current_job != job_id and project.get("status") != "cancelling":
                raise
            cancelled = isinstance(exc, JobCancelled) or job_manager.stopped(job_id)
            for item in project.get("segments") or []:
                if item.get("status") == "running":
                    item["status"] = "pending" if cancelled else "failed"
                    item["error"] = "" if cancelled else str(exc)[:300]
            internal_queue = project.get("internal_queue")
            if isinstance(internal_queue, dict) and not internal_queue.get("completed"):
                current_block = max(1, int(internal_queue.get("current_block") or internal_queue.get("resume_block") or 1))
                total_blocks = max(1, int(internal_queue.get("total_blocks") or len(project.get("segments") or []) or 1))
                internal_queue["resume_block"] = min(current_block, total_blocks)
            project["status"] = "cancelled" if cancelled else "failed"
            project["error"] = "" if cancelled else str(exc)[:500]
            stop_message = "已停止视频复刻"
            if cancelled and isinstance(internal_queue, dict) and internal_queue.get("resume_block"):
                stop_message += f" · 可从第 {internal_queue['resume_block']} 块继续"
            project["generation"] = {
                "status": project["status"],
                "progress": project.get("generation", {}).get("progress", 0),
                "message": stop_message if cancelled else str(exc)[:200],
                "job_id": job_id,
            }
            _save(project)
            raise
    return work


def _reconcile_stale_project(project: dict[str, Any]) -> dict[str, Any]:
    if project.get("status") not in {"queued", "running", "cancelling"}:
        return project
    job_id = str((project.get("generation") or {}).get("job_id") or "")
    try:
        job = job_manager.get(job_id) if job_id else {}
    except KeyError:
        job = {}
    if str(job.get("status") or "") in {"queued", "running", "cancelling"}:
        return project
    project["status"] = "cancelled"
    for item in project.get("segments") or []:
        if item.get("status") == "running":
            item["status"] = "pending"
            item["error"] = ""
    internal = project.get("internal_queue")
    message = "上次运行已中断"
    if isinstance(internal, dict) and not internal.get("completed"):
        resume_block = max(1, int(internal.get("current_block") or internal.get("resume_block") or 1))
        total_blocks = max(1, int(internal.get("total_blocks") or len(project.get("segments") or []) or 1))
        internal["resume_block"] = min(resume_block, total_blocks)
        message += f" · 可从第 {internal['resume_block']} 块继续"
    project["generation"] = {
        "status": "cancelled",
        "progress": float((project.get("generation") or {}).get("progress") or 0),
        "message": message,
        "job_id": job_id,
    }
    return _save(project)


@router.get("/projects")
def list_projects() -> list[dict[str, Any]]:
    _ensure_dirs()
    rows = []
    for path in PROJECTS.glob("*/project.json"):
        try:
            project = _load(path.parent.name)
        except HTTPException:
            continue
        project = _reconcile_stale_project(project)
        rows.append({
            "id": project["id"],
            "name": project.get("name") or "视频复刻",
            "updated_at": project.get("updated_at") or 0,
            "mode": project.get("mode"),
            "status": project.get("status"),
            "segment_count": len(project.get("segments") or []),
        })
    return sorted(rows, key=lambda item: float(item.get("updated_at") or 0), reverse=True)


@router.post("/import")
async def import_project(file: UploadFile = File(...)) -> dict[str, Any]:
    handle = tempfile.NamedTemporaryFile(prefix="szy-video-replicate-", suffix=".vrzr", delete=False)
    source = Path(handle.name)
    try:
        with handle:
            total = 0
            while chunk := await file.read(1 << 20):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise HTTPException(status_code=413, detail="视频复刻项目包不能超过100GB")
                handle.write(chunk)
        return await run_in_threadpool(_import_project_archive, source)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"视频复刻项目包无法导入：{exc}") from None
    finally:
        source.unlink(missing_ok=True)


@router.get("/projects/{project_id}/export")
def export_project(project_id: str) -> FileResponse:
    project = _reconcile_stale_project(_load(project_id))
    if project.get("status") in {"queued", "running", "cancelling"}:
        raise HTTPException(status_code=409, detail="视频复刻仍在运行或正在停止，请完全停止后再导出项目")
    handle = tempfile.NamedTemporaryFile(prefix="szy-video-replicate-", suffix=".vrzr", delete=False)
    archive = Path(handle.name)
    handle.close()
    try:
        _write_project_archive(project_id, archive)
    except Exception:
        archive.unlink(missing_ok=True)
        raise
    return FileResponse(
        archive,
        filename=_archive_export_name(str(project.get("name") or "视频复刻项目")),
        media_type="application/zip",
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


@router.post("/projects")
def create_project(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    _ensure_dirs()
    project_id = uuid.uuid4().hex[:12]
    folder = _project_dir(project_id)
    folder.mkdir(parents=True, exist_ok=False)
    project = {
        "id": project_id,
        "name": str(payload.get("name") or "视频复刻项目").strip()[:60],
        "mode": "character_swap",
        "prompt": "",
        "segment_seconds": 12,
        "aspect": "16:9",
        "resolution": DEFAULT_RESOLUTION,
        "first_steps": 6,
        "second_steps": 4,
        "context_epoch": 0,
        "dynamic_enhance": False,
        "global_stream": False,
        "source_path": "",
        "source_info": {},
        "character_path": "",
        "character_2_path": "",
        "scene_path": "",
        "segments": [],
        "result_path": "",
        "status": "idle",
        "error": "",
        "two_pass": True,
        "generation": {"status": "idle", "progress": 0, "message": "", "job_id": ""},
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    return _public(_save(project))


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    return _public(_reconcile_stale_project(_load(project_id)))


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") == "running":
        raise HTTPException(status_code=409, detail="视频复刻正在运行，请先停止")
    if "name" in payload:
        project["name"] = str(payload["name"] or "").strip()[:60] or project["name"]
    source_changed = False
    if "prompt" in payload:
        prompt = str(payload["prompt"] or "")[:12000]
        if prompt != project.get("prompt"):
            project["context_epoch"] = int(project.get("context_epoch") or 0) + 1
            for item in project.get("segments") or []:
                item["status"] = "pending"
                item["error"] = ""
                item["result_path"] = ""
        project["prompt"] = prompt
    if "mode" in payload:
        mode = str(payload["mode"] or "")
        if mode not in MODES:
            raise HTTPException(status_code=400, detail="视频复刻模式无效")
        source_changed |= mode != project.get("mode")
        project["mode"] = mode
    for key in ("character_1_description", "character_2_description"):
        if key in payload:
            value = " ".join(str(payload[key] or "").split())[:120]
            source_changed |= value != (project.get(key) or "")
            project[key] = value
    if "global_stream" in payload:
        value = payload["global_stream"]
        if not isinstance(value, bool):
            raise HTTPException(status_code=400, detail="省显存设置必须为开关")
        project["global_stream"] = value
    if "segment_seconds" in payload:
        try:
            seconds = int(round(float(payload["segment_seconds"])))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="分段时长必须是 4–15 秒的整数") from exc
        if not 4 <= seconds <= 15:
            raise HTTPException(status_code=400, detail="分段时长必须是 4–15 秒的整数")
        source_changed |= seconds != int(project.get("segment_seconds") or 12)
        project["segment_seconds"] = seconds
    if "dynamic_enhance" in payload:
        dynamic_enhance = bool(payload.get("dynamic_enhance"))
        if dynamic_enhance and not (
            COMFY_ROOT / "models" / "loras" / "H3" / "FeiHou_H3_Remix_Enhancer_v1.safetensors"
        ).is_file():
            raise HTTPException(status_code=400, detail="高动态戏 LoRA 未安装")
        source_changed |= dynamic_enhance != bool(project.get("dynamic_enhance"))
        project["dynamic_enhance"] = dynamic_enhance
    if "second_steps" in payload:
        try:
            second_steps = int(payload["second_steps"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="二采步数只支持 4 或 6") from exc
        if second_steps not in {4, 6}:
            raise HTTPException(status_code=400, detail="二采步数只支持 4 或 6")
        if second_steps != int(project.get("second_steps") or 4):
            for item in project.get("segments") or []:
                item["status"] = "pending"
                item["error"] = ""
                item["result_path"] = ""
            project["result_path"] = ""
        project["second_steps"] = second_steps
    for key, allowed in (("aspect", {"16:9", "9:16", "21:9", "1:1", "3:4", "4:3", "3:2", "2:3"}),
                         ("resolution", set(RESOLUTION_MP))):
        if key in payload:
            value = str(payload[key] or "")
            if value not in allowed:
                raise HTTPException(status_code=400, detail=f"{key} 取值无效")
            source_changed |= value != project.get(key)
            project[key] = value
    if source_changed:
        project["context_epoch"] = int(project.get("context_epoch") or 0) + 1
        project["segments"] = []
        project["result_path"] = ""
    project["status"] = "idle"
    project["two_pass"] = True
    return _public(_save(project))


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") == "running":
        raise HTTPException(status_code=409, detail="视频复刻正在运行，请先停止")
    folder = _project_dir(project_id)
    if folder.is_symlink() or not folder.resolve().is_relative_to(PROJECTS.resolve()):
        raise HTTPException(status_code=400, detail="项目路径异常")
    shutil.rmtree(folder)
    return {"deleted": project_id}


@router.post("/projects/{project_id}/uploads/{kind}")
async def upload(project_id: str, kind: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") == "running":
        raise HTTPException(status_code=409, detail="视频复刻正在运行，请先停止")
    folder = _project_dir(project_id) / "uploads"
    if kind == "source":
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(status_code=400, detail="源文件必须是视频")
        destination = folder / f"source{suffix}"
        await _store_upload(file, destination, VIDEO_EXTENSIONS)
        project["source_path"] = str(destination)
        project["source_info"] = _probe_video(destination)
    elif kind in {"character", "character_2", "scene"}:
        suffix = Path(file.filename or "").suffix.lower()
        destination = folder / f"{kind}{suffix}"
        await _store_upload(file, destination, IMAGE_EXTENSIONS)
        project[f"{kind}_path"] = str(destination)
    else:
        raise HTTPException(status_code=404, detail="上传类型无效")
    project["context_epoch"] = int(project.get("context_epoch") or 0) + 1
    project["segments"] = []
    project["result_path"] = ""
    project["status"] = "idle"
    project["error"] = ""
    return _public(_save(project))


@router.post("/projects/{project_id}/run")
def run(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    from .ai_service import ai_service

    if not ai_service.configured():
        raise HTTPException(
            status_code=400,
            detail="视频复刻需要先在设置中配置视觉 LLM API，用于逐段分析参考视频和参考图",
        )
    project = _load(project_id)
    if project.get("status") in {"queued", "running", "cancelling"}:
        raise HTTPException(status_code=409, detail="视频复刻仍在运行或正在停止，请等待完全停止后再继续")
    if not Path(str(project.get("source_path") or "")).is_file():
        raise HTTPException(status_code=400, detail="请先上传源视频")
    if project.get("mode") in CHARACTER_MODES and not Path(str(project.get("character_path") or "")).is_file():
        raise HTTPException(status_code=400, detail="请先上传替换人物图")
    if project.get("mode") == "dual_character_swap":
        if not Path(str(project.get("character_2_path") or "")).is_file():
            raise HTTPException(status_code=400, detail="请先上传人物 B 的目标参考图")
        targets = [str(project.get(f"character_{number}_description") or "").strip() for number in (1, 2)]
        if not all(targets) or targets[0] == targets[1]:
            raise HTTPException(status_code=400, detail="请分别填写原片中人物 A 和 B 的不同特征")
    if (project.get("mode") == "dual_character_swap" or project.get("global_stream")) and not _feihou_available():
        raise HTTPException(status_code=400, detail="请连接本地生成引擎并确认视频复刻节点已加载")
    if project.get("mode") == "scene_swap" and not Path(str(project.get("scene_path") or "")).is_file():
        raise HTTPException(status_code=400, detail="请先上传目标场景图")
    if str(project.get("resolution") or "") not in RESOLUTION_MP:
        raise HTTPException(status_code=400, detail="视频复刻双采最低使用 540p")
    if bool(project.get("dynamic_enhance")) and not (
        COMFY_ROOT / "models" / "loras" / "H3" / "FeiHou_H3_Remix_Enhancer_v1.safetensors"
    ).is_file():
        raise HTTPException(status_code=400, detail="高动态戏 LoRA 未安装")
    # 免费版只在真正创建任务时扣一次；有效体验码/激活码在 helper 内直接放行。
    from .main import _consume_free_quota
    _consume_free_quota("video_replicate")
    raw_indexes = payload.get("indexes")
    indexes = [int(value) for value in raw_indexes] if isinstance(raw_indexes, list) else None
    job = job_manager.submit(f"vr_{project_id}", "video_replicate", run_work(project_id, indexes),
                             f"video_replicate:{project_id}")
    job_manager.update(job["id"], name=f"视频复刻 · {project.get('name') or '未命名项目'}")
    job = job_manager.get(job["id"])
    project["generation"] = {"status": "queued", "progress": 0, "message": "排队中", "job_id": job["id"]}
    project["status"] = "queued"
    _save(project)
    return {"job": job, "project": _public(project)}


@router.post("/projects/{project_id}/cancel")
def cancel(project_id: str) -> dict[str, Any]:
    from .comfy import cancel_comfy_prompt, comfy_client

    project = _load(project_id)
    job_id = str((project.get("generation") or {}).get("job_id") or "")
    was_running = False
    if job_id:
        try:
            was_running = str(job_manager.get(job_id).get("status") or "") == "running"
            job_manager.stop(job_id)
        except KeyError:
            pass
    internal = project.get("internal_queue") if isinstance(project.get("internal_queue"), dict) else {}
    prompt_ids = {
        str(internal.get("initial_prompt_id") or ""),
        *(str(value or "") for value in internal.get("prompt_ids") or []),
    }
    prompt_ids.discard("")
    if prompt_ids:
        try:
            comfy_base = str(comfy_client.settings().get("comfy_url") or "")
            for prompt_id in prompt_ids:
                cancel_comfy_prompt(comfy_base, prompt_id)
        except Exception:
            # Job cancellation remains authoritative; cleanup is best effort.
            pass
    project["status"] = "cancelling" if was_running else "cancelled"
    project["generation"] = {
        **(project.get("generation") or {}),
        "status": project["status"],
        "message": "正在中断当前复刻任务…" if was_running else "已停止视频复刻",
    }
    return _public(_save(project))


@router.get("/projects/{project_id}/file/{kind}")
@router.get("/projects/{project_id}/file/{kind}/{index}")
def file_response(project_id: str, kind: str, index: int | None = None) -> FileResponse:
    project = _load(project_id)
    if kind == "source":
        path = Path(str(project.get("source_path") or ""))
    elif kind in {"character", "character_2"}:
        path = Path(str(project.get(f"{kind}_path") or ""))
    elif kind == "scene":
        path = Path(str(project.get("scene_path") or ""))
    elif kind == "result":
        path = Path(str(project.get("result_path") or ""))
    elif kind == "segment" and index is not None:
        row = next((item for item in project.get("segments") or []
                    if int(item.get("index") or 0) == int(index)), None)
        path = Path(str((row or {}).get("result_path") or ""))
    else:
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(_safe_project_file(project_id, path))
