"""一键发布 · 素材管理：把主视频和若干插入片段合成一条（纯 ffmpeg，CPU，不占显卡）。

和既有模块的关系（沿用配音 / 字幕 / 发布 / 超清重塑那条铁律）：
1. 本文件是新增文件；除 main.py 里一行注册外，不改任何旧模块代码；
2. 全部接口挂在 /api/media_manager/* 下，互不干扰；
3. 只做本地 ffmpeg 拼接，不调任何外部 API；
4. 用户明确要的语义：**主视频画面不动**，插入的片段按"片头 / 片尾 / 第 N 秒处"塞进去；
   尺寸不一样就等比缩放居中、四周补黑边，保证画面完整不被裁。

拼接流程（每一段都先"归一化"再拼，避免不同编码/尺寸/帧率直接拼接出错）：
    主视频按插入点切成若干 parts
    顺序 = 片头片段 → 主视频第1段 →（第1个插入点后的片段）→ 主视频第2段 → … → 片尾片段
    每段统一：H.264 / yuv420p / 主视频的宽高与帧率 / AAC 48k 立体声（源没声音就补静音）
    最后用 concat 解复用器 -c copy 串起来（归一化后参数一致，拼接不重编码、不糊画质）
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import DATA_DIR, FFMPEG, FFPROBE, atomic_json_write

router = APIRouter(prefix="/api/media_manager", tags=["media-manager"])

MEDIA_DIR = DATA_DIR / "media_manager"
UPLOAD_DIR = MEDIA_DIR / "uploads"
WORK_DIR = MEDIA_DIR / "work"
OUTPUT_DIR = MEDIA_DIR / "outputs"
INDEX_PATH = MEDIA_DIR / "assets.json"

ALLOWED_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts")
MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024     # 单个文件 8GB 上限（够放长片，也防误传）

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_QUEUE: "queue.Queue[str]" = queue.Queue()
_WORKER_STARTED = False


# ------------------------------------------------------------------ 基础设施

def _ensure_dirs() -> None:
    for folder in (MEDIA_DIR, UPLOAD_DIR, WORK_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def _load_assets() -> list[dict[str, Any]]:
    _ensure_dirs()
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("assets") if isinstance(data, dict) else data
    return [item for item in (items or []) if Path(str(item.get("path") or "")).is_file()]


def _save_assets(items: list[dict[str, Any]]) -> None:
    _ensure_dirs()
    atomic_json_write(INDEX_PATH, {"assets": items})


def _probe(video: Path) -> dict[str, Any]:
    """读时长 / 宽高 / 帧率 / 有没有音轨（都用包内 ffprobe）。"""
    result = subprocess.run(
        [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,duration", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(f"读不出视频信息（文件可能损坏或不是视频）：{(result.stderr or '')[:160]}")
    payload = json.loads(result.stdout or "{}")
    stream = (payload.get("streams") or [{}])[0]
    num, _, den = str(stream.get("r_frame_rate") or "0/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        fps = 0.0
    duration = float(stream.get("duration") or (payload.get("format") or {}).get("duration") or 0)
    if duration <= 0 or int(stream.get("width") or 0) <= 0:
        raise RuntimeError("这个文件里没有可用的视频轨道")
    try:
        audio = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_type", "-of", "json", str(video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=120, creationflags=_NO_WINDOW,
        )
        has_audio = bool(json.loads(audio.stdout or "{}").get("streams"))
    except (ValueError, OSError, subprocess.SubprocessError):
        has_audio = False
    return {
        "duration": round(duration, 3),
        "fps": round(fps or 30.0, 4),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "has_audio": has_audio,
    }


def _run_ffmpeg(args: list[str], timeout: int = 7200) -> None:
    result = subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", *args],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout, creationflags=_NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 处理失败：{(result.stderr or '').strip()[-300:]}")


def _asset(asset_id: str) -> dict[str, Any]:
    for item in _load_assets():
        if str(item.get("id")) == str(asset_id):
            path = Path(str(item.get("path") or ""))
            if path.is_file():
                return {**item, "path": str(path)}
    raise HTTPException(status_code=404, detail="素材不存在或已被删除，请重新上传")


def _public_asset(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"), "kind": item.get("kind"), "name": item.get("name"),
        "duration": item.get("duration"), "width": item.get("width"),
        "height": item.get("height"), "fps": item.get("fps"),
        "has_audio": item.get("has_audio"), "created": item.get("created"),
        "url": f"/api/media_manager/assets/{item.get('id')}/file",
    }


# ------------------------------------------------------------------ 归一化与拼接

def _normalize(src: Path, dst: Path, *, width: int, height: int, fps: float,
               has_audio: bool, start: float = 0.0, duration: float) -> None:
    """把一段视频转成"统一规格"的临时片段（这是拼接不出错的关键）。"""
    duration = max(0.2, float(duration))
    chain = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bicubic,"
             f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x000000,setsar=1,"
             f"fps={fps:.6f},format=yuv420p")
    args = ["-y"]
    if start > 0.01:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(src)]
    if not has_audio:
        args += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i",
                 "anullsrc=channel_layout=stereo:sample_rate=48000"]
    args += ["-t", f"{duration:.3f}"]
    args += ["-vf", chain, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
             "-pix_fmt", "yuv420p"]
    if has_audio:
        args += ["-af", "aresample=async=1:first_pts=0", "-c:a", "aac",
                 "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    else:
        args += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac",
                 "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest"]
    args += ["-movflags", "+faststart", str(dst)]
    _run_ffmpeg(args)


def _concat(parts: list[Path], out_path: Path, work: Path) -> None:
    list_file = work / "concat.txt"
    lines = []
    for part in parts:
        text = str(part).replace("'", "'\\''")
        lines.append(f"file '{text}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _run_ffmpeg(["-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                 "-c", "copy", "-movflags", "+faststart", str(out_path)])


def _pieces(main: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把"主视频 + 插入指令"摊平成一串待归一化的片段（顺序就是最终成片顺序）。"""
    duration = float(main["duration"])
    head = [it for it in items if it["position"] == "head"]
    tail = [it for it in items if it["position"] == "tail"]
    ats = sorted((it for it in items if it["position"] == "at"), key=lambda it: float(it["at"]))
    pieces: list[dict[str, Any]] = []
    for it in head:
        asset = _asset(it["id"])
        pieces.append({"asset": asset, "start": 0.0, "duration": float(asset["duration"])})
    cursor = 0.0
    for it in ats:
        cut = max(0.0, min(float(it["at"]), duration))
        if cut - cursor > 0.05:
            pieces.append({"asset": main, "start": cursor, "duration": cut - cursor})
            cursor = cut
        asset = _asset(it["id"])
        pieces.append({"asset": asset, "start": 0.0, "duration": float(asset["duration"])})
    if duration - cursor > 0.05:
        pieces.append({"asset": main, "start": cursor, "duration": duration - cursor})
    for it in tail:
        asset = _asset(it["id"])
        pieces.append({"asset": asset, "start": 0.0, "duration": float(asset["duration"])})
    return pieces


# ------------------------------------------------------------------ 任务队列

def _ensure_worker() -> None:
    global _WORKER_STARTED
    with _LOCK:
        if _WORKER_STARTED:
            return
        _WORKER_STARTED = True
        threading.Thread(target=_worker_loop, daemon=True, name="media-manager-worker").start()


def _worker_loop() -> None:
    while True:
        job_id = _QUEUE.get()
        try:
            _run_job(job_id)
        except Exception as exc:  # noqa: BLE001 - 任务失败只标记，不拖垮线程
            with _LOCK:
                job = _JOBS.get(job_id)
                if job is not None:
                    job.update(state="failed", error=str(exc)[:400], finished=time.time())
        finally:
            _QUEUE.task_done()


def _set(job: dict[str, Any], **fields: Any) -> None:
    with _LOCK:
        job.update(fields)


def _run_job(job_id: str) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        main = _asset(job["main_id"])
        items = job["items"]
    work = WORK_DIR / job_id
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        pieces = _pieces(main, items)
        if len(pieces) < 2:
            raise RuntimeError("至少要有主视频加一个插入片段，才有东西可拼")
        width, height = int(main["width"]), int(main["height"])
        fps = float(main["fps"] or 30.0)
        total = len(pieces) + 1
        _set(job, state="running", progress=0.0, total=total,
             message=f"正在处理第 1/{len(pieces)} 段素材…")
        parts: list[Path] = []
        for index, piece in enumerate(pieces, 1):
            asset = piece["asset"]
            target = work / f"part_{index:03d}.mp4"
            _normalize(Path(str(asset["path"])), target, width=width, height=height, fps=fps,
                       has_audio=bool(asset.get("has_audio")), start=float(piece["start"]),
                       duration=float(piece["duration"]))
            parts.append(target)
            _set(job, progress=round(index / total * 100, 1),
                 message=f"正在处理第 {index}/{len(pieces)} 段素材…")
        output = OUTPUT_DIR / f"{job_id}.mp4"
        _set(job, message="正在按顺序拼接…", progress=round(len(pieces) / total * 100, 1))
        _concat(parts, output, work)
        info = _probe(output)
        expect = sum(float(piece["duration"]) for piece in pieces)
        _set(job, state="done", progress=100.0, message="合成完成", finished=time.time(),
             output=str(output), output_name=job.get("output_name") or "拼接成片.mp4",
             output_duration=info["duration"], output_width=info["width"],
             output_height=info["height"], note=(
                 "" if abs(info["duration"] - expect) <= 2.0 else
                 f"成片时长 {info['duration']:.1f}s 与预计 {expect:.1f}s 略有出入（分段边界导致，属正常）"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job["id"], "state": job["state"], "progress": job.get("progress", 0.0),
        "message": job.get("message", ""), "error": job.get("error", ""),
        "note": job.get("note", ""), "total": job.get("total", 0),
        "output_duration": job.get("output_duration"), "output_width": job.get("output_width"),
        "output_height": job.get("output_height"), "output_name": job.get("output_name", ""),
        "output_url": f"/api/media_manager/jobs/{job['id']}/file" if job.get("output") else "",
    }


# ------------------------------------------------------------------ 接口

@router.get("/assets")
def list_assets() -> list[dict[str, Any]]:
    return [_public_asset(item) for item in _load_assets()]


@router.post("/assets")
async def upload_asset(kind: str = "clip", file: UploadFile = File(...)) -> dict[str, Any]:
    if kind not in {"main", "clip"}:
        raise HTTPException(status_code=400, detail="素材类型只支持 main / clip")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的视频格式：{suffix or '未知'}")
    _ensure_dirs()
    asset_id = uuid.uuid4().hex[:12]
    target = UPLOAD_DIR / f"{asset_id}{suffix}"
    written = 0
    with target.open("wb") as handle:
        while chunk := await file.read(1 << 20):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="单个文件不能超过 8GB")
            handle.write(chunk)
    try:
        info = _probe(target)
    except Exception as exc:  # noqa: BLE001 - 不是视频就当场告诉用户
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from None
    entry = {"id": asset_id, "kind": kind, "name": Path(file.filename or target.name).name,
             "path": str(target), "created": time.time(), **info}
    with _LOCK:
        items = _load_assets()
        items.append(entry)
        _save_assets(items)
    return _public_asset(entry)


@router.delete("/assets/{asset_id}")
def delete_asset(asset_id: str) -> dict[str, Any]:
    with _LOCK:
        items = _load_assets()
        keep, removed = [], None
        for item in items:
            if str(item.get("id")) == str(asset_id):
                removed = item
            else:
                keep.append(item)
        if removed is None:
            raise HTTPException(status_code=404, detail="素材不存在")
        Path(str(removed.get("path") or "")).unlink(missing_ok=True)
        _save_assets(keep)
    return {"ok": True}


@router.delete("/assets")
def clear_assets() -> dict[str, Any]:
    """清空已上传的全部素材（界面上 × 下面的「清空」用）。

    只删上传的主视频 / 片段，已经合成好的成片（outputs/）不动 —— 用户可能还没下载。
    """
    with _LOCK:
        items = _load_assets()
        for item in items:
            Path(str(item.get("path") or "")).unlink(missing_ok=True)
        _save_assets([])
    return {"ok": True, "removed": len(items)}


@router.get("/assets/{asset_id}/file")
def asset_file(asset_id: str) -> FileResponse:
    item = _asset(asset_id)
    return FileResponse(item["path"], media_type="video/mp4",
                        headers={"Cache-Control": "no-store"})


@router.post("/jobs")
def create_job(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    main_id = str(payload.get("main_id") or "").strip()
    if not main_id:
        raise HTTPException(status_code=400, detail="请先上传主视频")
    main = _asset(main_id)
    raw_items = payload.get("items") or []
    if not isinstance(raw_items, list) or not raw_items:
        raise HTTPException(status_code=400, detail="请先给插入片段选好位置（片头 / 片尾 / 第几秒）")
    items: list[dict[str, Any]] = []
    for raw in raw_items:
        position = str(raw.get("position") or "")
        if position not in {"head", "tail", "at"}:
            raise HTTPException(status_code=400, detail="插入位置只能是片头 / 片尾 / 第几秒")
        entry = {"id": str(raw.get("id") or ""), "position": position}
        if position == "at":
            try:
                entry["at"] = max(0.0, float(raw.get("at") or 0))
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="插入时间点填的不是数字") from None
        _asset(entry["id"])
        items.append(entry)
    job_id = uuid.uuid4().hex[:12]
    job = {"id": job_id, "state": "queued", "progress": 0.0, "message": "排队中",
           "error": "", "note": "", "main_id": main_id, "items": items,
           "output_name": str(payload.get("output_name") or "").strip(), "created": time.time()}
    with _LOCK:
        _JOBS[job_id] = job
    _ensure_worker()
    _QUEUE.put(job_id)
    return _public_job(job)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在（软件重启过就会清空，重拼一次即可）")
    return _public_job(job)


@router.get("/jobs/{job_id}/file")
def job_file(job_id: str) -> FileResponse:
    with _LOCK:
        job = _JOBS.get(job_id)
    if job is None or not job.get("output"):
        raise HTTPException(status_code=404, detail="成片还没生成好")
    path = Path(str(job["output"]))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="成片文件不在了，请重新合成")
    return FileResponse(path, media_type="video/mp4",
                        filename=str(job.get("output_name") or "拼接成片.mp4"),
                        headers={"Cache-Control": "no-store"})


@router.get("/outputs")
def list_outputs() -> list[dict[str, Any]]:
    """最近合成过的成片（软件重启后还能回来下载）。"""
    _ensure_dirs()
    files = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]
    return [{"id": path.stem, "name": "拼接成片.mp4", "size": path.stat().st_size,
             "created": path.stat().st_mtime,
             "url": f"/api/media_manager/outputs/{path.stem}/file"} for path in files]


@router.get("/outputs/{output_id}/file")
def output_file(output_id: str) -> FileResponse:
    if not output_id.isalnum():
        raise HTTPException(status_code=400, detail="成片编号不合法")
    path = OUTPUT_DIR / f"{output_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="成片文件不在了")
    return FileResponse(path, media_type="video/mp4", filename="拼接成片.mp4",
                        headers={"Cache-Control": "no-store"})
