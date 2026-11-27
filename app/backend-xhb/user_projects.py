"""User project migration. Never includes application settings or authorization."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from . import infinite_canvas as ic, longstory as ls, video_replicate as vr
from .store import ProjectStore, project_store

router = APIRouter(prefix="/api/user-projects", tags=["user-projects"])
LOCK = threading.Lock()
DOWNLOADS: dict[str, tuple[Path, float]] = {}
FORMAT = "shuzhidaoyan-user-projects-v1"
MAX_BYTES = 200 * 1024 ** 3
MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif", ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".srt", ".vtt", ".ass", ".txt", ".csv", ".npz", ".npy", ".pt", ".safetensors"}
PRIVATE = re.compile(r"(?:api[_-]?key|(?:access|refresh|auth)[_-]?token|password|cookies?|credentials?|activation[_-]?code|machine[_-]?id|license(?:[_-].*)?|licensing)", re.I)
VIDEO_REPLICATE_ARCHIVE_ROOT = "shuziren-video-replicate"


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if not PRIVATE.fullmatch(str(k)) and not str(k).lower().endswith(("_api_key", "_password", "_cookie", "_token"))}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _portable_video_replicate_project(project: dict, folder: Path) -> dict:
    """Keep project metadata and convert only in-project absolute file paths to POSIX relatives."""
    root = folder.resolve()

    def relative(value: Any) -> str:
        try:
            return Path(str(value)).resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            return ""

    def walk(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if str(key).endswith("_path") and isinstance(item, str):
                    result[key] = relative(item) if item else ""
                else:
                    result[key] = walk(item)
            return result
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk(clean(copy.deepcopy(project)))


def idle():
    from .jobs import job_manager
    if any(j.get("status") in {"queued", "running"} for j in job_manager._jobs.values()) or any(t.is_alive() for t in ls._RUNNING.values()) or any(c["running_count"] for c in ic.list_canvases()):
        raise HTTPException(409, "请等待生成任务结束后再导出或导回项目")


def safe_zip(archive: zipfile.ZipFile):
    infos = archive.infolist()
    if len(infos) > 100000 or sum(i.file_size for i in infos) > MAX_BYTES or len({i.filename.casefold() for i in infos}) != len(infos):
        raise ValueError("迁移包过大或含重复文件")
    for info in infos:
        path = PurePosixPath(info.filename)
        if "\\" in info.filename or path.is_absolute() or ".." in path.parts or ":" in info.filename or ((info.external_attr >> 16) & 0o170000) == 0o120000:
            raise ValueError("迁移包包含非法路径")


def export_bundle(destination: Path) -> dict:
    """Whitelist every project family and the shared media registry only."""
    idle()
    counts = {"projects": 0, "longstory": 0, "video_replicate": 0, "canvases": 0, "assets": 0}
    with tempfile.TemporaryDirectory(prefix="szy-user-export-") as temp:
        stage = Path(temp)
        entries = []
        for summary in project_store.list():
            folder = project_store.project_dir(summary["id"])
            target = stage / f"{summary['id']}.szrproj"
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as package:
                for path in folder.rglob("*"):
                    if not path.is_file() or path.is_symlink() or folder.resolve() not in path.resolve().parents:
                        continue
                    if path.name != "project.json" and path.suffix.lower() not in MEDIA:
                        continue
                    if PRIVATE.search(path.stem) or path.name.lower() in {"settings.json", "accounts.json"}:
                        continue
                    name = "shuziren-project/" + path.relative_to(folder).as_posix()
                    if path.name == "project.json":
                        package.writestr(name, json.dumps(clean(json.loads(path.read_text(encoding="utf-8"))), ensure_ascii=False))
                    else:
                        package.write(path, name)
            entries.append(("project", target)); counts["projects"] += 1
        for path in sorted(ls.PROJECTS_DIR.glob("*.json")):
            project = json.loads(path.read_text(encoding="utf-8"))
            manifest = copy.deepcopy(project)
            target = stage / (path.stem + ".lszr")
            written = {}
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as package:
                slots = ls._path_slots(manifest)
                output = Path(ls._settings()["comfy_output_dir"])
                for segment in manifest.get("segments", []):
                    relative = segment.get("context_path")
                    expected = ls.context_slot(project["id"], segment["index"])
                    context = output / expected
                    if relative == expected and context.is_file() and segment.get("context_mtime_ns") == context.stat().st_mtime_ns:
                        segment["context_path"] = str(context); slots.append((segment, "context_path"))
                    else:
                        segment.pop("context_path", None); segment.pop("context_mtime_ns", None)
                for index, (container, key) in enumerate(slots):
                    source = Path(str(container.get(key) or ""))
                    if not source.is_file() or source.suffix.lower() not in {*ic.EXTS, ".safetensors"}:
                        container[key] = ""; continue
                    resolved = source.resolve()
                    if resolved not in written:
                        written[resolved] = f"files/{index:04d}{source.suffix.lower()}"
                        package.write(source, f"{ls.ARCHIVE_ROOT}/{written[resolved]}")
                    container[key] = written[resolved]
                package.writestr(f"{ls.ARCHIVE_ROOT}/{ls.ARCHIVE_MANIFEST}", json.dumps(clean(manifest), ensure_ascii=False))
            entries.append(("longstory", target)); counts["longstory"] += 1
        if vr.PROJECTS.is_dir():
            for folder in sorted(p for p in vr.PROJECTS.iterdir() if p.is_dir()):
                project_path = folder / "project.json"
                if not project_path.is_file():
                    continue
                project = json.loads(project_path.read_text(encoding="utf-8"))
                portable = _portable_video_replicate_project(project, folder)
                target = stage / (folder.name + ".vrzr")
                with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as package:
                    package.writestr(
                        f"{VIDEO_REPLICATE_ARCHIVE_ROOT}/project.json",
                        json.dumps(portable, ensure_ascii=False),
                    )
                    for file in folder.rglob("*"):
                        if (
                            not file.is_file()
                            or file == project_path
                            or file.is_symlink()
                            or folder.resolve() not in file.resolve().parents
                            or file.suffix.lower() not in MEDIA
                            or PRIVATE.search(file.stem)
                        ):
                            continue
                        relative = file.relative_to(folder).as_posix()
                        package.write(file, f"{VIDEO_REPLICATE_ARCHIVE_ROOT}/{relative}")
                entries.append(("video_replicate", target))
                counts["video_replicate"] += 1
        with ic.LOCK:
            media = ic.media_all()
            canvases = [ic.read(p) for p in sorted((ic.BASE / "canvases").glob("*.json"))]
            canvases = [clean(c) for c in canvases if c]
            for canvas in canvases:
                canvas.pop("jobs", None)
            counts["canvases"] = len(canvases)
            counts["assets"] = sum(bool(m.get("asset")) for m in media.values())
            manifest = {"format": FORMAT, "counts": counts, "entries": [], "canvases": canvases, "media": clean(media)}
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED, allowZip64=True) as package:
                for index, (kind, source) in enumerate(entries):
                    name = f"{kind}/{index:05d}{source.suffix}"
                    package.write(source, name)
                    manifest["entries"].append({"kind": kind, "path": name, "sha256": digest(source)})
                for mid, item in media.items():
                    source = ic.media_path(mid)
                    if not source.is_file():
                        raise ValueError("素材文件缺失，请检查资产库后重试")
                    name = f"media/{mid}{source.suffix.lower()}"
                    package.write(source, name)
                    manifest["entries"].append({"kind": "media", "id": mid, "path": name, "sha256": digest(source)})
                package.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    return counts


def restore_bundle(source: Path) -> dict:
    idle()
    # Stage everything before publishing. Roll back only our new UUID paths.
    committed = []
    with zipfile.ZipFile(source) as archive, tempfile.TemporaryDirectory(prefix="szy-user-import-") as temp, ic.LOCK:
        stage = Path(temp)
        safe_zip(archive)
        if archive.getinfo("manifest.json").file_size > 32 * 1024 ** 2:
            raise ValueError("迁移清单过大")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("format") != FORMAT:
            raise ValueError("请选择由“导出所有项目”生成的迁移包")
        if clean(manifest) != manifest:
            raise ValueError("迁移包含授权或账号字段，已拒绝导入")
        entries = manifest.get("entries", [])
        if len({item["path"] for item in entries}) != len(entries):
            raise ValueError("迁移清单包含重复文件")
        staged = {}; expanded = 0
        for index, entry in enumerate(entries):
            name, kind = entry["path"], entry["kind"]
            if kind not in {"project", "longstory", "video_replicate", "media"} or not name.startswith(kind + "/"):
                raise ValueError("迁移清单包含未知内容")
            path = stage / str(index)
            with archive.open(name) as handle, path.open("wb") as output:
                shutil.copyfileobj(handle, output, 1 << 20)
            if digest(path) != entry["sha256"]:
                raise ValueError("迁移包文件校验失败，请重新复制或下载")
            if kind in {"project", "longstory", "video_replicate"}:
                with zipfile.ZipFile(path) as inner:
                    safe_zip(inner)
                    expected = (
                        "shuziren-project/project.json" if kind == "project"
                        else f"{VIDEO_REPLICATE_ARCHIVE_ROOT}/project.json" if kind == "video_replicate"
                        else f"{ls.ARCHIVE_ROOT}/{ls.ARCHIVE_MANIFEST}"
                    )
                    for item in inner.infolist():
                        expanded += item.file_size
                        if item.is_dir(): continue
                        if item.filename != expected and (Path(item.filename).suffix.lower() not in MEDIA or PRIVATE.search(Path(item.filename).stem)):
                            raise ValueError("项目包含不支持的文件")
                    if inner.getinfo(expected).file_size > 32 * 1024 ** 2:
                        raise ValueError("项目清单过大")
                    value = json.loads(inner.read(expected))
                    if clean(value) != value:
                        raise ValueError("迁移包含授权或账号字段，已拒绝导入")
            else:
                expanded += path.stat().st_size
            if expanded > MAX_BYTES: raise ValueError("迁移包展开后过大")
            staged[name] = path
        pending = []
        counts = {"projects": 0, "longstory": 0, "video_replicate": 0, "canvases": 0, "assets": 0}
        temporary_store = ProjectStore(stage / "projects")
        names = {p["name"] for p in project_store.list()}
        ls_names = {ls.load_project(p.stem).get("name") for p in ls.PROJECTS_DIR.glob("*.json")}
        vr_names = set()
        if vr.PROJECTS.is_dir():
            for path in vr.PROJECTS.glob("*/project.json"):
                try:
                    vr_names.add(json.loads(path.read_text(encoding="utf-8")).get("name"))
                except (OSError, ValueError, TypeError):
                    continue
        def unique(name, taken):
            base = str(name or "导入的项目"); result = base; number = 2
            while result in taken: result = f"{base} {number}"; number += 1
            taken.add(result); return result
        for entry in entries:
            path = staged[entry["path"]]
            if entry["kind"] == "project":
                project = temporary_store.import_archive(path)
                project["name"] = unique(project["name"], names)
                temporary_store.save(project)
                folder = temporary_store.project_dir(project["id"])
                for file in folder.rglob("*"):
                    if file.is_file(): pending.append((file, project_store.project_dir(project["id"]) / file.relative_to(folder)))
                counts["projects"] += 1
            elif entry["kind"] == "longstory":
                with zipfile.ZipFile(path) as inner:
                    project = json.loads(inner.read(f"{ls.ARCHIVE_ROOT}/{ls.ARCHIVE_MANIFEST}"))
                    pid = uuid.uuid4().hex[:12]; project["id"] = pid
                    project["name"] = unique(project.get("name"), ls_names)
                    files = {}
                    slots = ls._path_slots(project)
                    slots += [(segment, "context_path") for segment in project.get("segments", []) if segment.get("context_path")]
                    for container, key in slots:
                        member = str(container[key])
                        if member not in files:
                            if not member.startswith("files/"): raise ValueError("长篇项目素材路径无效")
                            destination = (Path(ls._settings()["comfy_output_dir"]) / ls.context_slot(pid, container["index"])) if key == "context_path" else ls.UPLOADS_DIR / f"{pid}_{uuid.uuid4().hex}{PurePosixPath(member).suffix}"
                            local = stage / (uuid.uuid4().hex + destination.suffix)
                            with inner.open(f"{ls.ARCHIVE_ROOT}/{member}") as handle, local.open("wb") as output:
                                shutil.copyfileobj(handle, output, 1 << 20)
                            files[member] = str(destination); pending.append((local, destination))
                            if key == "context_path": container["context_mtime_ns"] = local.stat().st_mtime_ns
                        container[key] = ls.context_slot(pid, container["index"]) if key == "context_path" else files[member]
                    for position, segment in enumerate(project.get("segments", []), 1):
                        segment["index"] = position
                        if segment.get("status") in {"queued", "running", "cancelling"}: segment["status"] = "pending"
                        if isinstance(segment.get("audio_context"), dict): segment["audio_context"]["video_path"] = segment.get("video_path", "")
                    project["generation"] = {"status": "idle", "progress": 0, "message": "", "active_index": None}
                    project["plan_status"] = {"state": "done" if project.get("segments") else "idle", "message": "已导入"}
                    project["plan_cancel"] = False; project["created_at"] = project["updated_at"] = time.time()
                    local = stage / (pid + ".json"); ic.write(local, project)
                    pending.append((local, ls.PROJECTS_DIR / local.name)); counts["longstory"] += 1
            elif entry["kind"] == "video_replicate":
                with zipfile.ZipFile(path) as inner:
                    project = json.loads(inner.read(f"{VIDEO_REPLICATE_ARCHIVE_ROOT}/project.json"))
                    pid = uuid.uuid4().hex[:12]
                    while (vr.PROJECTS / pid).exists():
                        pid = uuid.uuid4().hex[:12]
                    extracted = {}
                    for item in inner.infolist():
                        if item.is_dir() or item.filename == f"{VIDEO_REPLICATE_ARCHIVE_ROOT}/project.json":
                            continue
                        member = PurePosixPath(item.filename)
                        if (
                            not member.parts
                            or member.parts[0] != VIDEO_REPLICATE_ARCHIVE_ROOT
                            or len(member.parts) < 2
                        ):
                            raise ValueError("视频复刻项目素材路径无效")
                        relative = PurePosixPath(*member.parts[1:]).as_posix()
                        if (
                            PurePosixPath(relative).suffix.lower() not in MEDIA
                            or PRIVATE.search(PurePosixPath(relative).stem)
                        ):
                            raise ValueError("视频复刻项目包含不支持的文件")
                        local = stage / f"video-replicate-{pid}-{uuid.uuid4().hex}{PurePosixPath(relative).suffix.lower()}"
                        with inner.open(item) as handle, local.open("wb") as output:
                            shutil.copyfileobj(handle, output, 1 << 20)
                        destination = vr.PROJECTS / pid / relative
                        extracted[relative] = str(destination)
                        pending.append((local, destination))

                    def rewrite_paths(value):
                        if isinstance(value, dict):
                            result = {}
                            for key, item in value.items():
                                if str(key).endswith("_path") and isinstance(item, str):
                                    result[key] = extracted.get(item, "") if item else ""
                                else:
                                    result[key] = rewrite_paths(item)
                            return result
                        if isinstance(value, list):
                            return [rewrite_paths(item) for item in value]
                        return value

                    project = rewrite_paths(project)
                    project["id"] = pid
                    project["name"] = unique(project.get("name"), vr_names)
                    project["status"] = "idle"
                    project["error"] = ""
                    project.pop("internal_queue", None)
                    for segment in project.get("segments") or []:
                        if segment.get("status") in {"queued", "running", "cancelling"}:
                            segment["status"] = "pending"
                            segment["error"] = ""
                    project["generation"] = {
                        "status": "idle", "progress": 0, "message": "", "job_id": "",
                    }
                    project["updated_at"] = time.time()
                    local = stage / f"{pid}.json"
                    ic.write(local, project)
                    pending.append((local, vr.PROJECTS / pid / "project.json"))
                    counts["video_replicate"] += 1
        items = ic.media_all(); mapping = {}; aliases = {}; metadata = manifest.get("media", {})
        if {entry["id"] for entry in entries if entry["kind"] == "media"} != set(metadata): raise ValueError("素材清单不完整")
        for entry in entries:
            if entry["kind"] != "media": continue
            old = entry["id"]; item = metadata[old]; suffix = PurePosixPath(entry["path"]).suffix.lower()
            if suffix not in ic.EXTS or ic.EXTS[suffix] != item["kind"]: raise ValueError("素材类型与文件不一致")
            mid = uuid.uuid4().hex; name = ic.unique_name(item["name"], items)
            mapping[old] = mid
            for alias in [item["name"], *item.get("aliases", [])]: aliases[alias] = name
            filename = mid + suffix; pending.append((staged[entry["path"]], ic.BASE / "media" / filename))
            items[mid] = {k: item[k] for k in (
                "kind", "asset", "library_asset", "category", "width", "height",
                "auto_project_id", "auto_project_name", "aliases",
            ) if k in item}
            items[mid].update(
                id=mid,
                name=name,
                filename=filename,
                url=f"/api/infinite-canvas/media/{mid}",
                size=staged[entry["path"]].stat().st_size,
                created_at=item.get("created_at") or time.time(),
            )
        for old, mid in mapping.items():
            audio_id = mapping.get(metadata[old].get("audio_id"))
            if audio_id:
                items[mid]["audio_id"] = audio_id
        for raw in manifest.get("canvases", []):
            canvas = copy.deepcopy(raw)
            for node in canvas["nodes"]:
                for key in ("media_id", "preview_media_id"):
                    if node.get(key): node[key] = mapping[node[key]]
                node["references"] = [mapping[mid] for mid in node.get("references", [])]
                if node.get("grid_media"): node["grid_media"] = [mapping[mid] if mid else None for mid in node["grid_media"]]
                for key in ("prompt", "original_prompt"):
                    if isinstance(node.get(key), str) and aliases:
                        node[key] = re.sub('@(' + '|'.join(re.escape(n) for n in sorted(aliases, key=len, reverse=True)) + ')', lambda m: '@' + aliases[m[1]], node[key])
            ic.check_graph([{k: v for k, v in node.items() if k not in {"media_id", "preview_media_id", "grid_media"}} for node in canvas["nodes"]], canvas.get("edges", [])); ic.check_viewport(canvas["viewport"])
            canvas["id"] = uuid.uuid4().hex; canvas["revision"] = 1; canvas["name"] = str(canvas.get("name") or "导入的画布")
            for history in canvas.get("history", []):
                if history.get("media_id"): history["media_id"] = mapping[history["media_id"]]
            canvas["jobs"] = {}
            ic.normalize_canvas(canvas)
            local = stage / (canvas["id"] + ".json"); ic.write(local, canvas)
            pending.append((local, ic.canvas_path(canvas["id"]))); counts["canvases"] += 1
        counts["assets"] = sum(bool(i.get("asset")) for i in metadata.values())
        # New UUID destinations only; registry replacement is the final atomic step.
        try:
            roots = (
                project_store.root.resolve(), ls.PROJECTS_DIR.resolve(),
                ls.UPLOADS_DIR.resolve(), ic.BASE.resolve(),
                (Path(ls._settings()["comfy_output_dir"]) / "h3_context" / "longstory").resolve(),
                vr.PROJECTS.resolve(),
            )
            for local, destination in pending:
                resolved = destination.resolve()
                if destination.exists() or not any(root in resolved.parents for root in roots): raise ValueError("导入目标冲突，请重试")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with local.open("rb") as handle, destination.open("xb") as output:
                    committed.append(destination)
                    shutil.copyfileobj(handle, output, 1 << 20)
                shutil.copystat(local, destination)
            ic.write(ic.BASE / "media.json", items)
        except Exception:
            for destination in reversed(committed): destination.unlink(missing_ok=True)
            # Only remove now-empty directories we created under new project IDs.
            for destination in reversed(committed):
                parent = destination.parent
                while any(root in parent.resolve().parents for root in roots):
                    try: parent.rmdir()
                    except OSError: break
                    parent = parent.parent
            raise
        return counts


@router.post("/export")
def prepare_export():
    if not LOCK.acquire(False): raise HTTPException(409, "项目迁移正在处理，请稍候")
    destination = None
    try:
        for token, (path, expires) in list(DOWNLOADS.items()):
            if expires < time.time(): path.unlink(missing_ok=True); DOWNLOADS.pop(token, None)
        handle = tempfile.NamedTemporaryFile(prefix="szy-user-projects-", suffix=".zip", delete=False)
        destination = Path(handle.name); handle.close()
        counts = export_bundle(destination)
        token = uuid.uuid4().hex; DOWNLOADS[token] = (destination, time.time() + 3600)
        return {"download_url": f"/api/user-projects/export/{token}", "counts": counts}
    except Exception as exc:
        if destination: destination.unlink(missing_ok=True)
        if isinstance(exc, HTTPException): raise
        raise HTTPException(400, f"项目导出失败：{exc}") from None
    finally: LOCK.release()


@router.get("/export/{token}")
def download_export(token: str):
    entry = DOWNLOADS.pop(token, None)
    if not entry or entry[1] < time.time():
        if entry: entry[0].unlink(missing_ok=True)
        raise HTTPException(404, "下载已过期，请重新导出")
    return FileResponse(entry[0], filename="数智导演-所有项目.zip", media_type="application/zip", background=BackgroundTask(entry[0].unlink, missing_ok=True))


@router.post("/import")
async def import_all(file: UploadFile = File(...)):
    if not LOCK.acquire(False): raise HTTPException(409, "项目迁移正在处理，请稍候")
    handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False); path = Path(handle.name)
    try:
        with handle:
            total = 0
            while chunk := await file.read(1 << 20):
                total += len(chunk)
                if total > MAX_BYTES: raise ValueError("迁移包过大")
                handle.write(chunk)
        return await run_in_threadpool(restore_bundle, path)
    except Exception as exc:
        if isinstance(exc, HTTPException): raise
        raise HTTPException(400, f"项目导回失败：{exc}") from None
    finally:
        path.unlink(missing_ok=True); LOCK.release()
