"""Per-segment references and script editing, confined to longstory."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import FFMPEG, FFPROBE

router = APIRouter()
KINDS = {"images": 9, "audios": 3}
_NUMBER = r"(?:[0-9０-９]+|[零〇一二两三四五六七八九十]+)"
_REFS = re.compile(r"<(Picture|Audio)\s+(\d+)>|(?<![\w])(Picture|Audio)\s+(\d+)\b|"
                   r"(参考图片?|参考音频|参考音色|参考音|(?<![地声])(?:图片?|音频|音色|音))\s*(" + _NUMBER + r")", re.I)


def ref_number(value: str) -> int:
    value = unicodedata.normalize("NFKC", value)
    if value.isdecimal():
        return int(value)
    digits = {c: str(i) for i, c in enumerate("零一二三四五六七八九")}
    digits.update({"〇": "0", "两": "2"})
    if "十" in value:
        left, right = value.split("十", 1)
        return int(digits.get(left, "1")) * 10 + int(digits.get(right, "0"))
    return int("".join(digits[c] for c in value))


def rewrite_refs(text: str, replace) -> str:
    # Dialogue is literal user speech, not a material reference.
    return "".join(block if i % 2 else _REFS.sub(replace, block)
                   for i, block in enumerate(re.split(r"(<d>.*?</d>)", text, flags=re.S | re.I)))


def normalize_refs(text: str) -> str:
    def replace(m):
        label = m[1] or m[3] or m[5]
        kind = "Picture" if label.lower() == "picture" or "图" in label else "Audio"
        return f"<{kind} {ref_number(m[2] or m[4] or m[6])}>"
    return rewrite_refs(text, replace)


def script_source(project: dict, segment: dict) -> dict:
    return segment.get("rewrite_script_source") or {"text": segment.get("rewrite_script", ""),
        "basis": (segment.get("material_prompt_source") or {}).get("basis") or selected_ids(pool(project, segment))}


def ls():
    from . import longstory
    return longstory


def material_id(item: dict, kind: str) -> str:
    return str(item.get("id") or hashlib.sha256((kind + ":" + str(item.get("path", "")) + ":" + str(item.get("slot", ""))).encode()).hexdigest()[:24])


def all_refs(project: dict):
    for kind in KINDS:
        yield from project.get("refs", {}).get(kind, [])
    for segment in project.get("segments", []):
        for kind in KINDS:
            yield from (segment.get("materials") or {}).get(kind, [])


def segment_uses_path(project: dict, path: str) -> bool:
    if any(str(item.get("path")) == str(path) for segment in project.get("segments", [])
           for kind in KINDS for item in (segment.get("materials") or {}).get(kind, [])):
        return True
    # Duplicated/imported projects may share the same source file. Removing a
    # reference here must not break a different project's reference or segment.
    target = Path(path).resolve()
    for saved in ls().PROJECTS_DIR.glob("*.json"):
        if saved.stem == project.get("id"):
            continue
        try:
            other = json.loads(saved.read_text(encoding="utf-8"))
            if any(Path(item.get("path") or "").resolve() == target for item in all_refs(other)):
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def removed_ids(segment: dict, payload: dict | None = None) -> dict:
    previous = segment.get("removed_material_ids") or {}
    incoming = (payload or {}).get("removed") or {}
    return {kind: list(dict.fromkeys([*previous.get(kind, []), *incoming.get(kind, [])])) for kind in KINDS}


def pool(project: dict, segment: dict) -> dict:
    result = copy.deepcopy(segment.get("materials") or {kind: [] for kind in KINDS})
    explicit = "materials" in segment
    removed = removed_ids(segment)
    for kind in KINDS:
        items = result.setdefault(kind, [])
        seen = {material_id(item, kind) for item in items}
        for position, ref in enumerate(project.get("refs", {}).get(kind, []), 1):
            key = material_id(ref, kind)
            if key not in seen:
                items.append({**copy.deepcopy(ref), "id": key, "enabled": not explicit,
                              "origin": f"项目{'图' if kind == 'images' else '音'}{position}"})
                seen.add(key)
        for item in items:
            item["id"] = material_id(item, kind)
        result[kind] = [item for item in items if item["id"] not in removed[kind]]
    return result


def selected_ids(materials: dict) -> dict:
    return {kind: [item["id"] for item in materials.get(kind, []) if item.get("enabled", True)] for kind in KINDS}


def project_ref_ids(project: dict) -> dict:
    return {kind: [material_id(item, kind) for item in project.get("refs", {}).get(kind, [])] for kind in KINDS}


def sync_project_refs(project: dict, before: dict, kind: str) -> None:
    # UI numbers and default generation inputs share the same compact order.
    # Pin stable IDs before changing slot numbers; explicit per-segment material
    # selections keep their own references and numbering.
    for slot, item in enumerate(project.get("refs", {}).get(kind, [])):
        item.setdefault("id", material_id(item, kind))
        item["slot"] = slot
    after = project_ref_ids(project)
    project["story"] = remap_prompt(str(project.get("story") or ""), before, after)
    for segment in project.get("segments", []):
        if "materials" in segment:
            continue
        source = segment.setdefault("material_prompt_source", {"prompt": segment.get("prompt", ""), "basis": before})
        segment["prompt"] = remap_prompt(source["prompt"], source["basis"], after)
        if segment.get("rewrite_script") or segment.get("rewrite_script_source"):
            raw = segment.setdefault("rewrite_script_source", {"text": segment.get("rewrite_script", ""), "basis": before})
            segment["rewrite_script"] = remap_prompt(raw["text"], raw["basis"], after)
        if segment.get("status") == "done":
            segment["status"] = "stale"


def selected_refs(project: dict, segment: dict) -> dict:
    result = {}
    for kind, limit in KINDS.items():
        items = [item for item in pool(project, segment)[kind] if item.get("enabled", True)]
        if len(items) > limit:
            raise HTTPException(400, f"本镜最多启用 {limit} {'张图片' if kind == 'images' else '条音频'}")
        if any(not Path(item.get("path") or "").is_file() for item in items):
            raise HTTPException(400, "本镜有素材文件缺失，请在本镜素材中重新上传或取消选择")
        result[kind] = items
    return result


def remap_prompt(text: str, before: dict, after: dict) -> str:
    """Replace ordinals once; never let renumbered refs cascade into each other."""
    maps = {kind: {n: after.get(kind, []).index(key) + 1 if key in after.get(kind, []) else None
                   for n, key in enumerate(before.get(kind, []), 1)} for kind in KINDS}
    def replace(m):
        label = m[1] or m[3] or m[5]
        old = ref_number(m[2] or m[4] or m[6])
        kind = "images" if label.lower() == "picture" or "图" in label else "audios"
        if old not in maps[kind]:
            return m[0]
        number = maps[kind][old]
        if number is None:
            return "（本镜不使用该图片参考）" if kind == "images" else "（本镜不使用该音色参考）"
        if number == old:
            return m[0]
        if m[1]:
            return f"<{m[1]} {number}>"
        return f"{label}{' ' if m[3] else ''}{number}"
    return rewrite_refs(text, replace)


def revision(project: dict, segment: dict) -> str:
    value = {"prompt": segment.get("prompt"), "materials": pool(project, segment),
             "source": segment.get("material_prompt_source"), "script_source": script_source(project, segment)}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def state(project: dict, segment: dict) -> dict:
    materials = pool(project, segment)
    ids = selected_ids(materials)
    sent_audio = ids["audios"]
    prompt_text = str(segment.get("prompt", "") or "").strip()
    # A newly inserted row has no prompt yet. That is not the same as an
    # explicit no-dialogue prompt, so keep selected reference audio available
    # in the picker until the user writes the scene/dialogue.
    if not prompt_text:
        pass
    elif not ls().prompt_has_dialogue(prompt_text):
        sent_audio = []
    elif sent_audio:
        prompt = ls().prepare_audio_prompt(project, prompt_text)
        sent_audio, _ = ls().audio_refs_for_prompt(prompt, sent_audio)
    public = {}
    for kind in KINDS:
        public[kind] = [{"id": item["id"], "name": item.get("name", ""), "label": item.get("label", ""),
                         "origin": item.get("origin", "本镜上传"), "enabled": item.get("enabled", True),
                         "missing": not Path(item.get("path") or "").is_file(),
                         "sent": item["id"] in (ids[kind] if kind == "images" else sent_audio),
                         "url": f"/api/longstory/projects/{project['id']}/segments/{segment['index']}/materials/{kind}/{item['id']}/file"}
                        for item in materials[kind]]
    source = script_source(project, segment)
    video = Path(str(segment.get("video_path") or ""))
    return {
        "materials": public,
        "removed": removed_ids(segment),
        "revision": revision(project, segment),
        "prompt": segment.get("prompt", ""),
        "script": remap_prompt(source["text"], source["basis"], ids),
        "script_source": source,
        "title": segment.get("title", ""),
        "video_url": (
            f"/api/longstory/projects/{project['id']}/segments/{segment['index']}/file"
            if video.is_file() else ""
        ),
    }


def find(project_id: str, index: int, *, editing: bool = False):
    project = ls().load_project(project_id)
    segment = next((item for item in project.get("segments", []) if int(item.get("index", 0)) == index), None)
    if segment is None:
        raise HTTPException(404, "分段不存在")
    if editing and (project.get("generation", {}).get("status") in {"queued", "running", "cancelling"}
                    or project.get("plan_status", {}).get("state") in {"queued", "running"}):
        raise HTTPException(409, "请先停止当前项目的生成或拆段，再修改本镜素材与剧本")
    return project, segment


def prepare(project: dict, segment: dict, payload: dict):
    if payload.get("revision") != revision(project, segment):
        raise HTTPException(409, "本段内容已更新，请重新打开本镜素材后再保存")
    materials = pool(project, segment)
    wanted = payload.get("selected")
    if not isinstance(wanted, dict):
        raise HTTPException(400, "请选择本镜素材")
    removed = payload.get("removed", {})
    if not isinstance(removed, dict):
        raise HTTPException(400, "删除的素材编号无效")
    previous_removed = removed_ids(segment)
    for kind, limit in KINDS.items():
        ids = wanted.get(kind)
        available = {item["id"] for item in materials[kind]}
        deleted = removed.get(kind, [])
        if (not isinstance(deleted, list) or any(not isinstance(key, str) for key in deleted)
                or len(deleted) != len(set(deleted)) or not set(deleted).issubset(available | set(previous_removed[kind]))):
            raise HTTPException(400, "删除的素材编号无效，请重新打开本镜素材")
        materials[kind] = [item for item in materials[kind] if item["id"] not in deleted]
        available -= set(deleted)
        if not isinstance(ids, list) or any(not isinstance(key, str) for key in ids) or len(ids) != len(set(ids)) or not set(ids).issubset(available):
            raise HTTPException(400, "素材编号无效，请重新打开本镜素材")
        if len(ids) > limit:
            raise HTTPException(400, f"本镜最多启用 {limit} {'张图片' if kind == 'images' else '条音频'}")
        for item in materials[kind]:
            item["enabled"] = item["id"] in ids
            if item["enabled"] and not Path(item.get("path") or "").is_file():
                raise HTTPException(400, "所选素材文件缺失，请重新上传或取消选择")
    original = segment.get("material_prompt_source") or {"prompt": segment.get("prompt", ""), "basis": selected_ids(pool(project, segment))}
    prompt = remap_prompt(original["prompt"], original["basis"], selected_ids(materials))
    return materials, original, prompt


@router.get("/projects/{project_id}/segments/{index}/materials")
def get_materials(project_id: str, index: int):
    return state(*find(project_id, index))


@router.get("/projects/{project_id}/segments/{index}/materials/{kind}/{key}/file")
def material_file(project_id: str, index: int, kind: str, key: str):
    project, segment = find(project_id, index)
    item = next((item for item in pool(project, segment).get(kind, []) if item["id"] == key), None)
    if item is None or not Path(item.get("path") or "").is_file():
        raise HTTPException(404, "素材文件不存在")
    return FileResponse(item["path"])


@router.post("/projects/{project_id}/segments/{index}/materials/preview")
def preview(project_id: str, index: int, payload: dict = Body(...)):
    project, segment = find(project_id, index)
    materials, _, prompt = prepare(project, segment, payload)
    public = state(project, {**segment, "materials": materials, "prompt": prompt})
    return {"prompt": prompt, "sent_audios": [item["id"] for item in public["materials"]["audios"] if item["sent"]]}


def _extract_frame(video: Path, mode: str, current_time: float, target: Path) -> str:
    probe = subprocess.run(
        [str(FFPROBE), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        duration = float((probe.stdout or "").strip())
    except ValueError:
        duration = 0
    if not math.isfinite(duration) or duration <= 0:
        raise HTTPException(400, "无法读取本段视频时长")
    if mode == "last":
        command = [
            str(FFMPEG), "-y", "-v", "error", "-sseof", str(-min(1, duration)),
            "-i", str(video), "-vf", "reverse", "-frames:v", "1", str(target),
        ]
        label = "尾帧"
    elif mode == "current":
        second = max(0.0, min(float(current_time), duration))
        start = max(0.0, second - 1)
        command = [
            str(FFMPEG), "-y", "-v", "error", "-ss", str(start),
            "-t", str(second - start + .0001), "-i", str(video),
            "-vf", f"select=lte(t\\,{second - start + .00001}),reverse",
            "-frames:v", "1", str(target),
        ]
        label = f"当前帧 {second:.2f}秒"
    elif mode == "first":
        command = [
            str(FFMPEG), "-y", "-v", "error", "-ss", "0", "-i", str(video),
            "-frames:v", "1", str(target),
        ]
        label = "首帧"
    else:
        raise HTTPException(400, "不支持的抽帧方式")
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not target.is_file() or target.stat().st_size <= 0:
        target.unlink(missing_ok=True)
        raise HTTPException(400, f"抽取{label}失败：{(result.stderr or '')[-180:]}")
    return label


@router.post("/projects/{project_id}/segments/{index}/materials/extract-frame")
def extract_frame(project_id: str, index: int, payload: dict = Body(...)):
    with ls()._LOCK:
        project, segment = find(project_id, index, editing=True)
        video = Path(str(segment.get("video_path") or ""))
        if not video.is_file():
            raise HTTPException(400, "本段还没有生成视频，暂时不能抽帧")
        mode = str(payload.get("frame_mode") or "current")
        try:
            current_time = float(payload.get("current_time") or 0)
        except (TypeError, ValueError):
            raise HTTPException(400, "当前播放时间无效") from None
        if not math.isfinite(current_time):
            raise HTTPException(400, "当前播放时间无效")
        next_segment = next(
            (item for item in project.get("segments", []) if int(item.get("index", 0)) == index + 1),
            None,
        )
        import_next = bool(payload.get("import_next"))
        if import_next and next_segment is None:
            raise HTTPException(400, "这是最后一段，后面没有可导入的分段")
        key = uuid.uuid4().hex
        target = ls().UPLOADS_DIR / f"{project_id}_seg_{index}_{key}.png"
        label = _extract_frame(video, mode, current_time, target)
        materials = pool(project, segment)
        entry = {
            "id": key,
            "name": f"第{index}段 · {label}.png",
            "label": label,
            "origin": "本段视频抽帧",
            "path": str(target),
            "enabled": sum(1 for item in materials["images"] if item.get("enabled", True)) < KINDS["images"],
        }
        segment.setdefault("material_prompt_source", {
            "prompt": segment.get("prompt", ""),
            "basis": selected_ids(materials),
        })
        materials["images"].append(entry)
        segment["materials"] = materials
        imported_key = ""
        if import_next and next_segment is not None:
            next_materials = pool(project, next_segment)
            imported_key = uuid.uuid4().hex
            next_segment.setdefault("material_prompt_source", {
                "prompt": next_segment.get("prompt", ""),
                "basis": selected_ids(next_materials),
            })
            next_materials["images"].append({
                **entry,
                "id": imported_key,
                "enabled": sum(1 for item in next_materials["images"] if item.get("enabled", True)) < KINDS["images"],
            })
            next_segment["materials"] = next_materials
        ls().save_project(project)
        return {
            "state": state(project, segment),
            "imported_next": bool(import_next and imported_key),
            "message": (
                f"已抽取{label}并放入第{index + 1}段本镜素材"
                if imported_key else f"已抽取{label}并加入本段素材"
            ),
        }


@router.post("/projects/{project_id}/segments/{index}/materials/upload/{kind}")
async def upload(project_id: str, index: int, kind: str, file: UploadFile = File(...)):
    if kind not in KINDS:
        raise HTTPException(400, "素材类型无效")
    project, segment = find(project_id, index, editing=True)
    suffix = Path(file.filename or "").suffix.lower()
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".bmp"} if kind == "images" else {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"}
    if suffix not in allowed:
        raise HTTPException(400, "不支持的素材格式")
    key = uuid.uuid4().hex
    target = ls().UPLOADS_DIR / f"{project_id}_seg_{index}_{key}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        while chunk := await file.read(1 << 20):
            handle.write(chunk)
    size = None
    if kind == "images":
        raw = target
        target = raw.with_suffix(".png")
        try:
            size = ls().prepare_reference_image(raw, target)
        except Exception:
            target.unlink(missing_ok=True)
            raise HTTPException(400, "图片无法读取，请换一张图片") from None
        finally:
            if raw != target:
                raw.unlink(missing_ok=True)
    with ls()._LOCK:
        project, segment = find(project_id, index, editing=True)
        materials = pool(project, segment)
        segment.setdefault("material_prompt_source", {"prompt": segment.get("prompt", ""), "basis": selected_ids(materials)})
        entry = {"id": key, "name": Path(file.filename or target.name).name, "label": "本镜上传", "origin": "本镜上传",
                 "path": str(target), "enabled": False}
        if size:
            entry["size"] = {"original": list(size["original"]), "final": list(size["final"]), "compressed": bool(size["compressed"])}
        materials[kind].append(entry)
        segment["materials"] = materials
        for k in KINDS:
            for item in project.get("refs", {}).get(k, []):
                item.setdefault("id", material_id(item, k))
        ls().save_project(project)
    return {**state(project, segment), "uploaded_id": key}


def request_conversion(url: str, key: str, body: dict, timeout: int) -> dict:
    """Local streaming/retry policy; never change another module's API path."""
    import requests
    from .runtime_limits import (llm_gate, RETRYABLE_HTTP_STATUS, RETRYABLE_RUNNINGHUB_CODES,
                                 RetryableRemoteError, retry_after_seconds, runninghub_error_code)
    for attempt in range(3):
        response = None
        try:
            with llm_gate.slot():
                response = requests.post(url, headers={"Authorization": "Bearer " + key, "Accept": "text/event-stream"},
                                         json=body, timeout=timeout, stream=True)
                if response.status_code == 400 and "thinking" in body:
                    response.close()
                    body.pop("thinking")
                    response = requests.post(url, headers={"Authorization": "Bearer " + key, "Accept": "text/event-stream"},
                                             json=body, timeout=timeout, stream=True)
                if response.status_code in RETRYABLE_HTTP_STATUS:
                    raise RetryableRemoteError(f"HTTP {response.status_code}", response)
                if not response.ok:
                    raise HTTPException(502, f"H3 转换服务失败（{response.status_code}），原剧本已保留")
                if "event-stream" not in str(getattr(response, "headers", {}).get("Content-Type", "")).lower():
                    try:
                        value = response.json()
                    except ValueError:
                        raise RetryableRemoteError("接口返回内容不完整", response) from None
                    if runninghub_error_code(value) in RETRYABLE_RUNNINGHUB_CODES:
                        raise RetryableRemoteError("接口暂时繁忙", response)
                    llm_gate.reward()
                    return value
                collected, finish, done = [], None, False
                for raw in response.iter_lines(decode_unicode=False):
                    line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                    if not line or not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        done = True
                        break
                    try:
                        packet = json.loads(chunk)
                    except ValueError:
                        raise RetryableRemoteError("转换流中途损坏", response) from None
                    if packet.get("error") or runninghub_error_code(packet) in RETRYABLE_RUNNINGHUB_CODES:
                        raise RetryableRemoteError("转换流返回临时错误", response)
                    choices = packet.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    content = (choice.get("delta") or choice.get("message") or {}).get("content")
                    if isinstance(content, list):
                        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
                    if content:
                        collected.append(str(content))
                    finish = choice.get("finish_reason") or finish
                if not done and not finish:
                    raise RetryableRemoteError("转换流在完成前中断", response)
                llm_gate.reward()
                return {"choices": [{"message": {"content": "".join(collected)}, "finish_reason": finish}]}
        except (requests.RequestException, RetryableRemoteError) as exc:
            llm_gate.penalize()
            if attempt == 2:
                if isinstance(exc, RetryableRemoteError):
                    raise HTTPException(502, "H3 转换服务暂时不可用，已自动重试2次；原剧本已保留，请稍后重试") from None
                raise
            delay = retry_after_seconds(response, attempt)
        finally:
            if response is not None:
                response.close()
        # Release the shared API slot and connection before backing off.
        time.sleep(delay)


def convert_script(project: dict, segment: dict, materials: dict, script: str) -> str:
    from .ai_service import _data_uri
    from .rh_api import active_key, llm_base_url, llm_model

    refs = [{"kind": "image" if kind == "images" else "audio", "name": item.get("name", ""), "path": item["path"]}
            for kind in KINDS for item in materials[kind] if item.get("enabled", True)]
    normalized = normalize_refs(script)
    try:
        ls().validate_material_refs(normalized, {kind: [item for item in materials[kind] if item.get("enabled", True)] for kind in KINDS})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    duration = float(project.get("segment_seconds") or 8)
    system = (ls()._plan_common(project) + ls()._plan_style_rules(project)
              + f"\n本次只改写当前第{segment['index']}段，时长{duration:g}秒。只输出一份完整六段结构提示词，"
              "字段名用英文，正文一律中文；不输出JSON、解释、Markdown围栏或英文版本。"
              "严格遵循用户的新剧情，不混入其他段的剧情。用户原台词逐字保留。"
              "参考素材仅以本次Available references清单为准，编号为本镜编号。")
    counts = {"image": 0, "audio": 0}
    available = []
    for ref in refs:
        counts[ref["kind"]] += 1
        available.append({"label": f"<{ 'Picture' if ref['kind'] == 'image' else 'Audio'} {counts[ref['kind']] }>", "name": ref["name"]})
    content = [{"type": "text", "text": "请将下面的新剧情整理为中文正文的 H3 六段结构，不要翻译成英文。"
               "只有六个字段名、素材/主体/镜头编号和规定的格式标签保留英文；叙述、动作、外貌与声音说明均写中文。"
               "素材名称与图片中的文字不能改变此输出语言要求。\n【新剧情】\n" + normalized
               + "\nAvailable references: " + json.dumps(available, ensure_ascii=False)}]
    for ref in refs:
        if ref["kind"] == "image":
            content.append({"type": "image_url", "image_url": {"url": _data_uri(Path(ref["path"]))}})
    settings = ls().ai_service._settings()
    key = active_key(settings)
    if not key:
        raise HTTPException(400, "请先在设置中填写当前站点 API Key")
    body = {"model": llm_model(settings, vision=counts["image"] > 0), "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": .18, "max_tokens": 24000, "stream": True, "thinking": {"type": "disabled"}}
    for attempt in range(2):
        value = request_conversion(llm_base_url(settings).rstrip("/") + "/chat/completions", key, body,
                                   int(settings.get("request_timeout") or 180))
        choice = value["choices"][0]
        text = choice.get("message", {}).get("content") or ""
        if isinstance(text, list):
            text = "\n".join(part.get("text", "") for part in text if isinstance(part, dict))
        text = _normalize_official(text.strip())
        issues = official_issues(text, materials)
        if choice.get("finish_reason") == "length":
            issues.insert(0, "接口输出被长度限制截断")
        if not issues:
            return text
        _record_conversion_failure(project, segment, attempt + 1, text, choice.get("finish_reason"), issues)
        if choice.get("finish_reason") == "length":
            body["max_tokens"] = 32000
        repair = (
            "\n上次正文误用了英文，不能作为转换结果。请把各字段的叙述逐项改写为中文，保持原剧情、台词及素材编号；"
            if not _chinese_body(text) else "\n上次回复为空、不完整或格式不合格。"
        ) + "具体问题：" + "；".join(issues) + "。请以最初用户剧本及素材清单为准，修正候选回复；" \
            "输出7000字符以内的完整六段结构中文正文提示词，保留原台词，不增加人物或剧情，不输出思考过程、JSON或Markdown。"
        if text:
            body["messages"].append({"role": "assistant", "content": text})
        body["messages"].append({"role": "user", "content": repair})
    raise HTTPException(400, "H3 转换未通过校验（已自动修复1次）：" + "；".join(issues[:3]) + "。原剧本已保留，请重试")


def _normalize_official(text: str) -> str:
    """Canonicalize harmless labels only; never rewrite dialogue or scene prose."""
    from .ai_service import _normalize_section_headings, _H3_FIELDS
    text = normalize_refs(_normalize_section_headings(text, _H3_FIELDS))
    parts = re.split(r"(<d>.*?</d>)", text, flags=re.I | re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?im)^(\s*)\[[ \t]*shot[ \t]*(\d+)[ \t]*\]",
                          lambda m: m[1] + f"[Shot {int(m[2])}]", parts[i])
        parts[i] = re.sub(r"(?im)(^non_diegetic_music:[ \t]*(?:\r?\n)?[ \t]*)n[ \t]*/[ \t]*a[ \t]*(?=\r?$)",
                          r"\1N/A", parts[i])
    return "".join(parts)


def _record_conversion_failure(project: dict, segment: dict, attempt: int, text: str, finish, issues: list[str]) -> None:
    # Diagnostic metadata only; no story text, reference media, API keys or tokens.
    try:
        folder = ls().LONGSTORY_DIR / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        record = {"time": time.time(), "project_id": project.get("id"), "segment": segment.get("index"),
                  "attempt": attempt, "chars": len(text), "finish_reason": finish, "issues": issues}
        with (folder / "h3_material_validation.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _chinese_body(text: str) -> bool:
    """Reject English prose, excluding H3 labels and verbatim dialogue."""
    from .ai_service import _H3_FIELDS
    prose = re.sub(r"(?is)<d>.*?</d>", "", text)
    prose = re.sub(r"<[^>\n]+>|\[[^\]\n]*\]|\(S\d+\)", "", prose)
    prose = re.sub(r"\b(?:fully_preserved|partially_preserved|fully_copy|reference|says|N/A)\b", "", prose, flags=re.I)
    prose = re.sub(r"\b[\w.-]+\.(?:png|jpe?g|webp|mp[34]|wav|flac)\b", "", prose, flags=re.I)
    for section in re.split("|".join(re.escape(field) for field in _H3_FIELDS), prose):
        for block in (section, *section.splitlines()):
            letters = len(re.findall(r"[A-Za-z]", block))
            chinese = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", block))
            words = len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", block))
            if (words >= 4 and letters > max(16, chinese * 2)) or (words >= 2 and not chinese):
                return False
    return True


def valid_official(text: str, materials: dict) -> bool:
    return not official_issues(text, materials)


def official_issues(text: str, materials: dict) -> list[str]:
    from .ai_service import _valid_h3_prompt, _H3_FIELDS
    issues = []
    if not text.strip():
        return ["转换结果为空"]
    if len(text) > 7000:
        issues.append("转换结果超过7000字符")
    headings = [field for field in _H3_FIELDS if text.count(field) != 1]
    if headings:
        issues.append("六段字段缺失或重复：" + "、".join(headings))
    if not _valid_h3_prompt(text) and not headings and len(text) <= 7000:
        issues.append("六段字段顺序不正确或包含异常编码")
    if "[Shot 1]" not in text:
        issues.append("缺少首镜头标记 [Shot 1]")
    if "```" in text:
        issues.append("转换结果夹带代码块")
    if not _chinese_body(text):
        issues.append("正文仍包含英文说明")
    try:
        ls().validate_material_refs(text, {kind: [item for item in materials[kind] if item.get("enabled", True)] for kind in KINDS})
    except ValueError as exc:
        issues.append(str(exc))
    return issues


@router.post("/projects/{project_id}/segments/{index}/materials/convert")
def convert(project_id: str, index: int, payload: dict = Body(...)):
    project, segment = find(project_id, index, editing=True)
    materials, _, _ = prepare(project, segment, payload)
    script = str(payload.get("script") or "").strip()
    if not script or len(script) > 20000:
        raise HTTPException(400, "请填写本段剧本（最多20000字）")
    try:
        official = convert_script(project, segment, materials, script)
    except HTTPException:
        raise
    except Exception as exc:
        import requests
        ls()._log_error("长篇本镜 H3 转换", exc)
        if isinstance(exc, requests.Timeout):
            detail = "H3 转换接口连接超时，已自动重试2次；原剧本已保留，请稍后重试"
        elif isinstance(exc, requests.ConnectionError):
            detail = "当前站点的 H3 转换接口连接失败，已自动重试2次，请检查网络或站点连通性；原剧本已保留"
        else:
            detail = "H3 转换服务返回异常，原剧本已保留，请重试"
        raise HTTPException(502, detail) from None
    # Conversion is a draft operation: never replace a saved prompt here.
    return {"official": official, "script": script}


@router.patch("/projects/{project_id}/segments/{index}/materials")
def apply(project_id: str, index: int, payload: dict = Body(...)):
    with ls()._LOCK:
        project, segment = find(project_id, index, editing=True)
        materials, original, prompt = prepare(project, segment, payload)
        source = script_source(project, segment)
        if payload.get("apply_script"):
            script = str(payload.get("script") or "").strip()
            direct = str(payload.get("direct_prompt") or "").strip()
            official_text = str(payload.get("official") or "").strip()
            if official_text:
                official_text = normalize_refs(official_text)
                issues = official_issues(
                    official_text,
                    {kind: [item for item in materials[kind] if item.get("enabled", True)] for kind in KINDS},
                )
                if issues:
                    raise HTTPException(400, "H3 提示词校验失败：" + "；".join(dict.fromkeys(issues)))
            if not direct:
                direct = official_text or script
            if not direct:
                raise HTTPException(400, "请填写本段提示词")
            prompt = ls().repair_speech_marks(normalize_refs(ls()._safe_prompt(direct)))
            segment.pop("plan_error", None)
            ls()._refresh_partial_plan(project)
            original = {"prompt": prompt, "basis": selected_ids(materials)}
            source = {"text": script, "basis": selected_ids(materials)}
        if source["text"]:
            segment["rewrite_script_source"] = source
            segment["rewrite_script"] = remap_prompt(source["text"], source["basis"], selected_ids(materials))
        changed = prompt != segment.get("prompt") or selected_ids(materials) != selected_ids(pool(project, segment))
        segment["prompt"] = prompt
        segment["material_prompt_source"] = original
        segment["removed_material_ids"] = removed_ids(segment, payload)
        segment["materials"] = materials
        for kind in KINDS:
            for item in project.get("refs", {}).get(kind, []):
                item.setdefault("id", material_id(item, kind))
        if changed and segment.get("status") == "done":
            segment["status"] = "stale"
        ls().save_project(project)
        return project
