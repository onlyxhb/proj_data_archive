"""Standalone same-style router. Mount on the existing authenticated application.

Store integration: default_same_style() is deliberately import-safe (jobs/store
are imported below only after the defaults definition). No paid calls on GET/PUT.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import secrets
import uuid
from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from .config import read_resource_text


def default_same_style() -> dict:
    return dict(template_id=None, prompt_zh="", prompt_en="", prompt_language="zh",
                subject="", product="", background="", text="",
                character_reference=None, product_reference=None, background_reference=None,
                result=None, status="idle", error="", duration=15, aspect="9:16",
                optimization=None, last_generation=None, change_request="", rewrite=None,
                batch_mode="", batch_results=[])


# Keep imports lazy: store may call default_same_style while it is initializing.
def _services():
    from .store import project_store
    from .jobs import job_manager
    return project_store, job_manager


router = APIRouter(prefix="/api", tags=["same-style"])
TEMPLATES_PATH = Path(__file__).resolve().parents[1] / "resources/templates/same_style.json"
SAMPLES_DIR = TEMPLATES_PATH.parent / "same_style_samples"
ROLES = ("character", "product", "background")
VARIABLES = ("subject", "product", "background", "text")
EDITABLE = {*VARIABLES, "prompt_zh", "prompt_en", "prompt_language", "change_request", "batch_mode"}
BATCH_MODE_BLANK_LINES = "blank_lines"
MAX_BATCH_ITEMS = 100
BASE_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
FULL_FIELDS = ("subject_definitions", "summary", "retention_analysis", "detailed_description",
               "overall_soundscape", "non_diegetic_music")
MAX_UPLOAD = 20 * 1024 * 1024


def _bad(message, code=400):
    raise HTTPException(code, message)


def split_blank_line_requests(text: str) -> list[str]:
    """Each non-empty block separated by a blank line is one independent video."""
    return [item.strip() for item in re.split(r"(?:\r?\n)[ \t]*(?:\r?\n)+", str(text or "")) if item.strip()]


@router.get("/same-style/templates")
def templates() -> list[dict]:
    catalog = json.loads(read_resource_text(TEMPLATES_PATH))
    for item in catalog:
        sample = SAMPLES_DIR / (item["id"] + ".json")
        if (SAMPLES_DIR / (item["id"] + ".mp4")).is_file():
            metadata = json.loads(read_resource_text(sample))
            stream = next((v for v in metadata.get("probe", {}).get("streams", []) if v.get("codec_type") == "video"), {})
            if stream.get("width") and stream.get("height"):
                item["preview_aspect"] = f'{stream["width"]}/{stream["height"]}'
            item["local_sample"] = {
                key: metadata[key]
                for key in ("notes", "resolution", "steps", "language", "duration")
                if key in metadata
            }
            version = (SAMPLES_DIR / (item["id"] + ".mp4")).stat().st_mtime_ns
            item["local_preview_url"] = f'/api/same-style/samples/{item["id"]}/video?v={version}'
            item["poster_url"] = f'/api/same-style/samples/{item["id"]}/poster?v={version}'
    return catalog


@router.get("/same-style/samples/{template_id}/{kind}")
def sample_media(template_id: str, kind: str):
    catalog = json.loads(read_resource_text(TEMPLATES_PATH))
    if template_id not in {item["id"] for item in catalog} or kind not in {"video", "poster"}:
        _bad("样片不存在", 404)
    path = SAMPLES_DIR / (template_id + (".mp4" if kind == "video" else ".jpg"))
    if not path.is_file():
        _bad("样片尚未生成", 404)
    return FileResponse(path, media_type="video/mp4" if kind == "video" else "image/jpeg")


def _project(project_id):
    store, _ = _services()
    try:
        project = store.load(project_id)
    except ValueError as exc:
        _bad(str(exc))
    except FileNotFoundError:
        _bad("项目不存在", 404)
    if project.get("module_type") != "same_style":
        _bad("此接口仅支持一键同款项目")
    return project


def _config(project):
    saved = project.get("same_style") or {}
    if not isinstance(saved, dict):
        _bad("同款配置必须是对象")
    result = {**default_same_style(), **deepcopy(saved)}
    if any(not isinstance(result[k], str) for k in EDITABLE):
        _bad("同款可编辑字段必须是文本")
    if result["prompt_language"] not in {"zh", "en"}:
        _bad("prompt_language 必须为 zh 或 en")
    if result["batch_mode"] not in {"", BATCH_MODE_BLANK_LINES}:
        _bad("批量模式无效")
    if not isinstance(result.get("batch_results"), list):
        _bad("批量结果必须是列表")
    return result


def _idle(project_id):
    if _services()[1].has_active(project_id):
        _bad("本项目有排队或运行中的任务，请完成或停止后修改", 409)


def _path(project_id, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        _bad("媒体路径无效")
    if relative.startswith("/") or ".." in relative.split("/"):
        _bad("媒体路径无效")
    try:
        return _services()[0].media_path(project_id, relative)
    except ValueError as exc:
        _bad(str(exc))


def _url(project_id, relative):
    path = _path(project_id, relative)
    version = path.stat().st_mtime_ns if path.is_file() else 0
    return f"/api/projects/{quote(project_id, safe='')}/media/{quote(relative, safe='/')}?v={version}"


def _references(project_id, config):
    refs = []
    for role in ROLES:
        item = config.get(f"{role}_reference")
        if item:
            if not isinstance(item, dict):
                _bad("参考图配置无效")
            path = _path(project_id, item.get("path"))
            if not path.is_file():
                _bad(f"{role} 参考图已丢失，请重新上传或移除")
            refs.append((role, path))
    return refs


def _fingerprint(project_id, config):
    source = {key: config[key] for key in ("template_id", "prompt_zh", "change_request", "batch_mode", *VARIABLES)}
    source["references"] = [
        {"role": role, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for role, path in _references(project_id, config)
    ]
    return hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def input_fingerprint(project_id, config):
    source = deepcopy(config)
    source['prompt_zh'] = ''
    return _fingerprint(project_id, source)


def needs_rewrite(project_id, config):
    template = next((t for t in templates() if t['id'] == config.get('template_id')), None)
    if not template:
        return False
    custom = bool(_references(project_id, config) or config.get('change_request', '').strip()
                  or any(config[k].strip() and config[k] != template['defaults'].get(k, '') for k in VARIABLES))
    return custom and (config.get('rewrite') or {}).get('input_fingerprint') != input_fingerprint(project_id, config)


def translate_english(project_id, config, service):
    """Translate the approved timeline; construct reference bindings deterministically."""
    refs = _references(project_id, config)
    source = _expand(config['prompt_zh'], config, refs)
    if source.startswith('subject_definitions:'):
        sections = _sections(source, FULL_FIELDS)
        source = '\n\n'.join(f'{a}:\n{sections[b]}' for a, b in zip(BASE_FIELDS, ('detailed_description', *BASE_FIELDS[1:])))
    system = ('Translate the approved Chinese H3 timeline into English faithfully. Do not redesign shots or restore any template content. '
              'Preserve all camera actions, timing, subjects, products, environment and sound. Keep requested visible text and dialogue verbatim. '
              'Return ONLY these three fields in order: integrated_multimodal_description, overall_soundscape, non_diegetic_music. '
              'Preserve any supplied <Subject N> tags exactly, but never invent Picture/Subject/Audio tags or reference sections. '
              'Each [Shot N] starts a new line. Shot 1 has no timestamp; later shots begin At MM:SS.mmm with increasing times below 15 seconds. '
              'Target 3500-4200 characters, HARD LIMIT 4500 including spaces. Condense repeated appearance and background descriptions into Shot 1; preserve every distinct action, cut and camera move. Omit meta commentary quoting the user request or discussing replaced template content. Do not repeat obsolete objects even in negative statements. No Markdown. Reference definitions and retention are added by the application.')
    error = ''
    for _ in range(2):
        result = service.chat(system, source + error, temperature=0.12, max_tokens=10000)
        result = re.sub(r'^```[^\n]*\n|\n```$', '', result.strip())
        result = re.sub(r'\s*(\[Shot \d+\])', r'\n\1', result).strip()
        result = _normalize_headings(result)
        try:
            _sections(result, BASE_FIELDS)
            candidate = {**config, 'prompt_en': result, 'optimization': None}
            final, _ = effective_prompt(project_id, candidate, 'en')
            return final
        except HTTPException as exc:
            error = '\nRegenerate a complete concise translation under 4200 characters including spaces. Keep all shots/actions but remove repeated descriptions. Previous output length: ' + str(len(result)) + '. Format error: ' + str(exc.detail)
    _bad('英文转换格式校验失败，中文稿已保留，请重试')


def _expand(prompt, config, refs, language="zh"):
    bindings = {role: f"<Subject {index}>" for index, (role, _) in enumerate(refs, 1)}
    template = next((t for t in templates() if t["id"] == config.get("template_id")), {})
    defaults = template.get("defaults", {})
    values = {key: config[key] if config[key].strip() else defaults.get(key, "") for key in VARIABLES}
    if language == "en":
        for key in VARIABLES:
            if key != "text" and values[key] == defaults.get(key):
                values[key] = template.get("defaults_en", {}).get(key, values[key])
    for key, role in (("subject", "character"), ("product", "product"), ("background", "background")):
        if role in bindings:
            values[key] = bindings[role]
    prompt = re.sub(r"\{\{(subject|product|background|text)\}\}", lambda m: values[m[1]], prompt)
    if "{{" in prompt or "}}" in prompt:
        _bad("包含未展开或不支持的模板变量")
    return prompt.strip()


_HEADING_FIELDS = tuple(dict.fromkeys((*BASE_FIELDS, *FULL_FIELDS)))
_HEADING_ALT = "|".join(_HEADING_FIELDS)
_HEADING_PREFIX = r"^[ \t]*(?:\#{1,6}[ \t]*)?(?:\*\*)?"
# A heading may reach us with a full-width colon, wrapped in markdown emphasis,
# indented, or with the colon missing entirely, while the validators below only
# accept the canonical "field:" spelling at the start of a line. Model output is
# folded back to that spelling before validation; a line that merely mentions a
# field name mid-sentence is never rewritten.
_HEADING_COLON_RE = re.compile(
    r"(?im)" + _HEADING_PREFIX + rf"(?P<name>{_HEADING_ALT})(?:\*\*)?[ \t]*[:：]"
)
_HEADING_BARE_RE = re.compile(
    r"(?im)" + _HEADING_PREFIX + rf"(?P<name>{_HEADING_ALT})(?:\*\*)?[ \t]*$"
)


def _normalize_headings(prompt):
    """Fold harmless heading spelling back to the canonical "field:" form."""
    text = _HEADING_COLON_RE.sub(lambda match: match["name"] + ":", str(prompt))
    return _HEADING_BARE_RE.sub(lambda match: match["name"] + ":", text)


def _sections(prompt, fields):
    pattern = r"(?m)^(" + "|".join((*BASE_FIELDS, *FULL_FIELDS[:4])) + r"):"
    matches = list(re.finditer(pattern, prompt))
    if [m[1] for m in matches] != list(fields) or not prompt.startswith(fields[0] + ":"):
        _bad("提示词需保留 H3 官方字段及顺序")
    sections = {m[1]: prompt[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(prompt)].strip()
                for i, m in enumerate(matches)}
    if not all(sections.values()):
        _bad("H3 提示词字段不能为空")
    return sections


def _validate(prompt, count):
    if not isinstance(prompt, str) or not prompt or len(prompt) > 7000:
        _bad("最终有效提示词必须为 1–7000 个字符")
    sections = _sections(prompt, FULL_FIELDS if count else BASE_FIELDS)
    pictures = {int(n) for n in re.findall(r"<Picture (\d+)>", prompt)}
    if pictures != set(range(1, count + 1)) or re.search(r"<(?:Video|Audio) \d+>", prompt):
        _bad("提示词参考标签必须与实际上传图片一致，不能引用未上传媒体")
    subjects = set(re.findall(r"<Subject (\d+)>", prompt))
    if count:
        definitions = sections["subject_definitions"]
        defined = re.findall(r"(?m)^<Subject (\d+)>", definitions)
        if len(defined) != len(set(defined)) or subjects != set(defined):
            _bad("每个 Subject 必须在 subject_definitions 中唯一声明")
        if not sections["summary"].startswith("[reference generation]"):
            _bad("当前上传角色仅支持 reference generation")
        for n in range(1, count + 1):
            if f"<Picture {n}>" not in definitions:
                _bad("实际图片必须在 subject_definitions 中绑定")
        for n in subjects:
            if f"<Subject {n}>" not in sections["retention_analysis"]:
                _bad("Subject 缺少保留关系说明")
    elif subjects:
        _bad("无参考图时不能引用 Subject 标签")
    detail = sections["detailed_description" if count else "integrated_multimodal_description"]
    shots = list(re.finditer(r"\[Shot (\d+)\]", detail))
    if not shots or [int(m[1]) for m in shots] != list(range(1, len(shots) + 1)):
        _bad("镜头必须从 [Shot 1] 连续编号")
    last = 0.0
    for i, shot in enumerate(shots):
        tail = detail[shot.end():shots[i + 1].start() if i + 1 < len(shots) else len(detail)]
        if i == 0:
            if re.match(r"\s*At \d", tail):
                _bad("Shot 1 不应有切镜时间戳")
        else:
            if shot.start() and detail[shot.start() - 1] != "\n":
                _bad("每个镜头必须独占一行")
            timing = re.match(r" At (\d{2}):(\d{2})\.(\d{3})", tail)
            if not timing or int(timing[2]) >= 60:
                _bad("切镜时间码格式无效")
            current = int(timing[1]) * 60 + int(timing[2]) + int(timing[3]) / 1000
            if not last < current < 15:
                _bad("切镜时间必须递增且小于15秒")
            last = current


def effective_prompt(project_id, config, language=None):
    refs = _references(project_id, config)
    lang = language or config["prompt_language"]
    optimization = config.get("optimization")
    if lang == "en" and optimization and optimization["source_fingerprint"] != _fingerprint(project_id, config):
        _bad("英文优化稿已过期，请重新优化或手动编辑英文提示词")
    prompt = _expand(config[f"prompt_{lang}"], config, refs, lang)
    if refs and prompt.startswith(BASE_FIELDS[0] + ":"):
        base = _sections(prompt, BASE_FIELDS)
        definitions, retention = [], []
        names = {"character": "character identity and appearance", "product": "product shape, material and label design",
                 "background": "background layout, colors and lighting"}
        names_zh = {"character": "人物身份和外观", "product": "产品形状、材质和标签设计", "background": "背景布局、配色和光线"}
        for i, (role, _) in enumerate(refs, 1):
            if lang == "zh":
                definitions.append(f"<Subject {i}> 为 <Picture {i}> 中的{names_zh[role]}，仅采用可见特征。")
                retention.append(f"<Subject {i}>（该角色出现时）: fully_preserved - 在其出现期间保留参考中的{names_zh[role]}。")
            else:
                definitions.append(f"<Subject {i}> is the {names[role]} from <Picture {i}>; use only visible traits.")
                retention.append(f"<Subject {i}> (where the {role} appears): fully_preserved - retain the referenced {names[role]} throughout its appearances.")
        # Literal user edits may omit the variables; bind their semantic roles too.
        binding = " ".join(f"Use <Subject {i}> for the {role} wherever that role appears."
                           for i, (role, _) in enumerate(refs, 1))
        summary = "[reference generation] One 15-second showcase."
        style = "Preserve the visual style described below. "
        if lang == "zh":
            binding = " ".join(f"对应角色出现时以 <Subject {i}> 作为{names_zh[role]}参考。" for i, (role, _) in enumerate(refs, 1))
            summary = "[reference generation] 一条15秒展示短片。"
            style = "保持下文描述的视觉风格。"
        prompt = ("subject_definitions:\n" + "\n".join(definitions)
                  + "\n\nsummary:\n" + summary
                  + "\n\nretention_analysis:\n" + "\n".join(retention)
                  + "\n\ndetailed_description:\n" + style + binding + "\n"
                  + base[BASE_FIELDS[0]] + "\n\noverall_soundscape:\n" + base[BASE_FIELDS[1]]
                  + "\n\nnon_diegetic_music:\n" + base[BASE_FIELDS[2]])
    _validate(prompt, len(refs))
    return prompt, refs


def _view(project):
    config = _config(project)
    config["aspect"] = (project.get("generation") or {}).get("aspect") or "9:16"
    config["duration"] = 15
    pid = project["id"]
    for role in ROLES:
        item = config.get(f"{role}_reference")
        if item:
            item["url"] = _url(pid, item["path"])
    result = config.get("result")
    if result:
        if isinstance(result, str):
            config["result"] = {"path": result, "url": _url(pid, result)}
        else:
            result["url"] = _url(pid, result["path"])
    batch_results = []
    for item in config.get("batch_results") or []:
        if not isinstance(item, dict):
            continue
        clean = deepcopy(item)
        batch_item_result = clean.get("result")
        if isinstance(batch_item_result, dict) and batch_item_result.get("path"):
            batch_item_result["url"] = _url(pid, batch_item_result["path"])
        batch_results.append(clean)
    config["batch_results"] = batch_results
    config["batch_count"] = len(split_blank_line_requests(config.get("change_request", ""))) \
        if config.get("batch_mode") == BATCH_MODE_BLANK_LINES else 0
    config["needs_rewrite"] = needs_rewrite(pid, config)
    config["effective_prompt"] = None
    config["effective_prompt_error"] = ""
    try:
        config["effective_prompt"], _ = effective_prompt(pid, config)
    except HTTPException as exc:
        config["effective_prompt_error"] = exc.detail
    # Stop can mark a queued job cancelled before its worker ever starts.
    _, manager = _services()
    if config.get("job_id"):
        try:
            job = manager.get(config["job_id"])
            config["status"] = job["status"]
            config["error"] = job.get("error") or config["error"]
        except KeyError:
            if config["status"] in {"queued", "running"}:
                config.update(status="interrupted", error="服务已重启，请重新生成")
    return config


@router.get("/projects/{project_id}/same-style")
def get_config(project_id: str):
    return _view(_project(project_id))


def _save(project_id, config):
    return _services()[0].update(project_id, lambda p: p.update(same_style=deepcopy(config)))


@router.put("/projects/{project_id}/same-style")
def put_config(project_id: str, changes: dict = Body(...)):
    _, manager = _services()
    # Share the manager's RLock to make check + mutation atomic with submission.
    with manager._lock:
        project = _project(project_id)
        _idle(project_id)
        if set(changes) - EDITABLE:
            _bad("仅允许编辑提示词、语言、人物、产品、背景和文字")
        if any(not isinstance(v, str) or len(v) > 7000 for v in changes.values()):
            _bad("编辑字段必须是最多7000字符的文本")
        if "prompt_language" in changes and changes["prompt_language"] not in {"zh", "en"}:
            _bad("prompt_language 必须为 zh 或 en")
        if "batch_mode" in changes and changes["batch_mode"] not in {"", BATCH_MODE_BLANK_LINES}:
            _bad("批量模式无效")
        config = _config(project)
        english_changed = "prompt_en" in changes and changes["prompt_en"] != config["prompt_en"]
        chinese_changed = "prompt_zh" in changes and changes["prompt_zh"] != config["prompt_zh"]
        config.update(changes)
        if chinese_changed:
            config["rewrite"] = {"input_fingerprint": input_fingerprint(project_id, config), "method": "manual"}
            config["prompt_en"] = ""
            config["prompt_language"] = "zh"
        if english_changed:
            config["optimization"] = None
        config.update(status="idle", error="", job_id=None)
        # Drafts may be incomplete, but expanded text may never exceed the cap.
        refs = _references(project_id, config)
        for lang in ("zh", "en"):
            if len(_expand(config[f"prompt_{lang}"], config, refs, lang)) > 7000:
                _bad("展开后的提示词超过7000字符")
        return _view(_save(project_id, config))


@router.post("/projects/{project_id}/same-style/select")
def select_template(project_id: str, body: dict = Body(...)):
    _, manager = _services()
    with manager._lock:
        project = _project(project_id)
        _idle(project_id)
        template = next((t for t in templates() if t["id"] == body.get("template_id")), None)
        if not template or set(body) != {"template_id"}:
            _bad("模板 ID 无效")
        config = _config(project)
        config.update({k: template[k] for k in ("prompt_zh", "prompt_en")})
        config.update(template["defaults"])
        config.update(template_id=template["id"], optimization=None, rewrite=None, change_request="",
                      batch_mode="", batch_results=[], result=None, status="idle", error="", job_id=None)
        def apply_template(p):
            p['same_style'] = deepcopy(config)
            p['generation']['aspect'] = template.get('aspect', '9:16')
        return _view(_services()[0].update(project_id, apply_template))


def _role(role):
    if role not in ROLES:
        _bad("上传角色必须是 character、product 或 background")


@router.post("/projects/{project_id}/same-style/upload/{role}")
def upload_reference(project_id: str, role: str, file: UploadFile = File(...)):
    _role(role)
    _, manager = _services()
    with manager._lock:
        project = _project(project_id)
        _idle(project_id)
        content = file.file.read(MAX_UPLOAD + 1)
        if len(content) > MAX_UPLOAD:
            _bad("图片不得超过20MB", 413)
        try:
            with Image.open(io.BytesIO(content)) as img:
                if img.format not in {"PNG", "JPEG", "WEBP"} or img.width * img.height > 40_000_000:
                    _bad("仅支持最多4000万像素的 PNG/JPEG/WebP 图片")
                img.verify()
            with Image.open(io.BytesIO(content)) as img:
                clean = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            _bad("图片内容无效")
        relative = f"same_style/refs/{role}_{uuid.uuid4().hex}.png"
        target = _path(project_id, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        clean.save(target, format="PNG")
        config = _config(project)
        # Original name is display metadata only; never used to construct paths.
        filename = (file.filename or "image").replace("\\", "/").split("/")[-1][:200]
        config[f"{role}_reference"] = dict(path=relative, filename=filename, url=_url(project_id, relative))
        config.update(status="idle", error="", job_id=None)
        try:
            return _view(_save(project_id, config))
        except Exception:
            target.unlink(missing_ok=True)
            raise


@router.delete("/projects/{project_id}/same-style/upload/{role}")
def remove_reference(project_id: str, role: str):
    _role(role)
    _, manager = _services()
    with manager._lock:
        config = _config(_project(project_id))
        _idle(project_id)
        # Keep immutable source files for reproducing previous generations.
        config[f"{role}_reference"] = None
        config.update(status="idle", error="", job_id=None)
        return _view(_save(project_id, config))


def _write_job(project_id, job_id, **changes):
    def mutate(project):
        config = _config(project)
        # A stopped worker must never overwrite a later edit or a newer job.
        if config.get("job_id") == job_id:
            config.update(deepcopy(changes))
            project["same_style"] = config
    store, manager = _services()
    with manager._lock:
        if changes.get("status") == "complete":
            manager.checkpoint(job_id)
        return store.update(project_id, mutate)


def _parameters(project):
    from .comfy import ASPECT_RATIOS, RESOLUTIONS
    from .h3_pipeline import project_h3
    generation = project.get("generation") or {}
    if not isinstance(generation, dict):
        _bad("generation 必须是对象")
    try:
        steps = int(generation.get("steps", 8))
        strength = float(generation.get("lora_strength", 1.0))
    except (TypeError, ValueError, OverflowError):
        _bad("生成参数无效")
    if not 4 <= steps <= 25 or not 0 <= strength <= 2:
        _bad("steps 或 lora_strength 超出有效范围")
    resolution = generation.get("resolution") or "480p"
    quality = generation.get("video_quality") or "balanced"
    aspect = generation.get("aspect") or "9:16"
    if (not all(isinstance(v, str) for v in (resolution, quality, aspect))
            or resolution not in RESOLUTIONS or quality not in {"full", "balanced", "pruned"} or aspect not in ASPECT_RATIOS):
        _bad("分辨率或视频质量无效")
    try:
        project_h3(generation)
    except ValueError as exc:
        _bad(str(exc))
    return dict(duration=15, aspect=aspect, resolution=resolution, steps=steps,
                lora_strength=strength, video_quality=quality, style_lora=generation.get("style_lora"), h3=project_h3(generation))


def _work(project_id, snapshot, optimize, prompt, refs, parameters):
    def work(job_id):
        from .ai_service import ai_service
        from .comfy import comfy_client, trim_video_with_audio_for_concat
        from .runtime_limits import video_gate
        store, manager = _services()
        try:
            manager.checkpoint(job_id)
            _write_job(project_id, job_id, status="running", error="")
            mode = "multi_reference" if refs else "text_to_video"
            if optimize:
                manager.progress(job_id, 15, "正在优化 H3 英文提示词")
                fingerprint = _fingerprint(project_id, snapshot)
                english = translate_english(project_id, snapshot, ai_service)
                manager.checkpoint(job_id)
                record = dict(source_fingerprint=fingerprint, source_prompt=prompt,
                              source_raw=snapshot["prompt_zh"],
                              method="ai_service.optimize_basic_video_prompt", mode=mode, duration=15)
                _write_job(project_id, job_id, prompt_en=english, prompt_language="en", optimization=record, status="complete", error="")
                return dict(prompt_en=english, optimization=record)
            params = deepcopy(parameters)
            params["seed"] = secrets.randbelow(2 ** 63 - 1)
            record = dict(prompt=prompt, prompt_language=snapshot["prompt_language"], mode=mode,
                          parameters=deepcopy(params), seed=params.get("seed"),
                          template_id=snapshot["template_id"], references=[
                              dict(role=role, path=path.relative_to(store.project_dir(project_id)).as_posix(),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for role, path in refs])
            _write_job(project_id, job_id, last_generation=record)
            with video_gate.slot():
                manager.checkpoint(job_id)
                output, prompt_id = comfy_client.generate_basic_video(
                    mode=mode, prompt=prompt, images=[path for _, path in refs],
                    reference_audios=[], reference_videos=[], **params,
                    progress=lambda message: manager.progress(job_id, 45, message),
                    stop_requested=lambda: manager.stopped(job_id))
                video_gate.reward()
            manager.checkpoint(job_id)
            record["prompt_id"] = prompt_id
            output = Path(output)
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError("ComfyUI 未返回有效视频文件")
            relative = f"same_style/results/{job_id}_{uuid.uuid4().hex}.mp4"
            target = _path(project_id, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            manager.progress(job_id, 95, "正在整理15秒成片")
            trim_video_with_audio_for_concat(output, 15, target)
            manager.checkpoint(job_id)
            result = dict(path=relative, url=_url(project_id, relative), prompt_id=prompt_id,
                          reproduction=record)
            _write_job(project_id, job_id, result=result, last_generation=record, status="complete", error="")
            return result
        except Exception as exc:
            _write_job(project_id, job_id, status="cancelled" if manager.stopped(job_id) else "error", error=str(exc))
            raise
    return work


def _consume_free_quota() -> None:
    """免费版每天只能生成 2 条同款，真正开始跑之前先向服务器扣一次额度。

    扣减必须在提交任务之前：任务已经排队再报错，客户会以为"点了没反应"。
    完整版（激活码 / 48 小时体验）不限额，这里直接放行。
    """
    from .licensing import license_manager
    try:
        if license_manager.status().get("valid"):
            return
    except Exception:
        pass
    try:
        license_manager.consume_free_quota("same_style")
    except RuntimeError as exc:
        _bad(str(exc), 429)
    except Exception as exc:
        _bad(f"免费额度需要联网校验，请检查网络后重试：{exc}", 429)


def _submit(project_id, optimize=False):
    store, manager = _services()
    with manager._lock:
        project = _project(project_id)
        _idle(project_id)
        config = _config(project)
        if needs_rewrite(project_id, config):
            _bad("素材或描述已修改，请先点击「生出中文提示词」，确认后再转为 H3 英文")
        if optimize:
            refs = _references(project_id, config)
            prompt = _expand(config["prompt_zh"], config, refs)
            if not prompt or len(prompt) > 7000:
                _bad("请填写最多7000字符的中文提示词")
            if refs:
                prompt += "\nActual uploaded roles:\n" + "\n".join(
                    f"<Subject {i}> uses <Picture {i}> for the {role} only; preserve its visible traits."
                    for i, (role, _) in enumerate(refs, 1))
            if len(prompt) > 7000:
                _bad("有效优化输入超过7000字符")
        else:
            prompt, refs = effective_prompt(project_id, config)
        parameters = {} if optimize else _parameters(project)
        kind = "same_style_optimize" if optimize else "same_style_video"
        if not optimize:
            _consume_free_quota()
        try:
            job = manager.submit(project_id, kind, _work(project_id, deepcopy(config), optimize, prompt, refs, parameters), "same_style")
        except RuntimeError as exc:
            _bad(str(exc), 409)
        config.update(job_id=job["id"], status="queued", error="")
        try:
            _save(project_id, config)
        except Exception:
            manager.stop(job["id"])
            raise
        return job


@router.post("/projects/{project_id}/same-style/generate")
def generate(project_id: str):
    return _submit(project_id)


@router.post('/projects/{project_id}/same-style/rewrite')
def rewrite_chinese(project_id: str):
    return _submit_rewrite(project_id)


@router.post('/projects/{project_id}/same-style/auto-generate')
def auto_generate(project_id: str):
    return _submit_rewrite(project_id, auto_video=True)


def _submit_blank_line_batch(project_id: str, snapshot: dict, project: dict,
                             template: dict, refs: list[tuple[str, Path]]):
    """Run independent same-style requests one after another in one visible job."""
    requirements = split_blank_line_requests(snapshot.get("change_request", ""))
    if not requirements:
        _bad("请用空行分隔至少一条视频要求")
    if len(requirements) > MAX_BATCH_ITEMS:
        _bad(f"空格批量最多支持 {MAX_BATCH_ITEMS} 条要求")
    parameters = _parameters(project)
    store, manager = _services()
    rows = [dict(index=index + 1, requirement=requirement, status="queued",
                 progress=0, prompt_zh="", prompt_en="", error="", result=None)
            for index, requirement in enumerate(requirements)]

    def work(job_id):
        from .ai_service import ai_service
        from .comfy import comfy_client, trim_video_with_audio_for_concat
        from .runtime_limits import video_gate
        from .same_style_direction import rewrite_brief

        state = deepcopy(rows)
        completed = 0
        last_result = None
        last_record = None

        def persist(**changes):
            _write_job(project_id, job_id, batch_results=deepcopy(state), **changes)

        try:
            manager.checkpoint(job_id)
            persist(status="running", error="", result=None)
            for index, item in enumerate(state):
                if manager.stopped(job_id):
                    item.update(status="cancelled", error="批量生成已停止", progress=0)
                    persist(status="cancelled", error="批量生成已停止", result=last_result,
                            last_generation=last_record)
                    return dict(batch_results=state)

                item.update(status="running", error="", progress=1)
                persist(status="running", error="")
                requirement = item["requirement"]
                item_snapshot = {**snapshot, "change_request": requirement}
                manager.progress(job_id, max(1, round(index / len(state) * 90)),
                                 f"批量 {index + 1}/{len(state)}：正在改写中文分镜")
                try:
                    system, brief = rewrite_brief(template, item_snapshot, refs)
                    chinese = ""
                    error = ""
                    for attempt in range(2):
                        chinese = ai_service.chat(
                            system, brief + error, images=[path for _, path in refs],
                            vision=bool(refs), temperature=0.3, max_tokens=10000)
                        chinese = re.sub(r'^```[^\n]*\n|\n```$', '', chinese.strip())
                        chinese = re.sub(r'\s*(\[Shot \d+\])', r'\n\1', chinese).strip()
                        chinese = _normalize_headings(chinese)
                        try:
                            _validate(chinese, 0)
                            effective_prompt(project_id, {**item_snapshot, "prompt_zh": chinese}, "zh")
                            break
                        except HTTPException as exc:
                            if attempt:
                                raise
                            error = "\n请重新输出完整中文稿并修复格式问题：" + str(exc.detail)
                    if manager.stopped(job_id):
                        raise RuntimeError("批量生成已停止")
                    item.update(prompt_zh=chinese, progress=25)
                    persist(status="running", error="")

                    # A batch item has its own change_request, so a previous
                    # single-item English-optimization fingerprint is stale by
                    # definition. Clear only that marker; the new H3 English
                    # translation is written back immediately below.
                    rewritten = {**item_snapshot, "prompt_zh": chinese, "optimization": None}
                    manager.progress(job_id, max(2, round((index + .3) / len(state) * 90)),
                                     f"批量 {index + 1}/{len(state)}：正在转换 H3 英文")
                    english = translate_english(project_id, rewritten, ai_service)
                    if manager.stopped(job_id):
                        raise RuntimeError("批量生成已停止")
                    item.update(prompt_en=english, progress=45)
                    persist(status="running", error="")

                    # The translated H3 text is the actual video input. Without
                    # writing it back here, effective_prompt() still reads the
                    # template's old prompt_en and generates the wrong content.
                    rewritten.update(prompt_en=english, prompt_language="en")
                    prompt, video_refs = effective_prompt(project_id, rewritten, "en")
                    params = deepcopy(parameters)
                    params["seed"] = secrets.randbelow(2 ** 63 - 1)
                    record = dict(
                        prompt=prompt, prompt_language="en",
                        mode="multi_reference" if video_refs else "text_to_video",
                        parameters=deepcopy(params), seed=params.get("seed"),
                        template_id=snapshot["template_id"], batch_index=index + 1,
                        batch_requirement=requirement,
                        references=[
                            dict(role=role, path=path.relative_to(store.project_dir(project_id)).as_posix(),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                            for role, path in video_refs
                        ],
                    )
                    _consume_free_quota()
                    manager.progress(job_id, max(3, round((index + .5) / len(state) * 90)),
                                     f"批量 {index + 1}/{len(state)}：正在生成视频")
                    with video_gate.slot():
                        manager.checkpoint(job_id)
                        output, prompt_id = comfy_client.generate_basic_video(
                            mode=record["mode"], prompt=prompt, images=[path for _, path in video_refs],
                            reference_audios=[], reference_videos=[], **params,
                            progress=lambda message: manager.progress(job_id, 55, message),
                            stop_requested=lambda: manager.stopped(job_id))
                        video_gate.reward()
                    if manager.stopped(job_id):
                        raise RuntimeError("批量生成已停止")
                    manager.checkpoint(job_id)
                    output = Path(output)
                    if not output.is_file() or output.stat().st_size == 0:
                        raise RuntimeError("ComfyUI 未返回有效视频文件")
                    relative = f"same_style/results/{job_id}_{index + 1:03d}_{uuid.uuid4().hex}.mp4"
                    target = _path(project_id, relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    manager.progress(job_id, min(99, round((index + .85) / len(state) * 100)),
                                     f"批量 {index + 1}/{len(state)}：正在整理15秒成片")
                    trim_video_with_audio_for_concat(output, 15, target)
                    record["prompt_id"] = prompt_id
                    result = dict(path=relative, url=_url(project_id, relative),
                                  prompt_id=prompt_id, reproduction=record)
                    item.update(status="complete", progress=100, result=result, error="")
                    completed += 1
                    last_result = result
                    last_record = record
                    persist(status="running", error="", result=last_result,
                            last_generation=last_record)
                except HTTPException as exc:
                    if manager.stopped(job_id):
                        item.update(status="cancelled", error="批量生成已停止")
                    else:
                        item.update(status="error", progress=100, error=str(exc.detail))
                    persist(status="running" if not manager.stopped(job_id) else "cancelled",
                            error=str(exc.detail), result=last_result, last_generation=last_record)
                    if exc.status_code == 429 and not manager.stopped(job_id):
                        for rest in state[index + 1:]:
                            rest.update(status="skipped", progress=100, error="免费额度已用完")
                        break
                except Exception as exc:
                    stopped = manager.stopped(job_id) or "已停止" in str(exc)
                    item.update(status="cancelled" if stopped else "error",
                                progress=100, error="批量生成已停止" if stopped else str(exc))
                    persist(status="cancelled" if stopped else "running",
                            error=str(exc), result=last_result, last_generation=last_record)
                    if stopped:
                        break

            if manager.stopped(job_id):
                persist(status="cancelled", error="批量生成已停止", result=last_result,
                        last_generation=last_record)
                return dict(batch_results=state)
            failed = [item for item in state if item["status"] in {"error", "skipped"}]
            if not completed:
                details = next((item["error"] for item in failed if item.get("error")), "未生成任何视频")
                raise RuntimeError(f"空格批量失败：{details}")
            summary = "" if not failed else f"已完成 {completed}/{len(state)} 条，{len(failed)} 条失败或跳过"
            last_complete = next((item for item in reversed(state) if item["status"] == "complete"), {})
            persist(status="complete", error=summary, result=last_result,
                    last_generation=last_record,
                    prompt_zh=last_complete.get("prompt_zh", snapshot.get("prompt_zh", "")),
                    prompt_en=last_complete.get("prompt_en", snapshot.get("prompt_en", "")),
                    prompt_language="en",
                    rewrite=dict(input_fingerprint=input_fingerprint(project_id, snapshot),
                                 method="blank_line_batch"))
            return dict(batch_results=state, completed=completed, failed=len(failed))
        except Exception as exc:
            current = next((item for item in state if item["status"] == "running"), None)
            if current and not manager.stopped(job_id):
                current.update(status="error", progress=100, error=str(exc))
            _write_job(project_id, job_id,
                       status="cancelled" if manager.stopped(job_id) else "error",
                       error=str(exc), batch_results=deepcopy(state), result=last_result,
                       last_generation=last_record)
            raise

    job = manager.submit(project_id, "same_style_auto", work, "same_style")
    snapshot.update(job_id=job["id"], status="queued", error="",
                    batch_results=deepcopy(rows), result=None)
    try:
        _save(project_id, snapshot)
    except Exception:
        manager.stop(job["id"])
        raise
    return job


def _submit_rewrite(project_id: str, *, auto_video: bool = False):
    from .same_style_direction import rewrite_brief
    store, manager = _services()
    with manager._lock:
        project = _project(project_id)
        _idle(project_id)
        snapshot = _config(project)
        template = next((t for t in templates() if t['id'] == snapshot.get('template_id')), None)
        if not template:
            _bad('请先选择模板')
        refs = _references(project_id, snapshot)
        if auto_video and snapshot.get("batch_mode") == BATCH_MODE_BLANK_LINES:
            return _submit_blank_line_batch(project_id, snapshot, project, template, refs)
        fingerprint = input_fingerprint(project_id, snapshot)
        system, brief = rewrite_brief(template, snapshot, refs)
        def work(job_id):
            from .ai_service import ai_service
            try:
                manager.checkpoint(job_id)
                _write_job(project_id, job_id, status='running', error='')
                manager.progress(job_id, 15, '正在识别素材并改写完整中文分镜')
                error = ''
                for attempt in range(2):
                    chinese = ai_service.chat(system, brief + error, images=[p for _, p in refs],
                                              vision=bool(refs), temperature=0.3, max_tokens=10000)
                    chinese = re.sub(r'^```[^\n]*\n|\n```$', '', chinese.strip())
                    chinese = re.sub(r'\s*(\[Shot \d+\])', r'\n\1', chinese).strip()
                    chinese = _normalize_headings(chinese)
                    try:
                        _validate(chinese, 0)
                        effective_prompt(project_id, {**snapshot, 'prompt_zh': chinese}, 'zh')
                        break
                    except HTTPException as exc:
                        if attempt:
                            raise
                        error = '\n请重新输出完整中文稿并修复格式问题：' + str(exc.detail)
                manager.checkpoint(job_id)
                record = dict(input_fingerprint=fingerprint, method='vision_template_rewrite')
                _write_job(project_id, job_id, prompt_zh=chinese, prompt_en='', prompt_language='zh',
                           rewrite=record, optimization=None, status='running' if auto_video else 'complete', error='')
                if auto_video:
                    rewritten = {**snapshot, 'prompt_zh': chinese, 'rewrite': record}
                    manager.progress(job_id, 55, '正在转换 H3 英文提示词')
                    english = translate_english(project_id, rewritten, ai_service)
                    manager.checkpoint(job_id)
                    optimization = dict(source_fingerprint=_fingerprint(project_id, rewritten),
                                        source_prompt=chinese, source_raw=chinese,
                                        method='ai_service.optimize_basic_video_prompt',
                                        mode='multi_reference' if refs else 'text_to_video', duration=15)
                    _write_job(project_id, job_id, prompt_en=english, prompt_language='en',
                               optimization=optimization, status='running')
                    # The API stage never owns the GPU slot. Enqueue a normal video job
                    # only after both prompts succeed, using the current project settings.
                    with manager._lock:
                        manager.checkpoint(job_id)
                        latest = _project(project_id)
                        config = _config(latest)
                        prompt, video_refs = effective_prompt(project_id, config, 'en')
                        parameters = _parameters(latest)
                        _consume_free_quota()
                        video_job = manager.submit(project_id, 'same_style_video',
                            _work(project_id, deepcopy(config), False, prompt, video_refs, parameters), 'same_style')
                        manager.on_cancel(job_id, lambda: manager.stop(video_job['id']))
                        config.update(job_id=video_job['id'], status='queued', error='')
                        try:
                            _save(project_id, config)
                        except Exception:
                            manager.stop(video_job['id'])
                            raise
                    return dict(prompt_zh=chinese, prompt_en=english, video_job_id=video_job['id'])
                return dict(prompt_zh=chinese)
            except Exception as exc:
                _write_job(project_id, job_id, status='cancelled' if manager.stopped(job_id) else 'error', error=str(exc))
                raise
        job = manager.submit(project_id, 'same_style_auto' if auto_video else 'same_style_rewrite', work, 'same_style')
        snapshot.update(job_id=job['id'], status='queued', error='')
        try:
            _save(project_id, snapshot)
        except Exception:
            manager.stop(job['id'])
            raise
        return job


@router.post("/projects/{project_id}/same-style/optimize")
def optimize(project_id: str):
    return _submit(project_id, optimize=True)
