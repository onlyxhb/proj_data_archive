"""Novel/script -> isolated character, scene and voice asset projects.

Nothing enters the shared asset library until the user explicitly imports a
finished project. Auto-asset projects therefore never leak into the normal
"all assets" view by accident.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from . import moss_local
from .ai_service import _extract_json, ai_service
from .config import DATA_DIR, atomic_json_write, read_resource_text, settings_store
from .jobs import job_manager
from .rh_image import rh_image_client
from .tts_service import bank_voices, builtin_voices, manager as tts_manager


router = APIRouter(prefix="/api/auto-assets", tags=["auto-assets"])
BASE = DATA_DIR / "auto_assets"
PROJECTS = BASE / "projects"
FILES = BASE / "files"
MAX_SCRIPT = 120_000
MAX_ASSETS = 40
ACTIVE = {"queued", "running"}
SAVE_LOCK = threading.RLock()
AUTO_ASSETS_PROMPTS_PATH = Path(__file__).resolve().parents[1] / "resources/prompts/auto_assets_prompts.json"
_PROMPTS_LOCK = threading.Lock()
_PROMPTS: dict[str, str] | None = None


def _prompts() -> dict[str, str]:
    global _PROMPTS
    with _PROMPTS_LOCK:
        if _PROMPTS is None:
            _PROMPTS = json.loads(read_resource_text(AUTO_ASSETS_PROMPTS_PATH))
        return _PROMPTS

BUILTIN_VOICES = {
    "voice_01": "粗狂的男反派声音",
    "voice_02": "年轻的威严女声",
    "voice_03": "年轻的大小姐女声",
    "voice_04": "恶搞的反派男声",
    "voice_05": "备用音色 05（不参与自动选角）",
    "voice_06": "备用音色 06（不参与自动选角）",
    "voice_07": "年轻的正派男声",
    "voice_08": "年轻的大家闺秀女声",
    "voice_11": "年轻的大家闺秀女声02",
    "voice_09": "年轻的正常女声",
    "voice_12": "年轻的有力男声",
}

# 用户已逐条试听并改名，名称所表达的音色与人物倾向优先于旧自动标注。
# age_hint 只用于模糊偏好，不是角色设定或精确定年。
BUILTIN_CAST_META = {
    "voice_01": {"gender": "male", "age_group": "B", "age_hint": 36, "tone": "反派 粗犷", "duration": 2.4},
    "voice_02": {"gender": "female", "age_group": "C", "age_hint": 45, "tone": "权威 威严", "duration": 2.9},
    "voice_03": {"gender": "female", "age_group": "A", "age_hint": 15, "tone": "大小姐 清亮", "duration": 2.1},
    "voice_04": {"gender": "male", "age_group": "B", "age_hint": 30, "tone": "反派 恶搞", "duration": 2.3},
    "voice_05": {"gender": "male", "age_group": "C", "age_hint": 45, "tone": "备用", "duration": 8.4},
    "voice_06": {"gender": "neutral", "age_group": "B", "age_hint": 30, "tone": "备用", "duration": 6.2},
    "voice_07": {"gender": "male", "age_group": "B", "age_hint": 25, "tone": "正派 舒缓", "duration": 2.0},
    "voice_08": {"gender": "female", "age_group": "B", "age_hint": 25, "tone": "大家闺秀 温柔", "duration": 1.5},
    "voice_09": {"gender": "female", "age_group": "B", "age_hint": 25, "tone": "自然", "duration": 10.2},
    "voice_11": {"gender": "female", "age_group": "B", "age_hint": 25, "tone": "大家闺秀 温柔", "duration": 7.9},
    "voice_12": {"gender": "male", "age_group": "B", "age_hint": 35, "tone": "有力", "duration": 2.7},
}

# 这两个样本只保留给手动配音；自动资产选角不再使用。
AUTO_CAST_EXCLUDED = {"voice_05", "voice_06"}
AGE_GROUP_HINTS = {"A": 14.0, "B": 28.0, "C": 48.0, "D": 64.0}
AGE_PROFILE_HINTS = {
    "child": 10.0,
    "teen": 17.0,
    "adult": 28.0,
    "middle": 47.0,
    "elderly": 64.0,
}
VOICE_GENDERS = {"male", "female", "neutral"}
VOICE_AGE_GROUPS = set(AGE_PROFILE_HINTS)
VOICE_ACCENTS = {"north", "south", "neutral"}
VOICE_TONES = {
    "自然", "清亮", "低沉", "温柔", "有磁性", "爽朗", "克制",
    "权威", "俏皮", "威严", "慵懒", "反派", "正派",
}
VOICE_EMOTIONS = {"平静", "温暖", "悲伤", "紧张", "愤怒", "兴奋"}

# 不靠名字读音猜性别；只认剧本/资产描述里能明确指向该角色的称谓和描述词。
_FEMALE_GENDER_WORDS = (
    "女性", "女人", "女孩", "女孩儿", "女子", "女士", "少女", "姑娘",
    "女童", "小女孩", "女生", "妈妈", "母亲", "姐姐", "妹妹", "妻子",
    "女友", "女儿", "公主", "皇后", "太后", "妃子", "娘娘", "姨妈",
    "阿姨", "姑妈", "姑姑", "奶奶", "外婆", "婶子", "嬷嬷", "师太",
    "师姐", "师妹", "小姐", "大小姐", "女侠", "花魁", "御姐", "寡妇",
)
_MALE_GENDER_WORDS = (
    "男性", "男人", "男孩", "男孩儿", "男子", "男士", "少年", "男童",
    "小男孩", "男生", "爸爸", "父亲", "哥哥", "弟弟", "丈夫", "男友",
    "儿子", "王子", "皇帝", "帝王", "王爷", "公子", "少爷", "叔叔",
    "伯伯", "舅舅", "爷爷", "外公", "师父", "师兄", "师弟", "小伙",
    "小伙子", "少年侠客", "太监", "和尚", "道士", "员外",
)
_GENDER_PRONOUNS = {"female": ("她",), "male": ("他",)}

_VOICE_PROFILE_RULES = """
【自动选角性别与年龄硬规则】
1. voice_profile.gender 必须只根据原文里能明确指向该角色的证据判断：明确性别称谓、亲密关系、通用称谓、职业称谓或与角色姓名同句且指代清楚的“他/她”。
2. 禁止根据姓名读音、姓名用字的美丑、性格强弱、服装颜色、职业刻板印象猜测性别；证据冲突或不足时必须返回 neutral。
3. voice_profile.age 必须按明确年龄数字或“幼童/小学生/少年/少女/青年/中年/老年”等明确阶段词判断；证据不足时按剧情行为保守返回 adult，不能把普通年轻角色误判成 child。
4. 同一角色在原文中被反复使用“他”则 male，“她”则 female；只有明确男性称谓而没有任何女性称谓时返回 male，反向同理。
5. description 要保留能支持该性别和年龄判断的原文事实，不要写“可能是/大概是”的猜测。
""".strip()


EMOTION_VECTORS = {
    "高兴": [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.05],
    "兴奋": [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
    "愤怒": [0.0, 0.85, 0.0, 0.0, 0.0, 0.0, 0.08, 0.05],
    "悲伤": [0.0, 0.0, 0.82, 0.0, 0.0, 0.35, 0.08, 0.0],
    "害怕": [0.0, 0.0, 0.0, 0.82, 0.0, 0.10, 0.28, 0.0],
    "紧张": [0.0, 0.0, 0.0, 0.75, 0.0, 0.12, 0.22, 0.03],
    "温暖": [0.32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45],
    "平静": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.78],
}


def _ensure() -> None:
    for folder in (BASE, PROJECTS, FILES):
        folder.mkdir(parents=True, exist_ok=True)


def _project_path(project_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", project_id):
        raise HTTPException(400, "自动资产项目编号无效")
    return PROJECTS / f"{project_id}.json"


def _load(project_id: str) -> dict[str, Any]:
    path = _project_path(project_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "自动资产项目不存在") from None
    if not isinstance(value, dict):
        raise HTTPException(422, "自动资产项目数据损坏")
    return value


def _save(project: dict[str, Any]) -> dict[str, Any]:
    _ensure()
    project["updated_at"] = time.time()
    with SAVE_LOCK:
        atomic_json_write(_project_path(str(project["id"])), project)
    return project


def _public(project: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in project.items() if key not in {
        "script", "characters", "scenes", "analysis",
    }}
    result["script_preview"] = str(project.get("script") or "")[:180]
    result["characters"] = []
    for item in project.get("characters") or []:
        row = {key: value for key, value in item.items() if key not in {
            "image_path", "audio_path",
        }}
        value = item.get("image_path")
        row["image_url"] = (
            f"/api/auto-assets/projects/{project['id']}/file/character/{item['id']}"
            f"?v={item.get('image_revision', 0)}" if value and Path(value).is_file() else ""
        )
        audio = item.get("audio_path")
        row["audio_url"] = (
            f"/api/auto-assets/projects/{project['id']}/file/audio/{item['id']}"
            f"?v={item.get('audio_revision', 0)}" if audio and Path(audio).is_file() else ""
        )
        result["characters"].append(row)
    result["scenes"] = []
    for item in project.get("scenes") or []:
        row = {key: value for key, value in item.items() if key != "image_path"}
        value = item.get("image_path")
        row["image_url"] = (
            f"/api/auto-assets/projects/{project['id']}/file/scene/{item['id']}"
            f"?v={item.get('image_revision', 0)}" if value and Path(value).is_file() else ""
        )
        result["scenes"].append(row)
    return result


def _progress(project: dict[str, Any], job_id: str, value: float, message: str) -> None:
    project["progress"] = max(0.0, min(100.0, round(float(value), 1)))
    project["message"] = message
    _save(project)
    job_manager.progress(job_id, project["progress"], message)


def _analysis_prompt(script: str, requested: str) -> tuple[str, str]:
    prompts = _prompts()
    system = prompts["analysis_system"].rstrip() + "\n\n" + _VOICE_PROFILE_RULES
    extra = (
        prompts["analysis_requested_suffix"].replace("{{REQUESTED}}", requested)
        if requested else prompts["analysis_default_suffix"]
    )
    return system, f"【小说或剧本】\n{script}{extra}"


def _score_gender_words(text: str) -> tuple[int, int]:
    female = sum(text.count(word) for word in _FEMALE_GENDER_WORDS)
    male = sum(text.count(word) for word in _MALE_GENDER_WORDS)
    return male, female


def _gender_from_text(name: str, description: str, script: str) -> str | None:
    """Return only high-confidence explicit gender evidence; otherwise None."""
    direct = f"{name}\n{description}"
    male, female = _score_gender_words(direct)
    if male and not female:
        return "male"
    if female and not male:
        return "female"
    direct_pronoun_text = direct.replace("其他", "")
    direct_male = direct_pronoun_text.count("他")
    direct_female = direct_pronoun_text.count("她")
    if direct_male and not direct_female:
        return "male"
    if direct_female and not direct_male:
        return "female"

    # Pronoun evidence is accepted only when the name and one unambiguous pronoun
    # occur in the same short clause. Longer mixed-character paragraphs are ignored.
    clauses = re.split(r"[。！？!?；;\n]+", script or "")
    for clause in clauses:
        if not clause or name not in clause:
            continue
        # Dialogue after a colon/quote describes what the character says, not
        # who the character is. Ignore it so shouting "妈妈" cannot flip a boy
        # to female or vice versa.
        clause = re.sub(r"[：:].*$", "", clause)
        clause = re.sub(r"“[^”]*”|「[^」]*」|『[^』]*』", "", clause)
        clause_male, clause_female = _score_gender_words(clause)
        male += clause_male
        female += clause_female
        clause = clause.replace("其他", "")
        clause_male += sum(clause.count(word) for word in _GENDER_PRONOUNS["male"])
        clause_female += sum(clause.count(word) for word in _GENDER_PRONOUNS["female"])
        # A clause containing both pronouns usually has more than one referent.
        if clause_male and not clause_female:
            male += 2
        elif clause_female and not clause_male:
            female += 2

    if male and not female:
        return "male"
    if female and not male:
        return "female"
    if male >= female + 2:
        return "male"
    if female >= male + 2:
        return "female"
    return None


_CHINESE_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
                   "六": 6, "七": 7, "八": 8, "九": 9}


def _small_chinese_number(raw: str) -> int | None:
    if raw.isdigit():
        return int(raw)
    if raw == "十":
        return 10
    if "十" in raw:
        left, right = raw.split("十", 1)
        tens = _CHINESE_DIGITS.get(left, 1) if left else 1
        ones = _CHINESE_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    return _CHINESE_DIGITS.get(raw)


def _age_from_text(name: str, description: str, script: str) -> str | None:
    text = f"{name}\n{description}"
    snippets = [
        clause for clause in re.split(r"[。！？!?；;\n]+", script or "")
        if clause and name in clause
    ]
    text += "\n" + "\n".join(snippets[:20])

    ages: list[int] = []
    for raw in re.findall(r"(?<!\d)(\d{1,3}|[一二两三四五六七八九十]{1,3})岁", text):
        value = _small_chinese_number(raw)
        if value is not None and 0 < value < 120:
            ages.append(value)
    if ages:
        age = min(ages) if len(set(ages)) == 1 else int(sum(ages) / len(ages))
        if age <= 12:
            return "child"
        if age <= 17:
            return "teen"
        if age <= 39:
            return "adult"
        if age <= 59:
            return "middle"
        return "elderly"

    rules = (
        ("elderly", ("老年", "老人", "老翁", "老妇", "老太", "奶奶", "爷爷", "外公", "外婆")),
        ("middle", ("中年", "四十岁", "五十岁", "六十岁", "四十多", "五十多", "六十多")),
        ("child", ("幼童", "幼儿", "儿童", "孩童", "小孩", "小学生", "幼儿园")),
        ("teen", ("少年", "少女", "初中生", "高中生", "青少年", "青春期")),
        ("adult", ("青年", "成年", "年轻人", "大学生")),
    )
    for age_group, words in rules:
        if any(word in text for word in words):
            return age_group
    return None


def _normalize_voice_profile(
    item: dict[str, Any],
    script: str = "",
) -> dict[str, Any]:
    source = item.get("voice_profile")
    profile = dict(source) if isinstance(source, dict) else {}
    name = str(item.get("name") or "")
    description = str(item.get("description") or "")

    evidence_gender = _gender_from_text(name, description, script)
    # The model's own label is not independent evidence: it is the layer most
    # often wrong on Chinese names. Keep neutral until the text supplies proof.
    profile["gender"] = evidence_gender or "neutral"

    ai_age = str(profile.get("age") or "adult").strip().lower()
    if ai_age not in VOICE_AGE_GROUPS:
        ai_age = "adult"
    profile["age"] = _age_from_text(name, description, script) or ai_age

    accent = str(profile.get("accent") or "neutral").strip().lower()
    profile["accent"] = accent if accent in VOICE_ACCENTS else "neutral"

    tone = str(profile.get("tone") or "自然").strip()[:20]
    profile["tone"] = tone if tone in VOICE_TONES else "自然"
    emotion = str(profile.get("emotion") or "平静").strip()
    profile["emotion"] = emotion if emotion in VOICE_EMOTIONS else "平静"
    return profile


def _normalize_character_profiles(
    characters: list[dict[str, Any]],
    script: str = "",
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in characters:
        row = dict(item)
        row["voice_profile"] = _normalize_voice_profile(row, script)
        result.append(row)
    return result


def _analyze(script: str, requested: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    system, user = _analysis_prompt(script, requested)
    last_error: Exception | None = None
    for _ in range(2):
        try:
            text = ai_service.chat(
                system, user, 0.2, max_tokens=16000, no_thinking=True,
            )
            data = _extract_json(text)
            if not isinstance(data, dict):
                raise ValueError("资产分析没有返回 JSON 对象")
            characters = data.get("characters")
            scenes = data.get("scenes")
            if not isinstance(characters, list) or not isinstance(scenes, list):
                raise ValueError("资产分析缺少 characters 或 scenes")
            break
        except Exception as exc:  # noqa: BLE001 - retry once with a stricter nudge
            last_error = exc
    else:
        raise RuntimeError(f"资产分析失败：{last_error}")

    wanted = [
        token for token in re.split(r"[\s,，、;/；]+", requested.strip())
        if token
    ]
    wanted_set = set(wanted)

    def selected(item: Any) -> dict[str, Any] | None:
        if not isinstance(item, dict):
            return None
        name = str(item.get("name") or "").strip()[:60]
        description = str(item.get("description") or "").strip()[:1200]
        if not name or not description:
            return None
        if wanted_set and name not in wanted_set:
            return None
        return {**item, "name": name, "description": description}

    chars = [row for item in characters[:MAX_ASSETS] if (row := selected(item))]
    chars = _normalize_character_profiles(chars, script)
    scene_rows = [row for item in scenes[:MAX_ASSETS] if (row := selected(item))]
    if wanted and not chars and not scene_rows:
        raise RuntimeError("分析结果里没有找到你指定的准确资产名，请检查名字后重试")
    if not chars and not scene_rows:
        raise RuntimeError("没有识别到可生成的主要角色或场景")
    style_guide = str(data.get("style_guide") or "").strip()[:1000]
    if not style_guide:
        style_guide = "统一电影叙事画风，角色材质、场景光线、色彩与后期质感保持一致"
    return chars, scene_rows, style_guide


def _clean_analysis(
    data: Any,
    requested: str = "",
    selected_names: list[str] | None = None,
    script: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(data, dict):
        raise RuntimeError("资产分析数据无效")
    characters = data.get("characters")
    scenes = data.get("scenes")
    if not isinstance(characters, list) or not isinstance(scenes, list):
        raise RuntimeError("资产分析缺少角色或场景")
    requested_set = set(
        token for token in re.split(r"[\s,，、;/；]+", requested.strip()) if token
    )
    selected_set = set(selected_names or [])

    def clean(rows: list[Any], limit: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in rows:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()[:60]
            description = str(item.get("description") or "").strip()[:1200]
            if not name or not description or name in seen:
                continue
            if requested_set and name not in requested_set:
                continue
            if selected_set and name not in selected_set:
                continue
            seen.add(name)
            result.append({**item, "name": name, "description": description})
            if len(result) >= limit:
                break
        return result

    clean_characters = _normalize_character_profiles(
        clean(characters, MAX_ASSETS),
        script,
    )
    return clean_characters, clean(scenes, MAX_ASSETS)


def _name_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(
        str(name).strip()[:60] for name in value if str(name).strip()
    ))[:MAX_ASSETS]


def _normalized_moss_loras(value: Any) -> dict[str, float]:
    source = value if isinstance(value, dict) else {}
    result: dict[str, float] = {}
    for key in moss_local.LORAS:
        try:
            strength = float(source.get(key, 0))
        except (TypeError, ValueError):
            strength = 0.0
        result[key] = max(0.0, min(1.5, strength if math.isfinite(strength) else 0.0))
    return result


def _new_project(payload: dict[str, Any], script: str) -> dict[str, Any]:
    project_id = uuid.uuid4().hex
    image_model = str(payload.get("image_model") or "local_moss")
    if image_model not in {
        "local_moss", "g2", "g2_low", "pro", "pro_low",
        "g25_sunburst", "g25_flare",
    }:
        raise HTTPException(400, "生图模型无效")
    image_resolution = str(payload.get("image_resolution") or "2k").lower()
    if image_resolution not in {"1k", "2k", "4k"}:
        raise HTTPException(400, "生图清晰度无效")
    empty_nodes = bool(payload.get("empty_nodes"))
    name = str(payload.get("name") or "自动资产").strip()[:60] or "自动资产"
    project = {
        "id": project_id,
        "name": name,
        "created_at": time.time(),
        "updated_at": time.time(),
        "status": "queued",
        "progress": 0,
        "message": "排队中",
        "script": script,
        "requested_assets": str(payload.get("requested_assets") or "").strip()[:1000],
        "image_model": image_model,
        "image_resolution": image_resolution,
        "moss_loras": _normalized_moss_loras(payload.get("moss_loras")),
        "generate_audio": bool(payload.get("generate_audio", True)) and not empty_nodes,
        "empty_nodes": empty_nodes,
        "empty_image_characters": _name_list(payload.get("empty_image_characters")),
        "empty_audio_characters": _name_list(payload.get("empty_audio_characters")),
        "no_audio_characters": _name_list(payload.get("no_audio_characters")),
        "empty_image_scenes": _name_list(payload.get("empty_image_scenes")),
        "style_description": str(payload.get("style_description") or "").strip()[:1200],
        "style_media_id": str(
            payload.get("style_media_id")
            or payload.get("character_style_media_id")
            or payload.get("scene_style_media_id")
            or ""
        ),
        "character_style_media_id": str(payload.get("character_style_media_id") or ""),
        "scene_style_media_id": str(payload.get("scene_style_media_id") or ""),
        "characters": [],
        "scenes": [],
        "imported": False,
        "import_media_ids": [],
        "manual_media_ids": [],
    }
    if isinstance(payload.get("analysis"), dict):
        project["analysis"] = payload["analysis"]
    selected_names = payload.get("selected_names")
    if isinstance(selected_names, list):
        project["selected_names"] = list(dict.fromkeys(
            str(name).strip()[:60] for name in selected_names if str(name).strip()
        ))[:MAX_ASSETS * 2]
    return project


def _file_dir(project_id: str) -> Path:
    path = FILES / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _style_reference_guide(paths: list[Path], description: str) -> str:
    if not paths:
        return description.strip()
    prompts = _prompts()
    system = prompts["style_analysis_system"]
    user = prompts["style_analysis_user"].replace("{{DESCRIPTION}}", description or "无")
    return ai_service.chat(system, user, 0.15, images=paths, vision=True, max_tokens=1200, no_thinking=True).strip()[:1200]


def _style_guard(guide: str) -> str:
    return guide.strip()


def _style_negative(guide: str) -> str:
    return ""


def _image_prompt(character: dict[str, Any]) -> str:
    return _prompts()["character_sheet"].replace("{{DESCRIPTION}}", str(character["description"]))


def _scene_prompt(scene: dict[str, Any], style_guide: str = "") -> str:
    description = str(scene["description"]).strip()
    indoor = re.search(
        r"室内|内部|车厢|电梯|走廊|楼道|楼梯|房间|办公室|大厅|卧室|客厅|厨房|浴室|店内|厂房|仓库",
        description,
        re.I,
    )
    outdoor = re.search(
        r"户外|室外|街道|路面|广场|公园|森林|山地|海边|沙漠|庭院|码头|机场|车站|站台",
        description,
        re.I,
    )
    if indoor:
        guard = _prompts()["scene_guard_indoor"]
    elif outdoor:
        guard = _prompts()["scene_guard_outdoor"]
    else:
        guard = _prompts()["scene_guard_neutral"]
    return guard + _prompts()["scene_sheet"].replace("{{DESCRIPTION}}", description)


def _generate_image(
    project: dict[str, Any],
    item: dict[str, Any],
    kind: str,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    settings = settings_store.load()
    image_model, image_channel = {
        "g2": ("g2", "official"),
        "g2_low": ("g2", "low"),
        "pro": ("pro", "official"),
        "pro_low": ("pro", "low"),
    }.get(str(project["image_model"]), (str(project["image_model"]), "low"))
    settings["rh_image_model"] = image_model
    settings["rh_image_channel"] = image_channel
    settings["rh_image_resolution"] = str(project.get("image_resolution") or "2k")
    settings["moss_negative"] = str(project.get("resolved_style_negative") or "")
    if project.get("image_model") == "local_moss":
        settings["moss_loras"] = _normalized_moss_loras(project.get("moss_loras"))
    style_guide = str(project.get("resolved_style_guide") or "")
    style_guard = _style_guard(style_guide)
    asset_prompt = (
        _image_prompt(item) if kind == "character"
        else _scene_prompt(item, style_guide)
    )
    prompt = (style_guard + "\n" if style_guard else "") + asset_prompt
    style_key = "character_style_media_id" if kind == "character" else "scene_style_media_id"
    style_id = str(
        project.get("style_media_id")
        or project.get(style_key)
        or project.get("character_style_media_id" if kind == "scene" else "scene_style_media_id")
        or ""
    )
    references: list[Path] = []
    if style_id:
        from .infinite_canvas import media, media_path
        if media(style_id).get("kind") == "image":
            references = [media_path(style_id)]
    data = rh_image_client.generate(
        settings,
        prompt,
        references if project.get("image_model") != "local_moss" else [],
        "3:2" if kind == "character" else "16:9",
        cancel_check=cancel_check,
    )
    if cancel_check is not None and cancel_check():
        raise RuntimeError("任务已取消")
    directory = _file_dir(project["id"]) / kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{item['id']}.png"
    path.write_bytes(data)
    item["image_path"] = str(path)
    item["image_prompt"] = prompt
    item["image_revision"] = int(item.get("image_revision") or 0) + 1
    item["image_status"] = "ready"
    item["image_error"] = ""


def _character_audio_text(item: dict[str, Any]) -> str:
    text = str(item.get("sample_text") or "").strip()
    if not text:
        text = f"你好，我是{item['name']}。"
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 90:
        cut = max((match.end() for match in re.finditer(r"[。！？!?；;，,]", text[:90])), default=0)
        text = text[:cut] if cut >= 20 else text[:90]
    return text


def _pick_voice(
    item: dict[str, Any],
    used_voice_ids: set[str] | None = None,
) -> tuple[str, str, float]:
    profile = _normalize_voice_profile(item)
    gender = str(profile.get("gender") or "neutral")
    tone = str(profile.get("tone") or "自然")
    emotion = str(profile.get("emotion") or "平静")
    age = str(profile.get("age") or "adult")
    accent = str(profile.get("accent") or "neutral")
    used = used_voice_ids or set()
    age_target = AGE_PROFILE_HINTS.get(age, AGE_PROFILE_HINTS["adult"])
    candidates: list[dict[str, Any]] = []
    for voice in builtin_voices():
        if str(voice.get("id") or "") in AUTO_CAST_EXCLUDED:
            continue
        meta = BUILTIN_CAST_META.get(str(voice.get("id") or ""))
        if meta:
            candidates.append({**voice, **meta, "source_kind": "builtin"})
    candidates.extend({**voice, "source_kind": "bank"} for voice in bank_voices())

    def voice_age(voice: dict[str, Any]) -> float:
        try:
            return float(voice.get("age_hint"))
        except (TypeError, ValueError):
            return AGE_GROUP_HINTS.get(str(voice.get("age_group") or ""), age_target)

    def age_compatible(voice: dict[str, Any]) -> bool:
        hint = voice_age(voice)
        if age == "child":
            return hint <= 17
        if age == "teen":
            return 10 <= hint <= 24
        if age == "adult":
            return 18 <= hint <= 44
        if age == "middle":
            return 30 <= hint <= 65
        if age == "elderly":
            # 音色库缺少大量高龄样本，用成熟声线兜底，不把角色卡死在某个数字。
            return hint >= 35
        return True

    if gender in {"male", "female"}:
        gender_matched = [voice for voice in candidates if voice.get("gender") == gender]
        if gender_matched:
            candidates = gender_matched
        else:
            # Never fall through to the opposite sex just because the bank is thin.
            fallback = "voice_07" if gender == "male" else (
                "voice_03" if age in {"child", "teen"} else "voice_09"
            )
            return fallback, BUILTIN_VOICES.get(fallback, "自然旁白声"), 1.0
    age_matched = [voice for voice in candidates if age_compatible(voice)]
    if age_matched:
        candidates = age_matched

    if candidates:
        ranked = []
        fingerprint = json.dumps(
            {"name": item["name"], "profile": profile},
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = int(hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:8], 16)
        role_text = " ".join((
            str(item.get("name") or ""),
            str(item.get("description") or ""),
            tone,
            emotion,
        ))
        for voice in candidates:
            score = 0
            voice_gender = str(voice.get("gender") or "neutral")
            if gender in {"male", "female"} and voice_gender in {"male", "female"}:
                score += 45 if voice_gender == gender else -120
            age_distance = abs(voice_age(voice) - age_target)
            score += max(-12, 28 - round(age_distance * 0.8))
            if accent in {"north", "south"}:
                score += 6 if voice.get("accent") == accent else 0
            voice_tone = str(voice.get("tone") or "")
            voice_name = str(voice.get("name") or "")
            if tone and (tone in voice_tone or tone in voice_name):
                score += 22
            if emotion == "温暖" and "温柔" in voice_tone:
                score += 12
            if any(word in role_text for word in ("反派", "恶人", "坏人", "敌人", "对手")):
                if any(word in voice_name for word in ("反派", "恶搞")):
                    score += 30
            if any(word in role_text for word in ("正派", "正气", "正直", "好人")):
                if any(word in voice_name for word in ("正派", "正气")):
                    score += 28
            if any(word in role_text for word in (
                "威严", "权威", "掌权", "掌门", "董事长", "总裁", "老板",
                "局长", "经理", "长官",
            )):
                if "威严" in voice_name or "权威" in voice_tone:
                    score += 28
            if any(word in role_text for word in ("大妈", "阿姨", "母亲", "妈妈")):
                if "大妈" in voice_name:
                    score += 22
            if any(word in role_text for word in ("慵懒", "懒散", "散漫")):
                if "慵懒" in voice_name:
                    score += 22
            if any(word in role_text for word in ("小孩", "儿童", "孩子", "童")):
                if any(word in voice_name for word in ("童", "小孩", "小学", "初")):
                    score += 24
            try:
                pitch = float(voice.get("median_f0_hz"))
            except (TypeError, ValueError):
                pitch = 0.0
            if pitch and (
                (gender == "male" and 80 <= pitch <= 185)
                or (gender == "female" and 195 <= pitch <= 330)
            ):
                score += 5
            if voice.get("source_kind") == "builtin":
                score += 6
            if float(voice.get("duration") or 0) >= 2.5:
                score += 4
            if str(voice.get("id")) in used:
                score -= 200
            score += (digest ^ int(hashlib.sha256(str(voice.get("id")).encode()).hexdigest()[:4], 16)) % 7
            ranked.append((score, voice))
        ranked.sort(key=lambda pair: (-pair[0], str(pair[1].get("id"))))
        voice = ranked[0][1]
        speed = {"child": 1.06, "teen": 1.03, "adult": 1.0, "middle": 0.97, "elderly": 0.92}.get(age, 1.0)
        label = f"{voice.get('name')} · {tone}"
        return str(voice["id"]), label, speed
    if gender == "male":
        fallback = "voice_07"
    elif age in {"child", "teen"}:
        fallback = "voice_03"
    elif age in {"middle", "elderly"}:
        fallback = "voice_02"
    else:
        fallback = "voice_09"
    return fallback, BUILTIN_VOICES.get(fallback, "自然旁白声"), 1.0


def _voice_emotion(item: dict[str, Any]) -> tuple[list[float], float]:
    profile = item.get("voice_profile") if isinstance(item.get("voice_profile"), dict) else {}
    emotion = str(profile.get("emotion") or "平静")
    tone = str(profile.get("tone") or "自然")
    vector = list(EMOTION_VECTORS.get(emotion, EMOTION_VECTORS["平静"]))
    additions = {
        "俏皮": {0: 0.18, 6: 0.08},
        "爽朗": {0: 0.22},
        "温柔": {0: 0.12, 7: 0.20},
        "克制": {0: -0.10, 7: 0.20},
        "权威": {1: 0.10, 7: 0.25},
        "低沉": {5: 0.16, 7: 0.18},
        "有磁性": {7: 0.16},
        "舒缓": {7: 0.24},
    }
    for key, tone_name in enumerate(("高兴", "愤怒", "悲伤", "害怕", "厌恶", "忧郁", "惊讶", "平静")):
        if tone_name in tone:
            vector[key] = min(1.0, vector[key] + 0.15)
    for index, amount in additions.get(tone, {}).items():
        vector[index] = min(1.0, max(0.0, vector[index] + amount))
    expressive = any(value >= 0.2 for value in vector[:7])
    return [round(value, 4) for value in vector], 0.82 if expressive else 0.62


def _audio_request(project: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    vector, alpha = _voice_emotion(item)
    return {
        "text": _character_audio_text(item),
        "voice_id": str(item.get("voice_id") or "voice_09"),
        "voice_name": str(item.get("voice_name") or item.get("voice_id") or "voice_09"),
        "emo_mode": "vector",
        "emo_vector": vector,
        "emo_alpha": alpha,
        "speed": float(item.get("voice_speed") or 1.0),
        "beams": 3,
        "group": f"auto-assets:{project['id']}",
    }


def _store_audio_output(project: dict[str, Any], item: dict[str, Any], tts: dict[str, Any]) -> None:
    source = Path(str(tts.get("out") or ""))
    if not source.is_file():
        raise RuntimeError("角色音频已生成但文件不存在")
    directory = _file_dir(project["id"]) / "audio"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{item['id']}.wav"
    shutil.copyfile(source, target)
    item["audio_path"] = str(target)
    item["audio_revision"] = int(item.get("audio_revision") or 0) + 1
    item["audio_status"] = "ready"
    item["audio_error"] = ""


def _generate_audio_batch(
    project: dict[str, Any],
    items: list[dict[str, Any]],
    job_id: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> None:
    if not items:
        return
    jobs = tts_manager.submit([_audio_request(project, item) for item in items], 1)
    if not jobs:
        raise RuntimeError("角色音频任务没有创建")
    if len(jobs) != len(items):
        raise RuntimeError("角色音频任务数量不一致")
    pending = {
        str(job["id"]): (item, job)
        for item, job in zip(items, jobs, strict=True)
    }
    progress = {tts_id: 0.0 for tts_id in pending}
    deadline = time.monotonic() + max(900, 300 * len(pending))
    while pending and time.monotonic() < deadline:
        if job_manager.stopped(job_id):
            for tts_id in pending:
                tts_manager.cancel(tts_id)
            raise RuntimeError("任务已停止")
        current_detail = ""
        for tts_id, (item, _created) in list(pending.items()):
            try:
                tts = tts_manager.get_job(tts_id)
            except Exception as exc:  # noqa: BLE001 - keep other character audio jobs
                item["audio_status"] = "error"
                item["audio_error"] = str(exc)[:500]
                progress[tts_id] = 1.0
                pending.pop(tts_id, None)
                continue
            state = str(tts.get("status") or "")
            progress[tts_id] = max(0.0, min(1.0, float(tts.get("progress") or 0.0)))
            if state in {"done", "complete"}:
                try:
                    _store_audio_output(project, item, tts)
                except Exception as exc:  # noqa: BLE001
                    item["audio_status"] = "error"
                    item["audio_error"] = str(exc)[:500]
                progress[tts_id] = 1.0
                pending.pop(tts_id, None)
                continue
            if state in {"error", "cancelled"}:
                item["audio_status"] = "error"
                item["audio_error"] = str(tts.get("error") or "角色音频生成失败")[:500]
                progress[tts_id] = 1.0
                pending.pop(tts_id, None)
                continue
            detail = str(tts.get("message") or "等待本地配音")
            if not current_detail or progress[tts_id] >= max(progress[key] for key in pending):
                current_detail = f"{item['name']}：{detail}"
        if on_progress:
            total = len(items)
            completed = total - len(pending)
            overall = sum(progress.values()) / total
            message = f"正在生成角色音频（{completed}/{total} 已完成，本地配音一次处理一条）"
            if current_detail:
                message += f" · {current_detail}"
            on_progress(overall, message)
        time.sleep(2)
    if pending:
        for item, _created in pending.values():
            item["audio_status"] = "error"
            item["audio_error"] = "角色音频生成超时"
        raise RuntimeError("角色音频生成超时")


def _generate_audio(
    project: dict[str, Any],
    item: dict[str, Any],
    job_id: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> None:
    _generate_audio_batch(project, [item], job_id, on_progress)
    if item.get("audio_status") == "error":
        raise RuntimeError(str(item.get("audio_error") or "角色音频生成失败"))


def _run_generation(project_id: str, job_id: str, *, kind: str = "all", index: int = -1) -> None:
    project = _load(project_id)
    try:
        project["status"] = "running"
        project["job_id"] = job_id
        project["manager_id"] = job_id
        _progress(project, job_id, 2, "正在分析角色和场景")
        if kind == "character" and index >= 0:
            item = project["characters"][index]
            item["image_status"] = "running"
            _progress(project, job_id, 25, f"正在重生角色图：{item['name']}")
            _generate_image(project, item, "character", lambda: job_manager.stopped(job_id))
            _progress(project, job_id, 100, "角色图已重生")
            project["status"] = "ready"
            _save(project)
            return
        if kind == "scene" and index >= 0:
            item = project["scenes"][index]
            item["image_status"] = "running"
            _progress(project, job_id, 25, f"正在重生场景图：{item['name']}")
            _generate_image(project, item, "scene", lambda: job_manager.stopped(job_id))
            _progress(project, job_id, 100, "场景图已重生")
            project["status"] = "ready"
            _save(project)
            return
        if kind == "audio" and index >= 0:
            item = project["characters"][index]
            item["audio_status"] = "running"
            _progress(project, job_id, 25, f"正在重生角色音频：{item['name']}")
            _generate_audio(project, item, job_id)
            _progress(project, job_id, 100, "角色音频已重生")
            project["status"] = "ready"
            _save(project)
            return

        if isinstance(project.get("analysis"), dict):
            characters, scenes = _clean_analysis(
                project["analysis"],
                str(project.get("requested_assets") or ""),
                project.get("selected_names") if isinstance(project.get("selected_names"), list) else None,
                str(project.get("script") or ""),
            )
            style_guide = str(project["analysis"].get("style_guide") or "")
        else:
            characters, scenes, style_guide = _analyze(
                str(project["script"]), str(project.get("requested_assets") or ""),
            )
            selected_names = project.get("selected_names")
            if isinstance(selected_names, list) and selected_names:
                selected_set = set(str(name) for name in selected_names)
                characters = [item for item in characters if item["name"] in selected_set]
                scenes = [item for item in scenes if item["name"] in selected_set]
        if not characters and not scenes:
            raise RuntimeError("没有选中的角色或场景可生成")
        project["auto_style_guide"] = style_guide
        reference_paths: list[Path] = []
        style_media_ids = list(dict.fromkeys(
            str(project.get(key) or "")
            for key in ("style_media_id", "character_style_media_id", "scene_style_media_id")
            if str(project.get(key) or "")
        ))
        for media_id in style_media_ids:
            from .infinite_canvas import media, media_path
            if media(media_id).get("kind") == "image":
                reference_paths.append(media_path(media_id))
        user_style = str(project.get("style_description") or "").strip()
        project["resolved_style_guide"] = _style_reference_guide(reference_paths, user_style or style_guide)
        project["resolved_style_negative"] = _style_negative(project["resolved_style_guide"])
        _save(project)
        project["characters"] = []
        empty_image_characters = set(project.get("empty_image_characters") or [])
        empty_audio_characters = set(project.get("empty_audio_characters") or [])
        no_audio_characters = set(project.get("no_audio_characters") or [])
        empty_image_scenes = set(project.get("empty_image_scenes") or [])
        used_voice_ids: set[str] = set()
        for number, item in enumerate(characters, 1):
            voice, voice_name, voice_speed = _pick_voice(item, used_voice_ids)
            used_voice_ids.add(voice)
            empty_image = bool(project.get("empty_nodes")) or item["name"] in empty_image_characters
            no_audio = item["name"] in no_audio_characters
            empty_audio = not no_audio and (
                bool(project.get("empty_nodes")) or item["name"] in empty_audio_characters
            )
            project["characters"].append({
                "id": f"character_{number:02d}",
                "name": item["name"],
                "description": item["description"],
                "voice_id": voice,
                "voice_name": voice_name,
                "voice_profile": item.get("voice_profile") or {},
                "voice_speed": voice_speed,
                "sample_text": str(item.get("sample_text") or "")[:200],
                "manual": bool(item.get("manual")),
                "image_path": "",
                "audio_path": "",
                "empty_image": empty_image,
                "empty_audio": empty_audio,
                "no_audio": no_audio,
                "image_status": "placeholder" if empty_image else "pending",
                "audio_status": (
                    "off" if no_audio
                    else "placeholder" if empty_audio
                    else "pending" if project.get("generate_audio")
                    else "off"
                ),
                "image_revision": 0,
                "audio_revision": 0,
                "image_error": "",
                "audio_error": "",
            })
        project["scenes"] = [{
            "id": f"scene_{number:02d}",
            "name": item["name"],
            "description": item["description"],
            "manual": bool(item.get("manual")),
            "image_path": "",
            "empty_image": bool(project.get("empty_nodes")) or item["name"] in empty_image_scenes,
            "image_status": (
                "placeholder"
                if bool(project.get("empty_nodes")) or item["name"] in empty_image_scenes
                else "pending"
            ),
            "image_revision": 0,
            "image_error": "",
        } for number, item in enumerate(scenes, 1)]
        _save(project)
        if project.get("empty_nodes"):
            for item in project["characters"]:
                item["image_status"] = "placeholder"
                item["audio_status"] = "off" if item.get("no_audio") else "placeholder"
            for item in project["scenes"]:
                item["image_status"] = "placeholder"
            project["status"] = "ready"
            project["progress"] = 92
            project["message"] = "已拆分角色、场景和音色，未生成图片或音频"
            _save(project)
            return
        def step(percent: float, message: str) -> None:
            _progress(project, job_id, percent, message)

        image_tasks = [
            ("character", index, deepcopy(project), deepcopy(item))
            for index, item in enumerate(project["characters"])
            if item.get("image_status") == "pending"
        ] + [
            ("scene", index, deepcopy(project), deepcopy(item))
            for index, item in enumerate(project["scenes"])
            if item.get("image_status") == "pending"
        ]

        def generate_image_task(
            kind: str,
            index: int,
            snapshot: dict[str, Any],
            item: dict[str, Any],
        ) -> tuple[str, int, dict[str, Any]]:
            if job_manager.stopped(job_id):
                return kind, index, item
            item["image_status"] = "running"
            try:
                _generate_image(snapshot, item, kind, lambda: job_manager.stopped(job_id))
            except Exception as exc:  # noqa: BLE001 - keep other assets
                item["image_status"] = "error"
                item["image_error"] = str(exc)[:500]
            return kind, index, item

        image_done = 0
        image_total = len(image_tasks)
        image_stop_requested = False
        if image_tasks:
            step(
                8,
                "角色和场景已拆分，正在等待本地 MOSS 显卡"
                if project.get("image_model") == "local_moss"
                else "角色和场景已拆分，正在准备并发生图",
            )
            workers = 1 if project.get("image_model") == "local_moss" else min(4, len(image_tasks))
            with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="auto-assets-image") as pool:
                futures = [
                    pool.submit(generate_image_task, kind, index, snapshot, item)
                    for kind, index, snapshot, item in image_tasks
                ]
                for future in as_completed(futures):
                    kind, index, item = future.result()
                    target = project["characters"] if kind == "character" else project["scenes"]
                    target[index] = item
                    image_done += 1
                    label = "角色图" if kind == "character" else "场景图"
                    step(
                        8 + 62 * image_done / max(1, image_total),
                        f"已生成{label}：{item['name']}（{image_done}/{image_total}）",
                    )
                    _save(project)
                    if job_manager.stopped(job_id):
                        for pending in futures:
                            pending.cancel()
                        image_stop_requested = True
                        break
            if project.get("image_model") == "local_moss":
                step(69, "本地 MOSS 图片批次完成，正在释放模型显存")
                moss_local.free_models()
            if image_stop_requested:
                raise RuntimeError("任务已停止")
        audio_targets = [
            item for item in project["characters"]
            if item.get("audio_status") == "pending"
        ]
        if project.get("generate_audio") and audio_targets:
            audio_total = len(audio_targets)
            for item in audio_targets:
                item["audio_status"] = "running"
            step(70, f"正在批量提交 {audio_total} 个角色音色（本地配音一次处理一条）")

            def report_audio(local_progress: float, detail: str) -> None:
                step(70 + 22 * max(0.0, min(1.0, local_progress)), detail)

            try:
                _generate_audio_batch(project, audio_targets, job_id, report_audio)
            except Exception as exc:  # noqa: BLE001
                if job_manager.stopped(job_id):
                    raise
                for item in audio_targets:
                    if item.get("audio_status") != "ready":
                        item["audio_status"] = "error"
                        item["audio_error"] = str(exc)[:500]
            _save(project)
        errors = sum(
            item.get("image_status") == "error" or item.get("audio_status") == "error"
            for item in [*project["characters"], *project["scenes"]]
        )
        project["status"] = "partial" if errors else "ready"
        project["message"] = (
            f"已完成，{errors} 项失败，可单独重生" if errors
            else "全部资产已生成，可导入资产库"
        )
        _progress(project, job_id, 92, "资产生成完成，正在准备画布素材与分镜")
    except Exception as exc:
        project = _load(project_id)
        project["status"] = "cancelled" if job_manager.stopped(job_id) else "failed"
        project["message"] = str(exc)[:500]
        _save(project)
        raise


def _submit(project: dict[str, Any], *, kind: str = "all", index: int = -1) -> dict[str, Any]:
    job_token = uuid.uuid4().hex
    project["job_token"] = job_token
    project["status"] = "queued"
    project["progress"] = 0
    project["message"] = "排队中"
    _save(project)

    def work(job_id: str) -> None:
        _run_generation(project["id"], job_id, kind=kind, index=index)

    job = job_manager.submit(
        f"auto-assets:{project['id']}",
        "auto_assets",
        work,
        tag=job_token,
    )
    project = _load(project["id"])
    project["manager_id"] = job["id"]
    _save(project)
    job_manager.update(job["id"], name=f"自动资产 · {project['name']}")
    return project


@router.get("/projects")
def list_projects() -> list[dict[str, Any]]:
    _ensure()
    rows = []
    for path in PROJECTS.glob("*.json"):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(project, dict):
            rows.append(_public(project))
    return sorted(rows, key=lambda item: item.get("updated_at") or 0, reverse=True)


@router.post("/analyze")
def analyze_script(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    script = str(payload.get("script") or "").strip()
    if len(script) < 20:
        raise HTTPException(400, "请粘贴至少 20 个字的小说或剧本")
    if len(script) > MAX_SCRIPT:
        raise HTTPException(400, f"内容太长，请控制在 {MAX_SCRIPT} 字以内")
    if not ai_service.configured():
        raise HTTPException(400, "自动分析资产需要先在设置中配置 RunningHub API Key")
    characters, scenes, style_guide = _analyze(script, str(payload.get("requested_assets") or "").strip())
    return {
        "characters": [
            {**item, "id": f"character_{index:02d}"}
            for index, item in enumerate(characters, 1)
        ],
        "style_guide": style_guide,
        "scenes": [
            {**item, "id": f"scene_{index:02d}"}
            for index, item in enumerate(scenes, 1)
        ],
    }


@router.post("/projects")
def create_project(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    script = str(payload.get("script") or "").strip()
    if len(script) < 20:
        raise HTTPException(400, "请粘贴至少 20 个字的小说或剧本")
    if len(script) > MAX_SCRIPT:
        raise HTTPException(400, f"内容太长，请控制在 {MAX_SCRIPT} 字以内")
    if not ai_service.configured():
        raise HTTPException(400, "自动分析资产需要先在设置中配置 RunningHub API Key")
    project = _new_project(payload, script)
    _save(project)
    return _public(_submit(project))


@router.post("/projects/from-media")
def create_from_media(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Create an imported auto-asset project from selected canvas media."""
    raw_ids = payload.get("media_ids")
    if not isinstance(raw_ids, list) or not 1 <= len(raw_ids) <= 100:
        raise HTTPException(400, "请选择 1–100 个画布素材")
    ids = list(dict.fromkeys(str(value) for value in raw_ids if value))
    from .infinite_canvas import media, media_path, register
    project_id = uuid.uuid4().hex
    name = str(payload.get("name") or f"画布素材 {time.strftime('%Y-%m-%d %H:%M')}").strip()[:60]
    if not name:
        name = "画布素材"
    imported: list[str] = []
    for media_id in ids:
        item = media(media_id)
        if item.get("kind") not in {"image", "audio", "video"}:
            raise HTTPException(400, "只支持图片、音频和视频节点")
        path = media_path(media_id)
        created = register(
            path.read_bytes(),
            str(item.get("name") or path.stem),
            path.suffix.lower(),
            asset=True,
            auto_project_id=project_id,
            auto_project_name=name,
            category=item.get("category") if item.get("kind") == "image" else None,
        )
        imported.append(created["id"])
    project = {
        "id": project_id,
        "name": name,
        "created_at": time.time(),
        "updated_at": time.time(),
        "status": "imported",
        "progress": 100,
        "message": f"已从画布添加 {len(imported)} 个素材",
        "script": "",
        "requested_assets": "",
        "image_model": "",
        "generate_audio": False,
        "characters": [],
        "scenes": [],
        "imported": True,
        "import_media_ids": imported,
        "manual_media_ids": imported,
        "source": "canvas",
    }
    return _public(_save(project))


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") in ACTIVE and project.get("manager_id"):
        try:
            live = job_manager.get(str(project["manager_id"]))
            project["status"] = live.get("status") if live.get("status") in {
                "queued", "running",
            } else project.get("status")
            project["progress"] = live.get("progress", project.get("progress", 0))
            project["message"] = live.get("error") or live.get("message") or project.get("message")
        except KeyError:
            pass
    return _public(project)


@router.patch("/projects/{project_id}")
def rename_project(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = _load(project_id)
    name = str(payload.get("name") or "").strip()[:60]
    if not name:
        raise HTTPException(400, "项目名称不能为空")
    project["name"] = name
    return _public(_save(project))


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("manager_id"):
        try:
            job_manager.stop(str(project["manager_id"]))
        except KeyError:
            pass
    from .infinite_canvas import remove_auto_project_media
    remove_auto_project_media(project_id)
    shutil.rmtree(FILES / project_id, ignore_errors=True)
    _project_path(project_id).unlink(missing_ok=True)
    return {"ok": True}


@router.post("/projects/{project_id}/regenerate")
def regenerate(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") in ACTIVE:
        raise HTTPException(409, "这个自动资产项目正在生成")
    kind = str(payload.get("kind") or "")
    try:
        index = int(payload.get("index"))
    except (TypeError, ValueError):
        raise HTTPException(400, "重生编号无效") from None
    rows = project.get("characters" if kind in {"character", "audio"} else "scenes") or []
    if kind not in {"character", "scene", "audio"} or not 0 <= index < len(rows):
        raise HTTPException(400, "重生项目无效")
    if kind == "audio" and not project.get("generate_audio"):
        raise HTTPException(400, "这个项目创建时没有启用角色音频")
    return _public(_submit(project, kind=kind, index=index))


def _repair_imported_asset_names(project: dict[str, Any]) -> None:
    """Migrate old auto-asset library names without touching user renames."""
    from .infinite_canvas import media, update_media

    expected: dict[str, tuple[str, tuple[str, ...]]] = {}
    for item in project.get("characters") or []:
        if item.get("imported_audio_id"):
            expected[str(item["imported_audio_id"])] = (
                f"{item['name']}音色", (" · 音色", "音色", "MOSS生成"),
            )
        if item.get("imported_image_id"):
            expected[str(item["imported_image_id"])] = (
                str(item["name"]), (" · 角色三视图", "角色三视图", "MOSS生成"),
            )
    for item in project.get("scenes") or []:
        if item.get("imported_image_id"):
            expected[str(item["imported_image_id"])] = (
                str(item["name"]), (" · 场景", "场景", "MOSS生成"),
            )
    for media_id, (target, legacy_markers) in expected.items():
        try:
            current = str(media(media_id).get("name") or "")
        except HTTPException:
            continue
        if current != target and any(marker in current for marker in legacy_markers):
            try:
                update_media(media_id, {"name": target})
            except HTTPException:
                pass


@router.post("/projects/{project_id}/import")
def import_project(project_id: str) -> dict[str, Any]:
    project = _load(project_id)
    if project.get("status") in ACTIVE:
        raise HTTPException(409, "请等待自动资产生成完成")
    if project.get("imported"):
        _repair_imported_asset_names(project)
        return _public(project)
    from .infinite_canvas import register
    imported: list[str] = []
    character_media: dict[str, str] = {}
    audio_media: dict[str, str] = {}
    for item in project.get("characters") or []:
        audio_path = Path(str(item.get("audio_path") or ""))
        if audio_path.is_file():
            media = register(
                audio_path.read_bytes(),
                f"{item['name']}音色",
                ".wav",
                asset=True,
                auto_project_id=project_id,
                auto_project_name=project["name"],
            )
            audio_media[item["id"]] = media["id"]
            imported.append(media["id"])
        image_path = Path(str(item.get("image_path") or ""))
        if image_path.is_file():
            media = register(
                image_path.read_bytes(),
                str(item['name']),
                ".png",
                asset=True,
                auto_project_id=project_id,
                auto_project_name=project["name"],
                category="character",
            )
            character_media[item["id"]] = media["id"]
            imported.append(media["id"])
    for item in project.get("scenes") or []:
        image_path = Path(str(item.get("image_path") or ""))
        if image_path.is_file():
            media = register(
                image_path.read_bytes(),
                str(item['name']),
                ".png",
                asset=True,
                auto_project_id=project_id,
                auto_project_name=project["name"],
                category="scene",
            )
            item["imported_image_id"] = media["id"]
            imported.append(media["id"])
    from .infinite_canvas import update_media
    for item in project.get("characters") or []:
        image_id = character_media.get(item["id"])
        audio_id = audio_media.get(item["id"])
        if image_id:
            item["imported_image_id"] = image_id
        if audio_id:
            item["imported_audio_id"] = audio_id
        if image_id and audio_id:
            update_media(image_id, {"audio_id": audio_id})
    project["imported"] = True
    project["status"] = "imported"
    project["import_media_ids"] = imported
    placeholder_count = sum(
        int(item.get("image_status") == "placeholder")
        + int(item.get("audio_status") == "placeholder")
        for item in project.get("characters") or []
    ) + sum(
        int(item.get("image_status") == "placeholder")
        for item in project.get("scenes") or []
    )
    if placeholder_count:
        project["message"] = (
            f"已创建 {len(imported) + placeholder_count} 个资产节点"
            f"（{len(imported)} 个生成，{placeholder_count} 个空节点）"
        )
    else:
        project["message"] = f"已导入 {len(imported)} 个资产"
    return _public(_save(project))


@router.post("/projects/{project_id}/stop")
def stop_project(project_id: str) -> dict[str, Any]:
    project = _load(project_id)
    manager_id = str(project.get("manager_id") or project.get("job_id") or "")
    if manager_id:
        try:
            job_manager.stop(manager_id)
        except KeyError:
            pass
    if project.get("status") in ACTIVE:
        project["status"] = "cancelled"
        project["message"] = "已停止；已生成的资产会保留"
    return _public(_save(project))


_CANVAS_SHOT_MARKER = re.compile(r"\[镜头\s*(\d+)\]")
_CANVAS_TIMED_BLOCK = re.compile(
    r"(?<!\S)[ \t]*【[^】\n]*?\d+(?:\.\d+)?\s*(?:—|–|-|~|～|至)\s*"
    r"\d+(?:\.\d+)?\s*秒[^】\n]*】"
)
_CANVAS_CUT_CUE = re.compile(
    r"(?:切镜至|切镜到|镜头切至|镜头切到|画面切至|画面切到|硬切|跳切)"
)
_CANVAS_SOUND_LINE = re.compile(r"(?m)^[ \t]*音效\s*[：:]\s*(.+?)[ \t]*$")
_CANVAS_DYNAMIC_CAMERA = re.compile(
    r"推近|推进|推镜|缓推|短推|急推|快推|前推|拉远|拉开|后拉|前拉|横移|平移|"
    r"摇镜|摇摄|俯仰|俯拍|仰拍|跟拍|跟镜|环绕|绕拍|晃动|抖动|甩镜|升降|"
    r"手持|变焦|拉焦|推拉|\b(?:push\s*in|pull\s*out|pan|truck|tilt|arc\s*shot|"
    r"tracking(?:\s*shot)?|shake|dolly|zoom)\b",
    re.I,
)
_CANVAS_STATIC_CAMERA = re.compile(
    r"固定机位|固定镜头|静态机位|锁定机位|静止机位|"
    r"\b(?:static\s*(?:shot|camera)|locked\s*camera|camera\s+stays\s+static)\b",
    re.I,
)
_CANVAS_CAMERA_FALLBACKS = (
    "短推",
    "快速跟拍",
    "横向平移",
    "快速拉远",
    "低位跟拍",
    "缓慢环绕",
    "俯仰摇镜",
    "镜头轻微晃动",
)
_CANVAS_CAMERA_FALLBACK_RE = re.compile("|".join(map(re.escape, _CANVAS_CAMERA_FALLBACKS)))
_CANVAS_SPEECH_CUE = re.compile(
    r"[“”\"]|<d\b|(?:说|问|喊|答|道|叫|念白|台词|低声|大声|怒吼|自语)[：:\s]",
    re.I,
)
_CANVAS_QUOTE_RE = re.compile(r"[“\"]([^”\"\n]{1,300})[”\"]")


def _canvas_required_shots(seconds: int) -> int:
    if seconds >= 14:
        return 5
    if seconds >= 11:
        return 4
    if seconds >= 8:
        return 3
    return 2


def _canvas_timed_blocks(script: str) -> list[dict[str, Any]]:
    marks = list(_CANVAS_TIMED_BLOCK.finditer(script))
    blocks: list[dict[str, Any]] = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(script)
        text = script[mark.start():end]
        marker_count = len(_CANVAS_SHOT_MARKER.findall(text))
        cut_count = len(_CANVAS_CUT_CUE.findall(text))
        starts_at_cut = bool(re.match(
            r"\s*(?:切镜至|切镜到|镜头切至|镜头切到|画面切至|画面切到|硬切|跳切)",
            script[mark.end():end],
        ))
        inferred_from_cuts = cut_count if starts_at_cut else cut_count + 1
        sounds = [value.strip() for value in _CANVAS_SOUND_LINE.findall(text) if value.strip()]
        blocks.append({
            "min_shots": max(1, marker_count, inferred_from_cuts),
            "sound_line": f"音效：{sounds[-1]}" if sounds else "",
        })
    return blocks


def _canvas_extract_sound_line(description: str) -> str:
    values = [value.strip() for value in _CANVAS_SOUND_LINE.findall(description) if value.strip()]
    return f"音效：{values[-1]}" if values else ""


def _canvas_shot_content(body: str) -> str:
    text = _CANVAS_SOUND_LINE.sub("", body)
    text = _CANVAS_CUT_CUE.sub("", text)
    text = _CANVAS_CAMERA_FALLBACK_RE.sub("", text)
    return re.sub(r"[\s\"'“”‘’《》〈〉，,。.!！？?；;：:、…—\-（）()\[\]]+", "", text)


def _canvas_shot_integrity_issues(description: str) -> list[str]:
    markers = list(_CANVAS_SHOT_MARKER.finditer(description))
    issues: list[str] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(description)
        body = description[marker.end():end]
        if not _canvas_shot_content(body):
            issues.append(f"第{marker.group(1)}镜只有切镜提示，没有可见动作或画面内容")
    return issues


def _canvas_drop_empty_shots(description: str) -> str:
    sound_line = _canvas_extract_sound_line(description)
    text = _CANVAS_SOUND_LINE.sub("", description).rstrip()
    markers = list(_CANVAS_SHOT_MARKER.finditer(text))
    if not markers:
        return description
    prefix = text[:markers[0].start()].strip()
    blocks: list[str] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        body = text[marker.end():end].strip()
        if _canvas_shot_content(body):
            blocks.append(body)
    if not blocks:
        fallback = "[镜头1] 按原文剧情自然表演，主体动作与空间关系连贯，镜头平稳推进。"
        return f"{fallback}\n{sound_line}" if sound_line else fallback
    lines = [f"[镜头{index}] {body}" for index, body in enumerate(blocks, 1)]
    result = "\n".join(([prefix] if prefix else []) + lines)
    return f"{result}\n{sound_line}" if sound_line else result


def _canvas_camera_issues(description: str, source_mode: str) -> list[str]:
    # Script mode is author-controlled: missing camera language is valid when
    # the script itself did not request a cut or a camera move.
    if source_mode == "script":
        return []
    markers = list(_CANVAS_SHOT_MARKER.finditer(description))
    if len(markers) < 2:
        return []
    issues: list[str] = []
    static_shots: list[int] = []
    dynamic_shots: list[int] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(description)
        body = description[marker.end():end]
        if _CANVAS_DYNAMIC_CAMERA.search(body):
            dynamic_shots.append(index + 1)
        elif _CANVAS_STATIC_CAMERA.search(body):
            static_shots.append(index + 1)
        else:
            issues.append(f"第{index + 1}镜没有明确运镜")
    if source_mode == "novel":
        if len(static_shots) > 1:
            issues.append("小说模式同一段最多保留 1 个固定机位")
        if len(dynamic_shots) < len(markers) - 1:
            issues.append("小说模式除最多 1 个固定镜头外，其余镜头都必须有动态运镜")
    return issues


def _canvas_repair_camera_motion(description: str, source_mode: str) -> str:
    if source_mode == "script":
        return _canvas_drop_empty_shots(description)
    sound_line = _canvas_extract_sound_line(description)
    description = _CANVAS_SOUND_LINE.sub("", description).rstrip()
    description = _canvas_drop_empty_shots(description)
    markers = list(_CANVAS_SHOT_MARKER.finditer(description))
    if len(markers) < 2:
        return f"{description}\n{sound_line}".strip() if sound_line else description
    pieces: list[str] = []
    cursor = 0
    kept_static = False
    for index, marker in enumerate(markers):
        pieces.append(description[cursor:marker.end()])
        end = markers[index + 1].start() if index + 1 < len(markers) else len(description)
        body = description[marker.end():end]
        static_match = _CANVAS_STATIC_CAMERA.search(body)
        dynamic = bool(_CANVAS_DYNAMIC_CAMERA.search(body))
        fallback = _CANVAS_CAMERA_FALLBACKS[index % len(_CANVAS_CAMERA_FALLBACKS)]
        if source_mode == "novel" and static_match and kept_static:
            body = f"{body[:static_match.start()]}{fallback}{body[static_match.end():]}"
            dynamic = True
        elif static_match:
            kept_static = True
        if not dynamic:
            body = f"{body.rstrip('，,。；; ')}，镜头{fallback}。"
        pieces.append(body)
        cursor = end
    pieces.append(description[cursor:])
    repaired = "".join(pieces)
    return f"{repaired}\n{sound_line}".strip() if sound_line else repaired


def _normalize_canvas_shots(
    description: str,
    seconds: int,
    *,
    minimum_shots: int = 0,
    target_shots: int | None = None,
    sound_line: str = "",
    source_mode: str = "novel",
) -> str:
    required = (
        max(1, int(target_shots))
        if target_shots is not None
        else max(_canvas_required_shots(seconds), int(minimum_shots or 0))
    )
    preferred_sound = sound_line.strip() or _canvas_extract_sound_line(description)
    text = _CANVAS_SOUND_LINE.sub("", description).strip()
    text = _canvas_drop_empty_shots(text)
    markers = _CANVAS_SHOT_MARKER.findall(text)
    sequential = (
        bool(markers)
        and [int(value) for value in markers] == list(range(1, len(markers) + 1))
    )
    if len(markers) == required and sequential:
        body = text
    else:
        text = _CANVAS_SHOT_MARKER.sub("", text).strip()
        if not text:
            text = "按原文剧情自然表演，镜头稳定，动作连贯。"
        parts = [
            part.strip(" \t\r\n，,；;")
            for part in re.split(r"(?<=[。！？!?；;])|\n+", text)
            if part.strip(" \t\r\n，,；;") and _canvas_shot_content(part)
        ]
        target = required
        while len(parts) < target:
            split_at = -1
            split_part = ""
            for index, part in enumerate(parts):
                commas = [match.start() for match in re.finditer(r"[，,]", part)]
                if commas and len(part) > len(split_part):
                    split_at = index
                    split_part = part
            if split_at < 0:
                longest = max(range(len(parts)), key=lambda index: len(parts[index]))
                part = parts[longest]
                if len(part) < 12:
                    break
                middle = len(part) // 2
                cut = min(range(4, len(part) - 4), key=lambda value: abs(value - middle))
                parts[longest:longest + 1] = [
                    value for value in (part[:cut].strip(), part[cut:].strip())
                    if value and _canvas_shot_content(value)
                ]
                continue
            part = parts[split_at]
            commas = [match.start() for match in re.finditer(r"[，,]", part)]
            middle = len(part) // 2
            cut = min(commas, key=lambda value: abs(value - middle))
            parts[split_at:split_at + 1] = [
                value for value in (part[:cut].strip(), part[cut + 1:].strip())
                if value and _canvas_shot_content(value)
            ]
        if len(parts) > target:
            base, extra = divmod(len(parts), target)
            grouped: list[str] = []
            cursor = 0
            for index in range(target):
                count = base + (1 if index < extra else 0)
                grouped.append("".join(parts[cursor:cursor + count]))
                cursor += count
            parts = grouped

        lines = []
        for index, part in enumerate(parts, 1):
            body = _CANVAS_SHOT_MARKER.sub("", part).strip()
            if index > 1 and not re.match(r"^(?:切镜|硬切|跳切)", body):
                body = "切镜至" + body
            lines.append(f"[镜头{index}] {body}")
        body = "\n".join(lines)

    sound = preferred_sound or (
        "音效：按本段画面动作与环境生成同步环境声、动作声和必要冲击声；"
        "不添加对白或背景音乐。"
    )
    body = body[:2600]
    body = _canvas_repair_camera_motion(body, source_mode)
    return f"{body}\n{sound}"


def _canvas_speaking_names(
    description: str,
    present: list[str],
    declared: list[str],
) -> list[str]:
    """Only connect voice references for characters explicitly shown speaking."""
    if not present or not _CANVAS_SPEECH_CUE.search(description):
        return []
    valid_declared = [name for name in present if name in declared]
    detected: list[str] = []
    for name in present:
        escaped = re.escape(name)
        speaks = re.search(
            rf"{escaped}[^。！？\n]{{0,24}}"
            r"(?:说|问|喊|答|道|叫|念白|低声|大声|怒吼|自语)"
            r"[^。！？\n]{0,12}[：:\s“”\"]",
            description,
        ) or re.search(
            rf"{escaped}[^。！？\n]{{0,16}}[：:]\s*[“\"]",
            description,
        )
        if speaks:
            detected.append(name)
    if detected:
        return detected
    # A single declared speaker may be valid when the description uses a
    # pronoun ("he says") after naming the character earlier. Multiple declared
    # speakers without any name-adjacent speech cue are treated as model noise
    # and get no voice references.
    return valid_declared if len(valid_declared) == 1 else []


def _canvas_dialogue_candidates(
    script: str,
    known_characters: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Inventory quoted and explicit colon-style dialogue without inventing text."""
    known = {str(name) for name in known_characters or set() if str(name).strip()}
    entries: list[tuple[int, dict[str, Any]]] = []
    for match in _CANVAS_QUOTE_RE.finditer(script):
        line = match.group(1).strip()
        if not line:
            continue
        context = script[max(0, match.start() - 90):match.start()].strip()
        clause = re.split(r"[。！？\n]", context)[-1].strip()
        environment = bool(re.search(
            r"广播|短信|告示|屏幕|字幕|手机|提示|通知",
            clause,
        ))
        character_cue = bool(
            re.search(
                r"(?:说|问|喊|答|道|告诉|回答|只说|念|叫|低声|大声|怒吼)"
                r"[^。！？\n]{0,12}[：:]\s*$",
                clause,
            )
            or (re.search(r"[：:]\s*$", clause) and not environment)
        )
        entries.append((match.start(), {
            "line": line,
            "context": context[-90:],
            "speaker_label": "",
            "speaker_required": character_cue and not environment,
        }))

    parenthetical = re.compile(
        r"^(?P<label>[^\n：:]{1,40}?)\s*[（(][^）)\n]{0,100}[）)]\s*[：:]\s*(?P<line>[^\n]+)$"
    )
    verbal = re.compile(
        r"^(?P<label>[^\n：:]{1,32}?)(?:轻声|低声|大声|冷冷地|急促|低沉|冰冷|机械)?"
        r"(?:说|问|喊|答|道|告诉|回答|只说|念|叫)[^\n：:]{0,12}[：:]\s*(?P<line>[^\n]+)$"
    )
    blocked_labels = (
        "景别", "运镜", "画面", "音效", "告示", "提示", "屏幕", "字幕", "手机",
        "通知", "场景", "节点", "镜头", "时间", "时长", "比例", "分辨率", "画风",
    )
    for line_match in re.finditer(r"(?m)^[^\n]+$", script):
        raw_line = line_match.group(0).strip()
        if not raw_line or any(mark in raw_line for mark in ('“', '”', '"')):
            continue
        match = parenthetical.match(raw_line) or verbal.match(raw_line)
        label = ""
        line = ""
        if match:
            label = re.sub(r"[（(].*?[）)]", "", match.group("label")).strip()
            line = match.group("line").strip()
        else:
            first_colon = re.search(r"[：:]", raw_line)
            if not first_colon:
                continue
            label = raw_line[:first_colon.start()].strip()
            line = raw_line[first_colon.end():].strip()
            if label not in known:
                continue
        if not line or label.startswith(blocked_labels):
            continue
        environment = bool(re.search(r"广播|短信|告示|屏幕|字幕|手机|提示|通知", label))
        speakerish = bool(
            label in known
            or match is not None
            or re.search(r"(?:声音|女声|男声|旁白)$", label)
        )
        if not speakerish and not environment:
            continue
        line = line.strip().strip('“”"').strip()
        context = script[max(0, line_match.start() - 90):line_match.start()].strip()
        entries.append((line_match.start(), {
            "line": line,
            "context": context[-90:],
            "speaker_label": label,
            "speaker_required": speakerish and not environment,
        }))

    candidates: list[dict[str, Any]] = []
    for index, (_, item) in enumerate(sorted(entries, key=lambda pair: pair[0]), 1):
        candidates.append({"id": f"D{index}", **item})
    return candidates


def _canvas_infer_speaker(
    description: str,
    line: str,
    source: dict[str, Any],
    model_speaker: str,
    row_speakers: list[str],
    known_characters: set[str],
) -> str:
    source_speaker = str(source.get("speaker_label") or "").strip()
    if source_speaker in known_characters:
        return source_speaker
    if model_speaker in known_characters:
        return model_speaker
    position = description.find(line)
    before = description[:position] if position >= 0 else description
    nearest = [
        (before.rfind(name), name)
        for name in known_characters
        if before.rfind(name) >= 0
    ]
    if nearest:
        return max(nearest, key=lambda item: item[0])[1]
    valid_row_speakers = [name for name in dict.fromkeys(row_speakers) if name in known_characters]
    if len(valid_row_speakers) == 1:
        return valid_row_speakers[0]
    context_hits = [name for name in known_characters if name in str(source.get("context") or "")]
    return context_hits[0] if len(context_hits) == 1 else ""


def _canvas_strip_duplicate_dialogue(description: str, line: str) -> str:
    text = description
    removed = False
    for quoted in (f"“{line}”", f'"{line}"'):
        if quoted in text:
            text = text.replace(quoted, "")
            removed = True
            break
    if not removed and line in text:
        text = text.replace(line, "")
    text = re.sub(r"[：:]\s*(?=[，。！？；;]|$)", "", text)
    text = re.sub(r"[，,]\s*[，,]+", "，", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _canvas_rebuild_dialogues(
    rows: list[dict[str, Any]],
    dialogue_candidates: list[dict[str, Any]],
    known_characters: set[str],
    *,
    allow_partial: bool = False,
) -> list[tuple[int, str]]:
    """Rebuild dialogue IDs from the exact quote lines already present in each segment."""
    by_id = {item["id"]: item for item in dialogue_candidates}
    speaker_hints: dict[str, str] = {}
    for row in rows:
        for item in row.get("dialogue") or []:
            if not isinstance(item, dict):
                continue
            quote_id = str(item.get("quote_id") or "")
            speaker = str(item.get("speaker") or "").strip()
            if quote_id in by_id and speaker and quote_id not in speaker_hints:
                speaker_hints[quote_id] = speaker
    assigned: dict[int, list[dict[str, str]]] = {}
    used_locations: dict[str, set[int]] = {}
    problems: list[tuple[int, str]] = []
    last_row_index = 0
    for source in dialogue_candidates:
        quote_id = str(source["id"])
        line = str(source["line"])
        locations = [
            index for index, row in enumerate(rows)
            if line in str(row.get("description") or "")
        ]
        if not locations:
            problems.append((
                min(last_row_index, len(rows) - 1),
                f"{quote_id} 原句未出现",
            ))
            continue
        used = used_locations.setdefault(line, set())
        unused = [index for index in locations if index not in used]
        marked = [
            index for index in unused
            if any(
                isinstance(item, dict) and str(item.get("quote_id") or "") == quote_id
                for item in rows[index].get("dialogue") or []
            )
        ]
        forward = [index for index in unused if index >= last_row_index]
        row_index = min(marked if len(marked) == 1 else forward or unused or locations)
        used.add(row_index)
        last_row_index = max(last_row_index, row_index)
        row = rows[row_index]
        if source.get("speaker_required"):
            speaker = _canvas_infer_speaker(
                str(row.get("description") or ""),
                line,
                source,
                speaker_hints.get(quote_id, ""),
                [str(name) for name in row.get("speaking_characters") or []],
                known_characters,
            )
            if speaker not in known_characters:
                nearby = str(source.get("context") or "")[-60:]
                if any(name in nearby for name in known_characters):
                    problems.append((row_index, f"{quote_id} 缺少准确说话人"))
                    continue
                # Keep dialogue from a speaker outside the selected asset cast,
                # but never invent a voice link for that speaker.
                speaker = ""
        else:
            speaker = "N/A"
        assigned.setdefault(row_index, []).append({"quote_id": quote_id, "speaker": speaker})
    if problems and not allow_partial:
        raise ValueError("；".join(dict.fromkeys(message for _, message in problems)))
    for line, keep in used_locations.items():
        for index, row in enumerate(rows):
            if index not in keep:
                row["description"] = _canvas_strip_duplicate_dialogue(
                    str(row.get("description") or ""), line,
                )
    for index, row in enumerate(rows):
        row["dialogue"] = assigned.get(index, [])
    return list(dict.fromkeys(problems))


@router.post("/projects/{project_id}/canvas-plan")
def canvas_plan(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Allocate only the characters/scenes/voices used by each video segment."""
    project = _load(project_id)
    if project.get("status") in ACTIVE:
        raise HTTPException(409, "请等待资产制作完成")
    try:
        segments = int(payload.get("segments") or 1)
        seconds = int(payload.get("duration") or 8)
    except (TypeError, ValueError):
        raise HTTPException(400, "段数或每段秒数无效") from None
    segments = max(1, min(20, segments))
    seconds = max(4, min(30, seconds))
    script = str(project.get("script") or "")
    source_mode = str(payload.get("source_mode") or "novel")
    if source_mode not in {"novel", "script"}:
        raise HTTPException(400, "内容类型无效")
    characters = [item for item in project.get("characters") or [] if item.get("name")]
    scenes = [item for item in project.get("scenes") or [] if item.get("name")]
    if not characters and not scenes:
        raise HTTPException(400, "项目里没有可用角色或场景")
    if not ai_service.configured():
        raise HTTPException(400, "剧情分镜规划需要先在设置中配置 RunningHub API Key")
    required_shots = _canvas_required_shots(seconds) if source_mode == "novel" else 1
    source_blocks = _canvas_timed_blocks(script)
    timed_blocks_match = len(source_blocks) == segments
    source_story_shots = max(
        len(_CANVAS_SHOT_MARKER.findall(script)),
        len(_CANVAS_CUT_CUE.findall(script)) + 1,
    )
    segment_min_shots = [
        max(required_shots, int((source_blocks[index] if timed_blocks_match else {}).get("min_shots") or 0))
        for index in range(segments)
    ]
    segment_exact_shots = [
        int(source_blocks[index]["min_shots"]) if timed_blocks_match and source_mode == "script" else 0
        for index in range(segments)
    ]
    prompts = _prompts()
    if source_mode == "novel":
        mode_rule = prompts["storyboard_novel_rule"]
    else:
        mode_rule = prompts["storyboard_script_rule"]
    sound_rule = prompts["storyboard_sound_rule"]
    system = (
        prompts["storyboard_base"]
        .replace("{{MODE_RULE}}", mode_rule)
        .replace("{{SOUND_RULE}}", sound_rule)
        + "\n分别判断出镜角色和发声角色。原文明确写了具名角色的画外音或带台词的内心独白时，"
        "按原句标记说话人，即使角色没有出镜。环境广播和无具名的声音不绑定角色音色。"
        "\n每个 [镜头N] 必须完整写出可见主体、动作、空间变化或镜头落点；"
        "禁止只写“切镜至”后接引号、标点或直接留空，也不得把对白截成半句。"
    )
    character_text = "\n".join(
        f"- {item['name']}：{str(item.get('description') or '')[:240]}"
        + ("（用户手动补充）" if item.get("manual") else "")
        for item in characters
    )
    scene_text = "\n".join(
        f"- {item['name']}：{str(item.get('description') or '')[:240]}"
        + ("（用户手动补充）" if item.get("manual") else "")
        for item in scenes
    )
    manual_rule = (
        prompts["storyboard_manual_rule"]
        if any(item.get("manual") for item in characters + scenes)
        else ""
    )
    known_characters = {str(item["name"]) for item in characters}
    dialogue_candidates = _canvas_dialogue_candidates(script, known_characters)
    dialogue_text = "\n".join(
        f"- {item['id']} | speaker_required={str(item['speaker_required']).lower()} | "
        f"上下文：{item['context']} | 原文：{item['line']}"
        for item in dialogue_candidates
    ) or "无"
    block_rules = [
        f"第{index + 1}段：至少{segment_min_shots[index]}镜"
        + (f"，原文音效：{source_blocks[index]['sound_line']}" if timed_blocks_match and source_blocks[index]["sound_line"] else "")
        for index in range(segments)
    ]
    user = (
        f"总段数：{segments}\n每段秒数：{seconds}\n"
        f"内容类型：{'小说' if source_mode == 'novel' else '剧本'}\n"
        f"{manual_rule}"
        f"【可用角色】\n{character_text or '无'}\n【可用场景】\n{scene_text or '无'}\n"
        f"【原文明确对白清单】\n{dialogue_text}\n"
        f"【分段镜头硬约束】\n" + "\n".join(block_rules) + "\n"
        f"【原文】\n{script}"
    )
    dialogue_by_id = {item["id"]: item for item in dialogue_candidates}
    data: dict[str, Any] | None = None
    partial_candidate: dict[str, Any] | None = None
    last_error: Exception | None = None
    for attempt in range(3):
        request_system = system
        if attempt:
            request_system += " " + prompts["storyboard_retry_rule"]
            if last_error:
                request_system += " " + prompts["storyboard_retry_error_rule"].replace(
                    "{{ERROR}}", str(last_error),
                )
        try:
            text = ai_service.chat(request_system, user, 0.15, max_tokens=16000, no_thinking=True)
            candidate = _extract_json(text)
            rows = candidate.get("segments") if isinstance(candidate, dict) else None
            if not isinstance(rows, list) or len(rows) != segments:
                raise ValueError("剧情分镜规划没有返回完整段数")
            typed_rows = [row for row in rows if isinstance(row, dict)]
            if len(typed_rows) != len(rows):
                raise ValueError("剧情分段格式无效")
            partial_candidate = deepcopy(candidate)
            _canvas_rebuild_dialogues(typed_rows, dialogue_candidates, known_characters)
            integrity_issues = []
            for index, row in enumerate(typed_rows, 1):
                for issue in _canvas_shot_integrity_issues(str(row.get("description") or "")):
                    integrity_issues.append(f"第{index}段{issue}")
            if integrity_issues:
                raise ValueError("；".join(integrity_issues))
            counts = [
                len(_CANVAS_SHOT_MARKER.findall(str(row.get("description") or "")))
                for row in typed_rows
            ]
            expected_counts = [
                segment_exact_shots[index]
                if segment_exact_shots[index]
                else segment_min_shots[index]
                for index in range(segments)
            ]
            count_issues = []
            for index, (actual, expected) in enumerate(zip(counts, expected_counts), 1):
                if source_mode == "script" and segment_exact_shots[index - 1]:
                    if actual != expected:
                        count_issues.append(f"第{index}段应保持{expected}镜，实际{actual}镜")
                elif actual < expected:
                    count_issues.append(f"第{index}段至少{expected}镜，实际{actual}镜")
            if len(counts) != segments or count_issues:
                raise ValueError("；".join(count_issues) or "剧情分镜没有返回完整镜头")
            if (
                source_mode == "script"
                and not timed_blocks_match
                and sum(counts) < source_story_shots
            ):
                raise ValueError(
                    f"剧本模式原文至少包含{source_story_shots}个镜头，"
                    f"当前只生成了{sum(counts)}个"
                )
            for row in typed_rows:
                row["description"] = _canvas_repair_camera_motion(
                    str(row.get("description") or ""), source_mode,
                )
            camera_issues = []
            for index, row in enumerate(typed_rows, 1):
                for issue in _canvas_camera_issues(str(row.get("description") or ""), source_mode):
                    camera_issues.append(f"第{index}段{issue}")
            if camera_issues:
                raise ValueError("；".join(camera_issues))
            data = candidate
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    used_partial = False
    if data is None:
        if partial_candidate is None:
            raise HTTPException(502, f"剧情分镜规划失败：{last_error or '没有返回有效分段'}") from None
        data = partial_candidate
        used_partial = True
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or len(raw_segments) != segments:
        raise HTTPException(502, "剧情分镜规划没有返回完整段数，请重试")
    partial_row_errors: dict[int, list[str]] = {}
    if used_partial:
        typed_rows = [row for row in raw_segments if isinstance(row, dict)]
        for row_index, message in _canvas_rebuild_dialogues(
            typed_rows, dialogue_candidates, known_characters, allow_partial=True,
        ):
            partial_row_errors.setdefault(row_index, []).append(message)
    valid_characters = {str(item["name"]) for item in characters}
    valid_scenes = {str(item["name"]) for item in scenes}
    result = []
    for index, item in enumerate(raw_segments, 1):
        if not isinstance(item, dict):
            continue
        present = [str(name) for name in item.get("present_characters") or [] if str(name) in valid_characters]
        used_scenes = [str(name) for name in item.get("scenes") or [] if str(name) in valid_scenes]
        description = str(item.get("description") or "").strip()[:2400]
        if not description:
            description = "按原文剧情自然表演，镜头稳定，动作连贯。"
        source_block = source_blocks[index - 1] if timed_blocks_match else {}
        description = _normalize_canvas_shots(
            description,
            seconds,
            minimum_shots=segment_min_shots[index - 1],
            target_shots=segment_exact_shots[index - 1] or None,
            sound_line=str(source_block.get("sound_line") or ""),
            source_mode=source_mode,
        )
        row_errors = list(partial_row_errors.get(index - 1, []))
        marker_count = len(_CANVAS_SHOT_MARKER.findall(description))
        target_count = segment_exact_shots[index - 1] or segment_min_shots[index - 1]
        if (
            source_mode == "script"
            and segment_exact_shots[index - 1]
            and marker_count != target_count
        ):
            row_errors.append(f"应保持{target_count}镜，实际{marker_count}镜")
        elif marker_count < target_count:
            row_errors.append(f"至少需要{target_count}镜，实际{marker_count}镜")
        row_errors.extend(_canvas_camera_issues(description, source_mode))
        row_errors.extend(_canvas_shot_integrity_issues(description))
        row_errors = list(dict.fromkeys(row_errors))
        dialogue_rows = [
            dialogue for dialogue in item.get("dialogue") or []
            if isinstance(dialogue, dict)
        ]
        speaking = []
        for dialogue in dialogue_rows:
            source = dialogue_by_id.get(str(dialogue.get("quote_id") or ""))
            speaker = str(dialogue.get("speaker") or "")
            if source and source["speaker_required"] and speaker in valid_characters:
                speaking.append(speaker)
        result.append({
            "index": index,
            "duration": seconds,
            "present_characters": list(dict.fromkeys(present)),
            "speaking_characters": list(dict.fromkeys(speaking)),
            "scenes": list(dict.fromkeys(used_scenes)),
            "dialogue": dialogue_rows,
            "description": description,
            "valid": not row_errors,
            "validation_errors": row_errors,
        })
    if len(result) != segments:
        raise HTTPException(502, "剧情分镜规划数据不完整，请重试")
    warnings = [
        f"第{item['index']}段：{'；'.join(item['validation_errors'])}"
        for item in result if item["validation_errors"]
    ]
    return {"segments": result, "partial": bool(warnings), "warnings": warnings}


@router.get("/projects/{project_id}/file/{kind}/{item_id}")
def project_file(project_id: str, kind: str, item_id: str) -> FileResponse:
    project = _load(project_id)
    if kind in {"character", "audio"}:
        item = next((row for row in project.get("characters") or [] if row.get("id") == item_id), None)
        path = Path(str((item or {}).get("audio_path" if kind == "audio" else "image_path") or ""))
    elif kind == "scene":
        item = next((row for row in project.get("scenes") or [] if row.get("id") == item_id), None)
        path = Path(str((item or {}).get("image_path") or ""))
    else:
        raise HTTPException(404, "资产不存在")
    if not path.is_file():
        raise HTTPException(404, "资产文件还没生成")
    return FileResponse(path, headers={"Cache-Control": "no-store"})
