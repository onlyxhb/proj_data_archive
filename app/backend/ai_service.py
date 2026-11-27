from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import json5
from PIL import Image, ImageDraw, ImageOps

from .audio import plan_local, split_sentences, _split_atoms
from .config import H3_RULES_PATH, STORYBOARD_RULES_PATH, read_resource_text, settings_store
from .rh_api import active_key, llm_base_url, llm_model
from .rh_image import reference_limit, rh_image_client
from .runtime_limits import (
    RETRYABLE_HTTP_STATUS,
    RETRYABLE_RUNNINGHUB_CODES,
    RetryableRemoteError,
    current_image_mode,
    llm_gate,
    narrative_group_gate,
    retry_after_seconds,
    runninghub_error_code,
)
from .shot_identity import (
    assign_shot_types,
    group_subject_refs,
    narrative_environment_only,
    narrative_pov_mode,
    project_subject_names,
    shot_period_shift,
    shot_subject_names,
    should_bind_subject_reference,
    shot_type_of,
    storyboard_reference_order,
    visible_subject_entries,
    video_subject_refs,
    video_environment_only,
    visual_subject_result,
)
from .text import (
    looks_mojibake,
    repair_mojibake,
    sanitize_screen_text,
    screen_text_language_rule,
    text_script_language,
)

NO_SAMPLING_CONTROLS: set[str] = set()


def _endpoint(base: str, route: str) -> str:
    return f"{base.rstrip('/')}/{route.lstrip('/')}"


def _escape_unescaped_json_quotes(value: str) -> str:
    """Escape prose quotes emitted inside JSON strings without a backslash."""
    result: list[str] = []
    in_string = False
    escaped = False
    for index, char in enumerate(value):
        if in_string and escaped:
            result.append(char)
            escaped = False
            continue
        if in_string and char == "\\":
            result.append(char)
            escaped = True
            continue
        if char != '"':
            result.append(char)
            continue
        if not in_string:
            in_string = True
            result.append(char)
            continue

        cursor = index + 1
        while cursor < len(value) and value[cursor] in " \t\r\n":
            cursor += 1
        marker = value[cursor] if cursor < len(value) else ""
        closes_string = cursor >= len(value) or marker in "}]"
        if marker == ",":
            cursor += 1
            while cursor < len(value) and value[cursor] in " \t\r\n":
                cursor += 1
            closes_string = cursor >= len(value) or value[cursor] in '"[{'
            if not closes_string:
                closes_string = bool(re.match(
                    r"[A-Za-z_$][\w$.-]*\s*:",
                    value[cursor:],
                ))
        elif marker == ":":
            cursor += 1
            while cursor < len(value) and value[cursor] in " \t\r\n":
                cursor += 1
            closes_string = cursor < len(value) and value[cursor] in '"[{-0123456789tfn'

        if closes_string:
            in_string = False
            result.append(char)
        else:
            result.append('\\"')
    return "".join(result)


def _extract_json(text: str) -> Any:
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.I)
    clean = re.sub(r"\s*```$", "", clean)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        start_candidates = [value for value in (clean.find("{"), clean.find("[")) if value >= 0]
        if not start_candidates:
            raise
        start = min(start_candidates)
        end = max(clean.rfind("}"), clean.rfind("]"))
        candidate = clean[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # GLM/Qwen occasionally emits JavaScript-style objects with single
            # quotes, unquoted keys, comments, or trailing commas. json5 repairs
            # those cases without executing model output.
            try:
                return json5.loads(candidate)
            except ValueError:
                # Some models put unescaped English double quotes inside a
                # Chinese prose value, e.g. 广播响起："本次列车增加一站。"。
                # Standard JSON and json5 both reject that, although the value
                # is otherwise unambiguous. Repair only quote delimiters; never
                # evaluate or execute model text.
                repaired = _escape_unescaped_json_quotes(candidate)
                if repaired == candidate:
                    raise
                return json5.loads(repaired)


def _data_uri(path: Path) -> str:
    from .ref_images import needs_shrink, target_size

    suffix = path.suffix.lower()
    media_type = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(suffix, "image/jpeg")
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as source:
        shrink = needs_shrink(*source.size)
        if shrink or len(data) > 1024 * 1024:
            # Keep the same reference dimensions as H3. JPEG is only the LLM
            # transport copy; never modify the source or video reference file.
            image = source.convert("RGB")
            if shrink:
                image = image.resize(target_size(*source.size), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            image.save(output, "JPEG", quality=92, optimize=True)
            data, media_type = output.getvalue(), "image/jpeg"
    return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"


_H3_FIELDS = (
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)


def _clean_model_text(value: str) -> str:
    text = repair_mojibake(str(value or "").strip())
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _strip_chinese_outside_markers(value: str) -> str:
    """Remove CN chars outside <d>…</d> and double quotes so the six-section
    prose is pure English. MiniMax H3 keeps original-language dialogue inside
    <d>[Language] …</d> and on-screen text in double quotes; everything else
    must be English. The e-commerce presenter route drives lips from <Audio 1>
    (no <d>), so stray Chinese narration copied into detailed_description is
    harmless prose noise that would otherwise trip the "no Chinese prose" gate.
    """
    text = str(value or "")

    def _masked(part: str) -> str:
        return re.sub(r"[\u4e00-\u9fff]+", "", part)

    # Protect <d>…</d> and <scenetrans>…</scenetrans> and double-quoted strings.
    keep: list[str] = []
    parts = re.split(r"(<d\b[^>]*>.*?</d\b>|<scenetrans\b[^>]*>.*?</scenetrans\b>|\"[^\"]*\")", text, flags=re.I | re.S)
    for index, part in enumerate(parts):
        keep.append(part if index % 2 == 1 else _masked(part))
    return "".join(keep)


_ZH_PROMPT_GLOSSARY: dict[str, str] = {
    # 风格 / 媒介
    "写实场景": "realistic scene", "半写实": "semi-realistic", "写实": "live-action",
    "插画": "illustration", "手绘": "hand-drawn", "二维": "2D", "平面": "flat",
    "卡通角色": "cartoon character", "卡通": "cartoon", "吉祥物": "mascot",
    "画风": "style", "风格": "style", "迪士尼": "Disney",
    # 音乐 / 场景
    "摇滚": "rock", "电吉他": "electric guitar", "音乐节": "music festival",
    "演唱会": "concert", "舞台": "stage", "麦克风": "microphone", "吉他": "guitar",
    "钢琴": "piano", "架子鼓": "drum kit", "灯光": "lighting", "夜景": "night scene",
    "城市": "city", "街头": "street", "录音棚": "studio",
    # 牙科等专业（数字人/口播）
    "牙本质": "dentin", "牙釉质": "enamel", "牙龈": "gum", "牙缝": "tooth gap",
    "口腔": "oral cavity", "牙齿": "teeth", "臼齿": "molar", "蛀牙": "cavity",
    # 景别 / 运镜
    "半身": "waist-up", "特写": "close-up", "近景": "near shot", "中景": "medium shot",
    "全景": "wide shot", "远景": "long shot", "俯拍": "high angle", "仰拍": "low angle",
    "推近": "push-in", "拉远": "pull-back", "环绕": "orbit", "横移": "lateral pan",
    "运镜": "camera movement", "景别": "shot size", "机位": "camera position",
    # 主体 / 动作
    "歌手": "singer", "角色": "character", "人物": "person", "主角": "protagonist",
    "舞伴": "dancer", "演员": "performer", "嘴巴": "mouth", "嘴唇": "lips",
    "闭口": "closed mouth", "闭嘴": "close mouth", "眼神": "gaze",
    "表情": "expression", "手势": "gesture", "点头": "nod", "微笑": "smile",
}
_ZH_GLOSSARY_ORDERED = sorted(_ZH_PROMPT_GLOSSARY.items(), key=lambda kv: -len(kv[0]))


def _englishize_zh(value: str) -> str:
    """Translate common Chinese prompt words to English and guarantee the
    six-section prose has no Chinese outside double quotes / <d> / <scenetrans>.

    The text/vision LLM sometimes copies Chinese style terms (卡通/吉祥物/写实/插画)
    or domain words (牙本质) into the English H3 fields, which fails the
    "English prose only" gate. This maps the recurring terms and strips any
    remaining stray Chinese so the result always passes validation.
    """
    text = str(value or "")
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    parts = re.split(
        r'(<d\b[^>]*>.*?</d\b>|<scenetrans\b[^>]*>.*?</scenetrans\b>|"[^"\n]*")',
        text, flags=re.I | re.S,
    )
    for index, part in enumerate(parts):
        if index % 2 == 1:
            continue  # protected: quotes / <d> / <scenetrans>
        for zh, en in _ZH_GLOSSARY_ORDERED:
            part = part.replace(zh, en)
        parts[index] = part
    out = "".join(parts)
    out = _strip_chinese_outside_markers(out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def _strip_all_chinese(value: str) -> str:
    """Remove every CJK character (including inside quotes / <d>) from H3 prose.

    The e-commerce product-only route has no dialogue and no on-screen text, so
    its official English prompt must be pure English. If the model copies the
    Chinese voiceover line into the prompt (even wrapped in quotes or <d>), it
    gets rendered as visible label text on the product, so strip it all.
    """
    text = str(value or "")
    # 删掉所有 CJK 字符以及常见中文标点
    text = re.sub(r"[\u3400-\u9fff\uf900-\ufaff，。、！？；：·—…（）《》「」‘’“”]+", " ", text)
    # 删除因此产生的空引号对（"" 或空 <d>…</d>）
    text = re.sub(r'"\s*"', "", text)
    text = re.sub(r"<d\b[^>]*>\s*</d\b>", "", text, flags=re.I | re.S)
    # 合并多余空格
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def _has_prose_chinese(value: str) -> bool:
    """True when Chinese appears outside quotes / <d> / <scenetrans>."""
    prose = str(value or "")
    prose = re.sub(r'"[^"\n]*"', "", prose)
    prose = re.sub(r"<d\b[^>]*>.*?</d\b>", "", prose, flags=re.I | re.S)
    prose = re.sub(r"<scenetrans\b[^>]*>.*?</scenetrans\b>", "", prose, flags=re.I | re.S)
    return re.search(r"[\u4e00-\u9fff]", prose) is not None


def _custom_template_audio_flags(project: dict[str, Any], item: dict[str, Any]) -> tuple[bool, bool]:
    """Return (lip_sync, audio_reference) for the "built-in template off" path.

    The minimal envelope must keep exactly the audio contract the ComfyUI
    workflow actually honours, otherwise a reset shot either loses lip-sync or
    references an audio tag that was stripped before sampling.
    """
    module = str(project.get("module_type") or "")
    if module == "narrative_comic":
        # narrative_mode pops every ref_audio before sampling.
        return False, False
    if module == "music_mv":
        if bool(item.get("mv_instrumental")):
            # silent_visual pops ref_audio; the song is muxed after render.
            return False, False
        if shot_type_of(item) != "character":
            # scene / special shots never receive the vocal track.
            return False, False
        return True, True
    if module == "ecommerce":
        return not is_product_only(project), True
    return True, True


# 画面范围（e-commerce framing）-> English camera shot description.
ECOM_FRAMING_EN: dict[str, str] = {
    "product_closeup": (
        "a PRODUCT shot framed so the whole product is fully in view at a comfortable distance with breathing room, "
        "never a macro close-up where the product fills the frame; only a hand is briefly visible, the presenter's "
        "face, body and torso are entirely out of frame (no person visible)"
    ),
    "chest_up": (
        "a CHEST-UP shot of the presenter: the frame cuts just below the chest so only the head, neck, "
        "upper chest and the product are visible; the waist, hips and legs are below the frame"
    ),
    "waist_up": (
        "a WAIST-UP (half-body) shot: the frame cuts at the waist so the head, shoulders, torso to the "
        "waist and the product are visible; the hips and legs are below the frame"
    ),
    "three_quarter": (
        "a THIGH-UP (three-quarter) shot: the frame cuts at mid-thigh so the head, torso to the thighs "
        "and the product are visible; the knees and lower legs are below the frame"
    ),
    "knee_up": (
        "a KNEE-UP shot: the frame cuts just above the knees so the head, torso, hips, thighs and the "
        "product are visible; only the lower legs and feet are below the frame"
    ),
    "full_body": (
        "a FULL-BODY shot: the entire presenter from head to feet (whole body) is visible in frame together "
        "with the product, with headroom and space around the feet"
    ),
}


def ecom_framing_en(value: str | None) -> str:
    """Return the English shot description for a framing key."""
    return ECOM_FRAMING_EN.get(str(value or ""), ECOM_FRAMING_EN["waist_up"])


def is_product_only(project: dict[str, Any]) -> bool:
    """A product-only route (no presenter) is used when no character reference is bound."""
    return not bool(project.get("character_reference"))


def ecom_branch(project: dict[str, Any]) -> str:
    """Three e-commerce branches based on which references are bound.

    - ``product_only``: only a product is bound (pure product close-up selling).
    - ``talking_head``: only a person is bound (self-media talking-head, no product).
    - ``presenter``: both a person and a product are bound (person + product selling).
    """
    has_character = bool(project.get("character_reference"))
    has_product = bool(project.get("product_reference"))
    if not has_character:
        return "product_only"
    return "presenter" if has_product else "talking_head"


def is_talking_head(project: dict[str, Any]) -> bool:
    return ecom_branch(project) == "talking_head"


# 电商固定出图风格：选中后覆盖上传的风格图，用固定画风。
# 键与 store.ECOM_STYLE_OPTIONS 对齐（polished / realistic）。
ECOM_STYLE_FIXED_FINGERPRINT: dict[str, str] = {
    "polished": (
        "polished commercial e-commerce product photography with a refined, magazine-style finish: clean controlled "
        "studio lighting, crisp shallow depth of field, rich saturated color and clear contrast, subtle "
        "product-ad retouching and a premium editorial grade; keep the product realistic and recognizable."
    ),
    "realistic": (
        "手机实拍感觉，低饱和度，低对比度，未精修，像日常真实拍的照片；"
        "背景必须严格遵循『带货主题/产品说明』里描述的场景（例如桃树林等）；"
        "若主题里未指定背景，才回退到有生活感的装饰层次（书本、台灯、花瓶、绿植、干花等）"
    ),
}


def ecom_fixed_style_fingerprint(project: dict[str, Any]) -> str:
    """Return the fixed style fingerprint when a fixed 出图风格 is selected, else ''."""
    return ECOM_STYLE_FIXED_FINGERPRINT.get(str(project.get("ecom_style") or ""), "")


def ecom_fixed_style_active(project: dict[str, Any]) -> bool:
    """Whether the project uses a fixed 出图风格 (which overrides the uploaded style image)."""
    return str(project.get("ecom_style") or "") in ECOM_STYLE_FIXED_FINGERPRINT


# 电商带货专用 LLM 系统提示词。
# 比完整的 h3_ref2va_rules.txt 精简非常多（省固定输入 token），但仍保留主播口型同步、
# 角色/产品映射、固定镜头、fully_copy 音轨等关键命令式规则，避免为了省 token 让主播
# 带货丢了口型/声音同步。同时要求直接输出成品、不输出推理，避免 reasoning 空回复触发
# 32000 重发。
ECOM_H3_RULES = """你是 MiniMax H3 Reference-to-Video（Ref2VA）的官方英文提示词工程师，把用户的中文带货动作意图转换成英文六字段提示词。

严格按顺序输出，字段名不得改：subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music。

硬性规则：
- 只输出最终英文成品提示词本身。不要输出任何分析、解释、思考、推理、自我检查、候选或 Markdown 代码块；直接给最终结果。
- 六字段正文用英文，总长不超过 7000 字符，但不为短而省略关键内容。
- 参考图规则：<Picture 1> 是已确认带货主图（同时作为分镜+构图），提供主播身份、脸、发型、服装、身体比例、产品外观、完整背景、场景、光线与 [Shot 1] 精确首帧构图；如另传 <Picture 2> 则只锁产品外观，绝不覆盖 <Picture 1> 的构图与人物。不把人物图作为独立身份参考，也不编造参考里没有的外观。
- 布局默认 [单角色]。主播带货时：<Subject 1> 是讲播主播（Speaker ID=(S1)），完全跟说，口型完全由说话音频驱动。完全跟说，口型完全由说话音频驱动。
- <Audio 1>：fully_copy —— 完整复用该段配音作为最终音轨，逐字保留，绝不转写或新增台词。
- 镜头：保持一个连续无切镜 [Shot 1]，全片相机完全固定不动，无任何推拉摇移、环绕、跟随或变焦；全程保持 <Picture 1>（分镜图）的构图、景别、相机距离与人物画面占比不变，不切多镜头、不换人、不换产品、不改变背景与光线；允许主播加入自然的带货介绍动作（伸手介绍产品、抬手指向产品、在胸前托起或转动产品展示、摊手介绍或轻微侧身手势），并在整段时间内持续做多个连贯、有变化的动作与表情眼神变化，避免一个动作定格到结束、让长镜头冷场；动作克制、不改变画面构图、景别、相机距离与人物在画面中的占比，始终不走出画面；产品与手部始终保持在接近分镜图的位置；严禁推镜头；主播身体、头与脸保持远离镜头，人物头部禁止凑近镜头、禁止将产品拿至镜头前。
- 表情与状态：主播必须呈现真实、热情的带货表演，表情与动作不能僵硬或面无表情——保持自然的带货笑容，眼神明亮、像在与镜头前的观众交流，眉头与眉毛随语速自然变化，配合自然的点头、眨眼与介绍产品的手势；完全跟说，口型完全由说话音频驱动。完全跟说，口型完全由说话音频驱动。
- 首键帧与景别：这是以 <Picture 1> 为首键帧（frame zero）的 keyframe completion，而不是纯参考生成。每一段（包括续接段）summary 都必须以 "[keyframe completion]" 开头；subject_definitions 与 detailed_description 必须声明：[Shot 1] 的首帧与整段构图 = <Picture 1> 的精确构图（含景别、相机距离、人物在画面中的比例与位置、背景范围），并写明 "[Shot 1] frame zero = <Picture 1>"。全程构图、景别、相机距离与人物画面占比保持与 <Picture 1> 基本一致；续接段开头约 22 帧（0.917 秒）是会被裁掉的 Motion-Context 重叠区，只复现上一段真实尾帧，不得重置成 <Picture 1> 的静止首帧。
- 禁止字幕、文字、Logo、水印、气泡。
- 六字段都必须写完整正文，不许只给字段标签：summary 以 "[keyframe completion]" 开头并写明固定镜头+主播表演+产品展示概述；retention_analysis 用 "<Picture 1>: fully_preserved - ..." 与 "<Audio 1>: fully_copy - ..."；detailed_description 以 "[Shot 1]" 开头按官方格式写首帧构图、固定镜头与主播动作/表情链。

输出前内部检查（不要写出来）：六字段齐全且顺序正确；含 <Subject 1>、<Audio 1>、(S1) 与 <Audio 1>: fully_copy；单角色/固定镜头正确。"""


ECOM_PRODUCT_H3_RULES = """你是 MiniMax H3 Reference-to-Video（Ref2VA）的英文提示词工程师，把用户的中文产品动作提示词忠实转换成官方六字段英文。

严格按顺序输出，字段名不得改：subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music。所有正文用英文，总长不超过 7000 字符。

要点：
- <Picture 1> 是本段产品所在的场景、背景与光线（空间、台面、装饰、氛围）。
- <Subject 1> 是 <Picture 2> 里的实体商品本身：按 <Picture 2> 忠实呈现它的形状、颜色、材质、比例、纹理和完整外观。
- <Audio 1>：fully_copy —— 完整复用该段配音作为连续背景音，不转写、不把旁白写进任何字段、不驱动口型（无可见发声者，不用 (S1)）。
- 所有产品镜头（包括第一段）summary 都用 [reference generation + audio reuse]。<Picture 1> 只提供场景/背景/光线，<Picture 2> 只提供商品身份与外观，都不是首帧，不使用 keyframe completion。
- 当前镜头描述的产品数量、排列、景别在第一个可见帧已经成立：三个陈列就从三个开场，局部特写就直接从特写开场。只在明确写出的取放动作发生时改变数量，不从参考图单个产品逐渐变出多个。
- 手部：仅当本段中文动作明确写了手持/取放时，才允许出现局部手；中文没写到手的镜头，画面中一律不得出现手、手指或手臂。中文明确禁止人手（如"严禁出现人手"）时，必须在英文里原样保留该禁止，不得删改、不得翻译成允许。任何情况都不添加主播、脸或身体。
- 禁止字幕、文字、Logo、水印、气泡。
- detailed_description：逐字、忠实地把中文动作提示词里的产品、机位、景别、运镜和取放动作转换成自然英文；只写中文里已经写到的内容，不新增、不省略、不改写。
- retention_analysis：<Picture 1>: partially_preserved，仅保留背景/场景/光线风格；<Picture 2>: fully_preserved，仅保留商品身份与外观；数量、位置、构图和景别按本镜头重新生成，不复制参考图布局。<Audio 1>: fully_copy 完整复用音频。
- 只输出最终六字段英文提示词本身，不要解释、不要 Markdown 围栏、不要多余文字。"""


ECOM_TALKING_H3_RULES = """你是 MiniMax H3 Reference-to-Video（Ref2VA）的英文提示词工程师，把用户的中文自媒体口播动作意图转换成英文六字段提示词。

严格按顺序输出，字段名不得改：subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music。

硬性规则：
- 只输出最终英文成品提示词本身。不要输出任何分析、解释、思考、推理、自我检查、候选或 Markdown 代码块；直接给最终结果。
- 六字段正文用英文，总长不超过 7000 字符，但不为短而省略关键内容。
- 这是【自媒体分享口播】：画面主体为口播主播及主图原有完整环境，不新增任何商品或销售道具；保留主图原有桌椅、显示屏、布景、陈设和所有环境元素；不写任何“介绍产品/展示产品/拿起产品/指产品”等动作。
- <Picture 1> 是已确认的口播主图（同时作为分镜+构图），提供主播身份、脸、发型、服装、身体比例、完整背景、场景、光线与 [Shot 1] 精确首帧构图；不编造参考里没有的外观。
- 布局默认 [单角色]。主播口播时：<Subject 1> 是口播主播（Speaker ID=(S1)），完全跟说，口型完全由说话音频驱动。完全跟说，口型完全由说话音频驱动。
- <Audio 1>：fully_copy —— 完整复用该段配音作为最终音轨，逐字保留，绝不转写或新增台词。
- 镜头：保持一个连续无切镜 [Shot 1]，全片相机完全固定不动，无任何推拉摇移、环绕、跟随或变焦；全程保持 <Picture 1>（分镜图）的构图、景别、相机距离与人物画面占比不变，不切多镜头、不换人、不出现产品、不改变背景与光线；允许主播加入自然的分享口播动作与表情（摊手、点头、抬手强调、轻微侧身），并在整段时间内持续做多个连贯、有变化的动作与表情眼神变化，避免一个动作定格到结束、让长镜头冷场；动作克制、不改变画面构图、景别、相机距离与人物在画面中的占比，始终不走出画面；严禁推镜头；主播身体、头与脸保持远离镜头，人物头部禁止凑近镜头。
- 首键帧与景别：这是以 <Picture 1> 为首键帧（frame zero）的 keyframe completion，而不是纯参考生成。每一段（包括续接段）summary 都必须以 “[keyframe completion]” 开头；subject_definitions 与 detailed_description 必须声明：[Shot 1] 的首帧与整段构图 = <Picture 1> 的精确构图（含景别、相机距离、人物在画面中的比例与位置、背景范围），并写明 “[Shot 1] frame zero = <Picture 1>”。全程构图、景别、相机距离与人物画面占比保持与 <Picture 1> 基本一致；续接段开头约 22 帧（0.917 秒）是会被裁掉的 Motion-Context 重叠区，只复现上一段真实尾帧，不得重置成 <Picture 1> 的静止首帧。
- 禁止字幕、文字、Logo、水印、气泡。
- 六字段都必须写完整正文，不许只给字段标签：summary 以 “[keyframe completion]” 开头并写明固定镜头+主播口播表演概述；retention_analysis 用 “<Picture 1>: fully_preserved - ...” 与 “<Audio 1>: fully_copy - ...”；detailed_description 以 “[Shot 1]” 开头按官方格式写首帧构图、固定镜头与主播口播动作/表情链；画面不出现产品。

输出前内部检查（不要写出来）：六字段齐全且顺序正确；含 <Subject 1>、<Audio 1>、(S1) 与 <Audio 1>: fully_copy；单角色/固定镜头正确；无任何产品。"""


def _fit_h3_prompt(text: str, limit: int = 7000) -> str:
    """Field-safe truncation for the six-section H3 envelope.

    A naive ``text[:limit]`` can slice away the trailing ``non_diegetic_music``
    heading, which then fails the six-field validator as "missing or out of
    order" when a model translates a very long Chinese action prompt into
    English prose longer than the H3 ceiling. Instead, only compress the
    longest ``detailed_description`` body and keep every section heading and
    the remaining sections intact, so the output always stays both within the
    7000-character ceiling and structurally complete.
    """
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    heading = "detailed_description:"
    next_heading = "overall_soundscape:"
    start = text.find(heading)
    end = text.find(next_heading, start) if start >= 0 else -1
    if start >= 0 and end > start:
        head = text[:start + len(heading)]
        tail = text[end:]
        body = text[start + len(heading):end]
        budget = limit - len(head) - len(tail)
        if budget <= 0:
            return (head + " " + tail)[:limit]
        if len(body) > budget:
            keep = max(0, budget - 24)
            if keep <= 0:
                body = " … "
            else:
                prefix = body[:keep * 3 // 5].rstrip()
                suffix = body[-(keep * 2 // 5):].lstrip()
                body = (prefix + " … " + suffix) if prefix and suffix else (prefix or suffix or " … ")
                if len(body) > budget:
                    body = body[:budget].rstrip()
        return (head + body + " " + tail)[:limit]
    return text[:limit]


def _ecom_first_frame_anchored(text: str) -> bool:
    """Require the e-commerce H3 prompt to declare a keyframe-completion first frame.

    The e-commerce route runs through an H3 Reference-to-Video (Ref2VA) workflow
    that treats <Picture 1> as a reference rather than a guaranteed first frame,
    so the model may freely re-frame and start too close. Reasserting the
    keyframe-completion contract in the prompt (and validating it here) is what
    keeps the first frame locked to the chosen 带货主图 framing.
    """
    t = str(text or "").lower()
    # 只要声明了 keyframe completion 且明确把 <Picture 1> 当作首帧/构图锚即可，
    # 宽容识别 LLM 的常见措辞（frame zero / frame 0 / begins from / first frame /
    # starts from / exact...<Picture 1> 等），避免因措辞不同而误杀合法结果。
    if "keyframe completion" not in t:
        return False
    if "<picture 1>" not in t:
        return False
    return any(
        phrase in t
        for phrase in (
            "frame zero",
            "frame_zero",
            "frame-zero",
            "frame 0",
            "frame0",
            "begins exactly from <picture 1>",
            "begin exactly from <picture 1>",
            "begins from <picture 1>",
            "starts from <picture 1>",
            "start from <picture 1>",
            "first frame = <picture 1>",
            "first frame is <picture 1>",
            "first frame: <picture 1>",
            "<picture 1> is the first frame",
            "<picture 1> as the first frame",
            "exact first frame of <picture 1>",
            "first frame",
            "locked to <picture 1>",
        )
    )


def _valid_h3_prompt(value: str) -> bool:
    text = str(value or "")
    positions = [text.find(field) for field in _H3_FIELDS]
    return (
        all(position >= 0 for position in positions)
        and positions == sorted(positions)
        and len(text) <= 7000
        and not looks_mojibake(text)
    )


def _valid_interactive_h3_prompt(value: str) -> bool:
    """Validate the extra audio/speaker contract required by digital humans."""
    text = str(value or "")
    # Official prose must be English. Chinese is allowed only when it is
    # deliberately preserved as visible on-screen text inside double quotes.
    # H3 keeps original-language dialogue in <d>[Language] ...</d> (and scene
    # transition/lines in <scenetrans>), and visible text in double quotes;
    # strip all of those before the Chinese check so a lawful Chinese line does
    # not fail the "English prose only" gate.
    prose_without_visible_text = re.sub(r'"[^"\n]*"', "", text)
    prose_without_visible_text = re.sub(
        r"<d\b[^>]*>.*?</d\b>", "", prose_without_visible_text,
        flags=re.I | re.S,
    )
    prose_without_visible_text = re.sub(
        r"<scenetrans\b[^>]*>.*?</scenetrans\b>", "", prose_without_visible_text,
        flags=re.I | re.S,
    )
    return (
        _valid_h3_prompt(text)
        and "<Subject 1>" in text
        and "<Audio 1>" in text
        and "(S1)" in text
        and re.search(r"<Audio 1>\s*:\s*fully_copy", text, flags=re.I) is not None
        and re.search(r"[\u4e00-\u9fff]", prose_without_visible_text) is None
    )


def _normalize_section_headings(value: str, fields) -> str:
    """Normalize harmless model formatting without changing prompt content."""
    text = _clean_model_text(value)
    for field in fields:
        name = re.escape(field[:-1])
        # A heading may arrive with a half- or full-width colon followed by the
        # section body, or with no colon at all on its own line, optionally
        # wrapped in markdown emphasis. Every spelling means the same section
        # marker to a reader, so accept them all and emit the colon form the
        # validators and the bundled graph expect. Only a line that starts with
        # the bare name is treated as a heading, so ordinary prose that merely
        # mentions the word keeps its padding.
        text = re.sub(
            rf"(?im)^([ \t]*)(?:\#{{1,6}}[ \t]*)?(?:\*\*)?{name}(?:\*\*)?[ \t]*[:：]",
            r"\1" + field,
            text,
            count=1,
        )
        text = re.sub(
            rf"(?im)^([ \t]*)(?:\#{{1,6}}[ \t]*)?(?:\*\*)?{name}(?:\*\*)?[ \t]*(?=\r?\n|$)",
            r"\1" + field,
            text,
            count=1,
        )
    return text.strip()


def _normalize_h3_section_headings(value: str) -> str:
    """Normalize the six-field Ref2VA/full-reference envelope headings."""
    return _normalize_section_headings(value, _H3_FIELDS)


def _narrative_h3_validation_errors(value: str) -> list[str]:
    """Validate the objective H3 envelope without guessing prose semantics.

    Closed-mouth performance, pacing and camera safety are injected again by
    the deterministic wrapper. Natural-language synonyms are therefore not a
    reliable hard gate.
    """
    text = _normalize_h3_section_headings(value)
    lower = text.lower()
    errors: list[str] = []
    positions = [text.find(field) for field in _H3_FIELDS]
    if not all(position >= 0 for position in positions) or positions != sorted(positions):
        errors.append("六字段缺失或顺序错误")
    if len(text) > 7000:
        errors.append(f"超过 7000 字符（{len(text)}）")
    if looks_mojibake(text):
        errors.append("包含乱码")
    if re.search(r"[\u4e00-\u9fff]", text):
        errors.append("英文正文含中文")
    if re.search(r"<audio\s", text, flags=re.I):
        errors.append("错误引用旁白音频")
    if "<d>" in lower or re.search(r"\(s\d+", lower):
        errors.append("包含对白或发声者标签")
    return errors


def _valid_narrative_h3_prompt(value: str) -> bool:
    """Narrative H3 generation must not receive the later voice-over as a reference."""
    return not _narrative_h3_validation_errors(value)


def _valid_narrative_action_text(value: str) -> bool:
    """Validate a translation payload before the local safety wrapper is applied."""
    text = _clean_model_text(value)
    lower = text.lower()
    return (
        len(text) >= 80
        and not looks_mojibake(text)
        and not any(field in lower for field in _H3_FIELDS)
        and re.search(r"[\u4e00-\u9fff]", text) is None
    )


# 漫剧镜头摄影方案：按镜头类型区分，而不是按镜头序号循环。
# 特殊镜头（物体特写 / 眼神特写 / 动作局部 / POV）用极缓慢推近，保持特写近景，
# 绝不拉远变全景远景；场景镜头用稳定远景/全景，避免降到街巷近景；人物镜头才用
# 常规表演摄影方案。
_CAMERA_PUSH_IN = (
    (
        "采用缓慢平稳的推近（push-in）特写摄影：从分镜图的中近景以极慢速度向主体细节或动作局部平滑推进，"
        "焦段缓慢收紧、景别逐渐变近，镜头全程不得拉远、不得退成全景或远景、不改变空间关系，结束在细节最清晰的近景。",
        "Use one slow, steady push-in (dolly-in) close-up: glide very slowly from the storyboard's medium close-up toward the subject detail or action segment, with a gently tightening focal length and a gradually closer framing. Do not pull back, rack open, reveal a wide/far shot, or change the spatial relationships; end on the crispest near shot of the detail.",
    ),
    (
        "采用极缓慢的稳定前推（dolly-in）配合轻微焦点转移：镜头沿主体视线或动作方向缓慢向前推进，"
        "从一个局部逐渐揭示更细的细节，始终维持特写/近景景别，绝不拉远、不切全景、不改变画面透视与景别层级。",
        "Use one extremely slow, stable dolly-in with a subtle focus pull: move gently forward along the subject's sight line or action, progressively revealing finer detail, remaining in a close-up/near shot the whole time; never pull back, cut wide, or change the perspective/size hierarchy.",
    ),
    (
        "采用固定机位的微型推近（slow push）：机位几乎不动，只做极轻微、几乎不可察觉的缓慢前推，"
        "配合细节的微妙变化（呼吸、光线、尘埃、眼神），收尾仍停在特写近景，不暴露全景。",
        "Use a lock-off micro push-in: keep the camera almost still with only a barely perceptible slow forward creep, paired with subtle detail motion (breath, light, dust, gaze), ending still in a tight near shot without ever revealing a wide view.",
    ),
)

_CAMERA_SCENE_STABLE = (
    (
        "采用缓慢平稳的推近（dolly-in）：从分镜图的宽景/全景出发，沿场景纵深极慢向前推进，焦段缓慢收紧、景别微微变近，"
        "全程保持分镜图的地点、构图、背景结构与光线，不切镜、不拉远、不进入街巷近景、不新增人物或物体。",
        "Use one slow, steady push-in (dolly-in) from the storyboard's wide/establishing framing: glide very slowly forward along the scene depth with a gently tightening focal length and a slightly closer framing. Keep the storyboard's location, composition, background structure and lighting; never cut, pull back, descend to a street-level near view, or introduce any person or new object.",
    ),
    (
        "采用极缓慢的稳定前推（dolly-in）：机位沿原方向缓慢推进、轻微收紧景别，只允许画面内已有环境元素（云雾、光线、水面、尘烟）的自然变化；"
        "不切镜、不环绕、不拉远、不新增人物。",
        "Use one extremely slow, stable dolly-in along the original viewing direction, gently tightening the framing; allow only natural drift of already-visible environmental elements (cloud, fog, light, water, dust). Never cut, orbit, pull back, or add a person.",
    ),
)

# Strict narrative-comic first-person POV. These are deterministic override
# sentences so a model cannot reinterpret “first person” as merely a narrator.
_NARRATIVE_POV_ZH = (
    "严格全程第一人称主观视角（POV）：摄影机就是叙事主角的双眼和身体视点。"
    "主角的脸、头部、头发、背影、后脑、肩背轮廓、倒影、肖像和第三人称全身/半身一律不得出现；"
    "视点主角的物种、形态与身份以项目明确填写为最高优先；未填写时，只可依据全片旁白中叙述者自身的明确自称、身份、物种或身体线索判断，"
    "其他人物和模板示例不能当作视点主角的依据。"
    "明确为人类时，动作自然发生可从画面下沿带入局部人手或前臂；明确为动物时使用该动物真实爪或前肢，不得出现人手；"
    "无法明确判断时保持画外，不添加人手、动物爪、前肢、尾巴、毛发或动物身份。"
    "局部肢体只为真实感和互动服务，不要求每镜出现，也不能因此画出视点主角的脸、背影或第三人称身体。"
    "画面只呈现主角此刻亲眼看到的场景、人物、动物、物件和空间关系；视线中的其他人可以正常入镜，也可以看向镜头。"
    "镜头高度与运动必须符合已明确或可从叙述者自身线索可靠判断的主角物种、体型与姿态；仍无法判断时保持自然中性视点。"
    "不得把全部镜头偷换成无人空镜，也不得切到旁观者、监控、航拍或第三人称跟拍。"
)

_NARRATIVE_POV_EN = (
    "A continuous first-person POV through the eyes of an unseen viewer. The image is what the viewer sees looking outward. "
    "The explicitly defined viewpoint-owner species has highest priority. If the field is blank, infer only from clear in-script self-identification, identity, species or bodily evidence belonging to the narrator; other characters and template examples are not evidence. "
    "If the viewpoint owner is clearly human, a local hand or forearm may naturally enter from the frame edge when the action calls for it. If clearly an animal, show its real paw or forelimb with no human hand. "
    "If the species remains unclear, keep the owner off-screen and add no hand, paw, forelimb, tail, fur or creature identity. "
    "Camera height, gaze and movement follow the reliably established species, posture and physical action. "
    "A local limb is optional realism and interaction, never a requirement in every shot, and must not reveal the owner's face, back or third-person body. "
    "Other story characters ahead of the viewer remain visible and respond naturally to the viewer. "
    "The viewpoint owner stays off-screen for the whole shot."
)

_NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH = (
    "未单独填写物种与形态的第一人称视点主角"
    "（只按全片旁白中叙述者自身的明确身份判断；其他人物和模板示例不能作为依据，"
    "明确为人类可自然出现局部人手或前臂，明确为动物使用真实爪或前肢，无法判断时不显示肢体）"
)


_NARRATIVE_POV_GUIDANCE_START = "严格全程第一人称主观视角（POV）："
_NARRATIVE_POV_GUIDANCE_END = "也不得切到旁观者、监控、航拍或第三人称跟拍。"


def _strip_legacy_narrative_pov_guidance(text: str) -> str:
    """Remove old persisted POV instructions before appending the current rule.

    Saved projects may contain the former guidance that used a cat as an
    example. Re-appending the corrected rule without removing the old block
    leaves contradictory species instructions in the model prompt.
    """
    cleaned = str(text or "")
    while True:
        start = cleaned.find(_NARRATIVE_POV_GUIDANCE_START)
        if start < 0:
            break
        end = cleaned.find(_NARRATIVE_POV_GUIDANCE_END, start)
        if end < 0:
            break
        cleaned = (
            cleaned[:start]
            + cleaned[end + len(_NARRATIVE_POV_GUIDANCE_END):]
        )
    return cleaned.strip()


# These are instructions to the writing model, not extra prose for H3. Convert
# narrator/body descriptions into visible first-person effects before translating.
_NARRATIVE_POV_ACTION_RULE_ZH = (
    "【POV动作改写优先规则】旁白里的‘你/主角’是看画面的人，不是镜头前新增的角色。"
    "zh和en的动作正文只写视野里实际看得见的变化，不复述主角全身姿态或外貌，也不输出禁用项长清单。"
    "将主角动作换成摄影机双眼亲历的结果：走跑跳写视野前进、景物视差、视点起伏与落地反馈；"
    "打盹写眼前景物、轻微呼吸起伏与短暂眨眼，不写视点主人蜷卧、收紧身体、舔毛或熟睡；"
    "被抱起写对方双手靠近视野两侧、视点升高和眼前景物改变，不写对方怀中出现完整主角；"
    "视点物种优先按项目填写；未填写时只按全片文案中叙述者自身的明确线索判断。"
    "明确为人类且动作确需触碰或接物时，可让局部人手或前臂从画面下沿进入；明确为动物时使用真实爪或前肢；无法判断时不写肢体。"
    "例子只说明改写方法，实际事件、速度与观察对象须按当前旁白和首帧决定。"
    "可以写场景中其他人物或动物的动作表情；不要把视点主人另编为可见Subject或复制成另一只同名动物。"
    "en只写本镜具体可见的动作，不重复POV通用约束；中文已有第三人称表述时保留事件含义并改为主观视觉结果。"
)

_NARRATIVE_POV_MOTION_ZH = (
    "【第一人称运动】分镜图只固定第0秒的视线与姿态，不把摄影机锁死。根据本镜剧情选择有因果的自主动作："
    "转头左右观察、抬眼或低头、向前靠近或后退、行走；仅剧情需要时奔跑、起跳或落地。"
    "镜头始终随主角的眼睛和身体移动，速度、视线高度与起伏符合其物种、体型和动作，不能飘成独立摄影机。"
    "走、跑、跳表现为视野移动、近景视差与视点起伏，不能改画成同名人物或动物的全身在镜头前移动，也不能复制出另一个主角。"
    "物种优先按项目填写；未填写时只按全片文案中叙述者自身的明确线索判断。明确为人类时可低头看局部人手或前臂并接物、触碰或躲避；"
    "明确为动物时使用真实爪或前肢；无法判断时不添加手、爪或前肢，也不强迫每镜露肢体或跑跳。"
    "对面人物应根据互动改变眼神、眉头、身体重心、姿态和距离，不能全员面无表情、机械站桩。"
    "场景锁定指地点、布景、光照与物体的真实空间关系一致，允许视线转动、运动视差与人物合理位移；"
    "没有剧情动机时才安静观察，不靠持续抖动制造动感。主角不露脸、不露背影，不切第三人称，仍无对白。"
)
_NARRATIVE_POV_MOTION_EN = (
    "POV movement rule: Picture 1 fixes frame zero. Describe the visible result of each story action: "
    "a turn changes the gaze target, walking advances the view with foreground parallax, and a jump raises and settles the viewpoint. "
    "Quiet observation may stay still. Any brief local-limb interaction enters and leaves through the bottom edge. "
    "Visible companions respond through gaze, expression, posture and distance with mouths closed. "
    "Keep the same real space and lighting while the eye viewpoint moves continuously through it. "
)

_CAMERA_POV = (
    (
        "采用主角双眼的第一人称主观机位，根据事件转头观察、靠近或退让，视线随关注的人物与物体移动；镜头高度随主角体型和姿态自然变化。"
        "主角本人不进入画面，不出现脸、背影、肩背、倒影或第三人称身体；仅在动作需要时出现符合该物种的局部肢体。"
        "机位全程不切到旁观者、航拍、监控、环绕或第三人称跟拍，不拉远揭示主角本人。",
        "Use a first-person camera at the protagonist's eyes. Turn to observe, approach or retreat as motivated by the event, following the person or object of attention; camera height follows the protagonist's species and posture. "
        "The protagonist never enters the frame: no face, back, shoulders, rear silhouette, reflection or third-person body. Species-appropriate limbs may enter from the frame edge only when the action requires them. "
        "Never cut to an observer, aerial, surveillance, orbiting or third-person tracking angle, and never pull back to reveal the protagonist."
    ),
    (
        "保持主角双眼视点，按剧情行走并观察前方、侧面或身后的动静，转头后视线落到具体目标；机位随步伐自然起伏；"
        "不出现主角脸部、背影、肩背或第三人称身体，只允许必要的该物种局部肢体动作；其他人物按真实空间关系从主角视线中入镜。"
        "镜头不脱离主角身体，不切到旁观者或高空视角。",
        "Hold the protagonist's eye viewpoint. Walk when motivated, look ahead, sideways or over the shoulder toward a specific cue, and settle the gaze on its source; camera motion follows the physical gait. "
        "Never reveal the protagonist's face, back, shoulders or third-person body; only necessary species-appropriate limb actions may enter frame. Other people appear through the protagonist's real spatial sightline. "
        "The camera never leaves the protagonist's viewpoint, cuts to an observer or rises into an aerial view."
    ),
    (
        "采用第一人称互动机位，按事件低头关注局部肢体或眼前物件，完成接物、触碰、避让等具体互动，再抬眼跟随对方的表情与身体反应；没有这类动作时依剧情观察。"
        "主角本人始终在画外，符合该物种的局部肢体仅在动作需要时短暂出现；不出现正脸、背影、肩背或任何第三人称构图。",
        "Use an interactive first-person viewpoint: when the story calls for it, look down at appropriate limbs or an existing object, receive, touch or avoid it, then look up to follow the other character's expressive physical response. Otherwise observe as motivated by the story. "
        "The protagonist remains off-screen. Species-appropriate limbs appear only briefly when required by the action; never show a face, back, shoulders or any third-person composition."
    ),
)


_H3_BASE_FIELDS = (
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)


def _valid_h3_base_prompt(value: str, mode: str, duration: float) -> bool:
    """Validate the official T2VA/I2VA/FL2VA/L2VA three-field envelope."""
    text = str(value or "").strip()
    positions = [text.find(field) for field in _H3_BASE_FIELDS]
    if not (
        all(position >= 0 for position in positions)
        and positions == sorted(positions)
        and all(text.count(field) == 1 for field in _H3_BASE_FIELDS)
        and "[Shot 1]" in text
        and len(text) <= 7000
        and "```" not in text
        and not looks_mojibake(text)
    ):
        return False
    if any(field in text for field in _H3_FIELDS[:4]):
        return False
    if mode == "text_to_video":
        return text.startswith("integrated_multimodal_description:") and "<Picture " not in text
    if mode == "first_frame":
        return text.startswith(
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        )
    seconds = f"{max(4.0, min(15.0, float(duration))):.2f}"
    if mode == "first_last":
        expected = (
            "How the reference pictures align with the target video — Picture 1 (from Shot 1) "
            "aligns with the 0.00-second mark of the target video; Picture 2 (from Shot "
        )
        return text.startswith(expected) and f"aligns with the {seconds}-second mark of the target video.\n\n" in text
    if mode == "last_frame":
        expected = "How the reference pictures align with the target video — <Picture 1> (from [Shot "
        return text.startswith(expected) and f"aligns with the {seconds}-second mark of the target video.\n\n" in text
    return False


class AIService:
    def _settings(self) -> dict[str, Any]:
        return settings_store.load(include_secret=True)

    def configured(self) -> bool:
        return bool(active_key(self._settings()))

    def chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.35,
        *,
        images: list[Path] | None = None,
        vision: bool = False,
        max_tokens: int = 16000,
        concurrency_mode: str = "normal",
        no_reasoning_retry: bool = False,
        no_thinking: bool = False,
    ) -> str:
        settings = self._settings()
        key = active_key(settings)
        if not key:
            raise RuntimeError("请先在设置中配置当前 RunningHub 站点的企业级或消费级 API Key")
        image_paths = [path for path in (images or []) if path and path.is_file()]
        content: str | list[dict[str, Any]] = user
        if image_paths:
            content = [{"type": "text", "text": user}]
            content.extend(
                {"type": "image_url", "image_url": {"url": _data_uri(path)}}
                for path in image_paths[:3]
            )

        def request(system_text: str, budget: int) -> tuple[str, str]:
            last_error: Exception | None = None
            model_key = llm_model(settings, vision=vision or bool(image_paths))
            # 有些调用根本不需要"长思考"（比如长篇剧情"照大纲写提示词"那一步）：
            # GLM 这类推理模型的思考会先吃掉预算，实测 2 段就能思考 9000 tokens，
            # 预算被吃光时会返回空正文，然后代码又用 32000 重试一遍 —— 看起来就是"卡很久"。
            # 传 thinking={"type":"disabled"} 可实测关掉思考（首字 5 秒、正文完整）；
            # 万一网关/模型不认这个字段（返回 400），下面会自动去掉它再试一次。
            controls_ok = model_key not in NO_SAMPLING_CONTROLS
            thinking_body = {"thinking": {"type": "disabled"}} if no_thinking and controls_ok else {}
            thinking_dropped = False
            temperature_supported = controls_ok
            for attempt in range(6):
                response: requests.Response | None = None
                body_json: dict[str, Any] = {
                    "model": model_key,
                    "max_tokens": budget,
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": system_text},
                        {"role": "user", "content": content},
                    ],
                }
                if temperature_supported:
                    body_json["temperature"] = temperature
                body_json.update(thinking_body)
                try:
                    with llm_gate.slot(concurrency_mode):
                        response = requests.post(
                            _endpoint(llm_base_url(settings), "chat/completions"),
                            headers={
                                "Authorization": f"Bearer {key}",
                                "Content-Type": "application/json",
                                "Accept": "text/event-stream",
                            },
                            json=body_json,
                            timeout=int(settings.get("request_timeout", 180)),
                            stream=True,
                        )
                        if response.status_code in RETRYABLE_HTTP_STATUS:
                            llm_gate.penalize(concurrency_mode)
                            raise RetryableRemoteError(
                                f"HTTP {response.status_code}", response=response,
                            )
                        if response.status_code >= 400:
                            body = response.text[:300]
                            if (response.status_code == 400
                                    and (thinking_body or temperature_supported)):
                                NO_SAMPLING_CONTROLS.add(model_key)
                                thinking_dropped = True
                                thinking_body = {}
                                temperature_supported = False
                                continue
                            if "<!doctype" in body.lower() or "<html" in body.lower():
                                body = "返回了网页而不是 LLM API JSON；程序现已固定使用 llm.runninghub.ai/.cn，无需填写网页地址"
                            raise RuntimeError(f"RunningHub LLM 调用失败 ({response.status_code})：{body}")

                        content_type = str(response.headers.get("Content-Type") or "").lower()
                        if "json" in content_type and "event-stream" not in content_type:
                            try:
                                body_data = response.json()
                            except ValueError:
                                body_data = None
                            code = runninghub_error_code(body_data)
                            if code in RETRYABLE_RUNNINGHUB_CODES:
                                llm_gate.penalize(concurrency_mode)
                                raise RetryableRemoteError(
                                    f"RunningHub {code}: {body_data}", response=response,
                                )

                        collected: list[str] = []
                        reasoning: list[str] = []
                        # RunningHub's SSE response frequently omits a UTF-8
                        # charset. Decode raw SSE bytes as UTF-8 ourselves.
                        for raw_line in response.iter_lines(decode_unicode=False):
                            if not raw_line:
                                continue
                            line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
                            if not line.startswith("data:"):
                                continue
                            chunk = line[5:].strip()
                            if chunk == "[DONE]":
                                break
                            try:
                                delta = json.loads(chunk).get("choices", [{}])[0].get("delta", {})
                            except (json.JSONDecodeError, IndexError, TypeError):
                                continue
                            if delta.get("content"):
                                collected.append(str(delta["content"]))
                            if delta.get("reasoning_content"):
                                reasoning.append(str(delta["reasoning_content"]))
                        llm_gate.reward(concurrency_mode)
                        return "".join(collected), "".join(reasoning)
                except (requests.RequestException, RetryableRemoteError) as exc:
                    last_error = exc
                    if isinstance(exc, requests.RequestException):
                        llm_gate.penalize(concurrency_mode)
                    if attempt + 1 >= 6:
                        break
                    retry_response = exc.response if isinstance(exc, RetryableRemoteError) else response
                    time.sleep(retry_after_seconds(retry_response, attempt))
            raise RuntimeError(f"RunningHub LLM 暂时不可用，已自动重试：{last_error}") from last_error

        collected, reasoning = request(system, int(max_tokens))
        result = _clean_model_text(collected)
        if result:
            return result
        if reasoning and not no_reasoning_retry:
            # Qwen / GLM reasoning models spend the token budget on hidden
            # chain-of-thought (reasoning_content). When that reasoning alone
            # exhausts the cap the reply arrives empty. Retry once with much
            # more headroom and an explicit ask to emit only the final answer.
            nudge = "请直接输出最终结果本身，不要输出任何思考、推理、解释或多余文字。"
            retry_system = (system + "\n\n" + nudge) if system else nudge
            collected2, _ = request(retry_system, max(int(max_tokens), 32000))
            result2 = _clean_model_text(collected2)
            if result2:
                return result2
        detail = f"，推理内容 {len(reasoning)} 字但最终回复为空" if reasoning else ""
        raise RuntimeError(f"RunningHub LLM 返回空内容{detail}")

    def enrich_plan(
        self,
        script: str,
        duration: float,
        pauses: list[float],
        style_mode: str,
        style_description: str,
        style_reference_summary: str = "",
        module_type: str = "interactive_avatar",
        subject_description: str = "",
        subject_names: list[str] | None = None,
        subject_roster: list[dict[str, Any]] | None = None,
        subject_images: list[Path] | None = None,
        mv_vocal_start_second: int | None = None,
        detected_onset: float | None = None,
        instrumental_spans: list[list[float]] | None = None,
        silences: list[tuple[float, float]] | None = None,
        pov_mode: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        if module_type == "narrative_comic":
            return self._enrich_narrative_plan(
                script, duration, pauses, style_mode, style_description,
                style_reference_summary, subject_description, silences=silences,
                subject_names=subject_names,
                subject_roster=subject_roster,
                subject_images=subject_images,
                pov_mode=pov_mode,
            )
        if module_type == "music_mv":
            return self._enrich_music_mv_plan(
                script, duration, pauses, style_mode, style_description,
                style_reference_summary, subject_description, mv_vocal_start_second,
                detected_onset=detected_onset, instrumental_spans=instrumental_spans,
                silences=silences,
            )
        # 互动数字人：拆镜额外做"均衡"（把 2~3 秒的碎片并进邻居，再把超过 10 秒的
        # 按最接近均分的停顿劈开）——用户实测出现过 2.7s / 14.9s 这种极端差距。
        shots = plan_local(script, duration, pauses, silences=silences, balance=True)
        scene_medium = "摄影/写实环境" if style_mode == "live_action" else "插画/手绘环境"
        material_rule = (
            "背景采用真实摄影质感（真实光影、材质、景深、阴影）；主体若提供人物参考图，则严格按参考图原画风呈现"
            "（卡通/照片/3D 一律不变），不改成真人摄影、也不整体压成插画；若未提供参考图，主体与背景都按写实。"
            if style_mode == "live_action"
            else "背景采用统一的插画/手绘语言；主体若提供人物参考图，则严格按参考图原画风呈现"
            "（卡通/照片/3D 一律不变），不改成真人摄影、也不整体压成插画；若未提供参考图，主体与背景都按插画。"
        )
        style_fingerprint = str(style_reference_summary or "").strip()
        # 画面文字跟着旁白语种走：中文文案这一句和以前逐字一样（条件不成立时不加任何东西）。
        screen_language = text_script_language(script)
        screen_text_clause = (
            "大多数画面用真实物件、数字、箭头、大小关系和插画隐喻讲解；"
            "只允许一组必要数字或 2–6 字关键词，不出现字幕。"
            if screen_language == "zh" else
            "大多数画面用真实物件、数字、箭头、大小关系和插画隐喻讲解；"
            "只允许一组必要数字或 1–3 个与旁白同语言的短关键词，画面里不得出现中文字符，不出现字幕。"
        )
        global_prompt = (
            f"{scene_medium}。{('整体风格：' + style_description + '。') if style_description else ''}{material_rule}"
            "保持同一人物身份、发型、服装和比例；中景至接近四分之三身，人物高度约占单格 48%–56%；"
            "每格必须有不同的身体朝向、重心、手势、视线和表情，禁止证件照式站桩。"
            "每格只有一个绝对主视觉；副元素明显更小并围绕主视觉组成信息簇，禁止多块同级并列信息区。"
            + screen_text_clause
        )
        if style_fingerprint:
            global_prompt += (
                f"画风参考只提取以下风格指纹：{style_fingerprint}。"
                "严禁复制参考图中的具体背景、人物、物件、文字、构图或主题；每个镜头必须根据本段旁白重新设计场景内容。"
            )
        if not self.configured():
            return global_prompt, shots

        rules = read_resource_text(STORYBOARD_RULES_PATH) + screen_text_language_rule(script)
        def create_static(shot: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            user = (
                f"请为一个静态数字人关键帧设计画面。风格分支：{scene_medium}。{('整体风格：' + style_description + '。') if style_description else ''}\n"
                f"本镜完整旁白：{shot['narration']}\n"
                f"全局规则：{global_prompt}\n\n"
                "必须从旁白语义中选择一个具体、可见、独特的主视觉，不得只写泛化的屏幕或背景。"
                "优先组合与本段旁白主题直接相关的真实物件与编辑插画元素（数字、箭头、隐喻物体、响应特效），"
                "人物要有与主视觉对应的明确姿态，但这是单张静态画面，严禁‘先、随后、然后、最后、逐渐’等过程词。"
                "画风参考只允许控制色调、材质、光线、插画语言和版式气质，禁止复制其背景内容和构图。\n"
                "只输出严格 JSON 对象，不要 Markdown："
                f'{{"index":{shot["index"]},"title":"8至18字主题",'
                '"static_prompt":"人物构图：...\\n唯一主视觉：...\\n副层级：...\\n画面文字：..."}}。'
                "四项都必须具体完整；每格只允许一个绝对主视觉，副层级 1–3 组且明显更小。"
            )
            try:
                # Reasoning models may spend well over 1k tokens before the JSON
                # answer. Keep enough budget for the actual storyboard prompt.
                data = _extract_json(self.chat(
                    rules, user, temperature=0.35, max_tokens=3000, concurrency_mode="bulk",
                ))
            except Exception:
                return int(shot["index"]), None
            return int(shot["index"]), data if isinstance(data, dict) else None

        with ThreadPoolExecutor(max_workers=min(64, max(1, len(shots)))) as pool:
            futures = [pool.submit(create_static, shot) for shot in shots]
            results = dict(future.result() for future in as_completed(futures))
        for shot in shots:
            item = results.get(int(shot["index"])) or {}
            value = _clean_model_text(str(item.get("static_prompt") or ""))
            if value and all(label in value for label in ("人物构图", "唯一主视觉", "副层级", "画面文字")):
                shot["title"] = _clean_model_text(str(item.get("title") or shot["title"]))[:32]
                shot["static_prompt"] = sanitize_screen_text(value, script)
        return global_prompt, shots

    def _enrich_music_mv_plan(
        self,
        script: str,
        duration: float,
        pauses: list[float],
        style_mode: str,
        style_description: str,
        style_reference_summary: str = "",
        subject_description: str = "",
        mv_vocal_start_second: int | None = None,
        *,
        detected_onset: float | None = None,
        instrumental_spans: list[list[float]] | None = None,
        silences: list[tuple[float, float]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """音乐MV：按歌词/时长拆镜，每个镜头分配一个音乐MV镜头类型写画面提示词。"""
        from .music_timing import align_instrumental_gaps, music_base
        base = music_base(script, duration, pauses, mv_vocal_start_second, detected_onset)
        medium = "真人电影感摄影" if style_mode == "live_action" else "统一风格二维插画"
        if style_description:
            # 让每镜静态提示词的“材质与风格”也带上用户第一步写明的画风，避免被通用媒介顶掉。
            medium = f"{medium}；具体画风以用户描述为准：{style_description}"
        global_prompt = (
            f"{medium}。{('整体风格：' + style_description + '。') if style_description else ''}"
            "以歌手唱歌为主线，可穿插伴舞 / 其他角色 / 场景切换 / 剧情点缀。"
            "景别以半身特写(waist-up)、近景与特写为主，禁用远景 / 大全景(远景细节不足易糊)。"
            "人物镜头可有运镜（缓推/横移/环绕/后拉/俯仰/手持微晃，可正/侧/微俯/微仰，偶尔看向镜头），但不得改变构图/景别/人物占比；"
            "纯场景/细节/背影镜头镜头可缓慢拉近(缓推)，不切镜、不跳切，无剧烈运镜，仅按分镜首帧视角与构图取景。"
            "保持同一人物身份、发型、服装与比例；单格只有一个绝对主视觉，副元素更小并围绕主视觉；不出现字幕、文字、Logo、水印。"
        )
        if style_reference_summary:
            # 用户要求：上传画风参考图后，让所有宫格图的色调/风格贴近参考图。
            global_prompt += (
                f"画风参考只继承色调、光线、材质与整体气质，使全片视觉一致：{style_reference_summary}。"
                "不复制参考图的具体背景、构图、文字或事件。"
            )
        specs = self._music_mv_shot_specs()
        # 按镜头类型分组：character(绑定身份)/scene(纯场景)/special(细节/背影)。
        type_pool = {
            kind: [item for item in specs if item[3] == kind]
            for kind in ("character", "scene", "special")
        }
        seed = int.from_bytes(hashlib.sha256(f"{script}|{duration}".encode()).digest()[:8], "big")
        rng = random.Random(seed)
        # 类型：每4镜 = [人物,人物,人物,场景/细节(随机)]，人物约占75%（第三步据类型判断绑定）。
        for i, shot in enumerate(base):
            pos = i % 4
            shot_type = "character" if pos in (0, 1, 2) else rng.choice(("scene", "special"))
            shot["shot_type"] = shot_type
        if mv_vocal_start_second is not None:
            first_singing = next((s for s in base if not s.get("mv_instrumental")), None)
            if first_singing is not None:
                first_singing["shot_type"] = "character"
        # 计时：人物约7s、场景/细节约4.5s，缩放对齐总时长；让场景/细节短一些、人物镜头更多更足。
        # 前奏镜头（用户填的起唱时间，或自动检测出的人声起点）已经占住 [0, 前奏结束]，
        # 必须原样保留，只把"开唱之后"的镜头缩放到剩余时长，否则前奏边界会被冲掉。
        intro_shots = [s for s in base if s.get("mv_instrumental")]
        if mv_vocal_start_second is None:
            intro_end = float(intro_shots[-1]["end"]) if intro_shots else 0.0
            if intro_shots:
                # 自动识别出的前奏同样让第一个跟唱镜头落在人物镜头上（露脸开唱）。
                first_singing = next((s for s in base if not s.get("mv_instrumental")), None)
                if first_singing is not None:
                    first_singing["shot_type"] = "character"
            body = [s for s in base if not s.get("mv_instrumental")]
            targets = [7.0 if s["shot_type"] == "character" else 4.5 for s in body]
            total_target = float(sum(targets)) or 1.0
            scale = max(0.0, duration - intro_end) / total_target
            cur = intro_end
            for shot, target in zip(body, targets):
                d = round(target * scale, 3)
                shot["start"] = round(cur, 3)
                shot["duration"] = d
                cur += d
                shot["end"] = round(cur, 3)
        if instrumental_spans:
            # 间奏/尾奏对齐：把 ≥4 秒的纯音乐区间吸附成独立镜头，否则间奏被两个跟唱
            # 镜头劈开后，两边各带一点人声都不会被判成闭口，那几秒仍会跟着音乐动嘴。
            # 没有间奏/尾奏的歌（前奏直接接唱）边界不变。
            base = align_instrumental_gaps(base, instrumental_spans)
        # 每类镜头做一张"按歌曲打乱的序列"，循环取用：保证同一类内不重复，直到用完一轮，
        # 避免细节特写总抽到同一个(如全是手部)，同时相邻镜头、各类型内部都更丰富。
        pools = {kind: list(items) for kind, items in type_pool.items()}
        for kind in pools:
            rng.shuffle(pools[kind])
        cursor = {kind: 0 for kind in pools}
        for shot in base:
            shot_type = shot["shot_type"]
            pool = pools[shot_type]
            spec = pool[cursor[shot_type] % len(pool)]
            cursor[shot_type] += 1
            shot["static_prompt"] = self._music_mv_static_prompt(shot, spec, shot_type, medium, subject_description)
        shots = base
        return global_prompt, shots

    def _music_mv_shot_specs(self) -> list[tuple[str, str, str, str]]:
        """音乐MV镜头类型：(标签, 主体/构图描述, 动作/情绪描述, 类型)。
        character=人物镜头(绑定身份)；scene=纯场景(不绑定)；special=细节/背影(不绑定，无人物正脸)。
        人物镜头含多种景别(半身/中景/近景/特写/转身)，细节特写又分多种(手部/指尖/麦克风/步履/衣物/乐器局部)，保证画面不单调。"""
        return [
            ("歌手生活场景半身", "歌手在真实生活场景中的半身特写(腰部以上)，侧脸或背影，不看镜头", "自然行走或停顿，若有所思，光线柔和，画面像电影截图", "character"),
            ("录音棚录歌半身", "歌手坐在/站在录音棚麦克风前的半身特写，不看镜头", "专注演唱，手扶耳机或麦克风，灯光明暗交错", "character"),
            ("歌手面部特写", "歌手面部近景/特写，正脸或微侧脸，可微微看向镜头", "情绪饱满地演唱，眼神有故事，唇部呼吸感", "character"),
            ("嘴唇/面部特写", "歌手嘴唇与下半脸近景特写", "正在深情歌唱，口型清晰，光影在脸部流动", "character"),
            ("乐器弹奏半身", "歌手弹奏钢琴/吉他/架子鼓等乐器的半身特写", "双手演奏，专注投入，不看镜头", "character"),
            ("伴舞/其他角色", "歌手与伴舞/其他角色同框的中近景", "多人律动、走位或互动，形成音乐MV群像", "character"),
            ("歌手看向镜头半身", "歌手半身特写并正对/微侧对镜头", "直视镜头演唱，像在面对面唱给观众听", "character"),
            ("律动/舞蹈半身", "歌手随音乐节奏律动或起舞的半身特写", "动作有节奏感，肢体舒展，充满动感", "character"),
            ("歌手中景穿行", "歌手在场景中的中景镜头(膝上至腰上)，边走边唱或驻足", "人物在场景中移动，镜头保持或轻随，画面有叙事感", "character"),
            ("歌手近景侧脸", "歌手近景(胸上)侧脸或微侧，不看镜头", "安静演唱或停顿，光影在脸部流动", "character"),
            ("歌手半转身回眸", "歌手半身，侧身再回眸，可微看镜头", "转身瞬间回望，情绪转折", "character"),
            ("场景空镜", "纯环境/场景近景特写，画面中无人物、无人物脸部", "如夜晚草坪、街道、房间、车窗外的城市氛围", "scene"),
            ("场景氛围特写", "场景细节/氛围特写，无人物人物脸部", "如雨滴、灯光、飘动的窗帘、烟尘、水汽等", "scene"),
            ("手部情绪特写", "人物手部近景特写，不出现人物脸部", "攥紧的手、拨弄衣角、握紧拳头等表达情绪", "special"),
            ("指尖划过特写", "人物手指在玻璃/窗面/表面划动的近景特写", "指尖划过留下痕迹，情绪细腻", "special"),
            ("握麦克风特写", "握话筒/具体物件的近景特写", "握紧麦克风的手，投入演唱", "special"),
            ("步履/脚步特写", "人物脚步/鞋部的近景特写", "行走的步态、踩过地面、踏水等", "special"),
            ("衣物质感/配饰细节", "衣物/配饰/造型细节特写", "衣角、领口、发丝、首饰、质感", "special"),
            ("乐器局部特写", "乐器局部近景特写(如琴键/琴弦/鼓面)", "指尖弹奏、鼓棒敲击等局部", "special"),
            ("跟随后背", "人物背影/身后的半身或中近景，不露正脸", "镜头跟随歌手行走或转身，背影有情绪", "special"),
            ("场景切换/剧情", "人物在场景中穿行/转身的叙事性画面，可侧面/背影，不强调正脸", "镜头跟随或横移，画面有故事推进感", "special"),
        ]

    def _music_mv_static_prompt(
        self, shot: dict[str, Any], spec: tuple[str, str, str, str], shot_type: str, medium: str, subject: str
    ) -> str:
        label, composition, action = spec[0], spec[1], spec[2]
        if shot.get("mv_instrumental") and shot_type == "character":
            action = ("角色自然闭口、不演唱，用眼神、姿态与自然连贯的肢体动作（走动、转身、抬手、随节奏轻晃）表现音乐情绪；"
                      "背景环境与其他人物保持自然活动，画面不僵死")
        subj = subject.strip() or "主歌手"
        lyric = str(shot.get("narration") or "").strip()
        camera_line = (
            "镜头与机位：人物镜头，运镜可在分镜首帧构图内做连续镜头运动（缓推/横移/环绕/后拉/俯仰/手持微晃），机位在正/侧/微俯/微仰间变化，不切镜、一镜到底。\n"
            if shot_type == "character" else
            "镜头与机位：固定机位但镜头缓慢拉近(缓推)，无剧烈运镜、不切镜、不跳切，仅按分镜首帧视角与构图取景。\n"
        )
        if shot_type == "scene":
            subject_line = "主体与构图：纯场景/空镜近景或特写，画面中不出现可辨认的人物主体、不出现人物脸部；仅按分镜首帧的场景与氛围构图。\n"
        elif shot_type == "special":
            subject_line = "主体与构图：以局部细节或人物背影为主，不出现人物正脸/可辨认身份；仅按分镜首帧的细节或背影构图。\n"
        else:
            subject_line = (
                f"主体与构图：{composition}，{subj}为主体，可正脸/微侧/侧脸，身份、发型、服装、比例清晰可辨；以半身特写/近景为主，禁止远景大全景。\n"
            )
        return (
            f"类别：{label}\n"
            f"材质与风格：{medium}\n"
            f"{subject_line}"
            + ("口型与表情：人物嘴唇自然闭合、不张口、不作口型（口型由视频阶段按歌曲音频驱动，分镜图只要闭口的静态表情）。\n"
               if shot_type == "character" else
               "口型与表情：不涉及人物口型；画面若含局部手部/物件，保持自然静止或微动态，不作口型。\n")
            + f"动作与情绪：{action}。\n"
            + camera_line
            + f"歌词意境(用作情感与置景参考，不写字幕)：{lyric[:120]}\n"
            + "单格只有一个绝对主视觉，副元素明显更小并围绕主视觉；保持整体色调与风格跨镜头一致；不出现字幕、文字、Logo、水印。"
        )

    def analyze_narrative_shots(
        self,
        shots: list[dict[str, Any]],
        subject_roster: list[dict[str, Any]] | None = None,
        image_paths: list[Path] | None = None,
        pov_mode: bool = False,
    ) -> dict[str, Any]:
        """一次轻量调用判两件事，都写回镜头里（失败就什么都不做，绝不影响拆分）：

        ① **镜头类型**：主角镜头 / 场景（配角）镜头 / 细节镜头 → ``shot["shot_type"]``。
           2026-10-01 用户需求：文案明明在讲别人或讲环境时，第二步却总把主角画进去、
           第三步还把主角身份图挂上。判定结果后面被中文/英文提示词、生图、出视频共用
           （scene/special 自动不绑主角）。失败时保持原来的按位置排布。

        ② **主体归因**（只在项目里有"起了名字的主体"时做）：这一镜的文案实际涉及哪几位主体
           → ``shot["matched_subjects"]``。用户需求："穿越文里主角常被写成'你/我/主公'，
           光靠逐字匹配认不出来"。这里把主体名单（名字+别名）连同**主体图**一起交给模型，
           让它看着整份脚本逐镜归因；第二步挂图 / 第三步绑图直接用它。
           归因结果配 ``project.subject_attribution_key``（= subject_signature）判断是否过期。
        """
        if not shots or not self.configured():
            return {"types": 0, "attributed": False}
        roster = [
            entry for entry in (subject_roster or [])
            if str(entry.get("name") or "").strip()
        ]
        lines: list[str] = []
        for position, shot in enumerate(shots, start=1):
            narration = " ".join(str(shot.get("narration") or "").split())
            title = " ".join(str(shot.get("title") or "").split())
            lines.append(f"{position}. {title} | {narration}"[:240])
        system_parts = [
            "你是漫剧分镜类型判定员。用户会给你一部漫剧按时间顺序排列的每个镜头（编号. 标题 | 旁白）。"
            "请只根据这一镜自己的旁白，判断它属于下面哪一类：\n"
            "- character：这一镜的主体是叙事主角本人（第一人称叙述者，或明确在讲主角的动作与处境）。\n"
            "- scene：这一镜的主角不上镜：画面重点是没有主角的环境、地点、时代氛围，或焦点是其他人物（配角、路人、群体）。\n"
            "- special：这一镜是细节特写或主观视角（物件、手部、脚印、眼神、鸟瞰或第一人称 POV），主角不需要全身或正脸。\n"
            "判定要求：\n"
            "1. 只按旁白语义判断，不要按序号规律猜测；相邻镜头类型可以连续相同。\n"
            "2. 判断标准是「这一镜的画面主体是谁」，不是「旁白提到了谁」：\n"
            "   - 旁白用「我 / 你」指代主角并且在讲主角自己的动作、感受、遭遇 → character；\n"
            "   - 但如果主角只是旁观者、画面重点是别人（例如「你看着那个司机拍桌子」「一个穿工装的男人满脸不屑」"
            "「老周站起来」），即使句子里出现「你 / 我」，也要判 scene；\n"
            "   - 反过来，主角只是被提到但画面确实是主角自己在做动作，仍判 character。\n"
            "3. 拿不准时一律选 character（宁可选错成主角镜头，也不要让主角无故消失）。\n"
        ]
        if pov_mode:
            system_parts.append(
                "本片已开启严格全程第一人称 POV。主叙事主角就是摄影机视点，不是画面内可见角色："
                "任何镜头都不能安排主角正脸、背影、后脑、肩背、倒影、肖像或第三人称全身/半身；"
                "动作需要时可以出现符合已明确主角物种的局部肢体，也可以完全不出现身体。"
                "镜头类型只描述主观视点里看到的事件：看环境是 scene，看物件/手部/局部是 special，"
                "事件围绕主角但画面仍只呈现他眼前所见时可以保留 character。"
                "不要因为类型叫 character 就画出第三人称主角。\n"
                "另外判断叙述者自身最明确的物种、形态或身份，只依据叙述者自己的明确自称、身份、经历和身体线索；"
                "旁白里其他人物、配角和模板示例都不能作为叙述者物种的依据。无法可靠判断时留空字符串。"
            )
        json_shape = (
            '只输出严格 JSON：{"types":["character","character",...],"pov_subject":"叙述者明确身份，无法判断则空字符串"}，'
            "types 数组长度必须等于镜头数量，不要输出任何其它内容。"
            if pov_mode else
            '只输出严格 JSON：{"types":["character","character",...]}，数组长度必须等于镜头数量，不要输出任何其它内容。'
        )
        if roster:
            roster_text = "、".join(
                str(entry["name"]) + (
                    f'（别名：{"、".join(str(alias) for alias in entry.get("aliases") or [])}）'
                    if entry.get("aliases") else ""
                )
                for entry in roster
            )
            if image_paths:
                system_parts.append(
                    "附件是这份名单里主体的参考图（顺序与名单一致）。"
                    "可以用它们判断某个主体是人、动物还是物件，从而判断「他/她/它」这类指代指的是谁。"
                )
            system_parts.append(
                "还要判断每一镜的文案实际涉及下面哪几位主体（**只能从这份名单里选，按名单原样输出名字**）："
                f"{roster_text}。\n"
                "要求：\n"
                "a. 判断依据是「这一镜的画面里到底出现谁」，不是「旁白提到了谁」；\n"
                "b. 用「你 / 我 / 他 / 她 / 它 / 主公」这类代词或别名指代某位主体，并且画面焦点确实是该主体时，才列出该主体；\n"
                "c. 主角只是在旁边看着别人、画面重点是别人（例如「你看着那个司机拍桌子」「一个穿工装的男人满脸不屑」）时，"
                "不要列出主角；\n"
                "d. 只是顺带出现的背景人群、路人、群众不算；\n"
                "e. 拿不准就不要列；一位都不涉及就输出空数组；\n"
                "f. 每镜的数组长度可以为 0，不要为了凑数把不相干的主体写进去。"
            )
            if pov_mode:
                system_parts.append(
                    "POV模式补充：名单已排除作为镜头视点的主叙事主角。只列出真正从主角视线中可见的其他主体；"
                    "不要因为旁白说“我看到/我遇到”就把镜头视点本人列入可见主体。"
                )
            json_shape = (
                "只输出严格 JSON："
                + (
                    '{"types":["character","character",...],"subjects":[["主体名",...],["主体名"],...],"pov_subject":"叙述者明确身份，无法判断则空字符串"}，'
                    if pov_mode else
                    '{"types":["character","character",...],"subjects":[["主体名",...],["主体名"],...]}，'
                ) +
                "两个数组长度都必须等于镜头数量，子数组只放上面名单里的名字，不要输出任何其它内容。"
            )
        system = "\n".join(system_parts) + json_shape
        user = "镜头列表：\n" + "\n".join(lines)
        max_tokens = max(600, min(6000, 60 * len(shots) + 300))

        def _ask(images_: list[Path] | None) -> dict[str, Any]:
            data = _extract_json(self.chat(
                system, user, temperature=0.05, max_tokens=max_tokens,
                # 分类任务不需要长思考：glm 这类推理模型会把预算花在隐藏思考上
                #（用户账单：一次 $0.004~0.010、输出上千 token），关掉后正文一样完整。
                concurrency_mode="bulk", images=images_ or None, no_thinking=True,
            ))
            if not isinstance(data, dict):
                return {}
            types_value = data.get("types")
            if not isinstance(types_value, list) or len(types_value) != len(shots):
                return {}
            return data

        # 先带主体图判一次（能区分"他/她/它"到底指谁）；图不可用或结果不合法就退回纯文本。
        data: dict[str, Any] = {}
        attempts = ([image_paths] if image_paths else []) + [None]
        for attempt in attempts:
            try:
                data = _ask(attempt)
            except Exception:
                data = {}
            if data:
                break
        if not data:
            return {"types": 0, "attributed": False}

        applied = 0
        for shot, value in zip(shots, data["types"]):
            shot_type = str(value or "").strip().lower()
            if shot_type not in {"character", "scene", "special"}:
                continue
            shot["shot_type"] = shot_type
            applied += 1

        attributed = False
        subjects_value = data.get("subjects")
        if roster and isinstance(subjects_value, list) and len(subjects_value) == len(shots):
            known = {str(entry["name"]) for entry in roster}
            for shot, value in zip(shots, subjects_value):
                if not isinstance(value, list):
                    continue
                shot["matched_subjects"] = [str(item) for item in value if str(item) in known]
            attributed = True
        pov_subject = ""
        if pov_mode:
            pov_subject = " ".join(str(data.get("pov_subject") or "").split()).strip()[:120]
            if pov_subject.lower() in {"unknown", "none", "null", "未知", "无法判断", "不确定"}:
                pov_subject = ""
        return {"types": applied, "attributed": attributed, "pov_subject": pov_subject}

    def _enrich_narrative_plan(
        self,
        script: str,
        duration: float,
        pauses: list[float],
        style_mode: str,
        style_description: str,
        style_reference_summary: str,
        subject_description: str,
        *,
        silences: list[tuple[float, float]] | None = None,
        subject_names: list[str] | None = None,
        subject_roster: list[dict[str, Any]] | None = None,
        subject_images: list[Path] | None = None,
        pov_mode: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        shots = plan_local(script, duration, pauses, silences=silences)
        assign_shot_types(shots)
        # 2026-10-01：一次轻量调用同时判"镜头类型"和"这一镜涉及哪几位主体"（归因）。
        # 失败或没配模型时什么都不写，保持上面按位置排布的默认结果，绝不阻断拆分。
        analysis = self.analyze_narrative_shots(
            shots, subject_roster=subject_roster, image_paths=subject_images, pov_mode=pov_mode,
        )
        # 分段与旁白文字完全交给 plan_local（切点吸附到真实停顿、文字按“说话时间”投影），
        # 与互动数字人保持一致；不再按“场景/人物/特殊”重排时长，避免切在半句上导致画面比旁白快一拍。
        inferred_pov_subject = (
            str(analysis.get("pov_subject") or "").strip()
            if pov_mode else
            ""
        )
        subject = subject_description.strip() or (
            inferred_pov_subject or _NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH
            if pov_mode else
            "旁白中的第一人称叙事主体"
        )
        medium = (
            "背景为电影级写实环境；主体严格按人物参考图原画风呈现（若提供参考图），不改成真人或整体插画。"
            if style_mode == "live_action" else
            "背景为统一的电影感漫画插画；主体严格按人物参考图原画风呈现（若提供参考图），不改成真人或整体插画。"
        )
        first_person_clause = (
            _NARRATIVE_POV_ZH
            if pov_mode else
            "第一人称只表示故事由该主体经历和讲述，不强制主观视角；镜头可在特写、跟拍、广角、俯拍和宏观尺度间变化。"
        )
        if pov_mode:
            first_person_clause += (
                "遵循用户已经交代的事件与场景，不额外扩写血液、创口或人体组织细节；危险场面采用非血腥的构图与反应表达。"
                "不擅自新增地点、时段、角色或随身道具，不把其他人物持有的物品移给视点主角。"
            )
        identity_clause = (
            "跨镜头保持其他可见主体的物种、形态、颜色、材质和关键识别特征一致；"
            "主叙事主体本人不得作为可见角色出现，只作为镜头视点。"
            if pov_mode else
            "跨镜头保持主体的物种、形态、颜色、材质和关键识别特征一致；"
        )
        global_prompt = (
            f"{medium}。叙事主体：{subject}。{('整体画风：' + style_description + '。') if style_description else ''}"
            f"{first_person_clause}{identity_clause}若主体有人类服装、动物饰件或随身装备，"
            "其款式、内外层组合、颜色、纹样、材质、配饰和穿戴方式必须全程一致。允许同一套服装随剧情逐步变脏、湿润或破损，"
            "但不得换装、改色或凭空增减衣物与装备；时代、地点和天气随文案推进而变化，"
            "每个镜头呈现一个明确的新事件；具体题材、时代与场景完全依据旁白语义而定，不预设任何题材或年代。"
            "禁止任何角色看镜头口播；所有可见角色始终自然闭口，嘴唇合拢、下颌不做发音动作。剧情确有交谈、争执、呼喊或群体交流时，"
            "只通过眉眼、头部朝向、手势、身体重心、人物距离和相互视线表现，不得出现口型。画面禁止字幕、标题、气泡、界面文字、Logo和水印。"
        )
        if style_reference_summary:
            global_prompt += (
                f"画风参考只继承色调、光线、材质和绘制语言：{style_reference_summary}。"
                "不得复制参考图的具体背景、构图、文字或事件。"
            )

        def fallback(shot: dict[str, Any]) -> str:
            if pov_mode:
                return (
                    "主体与状态：主叙事主体是镜头视点，不出现其正脸、背影、肩背或第三人称身体；"
                    "只有动作需要时才允许符合主角物种的局部肢体进入画面。\n"
                    f"环境与时代：依据“{shot['narration']}”设计主角眼前所见的具体地点、时代、天气和空间关系。\n"
                    "关键事件：用一个静止瞬间表现当前视线中最重要的对象、人物反应、发现或变化。\n"
                    "构图与镜头：眼平第一人称主观视角，其他人物可以正常入镜并看向镜头，不能偷换成无人空镜或旁观者视角。\n"
                    "禁用项：无主角露脸、无第三人称背影、无旁观者机位、无对白口型、无字幕文字、无水印。"
                )
            return (
                f"主体与状态：{subject}在本段事件中的形态与处境保持清晰可辨。\n"
                f"环境与时代：依据“{shot['narration']}”设计一个具体地点、时代、天气和空间尺度。\n"
                "关键事件：用一个静止瞬间表现本段最重要的动作、发现或变化，不使用先后过程词。\n"
                "构图与镜头：电影叙事关键帧，主体和环境关系明确，景别与上一镜形成变化。\n"
                "禁用项：无对白口型、无主持人展示、无字幕文字、无气泡、无Logo、无水印。"
            )

        for shot in shots:
            shot["static_prompt"] = fallback(shot)
        if not self.configured():
            return global_prompt, shots

        system = (
            "你是电影漫剧分镜师。把旁白转换成可拍摄的无对白叙事关键帧。主体可以是人、动物、植物、种子或物体。"
            + (
                _NARRATIVE_POV_ZH +
                "POV镜头里的其他人物可以与镜头对视，但不得呈现主角本人的脸或背影。"
                if pov_mode else
                "第一人称是叙事身份而非强制主观镜头。"
            ) +
            "禁止角色看镜头口播；所有可见角色始终自然闭口，嘴唇合拢、下颌不做发音动作。"
            "交谈、争执、呼喊或群体反应只通过眉眼、头部朝向、手势、重心、距离和视线表现，同时避免站桩和面无表情。禁止字幕、文字、气泡、Logo、水印和主持人讲解构图。"
            "相邻镜头默认发生在同一连续时空：继承上一镜的地点区域、地貌、植被或建筑地标、天气、时段、光源方向、色温和空气状态。"
            "只有旁白明确写出到达另一地点、时间流逝或天气变化时才允许改变；即使进入相邻的新地貌，也必须保留上一镜可辨认的连接地形或地标，不能无交代跳变。"
            "当提供主角主体参考图视觉指纹时，绝对禁止为主角另写外貌、时代服装、换装或新装备；只写主角动作、姿态、视线、表情和处境。"
            "配角、路人及其他生物可以按剧情自由设计，不能把主角参考图的脸或服装复制给配角。"
        )
        def create_static(shot: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            position = shots.index(shot)
            previous_narration = shots[position - 1].get("narration", "") if position > 0 else "这是首镜"
            next_narration = shots[position + 1].get("narration", "") if position + 1 < len(shots) else "这是末镜"
            shot_type = shot_type_of(shot)
            type_rule = {
                "scene": (
                    "本镜是场景/环境镜头：以环境为主体（街道、建筑、地貌、天空等），画面里不锁定主角正脸或主角服装，"
                    "可有背景人物与场景元素，靠环境气氛交代故事，主角处于远景或不上镜。"
                ),
                "special": (
                    "本镜是特殊镜头：物体特写、人物眼神特写、动作局部特写或第一人称 POV 视角，用细节或主观动机画面制造张力，"
                    "不要求主角全身或正脸。"
                ),
                "character": (
                    "本镜是人物镜头：以主角为主体，明确姿态、动作、视线、表情与处境。"
                ),
            }.get(shot_type, "本镜是人物镜头：以主角为主体。")
            if pov_mode:
                type_rule = (
                    "本镜保持严格第一人称 POV。摄影机是主叙事主角双眼，主角本人不可见；"
                    "画面只描写主角眼前看到的场景、其他人物、动物、物件和空间关系。"
                    "类型只用于决定事件重心，不能把 character 解释成第三人称主角出镜。"
                )
            user = (
                f"叙事主体：{subject}\n上一镜旁白：{previous_narration}\n本镜旁白：{shot['narration']}\n下一镜旁白：{next_narration}\n全局连续性：{global_prompt}\n"
                f"镜头类型：{shot_type}。{type_rule}\n"
                "输出严格 JSON，不要 Markdown："
                f'{{"index":{shot["index"]},"title":"8至18字事件标题",'
                '"static_prompt":"主体与状态：...\\n环境与时代：...\\n关键事件：...\\n构图与镜头：...\\n禁用项：无看镜头口播、无字幕文字气泡、无Logo水印。"}}。'
                "这是单张静态画面，只描写一个决定性瞬间；必须具体写出地点、主体动作/状态、环境威胁或发现和镜头景别。"
                + (
                    "本镜必须从主角双眼向外看：不画主角正脸、背影、肩背、倒影或第三人称身体；"
                    "只有动作需要时画符合主角物种的局部肢体，其他人物可以出现在视线中。"
                    if pov_mode else ""
                )
                + "若本镜旁白没有明确转场或时间变化，环境与时代必须延续上一镜，尤其不得在丛林、平原、室内之间或白天、阴天、黄昏、夜晚之间无理由跳变。"
                + (
                    "主体与状态栏写的是镜头视点所见：不得把主叙事主角写成可见人物；只写其他可见人物的表情与动作，"
                    "以及动作需要时出现的符合主角物种的局部肢体。"
                    if pov_mode else
                    "主体与状态栏只能写参考图主角的动作、姿态、视线、表情、污渍/湿润/破损程度，不得写主角年龄、脸、发型、衣服款式、颜色、材质、鞋或配饰。"
                )
                + (
                    "例外：本镜旁白明确写了主体处于另一个时期或形态（例如幼年、长大后、破壳、蜕变）——"
                    "这时\"主体与状态\"要写出该时期的体型、年龄特征和当时的衣装，但面部/物种识别特征必须延续同一主体。"
                    if shot_period_shift(
                        shot,
                        subject_names,
                        include_generic_anchors=not pov_mode,
                        require_anchor_nearby=pov_mode,
                    ) else ""
                )
            )
            try:
                data = _extract_json(self.chat(
                    # 2026-10-01：每个镜头一次调用（第一步 26 镜就是 26 次），glm 的隐藏思考
                    # 让每次账单 $0.004~0.010，是"第一步到第二步太贵"的主因。这里关掉思考。
                    system, user, temperature=0.35, max_tokens=12000, concurrency_mode="bulk",
                    no_thinking=True,
                ))
            except Exception:
                return int(shot["index"]), None
            return int(shot["index"]), data if isinstance(data, dict) else None

        with ThreadPoolExecutor(max_workers=min(64, max(1, len(shots)))) as pool:
            results = dict(future.result() for future in as_completed([pool.submit(create_static, shot) for shot in shots]))
        for shot in shots:
            item = results.get(int(shot["index"])) or {}
            value = _clean_model_text(str(item.get("static_prompt") or ""))
            if value and all(label in value for label in ("主体与状态", "环境与时代", "关键事件", "构图与镜头", "禁用项")):
                shot["title"] = _clean_model_text(str(item.get("title") or shot["title"]))[:32]
                shot["static_prompt"] = value
        return global_prompt, shots

    def describe_style_reference(self, path: Path) -> str:
        if not path.is_file():
            return ""
        objective = self.objective_style_reference(path)
        if not self.configured():
            return objective
        system = (
            "你是视觉风格分析师。只提取画风，不复述图片内容。输出一段不超过180字的中文风格指纹，"
            "只描述色板、光线、材质、真实/插画混合方式、图形语言、空间层次和字体气质。"
            "用户消息中的客观像素统计是最高优先级证据，输出不得与它矛盾。"
        )
        user = (
            f"客观像素统计：{objective}\n"
            "分析这张画风参考图。禁止提到其中具体人物、动物、物品、文字、行业主题、背景地点或画面构图；"
            "后续新画面只能继承风格和色调，不能复制内容。只输出风格指纹。"
        )
        try:
            model_detail = _clean_model_text(
                self.chat(system, user, temperature=0.1, images=[path], vision=True, max_tokens=2000)
            )[:360]
        except Exception:
            return objective
        return f"{objective}；视觉模型补充：{model_detail}"[:720]

    def narrative_shot_render_prompt(self, project: dict[str, Any], shot: dict[str, Any]) -> str:
        """Remove LLM-invented protagonist wardrobe before sending a referenced shot to image generation."""
        raw = str(shot.get("static_prompt") or "").strip()
        if narrative_pov_mode(project):
            # In POV mode the protagonist identity image is intentionally not
            # attached by jobs._storyboard_reference_plan, so a style image is #1.
            style_number = 1 if project.get("style_reference") else None
            style_guard = (
                f"参考图{style_number}只提供画风、色调、材质与光线，不得把其中人物当作本格角色。"
                if style_number else ""
            )
            return (
                f"{_NARRATIVE_POV_ZH}"
                f"镜头所属主角：{str(project.get('subject_description') or _NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH).strip()}。"
                f"{style_guard}"
                "以下原分镜文字中若要求主角以第三人称出镜、露脸、背影或肩背，一律按POV约束改写为主角双眼所见；"
                "不得因此改掉旁白事件、地点、其他人物或关键物件。"
                f"本镜旁白语义：{str(shot.get('narration') or '').strip()}。"
                f"{raw}"
            ).strip()
        if not project.get("character_reference"):
            return raw
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        has_subject_line = any(line.startswith("主体与状态") for line in lines)
        # Generated narrative prompts use a dedicated protagonist line. Drop
        # that whole line because it may contain a complete but invented
        # wardrobe. For legacy/unlabelled text, rely on narration instead of
        # forwarding an untrusted appearance description to image generation.
        if shot.get("static_prompt_format") == "narrative_freeform_v1":
            # This format is generated with an explicit ban on describing the
            # referenced protagonist's appearance or wardrobe, so its concrete
            # scene, action, composition and lighting prose is safe to retain.
            remainder = lines
        else:
            remainder = [line for line in lines if not line.startswith("主体与状态")] if has_subject_line else []
        # 2026-10-04 修：主角参考图的编号必须按**真正挂图顺序**算 —— 以前这里写死"参考图1"，
        # 项目带画风参考图时 1 号其实是画风图（画风图里常常有人物），模型就照画风图里的人
        # 去画主角（异形项目第 9 组整组变成明代官员，根源就在这里：一格说"主角取自参考图1"，
        # 另一处又说"主体权威是参考图2"，两句互相打架，时对时错）。
        reference_numbers = {
            field: position + 1
            for position, field in enumerate(storyboard_reference_order(project))
        }
        character_number = reference_numbers.get("character_reference", 1)
        # 只有项目真的挂了画风图，才谈"画风图编号"，否则会凭空多出一句守卫。
        style_number = reference_numbers.get("style_reference") if project.get("style_reference") else None
        locked = (
            f"主角的物种/形态、头部与身体结构、面部或面甲形态、材质、颜色、服装与装备只取自参考图{character_number}，最高优先级。"
            "主角不是人类时（异形、动物、机器人、物品等）必须保持它本来的形态，不得画成人类、不得给它加头发或衣服；"
            "主角有服装或装备时保持同一整套，没有就保持原本的形态与材质。"
        )
        # 画风参考图只能提供画风：不写这一句，模型会顺手把画风图里的人物当角色用。
        style_guard = (
            f"参考图{style_number}只提供画风、色调、材质与光线，不得把其中的任何人物、生物或角色当作本格的角色来源或主角样貌。"
            if style_number else ""
        )
        narration = str(shot.get("narration") or "").strip()
        shot_type = shot_type_of(shot)
        type_prefix = (
            "本镜是场景/环境镜头：重点是环境本身，不要把主角当作主体，可安排其他人物与街道、建筑、地貌等场景元素，"
            "不得出现主角正脸或主角外形特写；用环境气氛交代故事。"
            if shot_type == "scene" else
            "本镜是特殊镜头：聚焦物体特写、人物眼神特写、动作局部特写或第一人称 POV 视角，"
            "用某个细节或主观动机画面制造张力，不要求出现主角全身或正脸。"
            if shot_type == "special" else
            f"{locked} 主角必须保持参考图里的同一种形态与外观（有服装或装备就保持同一整套，没有就保持原本的形态与材质），"
            "不得换成符合时代或环境的服装，也不得换成人类。泥污、湿润、破损和战损只能覆盖在原有外形与服装上；"
            "其他人物服装可以自由设计，且不得继承主角的外形或服装。"
        )
        action_tail = (
            "本镜按环境/细节本身组织画面，不强制主角动作与处境。"
            if shot_type in {"scene", "special"} else
            "主角动作与处境按本镜表现。"
        )
        return (
            f"{style_guard}{type_prefix}"
            f"本镜旁白语义：{narration}。{action_tail} "
            + " ".join(remainder)
        ).strip()

    @staticmethod
    def narrative_safety_retry_prompt(prompt: str, retry_number: int = 1) -> str:
        """Keep the narrative event while removing wording often over-blocked by image audits."""
        replacements = {
            "拼命逃生": "迅速撤离到安全区域",
            "不顾一切": "快速而谨慎",
            "火海边缘": "远离林火的安全区域",
            "咆哮火墙": "远处明亮的林火带",
            "火墙": "远处林火带",
            "烧焦破损": "沾有少量烟灰",
            "烧焦痕迹": "少量烟灰痕迹",
            "擦破痕迹": "泥水痕迹",
            "碎骨": "浅色岩石碎片",
            "捕食者": "大型生物",
            "死死锁定": "专注看向",
            "巨大黑影正缓缓向上游动逼近": "远处大型生物轮廓缓慢游动，与主角保持安全距离",
            "巨大黑影，慢慢朝你游了过来": "远处大型生物轮廓缓慢游动",
            "黑影逼近": "远处轮廓移动",
            "追迫威胁": "远处未知动静",
            "威胁": "未知动静",
            "惊恐": "警觉",
            "恐惧": "紧张",
        }
        sanitized = str(prompt)
        for source, target in replacements.items():
            sanitized = sanitized.replace(source, target)
        return (
            f"CONTENT-SAFETY RETRY {max(1, retry_number)}. Every human is clearly an adult age 25 or older and fully clothed in ordinary non-revealing clothing. "
            "Create a family-safe adventure storyboard: no nudity, sexualization, fetish framing, underwear emphasis, gore, blood, wounds, burns, corpses, bones, dismemberment, drowning, animal attack, bodily contact with danger, or graphic suffering. "
            "Show suspense only through facial alertness, distant environmental scale and safe separation. Fire and creatures remain visibly far from the protagonist; the protagonist is unharmed and in control. "
            + sanitized
        )

    def objective_style_reference(self, path: Path) -> str:
        """Extract deterministic tone/color evidence so vision prose cannot invert a style."""
        if not path.is_file():
            return ""
        with Image.open(path) as source:
            image = source.convert("RGB").resize((64, 64), Image.Resampling.BOX)
            pixels = list(image.getdata())
            luminance = [0.2126 * red + 0.7152 * green + 0.0722 * blue for red, green, blue in pixels]
            mean_luminance = sum(luminance) / len(luminance)
            variance = sum((value - mean_luminance) ** 2 for value in luminance) / len(luminance)
            contrast_value = variance ** 0.5
            dark_ratio = sum(value < 80 for value in luminance) / len(luminance)
            bright_ratio = sum(value > 190 for value in luminance) / len(luminance)
            saturation = sum(
                (max(pixel) - min(pixel)) / max(pixel) if max(pixel) else 0.0
                for pixel in pixels
            ) / len(pixels)
            quantized = image.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
            palette = quantized.getpalette() or []
            dominant: list[str] = []
            for _count, index in sorted(quantized.getcolors() or [], reverse=True)[:5]:
                offset = index * 3
                if offset + 2 < len(palette):
                    dominant.append("#{:02X}{:02X}{:02X}".format(*palette[offset:offset + 3]))

        tone = "暗调" if mean_luminance < 90 else "明亮调" if mean_luminance > 175 else "中等明度"
        contrast = "高对比" if contrast_value > 62 else "中等对比" if contrast_value > 38 else "低对比"
        chroma = "高饱和" if saturation > 0.48 else "中等饱和" if saturation > 0.25 else "低饱和"
        palette_text = "、".join(dominant) or "未提取"
        return (
            "客观图像统计（最高优先级）："
            f"{tone}，平均亮度{mean_luminance:.0f}/255，暗部占比{dark_ratio:.0%}，亮部占比{bright_ratio:.0%}，"
            f"{contrast}、{chroma}，主色{palette_text}。任何文字风格描述都不得把这些明暗、对比、饱和度和主色反转"
        )

    def refresh_static_prompts(
        self,
        project: dict[str, Any],
        shot_indices: list[int] | None = None,
    ) -> int:
        """Rewrite saved-project static prompts without replacing approved images."""
        if project.get("module_type") == "narrative_comic":
            selected = {int(value) for value in (shot_indices or [])}
            targets = [shot for shot in (project.get("shots") or []) if not selected or int(shot["index"]) in selected]
            if not targets:
                return 0
            subject = str(project.get("subject_description") or "").strip() or (
                _NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH
                if narrative_pov_mode(project) else
                "旁白中的第一人称叙事主体"
            )
            medium = "电影级写实" if project.get("style_mode") != "illustration" else "电影感漫画插画"
            global_prompt = _strip_legacy_narrative_pov_guidance(
                str(project.get("global_prompt") or "")
            )
            pov = narrative_pov_mode(project)
            if pov:
                global_prompt = (
                    global_prompt.replace(
                        "第一人称只表示故事由该主体经历和讲述，不强制主观视角；镜头可在特写、跟拍、广角、俯拍和宏观尺度间变化。",
                        "",
                    ).strip()
                    + _NARRATIVE_POV_ZH
                )
            style_description = str(project.get("style_description") or "").strip()
            style_fingerprint = str(project.get("style_reference_summary") or "").strip()
            has_reference = bool(project.get("character_reference"))
            # 主角编号同样按真实挂图顺序算（带画风参考图时主角是 2 号，写死 1 号会把
            # 画风图里的角色当成主角，2026-10-04 与 narrative_shot_render_prompt 一起修）。
            reference_numbers = {
                field: position + 1
                for position, field in enumerate(storyboard_reference_order(project))
            }
            character_number = reference_numbers.get("character_reference", 1)

            def fallback(shot: dict[str, Any]) -> str:
                narration = str(shot.get("narration") or "本段旁白事件").strip()
                if pov:
                    return (
                        f"{medium}第一人称主观视角叙事关键帧，画面凝固在“{narration}”中主角双眼所看到的最具视觉张力的瞬间。"
                        "主叙事主角是镜头视点，不出现其正脸、背影、肩背、倒影、肖像或第三人称身体；"
                        "只有动作需要时才允许符合主角物种的局部肢体进入画面，其他人物可从主角视线中正常入镜并看向镜头。"
                        "主体与状态、地点、天气、光线、材质和前中后景都必须属于主角此刻亲眼所见的空间；"
                        "保持眼平主观视角，不得偷换成无人空镜、旁观者、航拍、监控或第三人称跟拍构图。"
                        "所有可见角色自然闭口、不做口型；不得出现主持人展示、字幕、标题、气泡、界面文字、Logo或水印。"
                    )
                return (
                    f"{medium}叙事关键帧，画面凝固在“{narration}”最具视觉张力且可被单张图片清楚表达的瞬间。"
                    f"{subject}位于一个与本段事件吻合的具体时代和地点中，以明确的姿态、视线与表情回应眼前事件；"
                    "前景、中景与背景共同交代空间尺度和环境关系，镜头机位、景别与透视具有电影叙事感。"
                    "天气、空气介质、地表材质、既有物体和环境细节清晰可信，主光方向、色温、阴影、曝光与整体色板统一，"
                    "只表现一个静止瞬间；所有可见角色自然闭口、不做口型，人物交流只通过眉眼、对视、头部朝向、手势、姿态和距离表现，且不得看镜头口播，"
                    "不得出现主持人展示、字幕、标题、气泡、界面文字、Logo或水印。"
                )

            if self.configured():
                system = (
                    "你是电影漫剧分镜摄影师。把每段旁白重构成一段自由、具体、可直接用于生图的中文电影分镜提示词。"
                    "static_prompt 必须是自然连贯的描述，不得使用‘主体与状态、环境与时代、关键事件、构图与镜头、禁用项’"
                    "等栏目标题，不得写成表格、清单、模板或创作建议。只描写一个决定性静止瞬间，不能使用先、随后、然后、最后等过程词。"
                    "必须具体交代主体此刻的姿态、动作、视线和表情，真实地点与时代，地表和环境材质，前中后景关系，景别、机位、镜头感，"
                    "主光方向、色温、阴影、曝光、空气感和色板；所有内容必须能在一张图片中同时成立。"
                    "连续镜头必须维护同一份场景状态：后一镜默认继承前一镜的地点区域、地貌、植被或建筑地标、天气、时段、主光方向、色温和空气状态。"
                    "旁白没有明确转场或时间推进时，禁止从丛林跳到平原、从室外跳到室内、从阴天跳到夜晚。"
                    "旁白确实进入相邻新地貌时，用可见连接地形、旧地标或同一光线把两镜衔接起来，而不是瞬间换世界。"
                    "禁止任何角色看镜头讲解。所有可见角色始终自然闭口，嘴唇合拢、下颌不做发音动作；交流、争执、呼喊或群体反应只通过明确的眉眼、头部朝向、姿态、手势和相互视线表现，"
                    "闭口不等于冷脸或面无表情；禁止字幕、标题、气泡、界面文字、Logo和水印。"
                )
                if has_reference and not pov:
                    system += (
                        f"主角的物种/形态、外观、材质与服装装备由参考图{character_number}锁定。只能称为‘参考图{character_number}中的主角’并描写其动作、姿态、视线、表情、"
                        "泥污、湿润或破损程度；绝对不要描述或改写主角的年龄、物种/形态、脸或头部结构、发型、服装款式、颜色、材质、鞋、配饰或装备。"
                        "主角不是人类时不要写成人类；主角没有服装时不要给它添加衣服或头发。配角与其他生物可以按剧情具体设计。"
                    )
                if pov:
                    system += (
                        "本片最高优先级开关是严格全程第一人称 POV。" + _NARRATIVE_POV_ZH +
                        "分镜里如果出现主角本人，必须改为主角双眼看到的内容；不能把主角参考图当成本镜可见人物。"
                    )

                all_shots = sorted(project.get("shots") or [], key=lambda item: int(item["index"]))
                shot_positions = {int(shot["index"]): position for position, shot in enumerate(all_shots)}
                target_ids = {int(shot["index"]) for shot in targets}
                configured_groups = project.get("storyboard_groups") or []
                group_specs: list[tuple[int, list[dict[str, Any]]]] = []
                if configured_groups:
                    for group in configured_groups:
                        group_targets = [
                            shot for shot in all_shots
                            if int(shot["index"]) in target_ids
                            and int(shot["index"]) in {int(value) for value in group.get("shot_indices") or []}
                        ]
                        if group_targets:
                            group_specs.append((int(group["index"]), group_targets))
                else:
                    for offset in range(0, len(all_shots), 4):
                        group_targets = [shot for shot in all_shots[offset:offset + 4] if int(shot["index"]) in target_ids]
                        if group_targets:
                            group_specs.append((offset // 4 + 1, group_targets))

                def create_group(group_spec: tuple[int, list[dict[str, Any]]]) -> dict[int, dict[str, Any] | None]:
                    group_index, group_shots = group_spec
                    first_position = shot_positions[int(group_shots[0]["index"])]
                    last_position = shot_positions[int(group_shots[-1]["index"])]
                    preceding = all_shots[first_position - 1] if first_position > 0 else None
                    following = all_shots[last_position + 1] if last_position + 1 < len(all_shots) else None
                    continuity_rows = [
                        {
                            "index": int(shot["index"]),
                            "narration": str(shot.get("narration") or ""),
                            "current_prompt": str(shot.get("static_prompt") or ""),
                        }
                        for shot in group_shots
                    ]
                    user = (
                        f"重构第 {group_index} 组，共 {len(group_shots)} 个连续镜头。\n"
                        f"叙事主体：{subject}\n表现形式：{medium}\n"
                        + (
                            f"全片文案（仅用于判断视点主角的明确身份/物种，其他人物不能当作视点主角）：{str(project.get('script') or '').strip()}\n"
                            if pov else ""
                        ) +
                        f"{('整体画风：' + style_description + '。\n') if style_description else ''}"
                        f"全局连续性：{global_prompt}\n画风视觉指纹：{style_fingerprint}\n"
                        f"前一组结尾锚点：{json.dumps(preceding or {'index': 0, 'narration': '这是首组'}, ensure_ascii=False)}\n"
                        f"后一组开头锚点：{json.dumps(following or {'index': 0, 'narration': '这是末组'}, ensure_ascii=False)}\n"
                        f"本组连续性表：{json.dumps(continuity_rows, ensure_ascii=False)}\n\n"
                        "一次完成本组所有镜头。先在内部锁定地点、地貌、天气、时段、光源、色温、主体状态和服装破损进度，"
                        "再逐镜重构；无明确转场时必须继承上一镜。组首必须接住前一组结尾锚点，组尾不得破坏后一组开头锚点。"
                        "不要沿用当前固定栏目格式。只输出严格 JSON，不要 Markdown："
                        '{"shots":[{"index":1,"title":"8至18字事件标题","static_prompt":"约180至420字自由电影分镜描述"}]}。'
                        + (
                            "\n本片为严格第一人称 POV：每个镜头都是主叙事主角双眼看到的视图。"
                            "主角本人不得出现正脸、背影、肩背、倒影或第三人称身体；只有动作需要时才可出现符合主角物种的局部肢体；"
                            "其他人物可以入镜。不要因为当前提示词写了主角就画成旁观镜头。"
                            if pov else ""
                        )
                    )
                    try:
                        with narrative_group_gate.slot():
                            data = _extract_json(self.chat(
                                system, user, temperature=0.45, max_tokens=12000, no_thinking=True,
                            ))
                            narrative_group_gate.reward()
                    except Exception:
                        return {int(shot["index"]): None for shot in group_shots}
                    raw_items = data.get("shots") if isinstance(data, dict) and isinstance(data.get("shots"), list) else [data]
                    parsed = {
                        int(item.get("index")): item
                        for item in raw_items
                        if isinstance(item, dict) and str(item.get("index") or "").isdigit()
                    }
                    return {int(shot["index"]): parsed.get(int(shot["index"])) for shot in group_shots}

                # Greedily build waves containing no adjacent group numbers.
                # Separate user clicks use the same rule in JobManager; an
                # all-groups rewrite therefore behaves identically.
                pending = sorted(group_specs, key=lambda value: value[0])
                results: dict[int, dict[str, Any] | None] = {}
                while pending:
                    wave: list[tuple[int, list[dict[str, Any]]]] = []
                    remainder: list[tuple[int, list[dict[str, Any]]]] = []
                    for group_spec in pending:
                        if len(wave) < 8 and all(abs(group_spec[0] - existing[0]) > 1 for existing in wave):
                            wave.append(group_spec)
                        else:
                            remainder.append(group_spec)
                    with ThreadPoolExecutor(max_workers=max(1, len(wave)), thread_name_prefix="narrative-groups") as pool:
                        for future in as_completed([pool.submit(create_group, group_spec) for group_spec in wave]):
                            group_results = future.result()
                            results.update(group_results)
                            # Make completed anchors visible to the next wave.
                            for index, item in group_results.items():
                                shot = all_shots[shot_positions[index]]
                                value = _clean_model_text(str((item or {}).get("static_prompt") or "")).strip()
                                shot["static_prompt"] = value if value else fallback(shot)
                    pending = remainder
            else:
                results = {}

            forbidden_labels = ("主体与状态：", "环境与时代：", "关键事件：", "构图与镜头：", "禁用项：")
            completed = 0
            for shot in targets:
                item = results.get(int(shot["index"])) or {}
                value = _clean_model_text(str(item.get("static_prompt") or "")).strip()
                if len(value) < 80 or any(label in value for label in forbidden_labels) or looks_mojibake(value):
                    value = fallback(shot)
                shot["title"] = _clean_model_text(str(item.get("title") or shot.get("title") or ""))[:32]
                shot["static_prompt"] = value
                shot["static_prompt_format"] = "narrative_freeform_v1"
                shot["video_prompt"] = ""
                shot["video_prompt_user_edited"] = False
                shot["optimized_prompt"] = ""
                completed += 1
            return completed
        selected = {int(value) for value in (shot_indices or [])}
        targets = [
            shot for shot in (project.get("shots") or [])
            if not selected or int(shot["index"]) in selected
        ]
        if not targets:
            return 0
        style_mode = str(project.get("style_mode") or "live_action")
        scene_medium = "摄影/写实环境" if style_mode == "live_action" else "插画/手绘环境"
        # 画面文字跟着旁白语种走（中文文案时下面两处都是空操作，提示词逐字不变）。
        screen_script = str(project.get("script") or "")
        style_description = str(project.get("style_description") or "")
        material_rule = (
            "背景采用真实摄影质感（真实光影、材质、景深、阴影）；主体若提供人物参考图，则严格按参考图原画风呈现"
            "（卡通/照片/3D 一律不变），不改成真人摄影、也不整体压成插画；若未提供参考图，主体与背景都按写实。"
            if style_mode == "live_action"
            else "背景采用统一的插画/手绘语言；主体若提供人物参考图，则严格按参考图原画风呈现"
            "（卡通/照片/3D 一律不变），不改成真人摄影、也不整体压成插画；若未提供参考图，主体与背景都按插画。"
        )
        global_prompt = (
            f"{scene_medium}。{('整体风格：' + style_description + '。') if style_description else ''}{material_rule}"
            "保持同一人物身份、发型、服装和比例；每格设计不同的身体朝向、手势、视线和表情。"
            "每格只设一个绝对主视觉，组合真实物件和编辑插画隐喻；副元素明显更小，禁止同级并列信息区和站桩画面。"
        )
        style_fingerprint = str(project.get("style_reference_summary") or "").strip()
        if style_fingerprint:
            global_prompt += (
                f"画风参考只提取以下风格指纹：{style_fingerprint}。"
                "该风格指纹为锁定项，重写时不得发明、替换或偏移画风、色板、材质、光线与真实/插画混合比例。"
                "禁止复制参考图的背景、人物、物件、文字、构图或主题；本功能只重写内容与构图。"
            )
        project["global_prompt"] = global_prompt
        rules = read_resource_text(STORYBOARD_RULES_PATH) + screen_text_language_rule(screen_script)

        def create_static(shot: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            user = (
                f"请为一个静态数字人关键帧重写画面方案。风格分支：{scene_medium}。{('整体风格：' + style_description + '。') if style_description else ''}\n"
                f"本镜完整旁白：{shot.get('narration', '')}\n全局规则：{global_prompt}\n\n"
                "选择一个具体、可见、独特的主视觉。优先组合与本段旁白主题直接相关的真实物件，"
                "与数字、箭头、拟人隐喻和响应特效等编辑插画元素；人物姿态必须与主视觉直接互动。"
                "这是单张静态图，禁止先后过程词。画风是锁定项，只能重写画面内容与构图；"
                "参考图只控制色调、材质、光线和图形语言，不得改成另一种风格，也不得复刻其内容。"
                "只输出严格 JSON 对象："
                f'{{"index":{shot["index"]},"title":"8至18字主题",'
                '"static_prompt":"人物构图：...\\n唯一主视觉：...\\n副层级：...\\n画面文字：..."}}。'
            )
            try:
                data = _extract_json(self.chat(rules, user, temperature=0.35, max_tokens=3000))
            except Exception:
                return int(shot["index"]), None
            return int(shot["index"]), data if isinstance(data, dict) else None

        with ThreadPoolExecutor(max_workers=min(32, len(targets))) as pool:
            futures = [pool.submit(create_static, shot) for shot in targets]
            results = dict(future.result() for future in as_completed(futures))
        completed = 0
        for shot in targets:
            item = results.get(int(shot["index"])) or {}
            value = _clean_model_text(str(item.get("static_prompt") or ""))
            if value and all(label in value for label in ("人物构图", "唯一主视觉", "副层级", "画面文字")):
                shot["title"] = _clean_model_text(str(item.get("title") or shot.get("title") or ""))[:32]
                shot["static_prompt"] = sanitize_screen_text(value, screen_script)
                shot["video_prompt"] = ""
                shot["video_prompt_user_edited"] = False
                shot["optimized_prompt"] = ""
                completed += 1
        return completed

    @staticmethod
    def _fallback_video_prompt(shot: dict[str, Any]) -> str:
        return (
            "全程持续准确中文口型。嘴巴积极张开、持续做清晰口型，不抿嘴、不微张不动，仅配音真正静音处才自然闭合；"
            "人物先看向当前画面的核心信息，眉眼随讲解自然变化，身体重心轻微转向主视觉；"
            "一只手做与内容对应的明确指向或展示动作，另一只手保持自然平衡。手势到位后，主视觉中的关键数字、箭头或信息模块才轻微亮起、"
            "放大或沿既定路径响应；人物视线同步跟随响应区域，保持自然眨眼、呼吸和小幅头肩动作，最后回看观众并稳定停留。"
        )

    def prepare_video_prompts(
        self,
        project: dict[str, Any],
        *,
        force: bool = False,
        shot_indices: list[int] | None = None,
        project_dir: Path | None = None,
        include_official: bool = True,
    ) -> list[dict[str, Any]]:
        """Create editable motion prompts and, on initial entry, official H3 prompts."""
        if project.get("module_type") == "narrative_comic":
            return self._prepare_narrative_video_prompts(
                project, force=force, shot_indices=shot_indices, project_dir=project_dir,
                include_official=include_official,
            )
        shots = project.get("shots") or []
        selected = {int(value) for value in (shot_indices or [])}
        targets = []
        for shot in shots:
            value = str(shot.get("video_prompt") or "").strip()
            generic = "人物围绕“" in value or "人物先自然看向观众并开始口播" in value
            requested = not selected or int(shot["index"]) in selected
            # 用户已经为本镜关闭内置模板并写了自己的中文：中文是他自己的产物，
            # 这里不得再按内置模板重写，英文改走 optimize_h3_prompt 的自定义支路。
            custom_owned = bool(shot.get("builtin_template_off")) and bool(value)
            missing_initial_official = (
                include_official
                and not str(shot.get("optimized_prompt") or "").strip()
                and not shot.get("video_prompt_user_edited")
            )
            if requested and not custom_owned and (
                force
                or not value
                or looks_mojibake(value)
                or (generic and not shot.get("video_prompt_user_edited"))
                or missing_initial_official
            ):
                targets.append(shot)
        if not targets:
            return shots
        # Stage one always writes the editable Chinese motion prompt. Each
        # completed shot is translated to official H3 English immediately in
        # the same worker below, so English can never be authored independently
        # from a not-yet-final Chinese prompt.
        rules = read_resource_text(STORYBOARD_RULES_PATH)
        if not self.configured():
            for shot in targets:
                shot["video_prompt"] = self._fallback_video_prompt(shot)
                if project.get("module_type") == "music_mv" and shot.get("mv_instrumental") and shot.get("shot_type", "character") == "character":
                    shot["video_prompt"] = self._music_mv_closed_chinese(shot)
                shot["video_prompt_user_edited"] = False
                shot["optimized_prompt"] = ""
                shot["optimized_prompt_source"] = ""
                shot["video_prompt_h3"] = ""
                shot["video_prompt_h3_source"] = ""
                shot["video_prompt_inference_failed"] = False
                shot["prompt_error"] = ""
                if include_official:
                    shot["optimized_prompt"] = self.optimize_h3_prompt(
                        project, shot, project_dir=project_dir, use_llm=False,
                    )
                    shot["optimized_prompt_source"] = shot["video_prompt"]
            return shots

        def create_motion(shot: dict[str, Any]) -> tuple[int, str, str, bool, str]:
            if project.get("module_type") == "music_mv" and shot.get("mv_instrumental") and shot.get("shot_type", "character") == "character":
                return (int(shot["index"]), self._music_mv_closed_chinese(shot),
                        self._music_mv_instrumental_h3_prompt(project, shot) if include_official else "", False, "")
            identity_bound = bool(shot.get("subject_reference") or project.get("character_reference"))
            is_music = project.get("module_type") == "music_mv"
            if is_music:
                shot_type = str(shot.get("shot_type") or "character").lower()
                if shot_type in {"scene", "special"}:
                    common = (
                        "根据已验证的静态分镜，为一个音乐MV纯场景/细节镜头设计运镜。\n"
                        f"段落歌词（只用于理解情绪与场景，禁止抄写歌词成品）：{shot.get('narration', '')}\n"
                        f"静态画面：{shot.get('static_prompt', '')}\n\n"
                        "这是纯场景或细节镜头，画面中不出现清晰人物面部或口型。"
                        "中文动作提示词应以“保持分镜首帧构图。”开头，写清场景/细节的运镜走向(缓推/横移/环绕/后拉/俯仰/手持微晃等)，"
                        "景别与构图完全锁定静态分镜：构图、景别、相机距离、背景、光线、机位与分镜图完全一致；"
                        "视频首帧必须与静态分镜完全一致，运镜不改变首帧构图/景别/机位；"
                        "镜头全程不切镜、不跳切、一镜到底，只做镜头内连续运镜；"
                        "不出现人物脸、身体、口型；不写人物外貌/服装/镜头编号/秒数/歌词原文。"
                    )
                    lead = "保持分镜首帧构图。"
                else:
                    st = str(shot.get("shot_type") or "character")
                    camera_clause = (
                        "运镜可在分镜首帧构图内做连续的镜头运动（缓推、横移、环绕、后拉、俯仰、手持微晃），机位在正/侧/微俯/微仰间变化，但不得改变构图、景别、机位或人物占比；"
                        if st == "character" else
                        "镜头缓慢拉近(缓推)，无剧烈运镜、不切镜、不跳切，仅按分镜首帧视角与构图取景；"
                    )
                    common = (
                        "根据已验证的静态分镜，为一个音乐MV镜头设计动作与运镜。\n"
                        f"段落歌词（只用于理解情绪、场景与动作走向，禁止抄写歌词成品）：{shot.get('narration', '')}\n"
                        f"静态画面：{shot.get('static_prompt', '')}\n\n"
                        "中文动作提示词必须以“完全跟唱，口型完全由歌曲音频驱动（仅有人声演唱处张口，纯音乐/前奏/间奏/尾奏处闭嘴不唱）。”开头，随后按自然先后写清初始视线和表情、"
                        "头部与身体朝向、唱歌/表演动作、与场景或伴奏元素的互动、情绪层次的起伏，以及镜头运镜与景别走向。"
                        "视频首帧必须与静态分镜完全一致：构图、景别、相机距离、人物在画面中的占比、背景、环境与光线完全锁定分镜图；"
                        + camera_clause +
                        "镜头全程不切镜、不跳切、一镜到底，绝不硬切、转场或中途换机位；"
                        "景别以半身特写、近景与特写为主；"
                        "可穿插伴舞、其他角色、场景切换或剧情推进，但保持人物身份、画风与色调一致；"
                        "人物参考图只用于锁定同一张脸/发型/服装/身份；画面构图、背景、场景、光线完全以静态分镜为准，严禁把参考图的白底或棚拍背景带入画面，严禁输出白底人物站立图；"
                        "口型完全由歌曲音频驱动：仅有人声演唱处才主动张口、逐字清晰唱歌，纯音乐/前奏/间奏/尾奏处嘴唇闭合、不唱不张嘴；绝不因提示词被要求全程张嘴；"
                        "不要写外貌、服装、背景风格、人物占比、镜头编号、秒数、歌词原文或硬切跳接。"
                    )
                    lead = "完全跟唱，口型完全由歌曲音频驱动。"
            else:
                common = (
                    "根据已确认的静态分镜，为一个数字人口播镜头设计动作。\n"
                    f"旁白语义（只用于理解动作，禁止抄写或虚构台词）：{shot.get('narration', '')}\n"
                    f"静态画面：{shot.get('static_prompt', '')}\n\n"
                    "中文动作提示词必须以“全程持续准确中文口型。”开头，并按自然先后写清初始视线和表情、"
                    "头部与身体朝向、手势、与静态画面中具体主视觉的互动、已有数字/UI/图形/纸张/插画元素的响应、"
                    "视线跟随、结束表情与停留。动作要具体可执行，不能泛写‘配合讲解做手势’；"
                    "口型要全程持续、积极张开做清晰中文口型，不抿嘴、不微张不动，仅配音真正静音处才自然闭合；"
                    "不要写外貌、服装、背景风格、人物占比、镜头编号、秒数、台词原文、切镜或运镜。"
                )
                lead = "全程持续准确中文口型。"
            user = common + "\n只输出一段可直接使用的中文动作提示词，不要 JSON、英文或解释。"
            system = rules
            try:
                value = _clean_model_text(self.chat(
                    system, user, temperature=0.35, max_tokens=3000,
                    concurrency_mode="bulk",
                ))
            except Exception:
                value = ""
            value = re.sub(r"^(?:视频提示词|镜头\s*\d+)[：:]\s*", "", value).strip()
            if value and not value.startswith(lead):
                value = lead + value
            chinese_failed = (
                len(value) < 45
                or looks_mojibake(value)
            )
            official = ""
            official_error = ""
            if include_official and not chinese_failed:
                translation_shot = dict(shot)
                translation_shot.update({
                    "video_prompt": value,
                    "video_prompt_user_edited": True,
                    "video_prompt_h3": "",
                    "video_prompt_h3_source": "",
                })
                try:
                    official = self._interactive_h3_llm(
                        project, translation_shot, identity_bound=identity_bound, project_dir=project_dir,
                    )
                except Exception as exc:
                    official = ""
                    official_error = str(exc)
            official_failed = include_official and not _valid_interactive_h3_prompt(official)
            prompt_error = ""
            if official_failed:
                prompt_error = "官方英文未通过 MiniMax H3 校验，请重试本镜头" + (f"：{official_error}" if official_error else "")
            return int(shot["index"]), value, official, chinese_failed or official_failed, prompt_error

        with ThreadPoolExecutor(max_workers=min(64, max(1, len(targets)))) as pool:
            futures = [pool.submit(create_motion, shot) for shot in targets]
            generated = {
                index: (value, official, inference_failed, prompt_error)
                for index, value, official, inference_failed, prompt_error in (future.result() for future in as_completed(futures))
            }
        for shot in targets:
            value, official, inference_failed, prompt_error = generated.get(int(shot["index"]), ("", "", True, ""))
            shot["video_prompt"] = value if len(value) >= 45 and not looks_mojibake(value) else self._fallback_video_prompt(shot)
            shot["video_prompt_user_edited"] = False
            shot["video_prompt_inference_failed"] = inference_failed
            shot["prompt_error"] = prompt_error
            shot["optimized_prompt"] = ""
            shot["optimized_prompt_source"] = ""
            shot["video_prompt_h3"] = ""
            shot["video_prompt_h3_source"] = ""
            is_mv_instrumental = (
                project.get("module_type") == "music_mv"
                and bool(shot.get("mv_instrumental"))
                and str(shot.get("shot_type") or "character") == "character"
            )
            official_ok = _valid_h3_prompt(official) if is_mv_instrumental else _valid_interactive_h3_prompt(official)
            if include_official and official_ok:
                shot["optimized_prompt"] = official
                shot["optimized_prompt_source"] = shot["video_prompt"]
                shot["prompt_error"] = ""
        # 关闭内置模板的镜头：保留用户自己的中文，只补官方英文（走自定义最小骨架）。
        for shot in shots:
            if selected and int(shot["index"]) not in selected:
                continue
            if not shot.get("builtin_template_off") or not include_official:
                continue
            if not str(shot.get("video_prompt") or "").strip():
                continue
            if str(shot.get("optimized_prompt") or "").strip() and (
                str(shot.get("optimized_prompt_source") or "") == str(shot.get("video_prompt") or "")
            ):
                continue
            if not self.configured():
                break
            try:
                shot["optimized_prompt"] = self.optimize_h3_prompt(
                    project, shot, project_dir=project_dir, use_llm=True,
                )
                shot["optimized_prompt_source"] = str(shot.get("video_prompt") or "")
                shot["video_prompt_h3"] = ""
                shot["video_prompt_h3_source"] = ""
                shot["prompt_error"] = ""
            except Exception as exc:
                shot["optimized_prompt"] = ""
                shot["optimized_prompt_source"] = ""
                shot["prompt_error"] = str(exc)
        return shots

    def _prepare_narrative_video_prompts(
        self,
        project: dict[str, Any],
        *,
        force: bool = False,
        shot_indices: list[int] | None = None,
        project_dir: Path | None = None,
        include_official: bool = True,
    ) -> list[dict[str, Any]]:
        shots = project.get("shots") or []
        pov = narrative_pov_mode(project)
        selected = {int(value) for value in (shot_indices or [])}
        targets = [
            shot for shot in shots
            if (not selected or int(shot["index"]) in selected)
            and not (
                bool(shot.get("builtin_template_off"))
                and str(shot.get("video_prompt") or "").strip()
            )
            and (
                force
                or not str(shot.get("video_prompt") or "").strip()
                or not shot.get("video_prompt_user_edited")
                or (
                    include_official
                    and not str(shot.get("optimized_prompt") or "").strip()
                    and not shot.get("video_prompt_user_edited")
                )
            )
        ]
        if force and include_official:
            for shot in targets:
                if str(shot.get("video_prompt") or "").strip():
                    shot["video_prompt_revision"] = int(shot.get("video_prompt_revision") or 0) + 1
        silent_prefix = (
            "全程无可辨识人声、无旁白、无对白、无口型、无背景音乐。所有可见角色始终自然闭口，嘴唇保持合拢，下颌不做发音动作；"
            "情绪只通过眉眼、呼吸、头部、姿态、手势、重心和人物距离表现。"
        )
        camera_variants = (
            (
                "采用稳定中广景固定机位，让人物关系和利落动作在画面纵深内展开；机位与焦段全程不动，不推进、不环绕，结尾保持人物与环境关系。",
                "Use a stable medium-wide static shot with a locked camera position and lens; let brisk performance unfold in depth, with no push-in, orbit or facial close-up, and retain the character-to-environment relationship at the end.",
            ),
            (
                "采用一次短促明确的侧向平移或平行跟拍追随位移，利用前景遮挡产生层次；结尾停在动作造成的空间结果，不转成人脸特写。",
                "Use one brief, decisive lateral truck or parallel tracking move motivated by displacement, with foreground parallax; end on the spatial consequence of the action rather than a facial close-up.",
            ),
            (
                "采用快速但平稳的后拉并轻微升高，一次揭示环境威胁、群体关系或地标；动作清楚、不拖沓，结尾落在新揭示的信息。",
                "Use one quick but smooth pull-back with a slight rise to reveal environmental danger, group relationships or a landmark without lingering; end on the newly revealed information.",
            ),
            (
                "根据角色视线或画外动静做一次迅速准确的横摇或俯仰，保持原有空间轴线；结尾停在被注视的人、道具或环境反应上。",
                "Use one prompt, precise pan or tilt motivated by gaze or an off-frame cue while preserving the spatial axis; end on the observed person, prop or environmental response.",
            ),
            (
                "采用低机位快速跟随或短距离贴地移动突出脚步、重心和地表反馈；保持主体完整可读，不上升为脸部特写。",
                "Use a brisk low tracking move or short ground-level move to emphasize footsteps, weight transfer and ground response; keep the full performance readable and do not rise into a facial close-up.",
            ),
            (
                "保持双人或群像景别，用一次小幅但利落的横向重构在互动双方之间转移注意力；不环绕，不把结尾收成单人脸部。",
                "Hold a two-shot or ensemble composition and use one small but decisive lateral reframe to shift attention between participants; do not orbit or finish on one person's face.",
            ),
            (
                "只对手部、道具或环境变化做一次短促推进与快速焦点转移，人物脸部仍留在关系构图中；结尾落在剧情证据或动作结果。",
                "Use one brief push and prompt focus transfer toward a hand, prop or environmental change while keeping faces within the relational composition; end on plot evidence or the action result.",
            ),
            (
                "采用一次迅速的斜向直线移动形成前后景视差，跟随主体穿过原有空间；不改变为弧线或环绕，结尾保留前进方向和下一步行动。",
                "Use one quick diagonal linear dolly with foreground-background parallax as the subject moves through the existing space; keep the path linear, never arc or orbit, and preserve the direction of travel at the end.",
            ),
        )
        def camera_variant_index(shot: dict[str, Any]) -> int:
            base = max(1, int(shot.get("index") or 1)) - 1
            revision = max(0, int(shot.get("video_prompt_revision") or 0))
            return (base + revision) % len(camera_variants)

        def camera_plan(shot: dict[str, Any]) -> tuple[str, str]:
            index = max(1, int(shot.get("index") or 1))
            revision = max(0, int(shot.get("video_prompt_revision") or 0))
            if pov:
                return _CAMERA_POV[(index - 1 + revision) % len(_CAMERA_POV)]
            shot_type = shot_type_of(shot)
            if shot_type == "special":
                # 每个四宫格只出现一个特殊镜头，按“第几组”循环推近方案，避免同类型连用同一套。
                return _CAMERA_PUSH_IN[((index - 1) // 4 + revision) % len(_CAMERA_PUSH_IN)]
            if shot_type == "scene":
                # 场景镜头同理：第1组稳定鸟瞰、第2组稳定广角…交错，不重复。
                return _CAMERA_SCENE_STABLE[((index - 1) // 4 + revision) % len(_CAMERA_SCENE_STABLE)]
            return camera_variants[(index - 1 + revision) % len(camera_variants)]

        def fallback_zh_for(shot: dict[str, Any]) -> str:
            camera_zh, _ = camera_plan(shot)
            narration = str(shot.get("narration") or "当前事件").strip()
            duration = max(0.5, min(15.0, float(shot.get("duration") or 4.0)))
            if not pov and video_environment_only(project, shot, project_dir):
                return (
                    f"{silent_prefix}本镜是纯环境或无人空镜，只允许分镜图中已经存在的环境元素产生轻微自然变化；"
                    "不得新增、显露或暗示主角、配角、路人、人群、人影、动物或任何身份主体。"
                    "当前分镜图是整个视频唯一的场景与第0秒首帧权威，摄影机位置、焦距、构图、透视、高度、景别、地点、材质、"
                    "背景结构、时代、天气、时段、光线方向与颜色、阴影、曝光、色板、道具和空间关系全程保持不变。"
                    f"围绕“{narration}”只设计画面已有云层、雾气、树叶、水面、尘埃、烟气、旗帜、灯火或阴影中实际可见者的细微变化；"
                    "未在分镜图出现的元素一律不得生成。不得从鸟瞰或全景下降到街道，不得切入室内，不得改变地点、时段、天气或色温。"
                    f"本镜成片约 {duration:.1f} 秒，保持原机位与原焦距连续完成，只保留合理环境声和物理音效，不生成字幕、文字、Logo、水印或背景音乐。"
                )
            return (
                f"{silent_prefix}当前分镜图是整个视频唯一的场景与首帧权威，地点、材质、背景结构、时代、天气、光线、色板、道具和空间关系保持不变。"
                f"围绕“{narration}”设计具体表演：角色立即对当前刺激产生符合剧情的眼神和表情变化，紧接着通过身体朝向、步伐、手势、距离或与画面已有对象的互动推进事件；"
                f"本镜成片约 {duration:.1f} 秒，动作在开场 0.2 秒内启动，以正常偏快且利落的速度连续完成，主要动作在末尾前完成，只保留短暂停顿，禁止慢动作、长时间静止和拖沓预备。"
                "可见配角应有独立反应，不得所有人站桩、冷脸或使用相同动作；即使存在交谈、争执或呼喊关系，也必须保持嘴唇合拢、下颌无发音动作。"
                f"{camera_zh}只保留画面内合理的环境声和物理音效，不生成字幕、气泡、画面文字、Logo、水印或背景音乐。"
            )

        def fallback_en_for(shot: dict[str, Any]) -> str:
            _, camera_en = camera_plan(shot)
            if not pov and video_environment_only(project, shot, project_dir):
                return (
                    (_NARRATIVE_POV_EN + " " if pov else "")
                    + "Begin exactly from the approved environment storyboard and preserve its camera position, lens, framing, perspective, altitude, scale, architecture or terrain, era, weather, time of day, lighting, shadows, exposure and palette. "
                    "Never introduce or reveal a protagonist, supporting character, pedestrian, crowd, human silhouette or animal. Animate only subtle motion of environmental elements already visible in the approved frame, and never descend from an aerial or wide view into a street-level view."
                )
            return (
                (_NARRATIVE_POV_EN + " " if pov else "")
                + "The shot starts exactly from the approved storyboard first frame and preserves its location, materials, geometry, era, weather, lighting, palette, props and spatial relationships. "
                "Build a story-specific performance with a readable emotional change, purposeful body action and a physical consequence; supporting characters react independently instead of remaining expressionless. "
                "Every visible character keeps the mouth naturally closed with joined lips and no jaw articulation for speech; all emotion is carried by the eyes, brows, head direction, posture, gestures, weight and spacing. "
                "Action begins within the first 0.2 seconds and proceeds at a decisive normal-to-brisk pace, completing the main physical beat before the final hold, without slow motion, prolonged stillness or a drawn-out preparation. "
                f"{camera_en} Only visible-scene ambience and synchronized physical effects are audible."
            )
        if not self.configured():
            for shot in targets:
                fallback_zh = fallback_zh_for(shot)
                fallback_en = fallback_en_for(shot)
                shot["video_prompt"] = fallback_zh
                shot["video_prompt_user_edited"] = False
                shot["optimized_prompt"] = ""
                shot["optimized_prompt_source"] = ""
                shot["video_prompt_h3"] = ""
                shot["video_prompt_h3_source"] = ""
                shot["video_prompt_inference_failed"] = False
                shot["prompt_error"] = ""
                if include_official:
                    shot["video_prompt_h3"] = fallback_en
                    shot["video_prompt_h3_source"] = fallback_zh
                    shot["optimized_prompt"] = self._narrative_h3_prompt(
                        project, shot,
                        should_bind_subject_reference(project, shot),
                    )
                    shot["optimized_prompt_source"] = fallback_zh
            return shots
        system = (
            "你是 MiniMax H3 电影漫剧表演与摄影设计师。附件中的已确认分镜图是唯一视觉事实和视频第0秒首帧。"
            "只写一个连续镜头内可执行的表演、环境响应、摄影调度和音效。动作必须由本镜旁白事件和画面关系决定，"
            "不能机械套用‘看向—转身—迈步—抬手’三拍，也不能让所有人物站桩、面无表情或做同一种反应。"
            "角色应有事件刺激前后的具体情绪变化，通过眉眼、呼吸、头部、手势、重心、距离和对其他角色/物体的反应表现；配角与人群也要有各自合理的小动作。"
            "所有可见角色全程自然闭口，嘴唇保持合拢，下颌不得做发音动作；即使剧情包含交谈、争执、呼喊、大笑或哭喊，也只能改用眉眼、头部、姿态和手势表现。音轨绝对不生成任何人声、旁白、对白、可辨识字词或歌声。"
            "动作在画面开始后立即启动，以正常偏快且利落的节奏连续完成；禁止慢动作、慢慢抬头、长时间停顿、拖沓预备和结尾长时间站桩。"
            "每镜严格采用用户消息指定的一种摄影方案，可以固定机位；严禁 Arc Shot、环绕、绕拍、围着人物旋转，禁止惯性推进并在结尾聚焦人物脸部。结尾应落在动作结果、角色关系、道具变化、环境反应或下一步行动方向。"
            "必须全程锁定分镜图里的地点、地面材质、背景结构、时代、天气、光线方向与颜色、阴影、曝光、色板、道具和空间位置。"
            "严禁新增、替换或推断图中没有的建筑、室内空间、仓库、房间、木地板、门窗、道路、家具、灯具、天气或背景物体。"
            "禁止字幕、文字、气泡和背景音乐。"
            "人物或主体的身份、面孔、发型、身体、服装、职业、配饰和随身物品完全以分镜图为唯一权威；提示词里一律用“主角/角色”指代，"
            "不得描述或暗示其职业、穿着款式、身份、种族或任何图中没有的可见新事物。"
            "若你根据旁白推断出的装扮与分镜图不符，一律以分镜图为唯一事实，宁可省略也不要虚构。"
        )
        if pov:
            system = (
                "你是第一人称 POV 电影摄影师。根据附件首帧与本镜旁白，编写一段观众双眼亲历的连续画面。"
                "摄影机就是画外视点主人的双眼，正文主体是眼前的景物、视线变化、景物视差和可见对象的反应。"
                "先交代眼前看见什么，再写事件使视野怎样变化，最后落在可见结果。摄影机高度与移动符合视点主人的物种。"
                "旁白只提供事件含义，不作为画面内容逐字重演；不要把旁白里的‘你’另画成镜头前的角色。"
                "保留首帧的地点、已有物体、光照和画风。静止休息的事件可以保持安静，只表现细微呼吸或眨眼；"
                "主动事件应有目的地转头、靠近或移动，与眼前对象互动。其他入镜角色通过目光、姿态与距离自然回应。"
                "只写一镜内具体可见、可以拍出的动作。完整性和画面连贯优先，不机械增加运动。"
                "zh 与 en 都只写具体动作正文；不用抄写POV定义、禁用项、静音规则或模板说明，软件另行处理。"
                + _NARRATIVE_POV_ACTION_RULE_ZH
            )
        # 2026-10-01：**只有"这一镜要一次性拿到中英两条"时才合并成一次调用**
        #（首次进第三步、或用户点「重生所选镜头提示词」）。用户改完中文再点
        #「优化提示词格式」走的仍是单独一次英文转换；换分镜图那次（include_official=False）
        # 依旧只重写中文、完全不碰英文 —— 所以"先看中文、确认了再转英文"的流程不变。
        merged_english = bool(include_official)
        system += (
            "本次生成当前镜头的中文动作提示词，并在同一次回答里把它翻成英文动作段。"
            "只输出严格 JSON：{\"zh\":\"完整中文动作提示词\",\"en\":\"faithful English translation\"}。"
            "zh 是主体：必须完整具体，绝不能因为还要写 en 而缩短、概括或省略任何动作、视线、表情、"
            "身体重心、物体互动或摄影方案的细节；en 必须是 zh 的逐项忠实英文翻译（纯英文、100~220 词，"
            "不要字段名、标题、中文或任何额外解释），不得新增或删减内容。"
            if merged_english else
            "本次只生成或重写当前镜头的中文动作（这一步不要英文）。"
            "只输出严格 JSON：zh 为完整的中文可编辑动作提示词。"
        )

        def create_motion(shot: dict[str, Any]) -> tuple[int, str, str, str, bool, str]:
            image_path = project_dir / str(shot.get("image") or "") if project_dir else None
            image_ready = bool(image_path and image_path.is_file())
            if not image_ready:
                return int(shot["index"]), fallback_zh_for(shot), "", "", True, "分镜图不存在，无法生成官方英文"
            camera_zh, _ = camera_plan(shot)
            all_shots = project.get("shots") or []
            position = next((i for i, item in enumerate(all_shots) if int(item["index"]) == int(shot["index"])), -1)
            previous_narration = str(all_shots[position - 1].get("narration") or "") if position > 0 else "这是首镜"
            next_narration = str(all_shots[position + 1].get("narration") or "") if 0 <= position + 1 < len(all_shots) else "这是末镜"
            user = (
                f"上一镜旁白：{previous_narration}\n本镜旁白：{shot.get('narration', '')}\n下一镜旁白：{next_narration}\n"
                f"本镜最终成片时长：{max(0.5, min(15.0, float(shot.get('duration') or 4.0))):.1f} 秒。"
                "请直接观察附件中的最终分镜图，不要依据旧文字重新想象场景。"
                f"zh 必须以“{silent_prefix}”开头，并明确当前分镜场景、材质、光影全程锁定。"
                "根据本镜真正发生的事件设计不重复的情绪弧、主体动作、配角反应、角色之间或角色与已有物体之间的因果互动，不得使用通用三拍模板。"
                "动作必须在开场0.2秒内启动，以正常偏快且利落的速度连续完成，在成片结束前完成主要动作，只短暂停留；不得慢动作或拖延。"
                f"本镜指定中文摄影方案：{camera_zh}"
                "环境光影、色温、时段、曝光、色板与光线方向必须全程与分镜图一致，视频过程中严禁发生明显色调漂移"
                "（如由冷转暖、由暗转亮、改变季节或更换光线方向），也不得出现第二种来源的光线。"
            )
            if pov:
                user = (
                    f"上一镜旁白（仅供衔接）：{previous_narration}\n本镜旁白：{shot.get('narration', '')}\n"
                    f"下一镜旁白（不要提前发生）：{next_narration}\n"
                    f"本镜成片时长：{max(0.5, min(15.0, float(shot.get('duration') or 4.0))):.1f} 秒。\n"
                    f"画外视点主人：{str(project.get('subject_description') or _NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH).strip()}。\n"
                    "附件是此人或动物双眼向外看到的第0帧。只描述这双眼睛眼前的景物与变化；"
                    "视点主人保持画外身份，不给它编写可见的全身姿态。\n"
                    "将本镜旁白改成主观可见结果，保留事件与环境，省略不能由此视点看到的自身动作。"
                    "如休息打盹，只写眼前景物、细微呼吸起伏与一次短促眨眼，不把睡着的视点主人放进画面。"
                    "en 只译具体画面，不加规则说明。其他可见角色保持自然闭口，声音只含环境与物体音效。"
                )
            if not pov and video_environment_only(project, shot, project_dir):
                static_scene = _clean_model_text(str(shot.get("static_prompt") or "")).strip()
                user += (
                    "本镜已判定为纯环境、环境特写或明确无人空镜。zh 中禁止出现或新增主角、配角、路人、人群、人影、动物及任何人物动作；"
                    "即使项目上传了人物参考图，本镜也不使用它。只能描述附件分镜图中已经可见的环境元素的轻微自然变化。"
                    "必须保持附件的原始机位、焦距、构图、透视、高度、景别、时段、光线方向、色温、阴影、曝光和色板；"
                    "不得从鸟瞰/全景转为街道近景，不得切入另一地点。"
                    + (
                        "本镜分镜图已经权威文字确认的唯一场景事实如下，zh 描述的场地、景别、空间尺度、建筑/地形构造、时段、"
                        "光线与配色必须与之完全一致，严禁改成其它街巷、室内、近景或完全不同的地点：\n"
                        f"{static_scene[:1200]}"
                        if static_scene else ""
                    )
                )
            elif pov:
                user += "需要触碰时，只让符合物种的一只局部手或前爪从画面下沿短暂进入，与眼前已有对象接触后收回。"
            elif shot_type_of(shot) == "special" and not video_environment_only(project, shot, project_dir):
                static_scene = _clean_model_text(str(shot.get("static_prompt") or "")).strip()
                user += (
                    "本镜已判定为特殊镜头（物体特写 / 人物眼神特写 / 动作局部特写 / 第一人称 POV）。"
                    "zh 必须以极缓慢的推近（push-in）特写为主，始终维持特写/近景景别，向主体细节、动作局部、眼神或主观视线缓慢推进；"
                    "镜头不得拉远、不得退成全景或远景、不得改变画面透视或切成另一地点。"
                    + (
                        "必须保持附件分镜图确认的场景、空间尺度、材质、光线方向、色温、阴影、曝光与色板完全一致，"
                        "严禁出现由冷转暖等明显色调漂移或改成其它场景：\n"
                        f"{static_scene[:1200]}"
                        if static_scene else ""
                    )
                )
            previous_prompt = str(shot.get("video_prompt") or "").strip()
            if force and previous_prompt and not pov:
                user += (
                    "这是重生任务：分镜事实、旁白事件、角色身份和指定摄影方案必须保持，但动作组合、表情节拍、配角反应或与已有物体的互动至少改变一项。"
                    "旧提示词仅用于避免重复，禁止照抄："
                    f"{previous_prompt[:700]}"
                )
            user += (
                "只输出 JSON，不要 Markdown：{\"zh\":\"完整中文动作提示词\",\"en\":\"its faithful English translation\"}。"
                "zh 与 en 内容必须一一对应；en 里不许出现中文。"
                if merged_english else
                "只输出 JSON，不要 Markdown：{\"zh\":\"完整中文动作提示词\"}。"
            )
            prompt_error = ""
            model_en = ""
            try:
                data = _extract_json(self.chat(
                    system, user, temperature=0.4, max_tokens=5000,
                    images=[image_path] if image_ready else None, vision=image_ready,
                    concurrency_mode="bulk",
                ))
                zh = _clean_model_text(str(data.get("zh") or "")) if isinstance(data, dict) else ""
                candidate_en = _clean_model_text(str(data.get("en") or "")) if isinstance(data, dict) else ""
                # 英文不合格（含中文/太短/乱码）就不采用 —— 后面会自动回落到"再单独打一次"，
                # 所以最差情况和以前一样，不会更差。
                if candidate_en and _valid_narrative_action_text(candidate_en):
                    model_en = candidate_en
            except Exception as exc:
                zh = ""
                prompt_error = f"中文动作生成失败：{exc}"
            official = ""
            if zh:
                zh = re.sub(r"^全程无对白、无口型，所有可见角色自然闭口。", "", zh, count=1)
                zh = re.sub(
                    r"^全程不生成可辨识人声、旁白或对白音轨。画面角色可按剧情自然张口、交谈、呼喊、喘息或大笑，"
                    r"但只表现无声的嘴部与面部动作，不传出任何字词。",
                    "", zh, count=1,
                )
            if zh and not zh.startswith("全程无可辨识人声"):
                zh = silent_prefix + zh
            zh_validation_errors = []
            # Chinese prose is an editable intermediate, not a formal schema.
            # Only objectively unusable output may stop immediate conversion.
            if len(zh.strip()) < 20:
                zh_validation_errors.append("内容为空或明显不完整")
            if looks_mojibake(zh):
                zh_validation_errors.append("包含乱码")
            zh_failed = bool(zh_validation_errors)
            if zh_failed:
                zh, official = fallback_zh_for(shot), ""
                if not prompt_error:
                    prompt_error = f"中文动作未通过校验（{'、'.join(zh_validation_errors)}），已保留可编辑兜底；请重试本镜头"
            if include_official and not zh_failed:
                translation_shot = dict(shot)
                translation_shot.update({
                    "video_prompt": zh,
                    "video_prompt_user_edited": True,
                    "video_prompt_h3": "",
                    "video_prompt_h3_source": "",
                })
                if model_en:
                    # 同一次调用里已经把英文动作段写好了：直接套确定性六字段外壳，
                    # 不再为这一镜多打一次调用（5~8 分钟 → 约一半）。
                    translation_shot["video_prompt_h3"] = model_en
                    translation_shot["video_prompt_h3_source"] = zh
                    official = self._narrative_h3_prompt(
                        project, translation_shot,
                        should_bind_subject_reference(project, shot), project_dir,
                    )
                if not _valid_narrative_h3_prompt(official):
                    # 合并那次的英文没通过校验 → 回落到原来的"单独再打一次"（与改造前一致）。
                    official = ""
                    try:
                        official = self._narrative_h3_llm(
                            project,
                            translation_shot,
                            should_bind_subject_reference(project, shot),
                            project_dir=project_dir,
                        )
                    except Exception as exc:
                        official = ""
                        prompt_error = f"官方英文生成失败：{exc}"
            official_failed = include_official and not _valid_narrative_h3_prompt(official)
            if official_failed and not prompt_error:
                # 把具体原因带出来：以前只写"未通过六字段校验"，用户和排查的人都看不出
                # 到底是缺字段、超长还是混进中文（2026-10-01 那次"英文全失败"就卡在这里）。
                reasons = "、".join(_narrative_h3_validation_errors(official)) or "格式不符"
                prompt_error = f"官方英文未通过 MiniMax H3 六字段校验（{reasons}），请重试本镜头"
            return int(shot["index"]), zh, official, model_en, zh_failed or official_failed, prompt_error
        with ThreadPoolExecutor(max_workers=min(64, max(1, len(targets)))) as pool:
            generated = {
                index: (zh, official, model_en, inference_failed, prompt_error)
                for index, zh, official, model_en, inference_failed, prompt_error in (
                    future.result() for future in as_completed([pool.submit(create_motion, shot) for shot in targets])
                )
            }
        for shot in targets:
            zh, official, model_en, inference_failed, prompt_error = generated.get(
                int(shot["index"]),
                (fallback_zh_for(shot), "", "", True, "提示词生成任务未返回结果，请重试本镜头"),
            )
            shot["video_prompt"] = zh
            shot["video_prompt_user_edited"] = False
            shot["video_prompt_inference_failed"] = inference_failed
            shot["prompt_error"] = prompt_error
            shot["optimized_prompt"] = ""
            shot["optimized_prompt_source"] = ""
            shot["video_prompt_h3"] = ""
            shot["video_prompt_h3_source"] = ""
            if model_en:
                # 记下这次已经拿到手的英文动作段：后面这一步（例如生成视频前）就不会再重复转换。
                shot["video_prompt_h3"] = model_en
                shot["video_prompt_h3_source"] = zh
            if include_official and _valid_narrative_h3_prompt(official):
                shot["optimized_prompt"] = official
                shot["optimized_prompt_source"] = zh
        # 关闭内置模板的漫剧镜头：保留用户自己的中文，只补官方英文（自定义最小骨架）。
        for shot in shots:
            if selected and int(shot["index"]) not in selected:
                continue
            if not shot.get("builtin_template_off") or not include_official:
                continue
            if not str(shot.get("video_prompt") or "").strip():
                continue
            if str(shot.get("optimized_prompt") or "").strip() and (
                str(shot.get("optimized_prompt_source") or "") == str(shot.get("video_prompt") or "")
            ):
                continue
            if not self.configured():
                break
            try:
                shot["optimized_prompt"] = self.optimize_h3_prompt(
                    project, shot, project_dir=project_dir, use_llm=True,
                )
                shot["optimized_prompt_source"] = str(shot.get("video_prompt") or "")
                shot["video_prompt_h3"] = ""
                shot["video_prompt_h3_source"] = ""
                shot["prompt_error"] = ""
            except Exception as exc:
                shot["optimized_prompt"] = ""
                shot["optimized_prompt_source"] = ""
                shot["prompt_error"] = str(exc)
        return shots

    def generate_image(
        self,
        prompt: str,
        destination: Path,
        references: list[Path] | None = None,
        aspect_ratio: str = "1:1",
        concurrency_mode: str | None = None,
        cancel_check: Any = None,
        deadline_seconds: int | None = None,
    ) -> Path:
        settings = self._settings()
        effective_mode = concurrency_mode or current_image_mode()
        raw = rh_image_client.generate(
            settings, prompt, references or [], aspect_ratio, concurrency_mode=effective_mode,
            cancel_check=cancel_check, deadline_seconds=deadline_seconds,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.convert("RGB").save(destination, "JPEG", quality=95)
        return destination

    def image_reference_limit(self) -> int:
        """当前生图模型最多能吃几张参考图（旁白漫剧追加主体图前用它算预算）。"""
        try:
            settings = self._settings()
            return reference_limit(str(settings.get("rh_image_model") or "g2"))
        except Exception:
            return 3

    def ecommerce_grid_prompt(self, project: dict[str, Any]) -> str:
        """Build one 2x2 contact-sheet prompt for the four e-commerce frames.

        The four panels share one consistent seller identity and product but
        must differ in camera angle, lighting, setting and editorial framing,
        and obey the user-selected 画面范围. When no character reference is bound,
        the route becomes product-only (无人）：pure product close-ups with varied
        product camera moves and no presenter is invented. A style reference
        dominates tone/palette/medium; a product reference is the non-negotiable
        product authority. No text, captions or UI may appear.
        """
        has_character = bool(project.get("character_reference"))
        has_product = bool(project.get("product_reference"))
        has_style = bool(project.get("style_reference"))
        fixed_style = ecom_fixed_style_fingerprint(project)
        if fixed_style:
            has_style = False
        framing = ecom_framing_en(project.get("ecom_framing"))
        product_only = is_product_only(project)
        talking_head = is_talking_head(project)
        realistic = str(project.get("ecom_style") or "") == "realistic"
        polished = str(project.get("ecom_style") or "") == "polished"
        style_fingerprint = (
            fixed_style
            if fixed_style
            else str(project.get("style_reference_summary") or project.get("style_description") or "").strip()
        )
        subject = str(project.get("subject_description") or "").strip()

        pieces: list[str] = []
        pieces.append(
            "Create one clean 2x2 e-commerce selling contact sheet with four equal panels and narrow white gutters. "
            "Every panel is fully self-contained inside its quadrant; no person, limb, product, prop, light or "
            "composition element may cross a gutter. No panel labels, captions, subtitles, price tags, buttons, "
            "logos, watermarks, overlays, decorative lettering or added on-screen text in the panels; but keep the "
            "product's own printed label, brand name and any text printed directly on the product or its packaging, "
            "since that is part of the product's real appearance."
        )
        if product_only:
            pieces.append(
                "All four panels are PRODUCT-ONLY brand/product shots with NO presenter, NO person, NO hands from "
                "a person, NO face and NO body. Each panel shows the SAME product, clearly recognizable as the exact "
                "product in the reference, shown in a natural, realistic commercial product photograph scene. "
                f"Every panel keeps the whole product fully in view at a comfortable product-shot distance with breathing "
                "room, never a macro close-up that fills the frame ({framing}). Use realistic, moderate contrast and truthful "
                "natural color, avoiding an over-stylized, over-bright, hyper-sharp or heavily retouched AI product render. "
                "The background is not blank but a layered, lifestyle indoor scene with props such as books, a table lamp, "
                "vase, greenery or dried flowers, giving a cozy Xiaohongshu-style home vibe."
            )
            pieces.append(
                "The four panels must be four genuinely different product camera moves so the customer can compare: "
                "(1) straight-on product shot on a table with books, lamp and vase decor, natural light; "
                "(2) three-quarter angle in a cozy home setting with plants, frames and dried flowers, soft window light; "
                "(3) balanced low three-quarter angle with lamp, book and decor props, natural light; "
                "(4) top-down / 45-degree angle near a window with vase, greenery and books, soft natural light. "
                "The exact same product stays recognizable in every panel."
            )
        else:
            framing_rule = {
                "product_closeup": (
                    "frame ONLY the product and a hand: the presenter's face, torso, waist and legs are all "
                    "completely out of frame; the camera is very close with a tight/macro field of view"
                ),
                "chest_up": (
                    "the frame cuts just below the chest and only the head, neck and upper chest are visible; "
                    "the waist, hips and legs are all below the frame; keep a chest-up distance, not a waist-up"
                ),
                "waist_up": (
                    "the frame cuts at the waist: head, shoulders, torso to the waist and the product are visible; "
                    "the hips and legs are below the frame; keep a half-body distance"
                ),
                "three_quarter": (
                    "the frame cuts at mid-thigh: head, torso to the thighs and the product are visible; "
                    "knees and lower legs are below the frame; keep a three-quarter distance, wider than waist-up"
                ),
                "knee_up": (
                    "the frame cuts just above the knees: head, torso, hips, thighs and the product are visible; "
                    "only the lower legs and feet are below the frame; keep a knee-up distance, wider than three-quarter"
                ),
                "full_body": (
                    "the whole presenter from head to feet plus the product is visible, with headroom above and "
                    "floor space below the feet; pull the camera far back and lower to fit the entire body"
                ),
            }.get(project.get("ecom_framing"))
            pieces.append(
                "All four panels show the SAME live-selling presenter holding the SAME product to camera in a natural, "
                "approachable live-commerce pose, addressing the viewer. The product must remain clearly visible and "
                "recognizable as the exact product in the reference. The presenter keeps a consistent identity, face, "
                "hairstyle, body proportions and outfit across all four panels. The presenter's mouth must be naturally "
                "closed with a calm, neutral smile or a softly neutral expression — never open, never a talking/posed "
                "open mouth — because this panel is used as the video's key first frame and an open mouth breaks the "
                "opening lip-sync. "
                f"Every panel uses the SAME selected camera framing: {framing}. "
                + f"\nHARD FRAMING RULE (overrides everything, including the reference image): {framing_rule} "
                "(mandatory)\n"
                "The chosen framing is measured on the PDF/BODY, not on the reference image. The reference image is "
                "only an IDENTITY and appearance authority (face, hair, outfit, body proportions). NEVER copy the "
                "reference image's own crop, pose, vertical framing, camera distance or how much of the body it shows. "
                "If the reference is a tight waist-up crop but the chosen framing is full-body / knee-up / three-quarter, "
                "you MUST widen the camera distance accordingly and show exactly the required portion of the body; if "
                "the chosen framing is chest-up / product close-up, move closer and cut exactly there. Keep the same "
                "chosen framing and camera distance in all four panels."
            )
            if realistic:
                pieces.append(
                    "The four panels must be four genuinely different camera/setting turns so the customer can compare "
                    "looks, all shot like real unretouched phone/live footage in the SAME scene described in the theme: "
                    "(1) straight-on hero angle, natural light, realistic phone-shot look; "
                    "(2) gentle three-quarter angle, natural light; "
                    "(3) a slightly lower three-quarter angle for a livestream feel; "
                    "(4) a 45-degree / product-friendly angle near the described background. "
                    "Every panel keeps the SAME background scene from the description (do not switch to a studio, plain "
                    "wall or indoor home if the theme names an outdoor scene like a peach orchard). Use realistic, "
                    "moderate contrast, true color, no over-bright or hyper-sharp retouching, looking like an everyday "
                    "real phone photo. Keep the presenter and the same product recognizable in every treatment."
                )
            else:
                pieces.append(
                    "The four panels must be four genuinely different visual treatments so the customer can compare looks: "
                    "(1) bright clean studio livestream, soft ring light, shallow depth; "
                    "(2) warm cozy home/lifestyle tabletop scene with natural window light; "
                    "(3) premium dramatic product-poster look, strong key light, tight editorial crop; "
                    "(4) energetic colorful promo/commercial look with vivid saturated accent lighting. "
                    "Keep the presenter and the same product recognizable in every treatment."
                )
        if has_character:
            pieces.append(
                "Reference image 1 is the ONLY non-negotiable presenter identity authority. Preserve the exact face, "
                "facial structure, hairstyle, body proportions and outfit design from Reference image 1; redraw it into "
                "each new lighting/setting without copying the reference pose, background, props or composition."
            )
        if has_product:
            pieces.append(
                "The product reference is the highest-priority product authority across all four panels: preserve its "
                "exact shape, colors, materials, proportions and distinguishing features in every panel. A realistic "
                "product rendering is required; never invent a different product."
            )
        elif talking_head:
            pieces.append(
                "The image shows the SAME talking presenter to camera in a natural self-media sharing pose, with NO product in frame. "
                "The presenter keeps a consistent identity, face, hairstyle, body proportions and outfit. "
                "Hands are free and not holding anything. The presenter's mouth must be naturally closed with a calm, neutral smile — "
                "never open, never a talking/posed open mouth — because this image is the video's key first frame and an open mouth breaks the opening lip-sync. "
                f"MANDATORY camera framing, measured on the BODY: {framing}. "
                "The chosen framing overrides the pose/crop of any reference image; never copy the reference's own crop. "
                f"Use this treatment: {treatment}."
                + (" 整体像真实手机实拍、未精修：自然光线、低对比、真实室内环境，不像精修海报。" if realistic else "")
            )
        elif talking_head:
            pieces.append(
                "The image shows ONLY the exact character from the reference image (the IP mascot / cartoon figure as-is, in its OWN style and design), "
                "talking to camera in a natural self-media sharing pose, with NO product in frame and NO human presenter / person / extra figure. "
                "The subject keeps exactly the reference's own design: shape, proportions, colors, features and rendering style (a cartoon stays cartoon, a photographic character stays photographic); "
                "do not humanize it into a real woman, and do not add a second subject. "
                "The subject's mouth must be naturally closed with a calm, neutral smile — never open — because this image is the video's key first frame and an open mouth breaks the opening lip-sync. "
                f"MANDATORY camera framing, measured on the BODY of the subject: {framing}. "
                "The chosen framing overrides the pose/crop of any reference image; never copy the reference's own crop. "
                f"Use this treatment: {treatment}."
                + (" 整体像真实手机实拍、未精修：自然光线、低对比、真实室内环境，不像精修海报。" if realistic else "")
            )
        else:
            pieces.append(
                "The narration/script below is the only product description. Design a single, concrete, realistic "
                "sellable product that matches the script and keep the same product in every panel."
            )
        if has_style:
            style_number = (1 if has_product else 0)
            pieces.append(
                f"Reference image {style_number} is the ABSOLUTE rendering-medium and visual-style authority for all "
                "four panels. Meticulously match its color palette, light direction, white balance, saturation, "
                "contrast, luminance range, materials and editorial mood; a dark reference stays dark, a vivid "
                "reference never becomes pale or Morandi. Ignore its literal background scene, subject, text and "
                "composition and instead design four new selling scenes in that visual series."
            )
        if style_fingerprint:
            pieces.append(
                f"Apply only this style fingerprint: {style_fingerprint}. Never copy any reference background, "
                "objects, text, composition or subject matter."
            )
        if subject:
            theme_rule = (
                "The '带货主题/产品说明' description below is the AUTHORITY for both the product and the background "
                f"scene. Reproduce the background it names (e.g. a peach orchard) exactly in every panel; never replace a "
                "described outdoor/location background with a default studio, plain wall, generic indoor home or blank "
                "backdrop. Only when the description gives no specific background may you use a lived-in, layered decor "
                f"scene. Product / selling theme: {subject}"
            )
            if product_only:
                theme_rule = f"Product / selling theme: {subject}"
            pieces.append(theme_rule)
        script = str(project.get("script") or "").strip()
        if script:
            pieces.append(f"The presenter's selling narration is: {script[:1400]}")
        pieces.append(
            "Every panel is a single realistic live-commerce selling moment, not a time sequence, and contains no text."
        )
        return "\n".join(pieces)

    def ecommerce_individual_prompt(self, project: dict[str, Any], variant: int) -> str:
        """Build one full-resolution single-shot prompt for a wide framing.

        Used when the selected 画面范围 is a big/wide framing (full-body, knee-up)
        where a 2x2 contact sheet would shrink the person to unusably few pixels.
        Each variant is one full-image seller shot at full resolution; the four
        variants differ in camera angle / lighting / setting so the customer can
        compare looks, but keep the same identity, product, background and framing.
        """
        has_character = bool(project.get("character_reference"))
        has_product = bool(project.get("product_reference"))
        has_style = bool(project.get("style_reference"))
        fixed_style = ecom_fixed_style_fingerprint(project)
        if fixed_style:
            # 选中固定出图风格：忽略用户上传的风格图，用固定画风。
            has_style = False
        framing = ecom_framing_en(project.get("ecom_framing"))
        product_only = is_product_only(project)
        talking_head = is_talking_head(project)
        style_fingerprint = (
            fixed_style
            if fixed_style
            else str(project.get("style_reference_summary") or project.get("style_description") or "").strip()
        )
        subject = str(project.get("subject_description") or "").strip()

        _treatment_index = max(0, min(3, variant - 1))
        realistic = str(project.get("ecom_style") or "") == "realistic"
        polished = str(project.get("ecom_style") or "") == "polished"
        if product_only:
            # 纯产品路线：第二步只出“场景/背景图”，不含产品主体，供第三步在场景里摆放产品。
            treatment = [
                "an empty staged scene: an indoor tabletop styled with books, a table lamp, a vase, greenery and dried flowers, soft natural light, as a clean product-ad background, no product in frame",
                "an empty staged scene: a real room tabletop with greenery, a picture frame and dried flowers beside a window, natural daylight, no product in frame",
                "an empty staged scene: a real indoor corner with a lamp, books and decor objects, shot from a low three-quarter angle, natural light, no product in frame",
                "an empty staged scene: a windowsill tabletop with a vase, greenery and books, natural daylight, no product in frame",
            ][_treatment_index]
        elif talking_head:
            # 自媒体口播：只传人物、不出现产品，人物在场景里自然分享，不拿任何产品。
            treatment = [
                "the EXACT reference character (the IP mascot / cartoon figure as-is, in its own style and design) facing the camera in a natural self-media sharing pose, hands free and not holding anything, soft natural light, real indoor setting, no product and no human presenter",
                "the EXACT reference character (the IP mascot / cartoon figure as-is, in its own style and design) slightly turned toward the camera in a relaxed sharing pose, hands free and not holding anything, warm natural window light, real setting, no product and no human presenter",
                "the EXACT reference character (the IP mascot / cartoon figure as-is, in its own style and design) from a gentle three-quarter angle, hands free and not holding anything, natural light, real setting, no product and no human presenter",
                "the EXACT reference character (the IP mascot / cartoon figure as-is, in its own style and design) facing the camera with a natural sharing expression, hands free and not holding anything, soft light, real setting, no product and no human presenter",
            ][_treatment_index]
        elif polished:
            # 精修风格：主播带货，保留精修电商质感。
            treatment = [
                "a polished straight-on live-commerce angle with clean refined studio light and rich, moderate contrast",
                "a gentle three-quarter angle with premium lifestyle styling and controlled soft key light",
                "a balanced low three-quarter angle with shallow depth of field and editorial finish",
                "a 45-degree / top-down-friendly angle with clean, crisp, product-ad lighting",
            ][_treatment_index]
        elif realistic:
            # 实拍风格：主播带货，手机实拍质感，自然光、真实环境。
            treatment = [
                "主播正对镜头，站在/坐在主题描述的真实场景里，手拿产品对镜头介绍，手机实拍，背景遵循主题说明",
                "主播在主题描述的真实场景里微微侧身看向镜头，手拿产品，手机实拍，背景遵循主题说明",
                "主播在主题描述的真实场景里，从低一点的三四分之三角度拍，自然光，背景遵循主题说明",
                "主播在主题描述的真实场景里，自然光，手拿产品看镜头，手机实拍，背景遵循主题说明",
            ][_treatment_index]
        elif has_style:
            # 主播带货 + 风格图：四张保持同一画风/色调/光线，只换角度与构图。
            treatment = [
                "the SAME visual style, palette and lighting as the style reference, straight-on hero angle",
                "the SAME visual style, palette and lighting as the style reference, gentle three-quarter angle",
                "the SAME visual style, palette and lighting as the style reference, low-angle poster framing",
                "the SAME visual style, palette and lighting as the style reference, 45-degree / detail-friendly angle",
            ][_treatment_index]
        else:
            treatment = [
                "straight-on hero shot with soft clean studio light and shallow depth",
                "three-quarter angle in a warm lifestyle setting with natural window light",
                "dramatic low-angle poster look with a strong key light",
                "45-degree / top-down detail-friendly angle with vivid saturated accent lighting",
            ][_treatment_index]

        pieces: list[str] = []
        pieces.append(
            "Create ONE single full-resolution e-commerce selling still image. "
            "One frame only, no grid, no panels, no gutters, no labels, no captions, no price tags, "
            "no buttons, no logos, no watermarks, no overlays, no decorative lettering and no added on-screen text; "
            "but keep the product's own printed label, brand name and any text printed directly on the product or its "
            "packaging, since that is part of the product's real appearance."
        )
        if product_only:
            pieces.append(
                "The image is a SCENE-ONLY background: no presenter, no person, no hands, no face, no body and NO product in the frame. "
                "Generate only the staged scene/background (surface, props, lighting and atmosphere) where products will later be placed, "
                f"using: {treatment}. "
                "Keep it clean, natural and realistic like a commercial product-ad setting, with enough open surface for products to be placed later."
            )
        else:
            pieces.append(
                "The image shows the SAME live-selling presenter holding the SAME product to camera in a natural, "
                "approachable live-commerce pose. The presenter keeps a consistent identity, face, hairstyle, body "
                "proportions and outfit. The presenter's mouth must be naturally closed with a calm, neutral smile or a "
                "softly neutral expression — never open, never a talking/posed open mouth — because this image is used "
                "as the video's key first frame and an open mouth breaks the opening lip-sync. "
                f"MANDATORY camera framing, measured on the BODY: {framing}. "
                "The chosen framing overrides the pose/crop of any reference image; never copy the reference's own "
                "crop. On a big framing keep enough headroom above and floor space below. "
                f"Use this treatment: {treatment}."
                + (" 整体像真实手机实拍、未精修：自然光线、低对比、真实室内环境，不像精修海报。"
                   if realistic else "")
            )
        if has_character:
            pieces.append(
                (
                    "Reference image 1 is the ONLY non-negotiable SUBJECT AND RENDERING-STYLE authority. The subject is exactly the character in this reference "
                    "(the IP mascot / cartoon figure / photographic person, in its own style and design). Do NOT humanize it into a real person, do NOT add any human presenter, "
                    "and do NOT redraw it as a different rendering style. Discard only the reference's pose, background, props, layout and composition; create the new panel from the shot prompt. "
                    if talking_head else
                    "Reference image 1 is the ONLY non-negotiable presenter identity authority. Preserve the exact face, "
                    "facial structure, hairstyle, body proportions and outfit design; redraw it into this new lighting/setting "
                    "without copying the reference pose, background, props or composition."
                )
            )
        if has_product and not product_only:
            pieces.append(
                "The product reference is the highest-priority product authority: preserve its exact shape, colors, "
                "materials, proportions and distinguishing features. A realistic product rendering is required."
            )
        if has_style:
            style_number = 1 if product_only else (1 + (1 if has_character else 0) + (1 if has_product else 0))
            pieces.append(
                f"Reference image {style_number} is the ABSOLUTE rendering-medium and visual-style authority. Match its "
                "color palette, light direction, white balance, saturation, contrast, luminance range, materials and "
                "editorial mood; ignore its literal background, subject, text and composition."
            )
        if style_fingerprint:
            pieces.append(f"Apply only this style fingerprint: {style_fingerprint}. Never copy any reference background, objects, text, composition or subject matter.")
        if subject:
            if product_only:
                pieces.append(f"Scene / setting theme: {subject}（仅用于场景氛围，画面中不出现产品）")
            elif talking_head:
                pieces.append(
                    "The '带货主题/场景说明' below is the AUTHORITY for the background scene the person appears in. "
                    "Reproduce the background it names (e.g. a peach orchard) exactly; never replace a described outdoor/ "
                    "location background with a default studio, plain wall, generic indoor home or blank backdrop. "
                    f"Scene / sharing theme: {subject}（画面中只出现人物，不出现产品）"
                )
            else:
                pieces.append(
                    "The '带货主题/产品说明' description below is the AUTHORITY for both the product and the background "
                    "scene. Reproduce the background it names (e.g. a peach orchard) exactly; never replace a described "
                    "outdoor/location background with a default studio, plain wall, generic indoor home or blank "
                    f"backdrop. Only when the description gives no specific background may you use a lived-in scene. "
                    f"Product / selling theme: {subject}"
                )
        script = str(project.get("script") or "").strip()
        if script and not product_only:
            pieces.append(f"The presenter's selling narration is: {script[:1400]}")
        pieces.append(
            "The image is a single realistic live-commerce scene, not a time sequence, and contains no text."
        )
        return "\n".join(pieces)

    def ecommerce_segment_prompt(
        self,
        project: dict[str, Any],
        segment: dict[str, Any],
        *,
        index: int,
        total: int,
        previous_prompt: str = "",
    ) -> str:
        """Build the per-segment Chinese action prompt for a seamless relay (接龙).

        Each segment's prompt is driven by its own narration and rotated across a
        small set of natural live-selling beats (slight camera moves, product
        lift, product close-up) so the whole clip does not stay frozen. The
        previous segment is echoed as an airlock/anchor so consecutive segments
        keep the same subject, product, scene and light while still allowing a
        gentle change in framing inside the segment. Boundaries remain seamless
        because H3 Motion-Context carries the previous segment's tail latent.
        """
        narration = _clean_model_text(str(segment.get("narration") or "")).strip()
        action = _clean_model_text(str(segment.get("video_prompt") or "")).strip()
        if not narration:
            narration = "主播继续介绍产品"
        framing_en = ecom_framing_en(project.get("ecom_framing"))
        product_only = is_product_only(project)

        # Rotate a few natural beats so every segment feels different without
        # breaking continuity: open frame, step-forward/retreat, gentle orbit,
        # lock, opposite-orbit, settle back. No push-in (it hurt lip-sync).
        # 产品广告多镜头拼切：镜头1以分镜图构图开场；镜头2/3/4按用户原话，
        # 画面声明与动作严格分行，绝不额外加"切镜/不接力"等负面控制。
        product_beats = [
            # (画面声明, 本段动作)
            # 镜头1：一只手拿产品展示整体。
            ("纯产品展示（无人物、无面孔、无身体，可出现人手）",
             "开场第一帧一只手已经拿着一个产品（只露手，不露身体），"
             "倾斜展示整体造型、材质与主视觉，做一次很轻的缓慢推近，随后手把产品放回桌上。"),
            # 镜头2：单个产品特写的取景 → 镜头缓慢横移，把旁边第二个同款产品带进画面。
            # 实测：让产品"凭空出现/自己滑入"时，模型会重新编造一个与参考图纹理不同的
            # 实例（苹果斑纹对不上）；用"人手把产品放进画面"则会多出一只手。这里改成
            # "第二个产品从第一帧起就真实存在、全程静止不动，只由镜头横移改变取景"，
            # 画面里的数量由物理摆放决定，不用让物体中途出现或移动。
            ("纯产品展示（无人物、无人手、无面孔、无身体）",
             "开场第一帧画面只取景到一个产品的特写，第二个同款产品从第一帧起就已经真实摆在它旁边、"
             "全程静止不动，镜头从第一个产品一侧极缓慢地横移，把第二个同款产品自然带进画面，"
             "结束时两个产品并列清晰可见；全程画面中始终只有这两个产品，"
             "产品不出现、不消失、不移动、不翻滚、不增减，只有镜头在极缓慢横移；"
             "全程两个产品都必须与参考产品完全同款：相同的颜色、光泽、比例与表皮斑纹分布，"
             "不得出现颜色、斑纹或造型不同的第二个产品；严禁出现人手、手指、手臂、人物、面孔或身体，"
             "严禁产品凭空出现或自行滑入画面；镜头基本固定，只做极轻微的缓慢横移。"),
            # 镜头3：3 个同款产品精致排列。
            ("纯产品展示（无人物、无人手、无面孔、无身体）",
             "开场第一帧已有且仅有 3 个同款产品精致排列，两个产品挨在一起，一个产品横躺着。"
             "全程保持这 3 个产品，不从单个产品变成多个。镜头缓缓拉近。"),
            # 镜头4：两个产品并列摆放、人手抚摸。
            ("纯产品展示（无人物、无面孔、无身体，可出现人手）",
             "开场第一帧只有两个产品并列摆放的整体特写，一秒后出现一只人手拿着第三个同款产品摆放在旁边，完成后总数为三个，然后轻轻抚摸产品。镜头缓缓拉近。"),
        ]
        presenter_beats = [
            # 电商固定构图讲解主播：每段 10~13 秒，全程锁定分镜图(<Picture 1>)构图，
            # 之后在整段时间里做一串连贯、自然的带货动作与表情眼神变化（多次、不重复），让长镜头不冷场、
            # 不单调；相机全程完全固定，动作始终不改变景别、人物占比，也不向镜头方向递近/举起。
            "固定：相机完全固定不动；保持分镜图(<Picture 1>)构图；随后主播抬起另一只手、用手指向产品做介绍强调，眼神看向产品再看向镜头；接着把产品在原地轻轻转动展示侧面，放下另一只手做摊掌手势，再指一指产品的不同位置讲细节；全程配自然点头、眨眼与微笑，眼神在镜头和产品之间来回切换，表情热情、有带货感染力。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播双手端起产品在胸前轻轻展示，眼睛看着产品和镜头；接着一只手托住产品、另一只手摊开掌心朝上介绍，再轻点产品强调成分；随后把产品放回胸前原位，身体轻微侧向镜头、头部随讲解微转，配自然点头与微笑，表情真诚。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播一只手拿着产品，另一只手摊开掌心朝上做介绍手势，头部随讲解微转；接着把产品往旁边轻转角度给侧面，视线跟过去看产品再回到镜头；随后另一只手做两次小幅肯定的手势，眼神在与镜头和产品间切换，配自然眨眼与微笑，表情自信。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播把产品往旁边轻轻转一下展示侧面，头部和视线跟过去看产品，再回到镜头；接着用手指点在产品上介绍特点，另一只手做小幅摊掌强调，再把产品在胸前轻转回来，配点头、眨眼与微笑，表情自然。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播用手指轻轻点在产品上介绍成分或特点，另一只手做小幅肯定手势；接着把产品轻轻举到胸前展示、手再放回原处，另一只手摊开掌心朝上介绍；随后眼神看向产品再看向镜头，配自然点头、眨眼与微笑，表情专注。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播把产品在胸前轻轻转动展示侧面，另一只手向旁边摊开示意，身体轻微侧向镜头；接着手指点产品讲细节、手放回，再摊掌强调一次，眼神与表情自然热情；配自然点头、眨眼与微笑。",
            "固定：相机完全固定不动；保持分镜图构图；随后主播拿稳产品看镜头，另一只手轻轻拍一下产品表示质感，再摊手做强调；接着把产品在胸前轻轻转一下展示，另一只手做介绍手势，眼神看向产品再看向镜头，配自然点头、眨眼与微笑，表情真诚、有感染力。",
        ]
        talking_beats = [
            # 自媒体口播：只传人物、不出现产品。全程固定机位 + 保持分镜图的宽构图与完整背景，
            # 只做小幅手势/表情/眼神，绝不推进、拉近、换景别或偏移背景，接力才不丢背景。
            "固定：相机完全固定不动；全程保持分镜图(<Picture 1>)的宽构图与完整背景，画面中不得出现产品；主播看向镜头，抬起一只手在身侧做小幅的分享强调手势，眼神随讲解在镜头与画面外之间切换，另一只手自然放；配自然点头、眨眼与微笑，表情亲和、有分享感；动作始终不改变景别、人物占比与背景范围。",
            "固定：相机完全固定不动；全程保持分镜图(<Picture 1>)的宽构图与完整背景，画面中不得出现产品；主播双手在**身侧（不贴近镜头）**小幅摊开再收回，头部随讲解微转，眼睛看向镜头；配自然点头、眨眼与微笑；动作不推进、不拉近、不改变景别或背景。",
            "固定：相机完全固定不动；全程保持分镜图(<Picture 1>)的宽构图与完整背景，画面中不得出现产品；主播单手（不贴近镜头）做小幅强调手势、另一只手自然垂放，头部随讲解微微摆动；配自然眨眼、点头与微笑；始终保持分镜图景别与完整背景。",
            "固定：相机完全固定不动；全程保持分镜图(<Picture 1>)的宽构图与完整背景，画面中不得出现产品；主播微微侧向镜头，头部随讲解移动，双手在**身侧**小幅开合做分享手势；接着回到正对镜头，眼神看向镜头，配自然点头、眨眼与微笑；全程不改变构图、景别与背景范围。",
        ]
        branch = ecom_branch(project)
        if branch == "product_only":
            beats = product_beats
        elif branch == "talking_head":
            beats = talking_beats
        else:
            beats = presenter_beats
        if branch == "product_only":
            # 镜头1用 beats[0]；镜头2/3/4用 beats[1]/[2]/[3]，之后持续循环 2/3/4。
            if index <= 1:
                beat_scene, beat_action = beats[0]
            else:
                beat_scene, beat_action = beats[1 + ((index - 2) % 3)]
        else:
            # 全部镜头固定机位，按顺序轮换不同的自然带货动作，使各段画面不雷同。
            beat = beats[(index - 1) % len(beats)]

        has_product_clause = "、产品" if branch != "talking_head" else ""
        anchor = "带货主图" if branch == "presenter" else "分镜图"
        prev_section = (
            f"上一段是接龙开场，本段无需衔接；保持{anchor}的构图{has_product_clause}、人物、背景与光线即可。"
            if index == 1 or not previous_prompt
            else (
                f"接龙衔接：上一段的末帧构图{has_product_clause}、人物、背景与光线必须延续到本段开头，"
                f"采样开头 22 帧（约 0.917 秒）是随后会被工作流裁掉的隐藏 Motion-Context 重叠区，"
                f"它只复现上一段末尾的同一人物{has_product_clause}、场景、机位、动作与配音尾音；隐藏重叠区结束后，"
                f"成片从本段配音的第一个音素立即继续讲解，不增加可见停顿，也不延迟本段动作；"
                f"相邻段边界必须无缝，且本段相机全程完全固定不动、无任何推拉摇移环绕。"
            )
        )
        if product_only:
            return (
                f"画面：{beat_scene}\n"
                f"本段旁白（作为连续背景音，不驱动口型，不新增、不转写、不改写台词）。\n"
                f"本段动作：{beat_action}\n"
                "产品本身、品牌与光线保持一致避免穿帮；不出现文字、字幕、Logo、水印；"
                "画面整体保持真实电商产品广告质感。"
            )
        if branch == "talking_head":
            return (
                f"人物：面向镜头，保持与分镜图一致的人物、服装、背景和光线（画面中不出现产品）。\n"
                "完全跟说，口型完全由说话音频驱动。嘴型和音节时序必须逐音节匹配音频。\n"
                f"{prev_section}\n"
                f"本段动作：{beat}\n"
                 "约束：画面构图、景别、相机距离与人物在画面中的比例完全锁定分镜图，全程保持分镜图的宽构图与完整背景，"
                 "不推进、不拉近、不改变景别或背景范围，相机完全固定不动、无任何推拉摇移环绕；"
                "在整段时间内持续做多个连贯、有变化的分享手势与表情眼神变化（不只是一个动作停下来等），让长镜头不冷场、不单调，动作克制，"
                "不改变画面构图、景别、相机距离与人物在画面中的占比，始终不走出画面；"
                "镜头全程完全固定不动、无任何推拉摇移环绕，相机不跟随人物移动，严禁推镜头；"
                "人物身体、头与脸保持远离镜头，人物头部禁止凑近镜头；画面中不得出现任何产品；"
                "人物表情与动作要自然生动、有分享感染力：带着笑意、眼神像在跟观众交流，眉头与眉毛随语速自然变化，"
                "不能面无表情、僵直定住；"
                "完全跟说，口型完全由说话音频驱动，嘴型和音节时序必须逐音节匹配音频；人物身份、背景与光线全程一致；"
                "不出现文字、字幕、Logo、水印；"
                "画面整体保持真实口播质感。"
            )
        return (
            f"主播：面向镜头，拿着带货主图中的同款产品，保持与带货主图一致的人物、服装、产品、背景和光线。\n"
            "完全跟说，口型完全由说话音频驱动。嘴型和音节时序必须逐音节匹配音频。\n"
            f"{prev_section}\n"
            f"本段动作：{beat}\n"
            "约束：画面构图、景别、相机距离与人物在画面中的比例完全锁定带货主图，相机完全固定不动、无任何推拉摇移环绕；"
            "允许主播加入自然的带货介绍动作（伸手介绍产品、抬手指向产品、在胸前托起或转动产品展示、摊手或轻微侧身手势），"
            "在整段时间内持续做多个连贯、有变化的动作（不只是一个动作停下来等），让长镜头不冷场、不单调，动作克制，"
            "不改变画面构图、景别、相机距离与人物在画面中的占比，始终不走出画面；"
            "镜头全程完全固定不动、无任何推拉摇移环绕，相机不跟随人物移动，严禁推镜头；"
            "主播身体、头与脸保持远离镜头，人物头部禁止凑近镜头、禁止将产品拿至镜头前；"
            "主播表情与动作要自然生动、有带货感染力：带着笑意、眼神像在跟观众交流，眉头与眉毛随语速自然变化，"
            "不能面无表情、僵直定住；"
            "完全跟说，口型完全由说话音频驱动，嘴型和音节时序必须逐音节匹配音频；人物身份、产品、背景与光线全程一致；"
            "不出现文字、字幕、Logo、水印；"
            "画面整体保持真实带货直播质感。"
        )

    def ecommerce_video_prompt(
        self,
        project: dict[str, Any],
        segment: dict[str, Any],
        *,
        identity_bound: bool = True,
        reference_count: int = 1,
    ) -> str:
        """Build the official MiniMax H3 Ref2VA six-field English prompt for one relay segment."""
        raw_action = _clean_model_text(str(segment.get("video_prompt") or "")).strip()
        narration = _clean_model_text(str(segment.get("narration") or "")).strip()
        # Keep only the concrete performance beat instead of the whole structured
        # Chinese block, so detailed_description stays clean and the exact台词 can
        # be written into <d>[Chinese] 原文</d> (the model then mouths those words).
        if "本段动作：" in raw_action:
            action = raw_action.split("本段动作：", 1)[1].split("约束：", 1)[0].strip()
        else:
            action = raw_action
        lip_contract = (
            "The lips, jaw, cheeks and lower-face muscles remain synchronized with every phoneme and pause in "
            "<Audio 1> for the whole clip. Keep the <Picture 1> framing and the presenter's on-screen size essentially "
            "the same as the reference image from the first delivered frame to the last, so the framing stays stable; the "
            "presenter's body, head and face stay back from the lens the whole time, no push-in, no face-close-up, no "
            "product-lift-toward-the-camera."
        )
        is_first = int(segment.get("index") or 1) == 1
        reference_count = max(1, min(3, int(reference_count)))
        product_only = is_product_only(project)
        framing_en = ecom_framing_en(project.get("ecom_framing"))
        if product_only:
            from .product_contract import product_fallback
            return product_fallback(action)
        # The bound references beyond the chosen 带货主图 are, in order:
        # 视频段只引用主图 + 产品图：主图承担身份+构图+背景+首帧，产品图只锁产品。
        extra_roles = [role for role in ("product",) if project.get(f"{role}_reference")]
        extra_refs = "".join(
            (
                f"\n<Picture {index}> is the 'product' "
                f"reference: it locks only that attribute and never overrides the composition, background, product or scene of <Picture 1>."
            )
            for index, role in enumerate(extra_roles[:2], start=2)
        )
        if not action:
            action = (
                "The presenter keeps the exact posture, arm/hand position and product placement shown in <Picture 1>, then "
                "naturally reaches toward the product, points at it and gently rocks or turns it in place to show the side while "
                "speaking the narration warmly with a genuine live-selling expression, within the same framing and shot size."
            )
        product_directive = (
            "The framing, camera distance, subject scale and composition stay locked to <Picture 1> for the whole clip; "
            "the presenter keeps the exact posture, arm/hand position and product placement shown in <Picture 1>, with the lips "
            "and lower face articulating in sync with <Audio 1>; after that the presenter may make natural live-selling gestures, such as reaching out toward the "
            "product, pointing at it, gently rocking or turning it in place to show the side, or a subtle side lean and hand gesture, "
            "and keep making a flowing series of these small gestures plus eye, brow, nod and smile changes throughout the long "
            "segment so the shot never freezes on one pose; the presenter's on-screen size and the subject scale stay essentially "
            "the same as <Picture 1> from first delivered frame to last, all within the same framing and shot size without leaving "
            "the frame. The camera does not move toward the presenter and the presenter's body, head and face stay back from the "
            "lens the whole time; no push-in, no face-close-up, no product-lift-toward-the-camera. The camera stays completely "
            "fixed and lock-off for the whole clip with no pan, tilt, orbit, dolly, push-in, re-frame or product close-up cut, and "
            "no hard multi-shot cutting that would break the relay boundary. The presenter holds a warm live-selling expression: an "
            "easy smile, bright engaged eyes aimed at the audience, animated brows, natural nods and product-introducing gestures, "
            "never emotionless or frozen."
        )
        opening_directive = (
            "Begin exactly from <Picture 1>; [Shot 1] frame zero = <Picture 1>."
            if is_first else (
                "The sampling timeline begins with a hidden 22-frame Motion-Context overlap copied from the previous "
                "segment's real tail and matching narration tail; those overlap frames are removed before delivery. "
                "At the first delivered frame, continue immediately with the first phoneme and motion of the current "
                "<Audio 1>, with no visible hold, no restart, and no reset to a static <Picture 1> freeze. "
                "The [Shot 1] frame zero and the whole-clip composition, framing, camera distance and subject scale still "
                "begin from and stay locked to <Picture 1>."
            )
        )
        picture_retention = (
            "<Picture 1> ([Shot 1] first frame): fully_preserved - preserve the approved opening composition, "
            "presenter, product, prop, background, scene, light and camera position.\n"
            if is_first else (
                "<Picture 1>: fully_preserved as the presenter, product, environment and composition identity anchor; "
                "the actual opening pixels come from the previous segment's pinned Motion Context and must not reset "
                "to the original keyframe.\n"
            )
        )
        if identity_bound:
            return (
                "subject_definitions:\n"
                "<Picture 1> is the approved live-selling identity, product, environment and composition anchor for [Shot 1].\n"
                "<Subject 1> is the speaking live-selling presenter whose authoritative facial identity, facial "
                "structure, hairstyle, clothing and body identity come from <Picture 1>; the same exact product held "
                "by the presenter is the shared subject throughout. The visible background, scene, props and light "
                "shown in <Picture 1> are preserved as the shared environment throughout."
                f"{extra_refs}\n"
                "<Audio 1> is the complete supplied narration segment for <Subject 1> (S1) and defines the exact vocal "
                "timing and performance boundaries.\n\n"
                f"summary:\n[keyframe completion + reference generation + audio reuse] {opening_directive} "
                "preserve <Subject 1> and the product, and perform one continuous live-selling shot with "
                "<Audio 1>, with the camera completely fixed and lock-off for the whole clip (no push, pan, orbit or "
                "dolly), keeping the <Picture 1> framing the whole time while the presenter "
                "makes natural product-introducing "
                "gestures such as reaching toward, pointing at and slightly raising the product, with no product close-up cut.\n\n"
                "retention_analysis:\n"
                f"{picture_retention}"
                "<Subject 1> (appears in [Shot 1]): fully_preserved - preserve the exact facial identity, facial "
                "proportions, hairstyle, clothing and body identity from <Picture 1> and keep the same product "
                "recognizable throughout.\n"
                "<Audio 1>: fully_copy - reuse the complete supplied narration as the target video's final synchronized "
                "speech track.\n\n"
                f"detailed_description:\n{opening_directive} [Shot 1] "
                f"<Subject 1> (S1) performs the supplied narration while retaining the identity and product from "
                f"<Picture 1>. {action} {product_directive} The scene, background, props and lighting from <Picture 1> "
                "stay visually consistent and are never replaced by a blank or plain background. "
                f"{lip_contract} The final frame keeps the presenter, product, background and "
                "composition stable so the next relay segment can continue the same motion seamlessly.\n\n"
                "overall_soundscape:\nRetain the environmental, breathing and non-musical sounds already contained in "
                "<Audio 1>; introduce no additional dialogue.\n\n"
                "non_diegetic_music:\nRetain only music already present in <Audio 1>; add no new non-diegetic music."
            )[:8000]
        return (
            "subject_definitions:\n"
            "<Subject 1> is the speaking live-selling presenter and composition shown in <Picture 1>, preserving the "
            "visible facial identity, hairstyle, clothing, accessories, body proportions, the held product, framing "
            "and spatial relationships.\n"
            "<Audio 1> is the complete supplied narration segment for <Subject 1> (S1) and defines the exact vocal "
            "timing and performance boundaries.\n\n"
            "summary:\n[reference generation + audio reuse] One continuous uncut live-selling performance preserves the "
            "approved keyframe composition while <Subject 1> (S1) performs in precise synchronization with <Audio 1>.\n\n"
            "retention_analysis:\n<Subject 1>: fully_preserved - the visible identity, appearance, held product, "
            "background, scene, composition and spatial relationships from <Picture 1> are retained.\n"
            "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete final audio track.\n\n"
            "detailed_description:\nThe target remains visually consistent with the approved keyframe. [Shot 1] "
            f"<Subject 1> (S1) performs the complete spoken live-selling activity in <Audio 1>. {action} "
            f"{product_directive} {lip_contract} The background, scene, "
            "props and lighting from <Picture 1> remain consistent and are never replaced by a plain background. The "
            "camera stays completely fixed and lock-off on one continuous uncut shot (no push, pan, orbit or dolly), "
            "with no product close-up cut: the <Picture 1> framing is kept the whole time, "
            "and the presenter may make "
            "natural product-introducing gestures such as reaching toward, pointing at and slightly raising the product; "
            "the approved final composition is held for a seamless handoff to the next relay segment.\n\n"
            "overall_soundscape:\nThe environmental, breathing, and non-musical sounds already present in <Audio 1> "
            "are retained as part of the reused signal. No additional sound effects or dialogue are introduced.\n\n"
            "non_diegetic_music:\nAny music already contained in <Audio 1> is retained only as part of the reused "
            "source signal. No additional non-diegetic music is introduced."
        )[:8000]

    def optimize_ecommerce_h3_prompt(
        self,
        project: dict[str, Any],
        segment: dict[str, Any],
        *,
        identity_bound: bool = True,
        use_llm: bool = True,
        reference_count: int = 1,
    ) -> str:
        """Convert one e-commerce relay segment's Chinese action to six-field H3 English.

        Prefers the configured text model (same Ref2VA rules used by 数字人/漫剧)
        so the product presentation, subject relationship and `<Audio 1>:
        fully_copy` lip-sync contract are written by the LLM instead of a fixed
        template. Falls back to the deterministic template offline so the module
        still works without a configured API key.
        """
        if segment.get("builtin_template_off"):
            # 用户手动关闭本段内置模板：只保留最小六字段骨架 + 必要的音频契约。
            product_only = is_product_only(project)
            return self._custom_template_h3_prompt(
                project, segment,
                identity_bound=max(1, min(3, int(reference_count))) > 1,
                lip_sync=not product_only,
                audio_reference=True,
                duration=float(segment.get("duration") or 4.0),
                subject_role="product" if product_only else "presenter",
            )
        if self.configured() and use_llm:
            # 不再静默回退到模板英文：生成失败就明确抛错，让前端提示用户重试，
            # 避免用一份"假英文"视频把生成时间浪费在错误的接龙上。
            return self._ecommerce_h3_llm(project, segment, reference_count=reference_count)
        raise RuntimeError("未配置可用的文本模型，无法生成官方英文提示词，请检查 API 设置后重试")

    def _ecommerce_h3_llm(
        self,
        project: dict[str, Any],
        segment: dict[str, Any],
        *,
        reference_count: int = 1,
    ) -> str:
        action = _clean_model_text(str(segment.get("video_prompt") or "")).strip()
        if not action:
            raise ValueError("请先生成或填写当前带货动作提示词")
        narration = _clean_model_text(str(segment.get("narration") or "")).strip()
        is_first = int(segment.get("index") or 1) == 1
        talking = is_talking_head(project)
        rules = (
            ECOM_TALKING_H3_RULES if talking else
            (ECOM_PRODUCT_H3_RULES if is_product_only(project) else ECOM_H3_RULES)
        )
        reference_count = max(1, min(3, int(reference_count)))
        if is_product_only(project):
            return self._ecommerce_product_llm(project, segment, narration, action, rules)
        # 视频段只引用主图 + 产品图：主图承担身份+构图+背景+首帧，产品图只锁产品。
        ref_roles = [role for role in ("product",) if project.get(f"{role}_reference")]
        ref_map = {
            "character": "人物图（只锁定主播身份：脸、发型、服装、身体比例，不控制构图/背景）",
            "product": "产品图（只锁定产品外观：形状、颜色、材质、比例，不控制构图/背景）",
            "style": "风格图（只锁定视觉风格、色调、光线、场景氛围，不复制其具体内容）",
        }
        extra_map = "".join(
            f"\n<Picture {index}>：{ref_map[role]}" for index, role in enumerate(ref_roles[:2], start=2)
        )
        extra_rule = (
            "这些额外参考只锁定各自属性，绝不覆盖 <Picture 1> 的构图、背景、产品与场景。"
            if extra_map
            else ""
        )
        picture_role = (
            "构图、空间关系与[Shot 1] 的真实首帧。"
            if is_first else
            "构图、空间关系、人物画面占比与首帧参考；整段构图仍完全锁定 <Picture 1>，"
            "但续接段开头约 22 帧（0.917 秒）是会被裁掉的 Motion-Context 重叠区，只复现上一段真实尾帧，"
            "不得重置成 <Picture 1> 的静止首帧。"
        )
        role_map_hint = (
            "用户上传了 1 张主参考图（<Picture 1>），它是已确认的带货主图与一致性锚点。"
            "默认按 [单角色][角色1发声][保持参考构图] 处理："
            "<Picture 1> 是唯一的资格锚点，提供主播身份、脸、发型、服装、身体比例、手中产品、完整背景、场景、光线、"
            f"{picture_role}"
            f"{extra_map}{extra_rule}"
            "全程保持同一主播、同一产品、同一背景与场景、同一光线；"
            "镜头保持一个连续无切镜 [Shot 1]，全片相机完全固定不动、无任何推拉摇移环绕跟随；"
            "全程保持 <Picture 1>（分镜图）的构图、人物姿态、手部与产品位置；允许主播加入自然的"
            "带货介绍动作（伸手介绍产品、抬手指向产品、在胸前托起或转动产品展示、摊手或轻微侧身手势），"
            "并在整段时间内持续做多个连贯、有变化的动作与表情眼神变化，避免一个动作定格、让长镜头冷场；"
            "严禁推镜头；主播身体、头与脸保持远离镜头，人物头部禁止凑近镜头、禁止将产品拿至镜头前；"
            "幅度要克制，人物始终在画面内、"
            "不换人、不换产品、不改变背景与光线。禁止多镜头硬切，禁止大幅走动或整个人转出画面；"
            "主播表情必须自然、热情、有带货感染力：带着自然的笑容，眼神像在与观众交流，眉头与眉毛随语速变化，"
            "配合自然的点头、眨眼与介绍产品的手势，不能面无表情、僵直定住。"
            "完全跟说，口型完全由说话音频驱动。完全跟说，口型完全由说话音频驱动。"
            "相邻段边界必须无缝：续接段采样开头的 22 帧是会被裁掉的隐藏 Motion-Context 重叠区，"
            "只复现上一段真实尾帧与配音尾音；交付画面的第一帧立刻进入本段 <Audio 1> 的第一个音素与动作，"
            "不得再写可见的 0–2 秒等待或无对话。本段末帧的人物、产品、背景与构图应自然交给下一段。"
        )
        if talking:
            role_map_hint = (
                role_map_hint
                .replace("带货主图", "口播主图")
                .replace("手中产品、", "")
                .replace("、同一产品", "")
                .replace("、人物姿态、手部与产品位置", "、人物姿态")
                .replace(
                    "自然的带货介绍动作（伸手介绍产品、抬手指向产品、在胸前托起或转动产品展示、摊手或轻微侧身手势）",
                    "自然的分享口播手势与表情（摊手、点头、抬手强调、轻微侧身）",
                )
                .replace("、禁止将产品拿至镜头前", "")
                .replace("、不换产品", "")
                .replace("有带货感染力", "有分享口播感染力")
                .replace("介绍产品的手势", "自然的分享手势")
                .replace("人物、产品、背景与构图", "人物、背景与构图")
            )
        user = (
            f"{role_map_hint}\n\n"
            "本段带货旁白内容由 <Audio 1> 音频体现，无需抄写；介绍动作只依据带货主图(<Picture 1>)里的产品与本段动作给出，不出现旁白原文、不转写。\n"
            "当前最终中文动作提示词（这是动作、视线、表情、与产品互动和结束状态的唯一来源）：\n"
            f"[单角色][角色1发声][保持参考构图] {action}\n\n"
            "请严格按 MiniMax H3 官方 Full-Reference（Ref2VA）六字段格式，把上面的中文带货动作完整、规范地转换成官方英文提示词。"
            "必须依次输出这六个字段、每个字段都要写完整内容，且全部用英文："
            "subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music。"
            "每段结构要求：\n"
            "- subject_definitions：定义 <Subject 1> 是讲播主播（Speaker ID=(S1)），身份/脸/发型/服装/身体比例来自 <Picture 1>（与 <Picture 2> 若有则锁产品），"
            "并说明 <Audio 1> 是完整配音，fully_copy。\n"
            "- summary：以 \"[keyframe completion]\" 开头，一句话写明本段的固定镜头 + 主播表演 + 产品展示的完整概述，"
            "不得只给标签没有正文。\n"
            "- retention_analysis：用 \"<Picture 1>: fully_preserved - ...\" 和 \"<Audio 1>: fully_copy - ...\" 分别写明"
            "人物/产品/背景/构图保持、音频完整复用。\n"
            "- detailed_description：以 \"[Shot 1]\" 开头，按官方格式用自然英文写本段的首帧构图（= <Picture 1>）、"
            "固定镜头（全程无推拉摇移）、主播的动作/表情/视线/与产品互动的完整动作链，逐条覆盖中文里每一个动作、视线、表情和结束状态；"
            "不得直译、不得省略、不得新增中文里没有的元素。\n"
            "- overall_soundscape：写明环境音、呼吸声等，对白保留在 <Audio 1>。\n"
            "- non_diegetic_music：写明仅观众听见的配乐，无则写 \"None\"。\n"
            "约束：全程保持 <Picture 1>（分镜图）的构图、人物姿态、手部与产品位置；一个连续无切镜 [Shot 1]，相机完全固定不动；"
            "完全跟说，口型完全由说话音频驱动。完全跟说，口型完全由说话音频驱动；"
            "保留 <Picture 1> 的完整背景与场景（背景不是空白或纯色）；"
            "旁白是 <Audio 1> 音频驱动的口型内容，正文 (subject_definitions/summary/retention_analysis/detailed_description/overall_soundscape/non_diegetic_music) 全部用英文，"
            "不得出现任何中文旁白原文；如确需保留中文旁白，只能放在 <d>[Chinese] ... </d> 内，正文其余部分务必全英文。"
            "只输出最终六字段英文提示词本身，不要解释、不要 Markdown 围栏、不要多余文字。"
        )
        if talking:
            user = (
                user
                .replace(
                    "本段带货旁白内容由 <Audio 1> 音频体现，无需抄写；介绍动作只依据带货主图(<Picture 1>)里的产品与本段动作给出，不出现旁白原文、不转写。",
                    "本段口播旁白内容由 <Audio 1> 音频体现，无需抄写；口播动作只依据分镜图(<Picture 1>)与本段动作给出，不出现旁白原文、不转写，画面中不得出现任何产品。",
                )
                .replace("（与 <Picture 2> 若有则锁产品）", "；画面中不出现产品")
                .replace("主播表演 + 产品展示的完整概述", "主播表演 + 分享口播表演的完整概述")
                .replace("人物/产品/背景/构图保持", "人物/背景/构图保持")
                .replace("与产品互动", "分享动作")
                .replace("构图、人物姿态、手部与产品位置；", "构图、人物姿态；")
            )
        vision_args = {}
        if talking:
            from .config import PROJECTS_DIR
            image_path = PROJECTS_DIR / str(project.get("id") or "") / str(project.get("ecom_selected_image") or "")
            if image_path.is_file():
                vision_args = {"images": [image_path], "vision": True}
            user = (
                "只根据下面口播动作编写英文六字段。<Picture 1> 是已选口播场景主图，"
                "人物、完整演播室/房间、桌椅、屏幕、背景图案、颜色、光线、构图均以它为准。请根据实际图片逐项写出可见环境与主色，勿凭空猜测。定义 <Subject 2> 为原图完整环境，保留它的位置、几何与颜色。"
                "无商品仅指不新增售卖产品，不删除或替换原有布景和桌椅，不凭新闻题材发明演播室。"
                "<Subject 1> (S1) 是唯一口播者，<Audio 1> fully_copy 并驱动口型。"
                "相机保持固定；背景色彩、几何、物体位置全程保持，只有人物做自然分享动作。"
                + ("首段第一帧精确使用 <Picture 1>。" if is_first else
                   "续段开头使用上一段末尾22帧运动上下文，不重新回到原图静止姿势。")
                + "完整覆盖以下动作，不能添加产品展示、背景替换或背景消失：\n" + action
                + "\n输出完整六字段英文，不抄写旁白。"
            )
        result = _clean_model_text(self.chat(
            rules, user, temperature=0.12, max_tokens=24000,
            concurrency_mode="bulk", no_reasoning_retry=True, **vision_args,
        ))
        result = _strip_chinese_outside_markers(result)
        result = _englishize_zh(_fit_h3_prompt(result))
        if not _valid_interactive_h3_prompt(result) or not _ecom_first_frame_anchored(result):
            leaked_cn = re.findall(r"[\u4e00-\u9fff]{1,10}", re.sub(r'"[^"\n]*"', "", result))
            leaked = "、".join(sorted(set(leaked_cn)))[:120] if leaked_cn else ""
            retry = (
                user
                + "\n\n上一次输出不合格。重新逐项覆盖当前中文动作，不得使用通用兜底段落；必须全英文，严格包含并依次排列六字段"
                "（subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music），"
                "包含 <Subject 1>、<Audio 1>、(S1) 与 <Audio 1>: fully_copy；summary 必须以 '[keyframe completion]' 开头并写明概述正文（不能只给标签），"
                "并明确 <Picture 1> 是 [Shot 1] 的 frame zero、首帧必须精确复制其构图与景别、相机距离与人物画面占比，" 
                "retention_analysis 用 '<Picture 1>: fully_preserved - ...' 与 '<Audio 1>: fully_copy - ...' 标记，"
                "detailed_description 必须以 '[Shot 1]' 开头按官方格式写完整动作链；"
                "正文六字段全部用英文，不得出现中文旁白原文（如需保留只能放 <d>[Chinese] ... </d> 内）；"
                "全程构图锁定 <Picture 1>、不得重构图、不得改变景别距离；总长不超过 7000 字符。"
                + (f"\n注意：你上一版残留了中文（{leaked}），请把中文全部翻译成英文后再输出。" if leaked else "")
            )
            result = _clean_model_text(self.chat(
                rules, retry, temperature=0.05, max_tokens=24000,
                concurrency_mode="bulk", no_reasoning_retry=True, **vision_args,
            ))
            result = _englishize_zh(result)
        result = _fit_h3_prompt(result)
        if not _valid_interactive_h3_prompt(result):
            raise RuntimeError("当前带货动作转 H3 官方英文失败，请重试该接力段")
        return result

    def _ecommerce_product_llm(
        self,
        project: dict[str, Any],
        segment: dict[str, Any],
        narration: str,
        action: str,
        rules: str,
    ) -> str:
        """Product-only route: no presenter, product close-ups + camera moves, audio as background."""
        framing_en = ecom_framing_en(project.get("ecom_framing"))
        is_first = int(segment.get("index") or 1) == 1
        role_map_hint = (
            "<Picture 1> 是本段产品所在的场景、背景与光线参考（空间、台面、装饰、氛围）。"
            "<Picture 2> 是产品图，提供 <Subject 1> 产品外观（形状、颜色、材质、比例、纹理）。"
            "本段是纯产品展示，画面里只有产品（不出现人物身体、脸或全身衣物。"
            "只有当本段动作明确写了手持/取放时，才可有且仅有一只局部手；"
            "本段动作没写到手、或明确禁止人手时，画面中一律不得出现手、手指或手臂）。"
            "本镜按本镜动作描述的机位、景别与产品摆放直接开场；按中文动作写多少个产品就展示多少个"
            "（如 3 个 / 单个 / 两个），均为 <Picture 2> 里的同款产品，摆放在 <Picture 1> 的场景中。"
        )
        user = (
            f"{role_map_hint}\n\n"
            "请把下面这段中文产品动作提示词，逐字、忠实地翻译成 MiniMax H3 官方六字段英文；"
            "只补充一句 <Subject 1> 即 <Picture 2> 里的产品、<Picture 1> 为本段场景/背景/光线，其余完全按中文动作写，"
            "不新增、不省略、不改写任何运镜、景别或画面元素。\n"
            "当前最终中文产品动作提示词：\n"
            f"{action}\n\n"
            "六字段：subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music。"
            "- subject_definitions：<Subject 1> 即 <Picture 2> 里的实体商品本身；<Picture 1> 为本段场景/背景/光线；<Audio 1> 为完整背景配音，fully_copy。\n"
            "- summary：所有镜头都以 [reference generation + audio reuse] 开头，写明从第一帧已经成立的数量、摆放、景别，再写后续动作。\n"
            "- retention_analysis：<Picture 1>: partially_preserved（场景/背景/光线），<Picture 2>: fully_preserved（商品外观）；构图、产品数量和位置按本段重新生成；<Audio 1>: fully_copy。\n"
            "- detailed_description：按官方格式正向描述本段产品动作、景别与运镜，逐条覆盖中文。\n"
            "- overall_soundscape：<Audio 1> 作为连续背景音，加上符合场景的环境音。\n"
            "- non_diegetic_music：写明仅观众听见的配乐，无则写 \"None\"。\n"
            "只输出最终六字段英文提示词本身，不要解释、不要 Markdown 围栏。"
        )
        result = _clean_model_text(self.chat(
            rules, user, temperature=0.12, max_tokens=24000,
            concurrency_mode="bulk", no_reasoning_retry=True,
        ))
        result = _strip_all_chinese(result)
        from .product_contract import normalize_product_prompt
        result = normalize_product_prompt(_fit_h3_prompt(result))
        if not _valid_h3_prompt(result):
            leaked_cn = re.findall(r"[\u4e00-\u9fff]{1,10}", result)
            leaked = "、".join(sorted(set(leaked_cn)))[:120] if leaked_cn else ""
            retry = (
                user
                + "\n\n上一次输出不合格。重新逐项覆盖当前中文产品动作，不得使用通用兜底段落；必须全英文，"
                "严格包含并依次排列六字段（subject_definitions、summary、retention_analysis、detailed_description、"
                "overall_soundscape、non_diegetic_music），包含 <Subject 1>（产品）与 <Audio 1>: fully_copy，"
                "summary 必须写明本段景别+运镜+动作概述（不能只给标签没有正文），"
                "detailed_description 必须以 \"[Shot 1]\" 开头按官方格式写完整运镜与动作链，"
                "按中文保留明确要求的取放动作；中文没要求手或明确禁止人手时，不得出现手、手指或手臂；"
                "不添加主播、脸或身体；不用 keyframe completion，图片不是首帧，总长不超过 7000 字符。"
                + (f"\n注意：你上一版残留了中文（{leaked}），请把中文全部翻译成英文后再输出。" if leaked else "")
            )
            result = _englishize_zh(_clean_model_text(self.chat(
                rules, retry, temperature=0.05, max_tokens=24000,
                concurrency_mode="bulk", no_reasoning_retry=True,
            )))
            result = _strip_all_chinese(result)
            result = normalize_product_prompt(_fit_h3_prompt(result))
        if not _valid_h3_prompt(result):
            raise RuntimeError("当前产品动作转 H3 官方英文失败，请重试该接力段")
        return result

    def storyboard_sheet_prompt(self, project: dict[str, Any], shots: list[dict[str, Any]],
                                subject_map: list[tuple[str, int]] | None = None) -> str:
        if project.get("module_type") == "narrative_comic":
            return self._narrative_storyboard_sheet_prompt(project, shots, subject_map)
        if project.get("module_type") == "music_mv":
            return self._music_mv_storyboard_sheet_prompt(project, shots)
        panes = []
        for quadrant, shot in zip(("top-left", "top-right", "bottom-left", "bottom-right"), shots):
            panes.append(f"{quadrant} panel — shot {shot['index']}: {shot['static_prompt']}")
        while len(panes) < 4:
            panes.append("unused panel — simple neutral continuation of the same set, no person and no text")
        illustration_mode = str(project.get("style_mode") or "live_action") == "illustration"
        _user_style = str(project.get("style_description") or "").strip()
        bg_gate = (
            "BACKGROUND: NON-NEGOTIABLE — "
            + (("an illustrated / hand-drawn / editorial environment per the user's overall style. It may be 3D, semi-realistic, "
                "painterly or stylized as specified; do NOT force it back to flat 2D." + (f" USER-DEFINED STYLE (ground truth): {_user_style}." if _user_style else " Default illustrated/hand-drawn editorial style (not a real photograph)."))
               if illustration_mode else
               "a real photographed live-action environment: natural photographic depth, lighting, shadows and material realism; the background is a real scene, not a drawn one.")
        )
        if project.get("character_reference"):
            identity = (
                "SUBJECT: NON-NEGOTIABLE — the subject must be rendered EXACTLY in the reference image's OWN visual style (a cartoon / mascot / 3D / painted character stays exactly that; a photographic person stays photographic). "
                "Do NOT turn the subject into a realistic photographic human with photographic skin, and do NOT redraw it as a different flat / generic illustration. "
                "Preserve only the subject's design, shape, proportions, colors and identifying features from the reference; discard the reference's own pose, background, props, layout and composition, and create each new panel from the shot prompt. "
                "ONLY the background / environment follows the selected style mode; the subject keeps the reference's own style. "
            )
        else:
            identity = "Keep one consistent subject identity across all occupied panels. The whole image (subject + background) follows the selected style mode. "
        mode_gate = (
            "NON-NEGOTIABLE RENDERING MODE: the SUBJECT follows the reference image's original style when a character reference is provided; otherwise it follows the overall style. "
            f"{bg_gate}"
        )
        style_reference_number = 2 if project.get("character_reference") else 1
        if project.get("module_type") == "interactive_avatar" and project.get("style_reference"):
            reference_numbers = {field: i + 1 for i, field in enumerate(storyboard_reference_order(project))}
            style_reference_number = reference_numbers["style_reference"]
            if project.get("character_reference"):
                identity = f"Reference image {reference_numbers['character_reference']} is the subject identity reference. " + identity
        style_authority = (
            f"Reference image {style_reference_number} is the non-negotiable, highest-priority visual-style authority. Match its luminance range, "
            "dark-to-light distribution, dominant-color proportions, saturation, contrast, white balance, atmospheric lighting, material rendering, "
            "illustration-to-photography blend, line/shape language, texture density, and editorial mood. A dark reference must stay dark; a vivid or "
            "high-contrast reference must never become pale, white, low-contrast, pastel, or Morandi. Direct visual evidence and the objective pixel "
            "fingerprint override any conflicting adjective elsewhere in the global or per-shot text. Do not copy its literal background scene, props, "
            "text, subject placement, or composition. Instead, design a new content-specific environment for every occupied panel: the four backgrounds "
            "must be materially different from one another and from the reference while remaining unmistakably in the same visual series. "
            if project.get("style_reference") else ""
        )
        style_fingerprint = str(project.get("style_reference_summary") or project.get("style_description") or "").strip()
        style_ref = (
            f"Apply only this style fingerprint: {style_fingerprint}. Never copy any reference background, objects, text, composition, or subject matter. "
            if style_fingerprint else ""
        )
        return (
            "Create one clean 2x2 storyboard contact sheet with four equal panels and narrow white gutters. "
            "Every panel must be fully self-contained inside its quadrant. Never let a person, limb, prop, background element, light, or composition cross a white gutter into another panel. "
            "No panel labels, shot numbers, captions, subtitles, title bars, watermarks, or text outside explicitly requested visual keywords. "
            f"{identity}Global continuity: {project.get('global_prompt', '')} "
            "Every occupied panel is a single static keyframe, not a time sequence. Each panel has exactly one dominant visual hierarchy. "
            "Use content-specific physical props, papers, calculators, charts, dimensional symbols, and editorial illustration metaphors instead of repeating one generic background or dashboard. "
            + " ".join(panes)
            + f" FINAL STYLE GATE: {mode_gate}{style_authority}{style_ref}These final style rules override every earlier conflicting phrase and every reference-image rendering bias."
        )

    def _music_mv_storyboard_sheet_prompt(self, project: dict[str, Any], shots: list[dict[str, Any]]) -> str:
        panes = []
        reference_numbers = {field: i + 1 for i, field in enumerate(storyboard_reference_order(project))}
        character_number = reference_numbers["character_reference"]
        _user_style = str(project.get("style_description") or "").strip()
        for quadrant, shot in zip(("top-left", "top-right", "bottom-left", "bottom-right"), shots):
            style_note = f" [STYLE(GROUND-TRUTH): {_user_style}]" if _user_style else ""
            panes.append(f"{quadrant} panel — shot {shot['index']}: {shot['static_prompt']}{style_note}")
        while len(panes) < 4:
            panes.append("unused panel — simple neutral continuation of the same set, no person and no text")
        illustration_mode = str(project.get("style_mode") or "live_action") == "illustration"
        if project.get("character_reference") and illustration_mode:
            identity = (
                f"Reference image {character_number} controls only the singer's recognizable facial structure, hair, clothing design, body proportions, and identity. "
                "Redraw every visible part of that person as a fully illustrated character in the selected visual language. Do not preserve or recreate "
                "photographic skin, pores, camera realism, live-action lighting, or a pasted photo/cutout appearance. Discard the reference pose, background, "
                "props, layout, and composition; create each new panel from the shot prompt. "
            )
        elif project.get("character_reference"):
            identity = (
                f"Reference image {character_number} controls only the singer's identity: face, hair, body and outfit. "
                "Render the singer EXACTLY in that reference character's OWN visual style — a cartoon / mascot / 3D / painted / IP character "
                "stays exactly that style and is NEVER turned into a photorealistic human; only a real photographic person stays photographic. "
                "Discard its original background, props, layout, pose, and composition; create each new panel from the shot prompt. "
            )
        else:
            identity = "Keep one consistent singer identity across all occupied panels. "
        mode_gate = (
            "NON-NEGOTIABLE RENDERING MODE: an illustrated/drawn medium per the user's overall style. "
            + ("It may be 3D, semi-realistic, painterly or stylized as specified; do NOT force it back to flat 2D. "
               f"USER-DEFINED STYLE (ground truth): {_user_style}. " if _user_style else
               "Default illustrated/hand-drawn editorial style (not a real photograph). ")
            + "No photorealistic person, photographic face or skin, live-action body, camera portrait, photo collage or realistic human cutout is allowed."
            if illustration_mode else
            "NON-NEGOTIABLE RENDERING MODE: live-action photographic realism, but ONLY for a genuinely real human subject. "
            "If the singer reference is a cartoon / mascot / 3D / painted / IP character, keep it in exactly that character's own style "
            "and DO NOT turn it into a photorealistic person, real human face or photographic skin. "
        )
        style_reference_number = reference_numbers["style_reference"]
        style_authority = (
            f"Reference image {style_reference_number} is the non-negotiable, highest-priority visual-style authority. Match its luminance range, "
            "dark-to-light distribution, dominant-color proportions, saturation, contrast, white balance, atmospheric lighting, material rendering, "
            "illustration-to-photography blend, line/shape language, texture density, and editorial mood. A dark reference must stay dark; a vivid or "
            "high-contrast reference must never become pale, white, low-contrast, pastel, or Morandi. Direct visual evidence and the objective pixel "
            "fingerprint override any conflicting adjective elsewhere in the global or per-shot text. Do not copy its literal background scene, props, "
            "text, subject placement, or composition. Instead, design a new content-specific environment for every occupied panel: the four backgrounds "
            "must be materially different from one another and from the reference while remaining unmistakably in the same visual series. "
            if project.get("style_reference") else ""
        )
        style_fingerprint = str(project.get("style_reference_summary") or project.get("style_description") or "").strip()
        style_ref = (
            f"Apply only this style fingerprint: {style_fingerprint}. Never copy any reference background, objects, text, composition, or subject matter. "
            if style_fingerprint else ""
        )
        return (
            "Create one clean 2x2 storyboard contact sheet with four equal panels and narrow white gutters. "
            "Every panel must be fully self-contained inside its quadrant. Never let a person, limb, prop, background element, light, or composition cross a white gutter into another panel. "
            "No panel labels, shot numbers, captions, subtitles, title bars, watermarks, or text outside explicitly requested visual keywords. "
            f"{identity}Global continuity: {project.get('global_prompt', '')} "
            "Every occupied panel is a single static music-video keyframe, not a time sequence. Each panel has exactly one dominant visual hierarchy. "
            "Every visible person keeps lips naturally closed, no open mouth, no lip-reading or singing pose (lip-sync is driven later from the song audio, so the still should be a closed-mouth neutral expression). "
            "The character reference is a pure identity anchor only: keep the same face, hairstyle, clothing, body and proportions across panels, but never import its background, props, pose, lighting or a standalone white-background person cutout into any panel — every panel's composition, background, scene and lighting must come from the shot prompt. "
            "Each panel is a single static keyframe with no implied camera motion; shot each panel exactly from its own storyboard angle/framing (panels may differ in angle). "
            "Panels must read as distinct music-video shots: character panels show the singer as the clear subject (half-body close-up / close-up, no wide establishing shots); scene panels show a pure scene/empty shot with NO recognizable person face; detail/behind panels show only a close-up object/detail or a back view with no identifiable face. "
            "The singer's face, hair, costume, body and identity must be consistent across every character panel, and must never appear in the scene/detail/behind panels. "
            "with varied camera angles; available instruments, recording studio or mood scenes, and optional dancers, extra characters, scene transitions or narrative fragments. "
            "Keep the singer's face, hair, costume, body and identity consistent across every panel; the four panels must differ in framing, angle, lighting, expression and action. "
            + " ".join(panes)
            + f" FINAL STYLE GATE: {mode_gate}{style_authority}{style_ref}These final style rules override every earlier conflicting phrase and every reference-image rendering bias."
        )

    def _narrative_storyboard_sheet_prompt(self, project: dict[str, Any], shots: list[dict[str, Any]],
                                           subject_map: list[tuple[str, int]] | None = None) -> str:
        quadrants = ("top-left", "top-right", "bottom-left", "bottom-right")
        panes = [
            f"{quadrant} panel — shot {shot['index']}: {self.narrative_shot_render_prompt(project, shot)}"
            for quadrant, shot in zip(quadrants, shots)
        ]
        while len(panes) < 4:
            panes.append("unused panel — empty neutral continuation, no subject and no text")
        illustrated = project.get("style_mode") == "illustration"
        pov = narrative_pov_mode(project)
        _user_style = str(project.get("style_description") or "").strip()
        # 参考图编号必须和 jobs 真正挂上去的顺序完全一致（此前只在"插画 + 双参考图"
        # 的巧合下才对得上；电影写实 + 画风参考 + 主体参考 会整体错位一位）。
        reference_numbers = {
            field: position + 1
            for position, field in enumerate(storyboard_reference_order(project))
        }
        character_number = reference_numbers["character_reference"]
        style_number = reference_numbers["style_reference"]
        if pov and project.get("style_reference"):
            style_number = 1
        mode = (
            "A hand-drawn / illustrated BACKGROUND and environment per the user's overall style. "
            + ("It may be 3D, semi-realistic, painterly or stylized as specified; do NOT force it back to flat 2D. "
               f"USER-DEFINED STYLE (ground truth): {_user_style}." if _user_style else
               "Default illustrated/drawn editorial background; never photographic, never live-action, never hyperreal digital painting. ")
            if illustrated else
            "A photorealistic live-action BACKGROUND with natural materials, atmospheric lighting and physically plausible scale. "
            "The SUBJECT's rendering style is NOT decided here: it comes from the subject reference image (if any), and is never overridden by this background mode."
        )
        subject = str(project.get("subject_description") or "the first-person narrative subject")
        identity = (
            "No separate protagonist identity image is attached or authoritative. The protagonist is the off-screen first-person camera; "
            "never draw the protagonist's face, back, shoulders, reflection or third-person body. "
            f"VIEWPOINT OWNER (species, size and posture authority): {subject}. "
            if pov else
            f"Reference image {character_number} is ONLY the NON-NEGOTIABLE SUBJECT AND WARDROBE AUTHORITY (DESIGN ONLY). Preserve the persistent narrative subject's identity or defining form, "
            "face, hair, body proportions, silhouette, colors, materials and identifying features. If the subject wears clothing or equipment, preserve the exact same "
            "outerwear, inner layers, lower garments, footwear, accessories, colors, patterns, fabrics, construction, closures, fit and layering in every occupied panel and across every sheet. "
            "Dirt, wetness or damage may accumulate only on those same garments when the story requires it; never redesign, recolor, replace, add or remove clothing or equipment. "
            f"If clothing is hidden or partly occluded, reconstruct its design from Reference image {character_number} instead of inventing a new outfit. "
            "The SUBJECT must be rendered EXACTLY in this reference image's OWN visual style (a cartoon / mascot / 3D / painted character stays exactly that; a photographic person stays photographic). "
            "Discard only the reference's pose, background, props, text, layout and composition; do NOT turn the subject into a realistic photographic human, and do NOT redraw it as a different flat 2D illustration. "
            "If the referenced subject is not human (a creature, animal, machine, object or place), keep exactly that form: never give it human anatomy, human hair, human clothing or a different species. "
             "The live-action / illustration style toggle controls ONLY the BACKGROUND/environment; the subject keeps the reference's own style. "
            f"This authority applies ONLY to the persistent principal protagonist matching Reference image {character_number}. Supporting people may have different identities and clothing and must never inherit the protagonist's face or wardrobe. "
            if project.get("character_reference") else
            f"Keep the same persistent narrative subject across occupied panels: {subject}. Establish one fixed wardrobe/equipment design and reuse it exactly in every panel and later sheet; "
            "do not redesign or recolor it unless the narration explicitly requires a wardrobe change. "
        )
        style = (
            f"Reference image {style_number} is the ABSOLUTE RENDERING-MEDIUM AND VISUAL-STYLE AUTHORITY. "
            + (f"Match its 2D drawing language, linework, simplified illustrated shading, palette and graphic treatment." if illustrated else
               f"Match its photographic realism: natural lighting, lens, depth, color grade, contrast, material texture and atmospheric quality. The scene must look like a real photographed environment, never a 2D/illustrated drawing.")
            + " "
            "Ignore browser chrome, UI panels, captions, subtitles, watermarks and literal subject matter visible inside it. Never copy its background, composition, text or event. "
            + ("Its illustrated/cel treatment overrides the photographic appearance of every other reference and every conflicting word in the shot prompts. " if illustrated else "")
            if project.get("style_reference") else ""
        )
        # 旁白漫剧的"多主体"（2026-10-01）：说清"第几张图是哪位主体"、以及每一格该出现谁。
        # 编号来自 jobs 真正挂上去的参考图顺序，模型看到的图和文字永远一致。
        subject_block = self.narrative_subject_clause(project, shots, subject_map)
        period_block = self.narrative_period_clause(project, shots)
        sheet_prompt = (
            "Create one clean 2x2 cinematic narrative storyboard contact sheet with four equal panels and narrow white gutters. "
            "Every panel is a separate static keyframe and nothing may cross the gutters. No panel labels, captions, subtitles, speech bubbles, UI text, logos or watermarks. "
            "CONTENT SAFETY: every human is clearly an adult age 25 or older, fully clothed and non-sexualized. Keep the adventure non-graphic: no blood, wounds, burns, corpses, exposed body, drowning, attacks making bodily contact or visible suffering. Express danger only through distance, scale, atmosphere and alert expressions; the protagonist remains visibly unharmed. "
            f"NON-NEGOTIABLE MODE: {mode}. {identity}{style}{subject_block}{period_block}Global continuity: {project.get('global_prompt', '')} "
            + (
                "FINAL POV OVERRIDE: any per-shot wording that asks for the protagonist's face, head, hair, back, shoulders, reflection, portrait or third-person body must be ignored. "
                "Only the first-person viewpoint and, when action requires, species-appropriate limbs remain visible within each panel. "
                if pov else
                "FINAL CONTINUITY OVERRIDE: any per-shot wording that implies a conflicting outfit, jacket, coat, inner layer, trousers, footwear, accessory or equipment design must be ignored; "
                "the subject-reference wardrobe and equipment remain authoritative, with ONE exception: a panel whose narration explicitly establishes an earlier or later life stage or form of that subject (handled above) "
                "is rendered at that stage instead of the reference's current wardrobe and body. "
            )
            + (
                _NARRATIVE_POV_EN + " "
                if narrative_pov_mode(project) else
                "The first-person concept is narrative identity, not mandatory POV camera. Vary shot size, camera height and story event while preserving the subject. "
            )
            + "SCENE-STATE CONTINUITY: adjacent panels default to the same continuous place and time. Preserve the broad location, terrain, vegetation or architecture landmarks, weather, time of day, light direction, color temperature and atmospheric state unless the narration explicitly establishes travel, elapsed time or a weather change. "
            "A newly named adjacent destination must remain visibly connected through shared terrain, previous landmarks or unchanged lighting; never jump silently between jungle, plain, interior, day, dusk and night. "
            "Nobody presents to camera. Every visible character keeps the mouth naturally closed with joined lips and no speech articulation. Conversation, argument, calling out or crowd exchange is conveyed only through expressive eyes, brows, head direction, posture, gestures, weight and interpersonal spacing; closed mouths must never mean blank or expressionless faces. "
            + " ".join(panes)
            + (
                " FINAL MEDIUM GATE: every occupied panel's BACKGROUND must be an illustrated/drawn medium (not a photograph, live-action film still, or hyperreal painting). The SUBJECT keeps its own reference style and is NOT forced into illustration if the reference is photographic, and is NOT forced into photorealism if the reference is a cartoon."
                + ("Follow the user's stated style; do NOT force it to a flat 2D comic look."
                   if _user_style else
                   "Use the default illustrated/drawn editorial style.")
                if illustrated else ""
            )
            + (
                " FINAL OUTPUT LAYOUT: return ONE 2-by-2 contact sheet, NOT one full-canvas photograph. "
                "Draw a continuous narrow WHITE vertical gutter at exactly 50% width and a continuous narrow WHITE horizontal gutter at exactly 50% height. "
                "Render the four panel descriptions separately in top-left, top-right, bottom-left, bottom-right order; never merge them into one scene. "
                "Continuous first-person POV applies INSIDE EACH PANEL independently; it does not remove the four-panel layout or its gutters."
                if pov else ""
            )
        )
        if not pov:
            return sheet_prompt
        # Put each panel before the common POV constraints, and avoid repeating
        # the full POV paragraph inside every panel and in the global context.
        pov_panes = []
        labels = ("左上格 TOP LEFT", "右上格 TOP RIGHT", "左下格 BOTTOM LEFT", "右下格 BOTTOM RIGHT")
        for label, shot in zip(labels, shots):
            pov_panes.append(
                label + "（独立镜头，不得扩展占满整张画布）：\n"
                + self.narrative_shot_render_prompt(project, shot).replace(_NARRATIVE_POV_ZH, "")
            )
        for label in labels[len(pov_panes):]:
            pov_panes.append(label + "：空白中性色占位，不出现人物或文字。")
        context = sheet_prompt.replace(" ".join(panes), "").replace(_NARRATIVE_POV_ZH, "")
        return (
            "必须输出一张2×2四宫格分镜图：四个大小相等、完全独立的画面，中央白色十字分隔线。不是单张场景照片。四个画面都使用POV，但四宫格布局必须保留。\n"
            + "\n\n".join(pov_panes)
            + "\n\n以下统一规则分别适用于上面的每一格：\n" + context
        )

    def narrative_subject_clause(self, project: dict[str, Any], shots: list[dict[str, Any]],
                                 subject_map: list[tuple[str, int]] | None,
                                 *, single_panel: bool = False) -> str:
        """把"第几张图是哪位主体 + 这一格该出现谁"写成生图提示词里的一句话。

        subject_map 由 jobs 算出来（[(名字, 第几张参考图)]，编号=真正挂图的顺序），
        没有多主体时返回空串，提示词与老版本逐字一致。
        """
        # 多主体是旁白漫剧专属：别的模块即使传了映射也不写这段（双重保险）。
        if not subject_map or project.get("module_type") != "narrative_comic":
            return ""
        quadrants = ("top-left", "top-right", "bottom-left", "bottom-right")
        parts = [
            f'Reference image {number} is the named subject "{name}": its identity, face or defining form, '
            "material, colours and any clothing or equipment come exclusively from that image. "
            "A named subject may be a person, an animal, an object, a vehicle or a place - never assume it is a human."
            for name, number in subject_map
        ]
        if single_panel:
            names = shot_subject_names(project, shots[0]) if shots else []
            if names:
                parts.append(
                    "This panel must include " + ", ".join(f'"{name}"' for name in names)
                    + ", each rendered consistently with its own reference image."
                )
            else:
                parts.append("This panel names none of those subjects: do not add them to it.")
            return " ".join(parts) + " "
        for offset, panel_shot in enumerate((shots or [])[:4]):
            where = quadrants[offset] if offset < len(quadrants) else f"panel {offset + 1}"
            names = shot_subject_names(project, panel_shot)
            if names:
                parts.append(
                    f"The {where} panel must include " + ", ".join(f'"{name}"' for name in names)
                    + ", each rendered consistently with its own reference image and with the same look, materials and colours across panels."
                )
            else:
                parts.append(f"The {where} panel names none of those subjects: do not add them to that panel.")
        return " ".join(parts) + " "

    def narrative_period_clause(self, project: dict[str, Any], shots: list[dict[str, Any]]) -> str:
        """文案明确写了"主体处于另一个时期/形态"的那些格子，单独开一条例外。

        参考图只锁识别特征（脸/物种/材质），这些格子按文案写年龄、体型和当时的衣装，
        这样"蛋 → 幼年 → 成年"这类故事不会被参考图的成年样貌一路压回去。
        """
        quadrants = ("top-left", "top-right", "bottom-left", "bottom-right")
        notes: list[str] = []
        pov = narrative_pov_mode(project)
        subject_names = (
            [entry["name"] for entry in visible_subject_entries(project)]
            if pov else project_subject_names(project)
        )
        for offset, shot in enumerate((shots or [])[:4]):
            if not shot_period_shift(
                shot,
                subject_names,
                include_generic_anchors=not pov,
                require_anchor_nearby=pov,
            ):
                continue
            where = quadrants[offset] if offset < len(quadrants) else f"panel {offset + 1}"
            notes.append(
                f"The {where} panel's narration explicitly establishes a different life stage or form of the subject: "
                "render that panel at that stage - age, body size and proportions, hair and the clothing appropriate to that stage - "
                "while keeping the same facial identity and recognisable features; the reference image's wardrobe and body-shape lock does NOT apply to that panel."
            )
        return (" ".join(notes) + " ") if notes else ""

    def validate_storyboard_sheet(self, sheet: Path) -> None:
        """Check only API-generated sheets before cropping; imported sheets stay unchanged."""
        import numpy as np
        with Image.open(sheet) as image:
            pixels = np.asarray(image.convert('RGB'))
        height, width = pixels.shape[:2]
        if min(height, width) < 64:
            raise RuntimeError('返回图片尺寸异常，请重新生成本组。')
        white = (pixels >= 235).all(axis=2)
        # Narrow antialiased gutters may shift slightly after provider resizing.
        # Keep this local to the expected center, not bright scene edges/windows.
        vertical = white[:, int(width * .48):int(width * .52) + 1].mean(axis=0).max()
        horizontal = white[int(height * .48):int(height * .52) + 1, :].mean(axis=1).max()
        if vertical < .88 or horizontal < .88:
            raise RuntimeError('生图结果未形成完整四宫格，已保留原有分镜，请重新生成本组，或导入四宫格图片。')

    def neutralize_unused_panels(self, sheet: Path, used_count: int) -> None:
        """Force unused cells to be empty so a 1–3 shot group cannot span cells."""
        if used_count >= 4 or used_count < 0 or not sheet.is_file():
            return
        with Image.open(sheet) as image:
            canvas = image.convert("RGB")
            width, height = canvas.size
            # Use the sheet's average color so blank cells remain visually
            # compatible with the chosen palette without retaining subjects.
            average = canvas.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
            neutral = tuple(max(24, min(238, int(channel * 0.72 + 255 * 0.28))) for channel in average)
            boxes = [
                (0, 0, width // 2, height // 2),
                (width // 2, 0, width, height // 2),
                (0, height // 2, width // 2, height),
                (width // 2, height // 2, width, height),
            ]
            draw = ImageDraw.Draw(canvas)
            for position in range(used_count, 4):
                left, top, right, bottom = boxes[position]
                draw.rectangle((left, top, right, bottom), fill=neutral)
            gutter_x = max(3, int(width * 0.006))
            gutter_y = max(3, int(height * 0.006))
            draw.rectangle((width // 2 - gutter_x, 0, width // 2 + gutter_x, height), fill="white")
            draw.rectangle((0, height // 2 - gutter_y, width, height // 2 + gutter_y), fill="white")
            temporary = sheet.with_suffix(".normalized.jpg")
            canvas.save(temporary, "JPEG", quality=95)
            temporary.replace(sheet)

    def split_sheet(self, sheet: Path, outputs: list[Path]) -> None:
        with Image.open(sheet) as image:
            source = image.convert("RGB")
            width, height = source.size
            gutter_x = max(2, int(width * 0.008))
            gutter_y = max(2, int(height * 0.008))
            boxes = [
                (gutter_x, gutter_y, width // 2 - gutter_x, height // 2 - gutter_y),
                (width // 2 + gutter_x, gutter_y, width - gutter_x, height // 2 - gutter_y),
                (gutter_x, height // 2 + gutter_y, width // 2 - gutter_x, height - gutter_y),
                (width // 2 + gutter_x, height // 2 + gutter_y, width - gutter_x, height - gutter_y),
            ]
            for output, box in zip(outputs, boxes):
                output.parent.mkdir(parents=True, exist_ok=True)
                source.crop(box).save(output, "JPEG", quality=95)

    def replace_sheet_cell(self, sheet: Path, replacement: Path, position: int) -> None:
        """Replace one quadrant in an existing 2x2 sheet and keep all other cells."""
        if position not in range(4):
            raise ValueError("四宫格位置无效")
        if not sheet.is_file() or not replacement.is_file():
            return
        with Image.open(sheet) as sheet_image, Image.open(replacement) as replacement_image:
            canvas = sheet_image.convert("RGB")
            width, height = canvas.size
            gutter_x = max(2, int(width * 0.008))
            gutter_y = max(2, int(height * 0.008))
            boxes = [
                (gutter_x, gutter_y, width // 2 - gutter_x, height // 2 - gutter_y),
                (width // 2 + gutter_x, gutter_y, width - gutter_x, height // 2 - gutter_y),
                (gutter_x, height // 2 + gutter_y, width // 2 - gutter_x, height - gutter_y),
                (width // 2 + gutter_x, height // 2 + gutter_y, width - gutter_x, height - gutter_y),
            ]
            left, top, right, bottom = boxes[position]
            fitted = ImageOps.fit(
                replacement_image.convert("RGB"),
                (right - left, bottom - top),
                method=Image.Resampling.LANCZOS,
            )
            canvas.paste(fitted, (left, top))
            temporary = sheet.with_suffix(".replace.jpg")
            canvas.save(temporary, "JPEG", quality=95)
            temporary.replace(sheet)

    @staticmethod
    def _custom_template_prompt_valid(value: str, *, lip_sync: bool, audio_reference: bool) -> bool:
        text = str(value or "")
        if not _valid_h3_prompt(text) or "<Picture 1>" not in text or _has_prose_chinese(text):
            return False
        if lip_sync:
            return _valid_interactive_h3_prompt(text)
        if not audio_reference and re.search(r"<audio\s", text, flags=re.I):
            return False
        return True

    def _custom_template_h3_prompt(
        self,
        project: dict[str, Any],
        item: dict[str, Any],
        *,
        identity_bound: bool,
        lip_sync: bool,
        audio_reference: bool,
        duration: float,
        subject_role: str = "presenter",
        subject_ref_count: int = 1,
    ) -> str:
        """Minimal H3 envelope used when the user turns the built-in template off.

        Only what the ComfyUI workflow and the validators actually require is
        kept: the six sections, the reference labels that are really attached,
        and the audio contract of audio-driven modules. Every camera, framing,
        medium, closed-mouth and "no new person" rule is dropped so the user's
        own wording stays the sole authority over the picture.
        """
        source = _clean_model_text(str(item.get("video_prompt") or "")).strip()
        if not source:
            raise ValueError("已关闭内置模板，请先填写本镜的视频动作提示词")
        if not self.configured():
            raise RuntimeError("未配置可用的文本模型，无法把自定义提示词转成官方英文格式，请检查 API 设置后重试")
        pov = narrative_pov_mode(project)
        # 2026-10-02：多主体（旁白漫剧）关掉内置模板时也要把**实际挂了几张参考图**说清楚。
        # 以前这里写死只声明 <Picture 2>：勾了两位主体时 <Picture 3> 没人提，模型可能忽略它。
        subject_pictures = [
            f"<Picture {offset + 2}>"
            for offset in range(max(0, int(subject_ref_count)) if identity_bound else 0)
        ]
        labels = ["<Picture 1>", *subject_pictures]
        if audio_reference:
            labels.append("<Audio 1>")
        label_line = ", ".join(labels)
        seconds = max(0.5, min(15.0, float(duration or 4.0)))
        rules = [
            "You are a MiniMax H3 Ref2VA prompt writer. Turn the user's current Chinese description into one "
            f"production-ready English prompt for a single continuous clip of about {seconds:.1f} seconds.",
            "The user's description is the ONLY source of intent. Preserve every concrete subject, action, expression, "
            "camera move, shot size, framing, angle, lighting, visual medium/style and sound fact the user wrote.",
            "Never add a camera rule, framing lock, shot-size lock, visual-medium rule, closed-mouth rule, no-music rule "
            "or any must-not-appear rule the user did not ask for, and never override the user's wording with a house style.",
            f"The reference labels actually attached to this clip are: {label_line}. Use exactly these labels and no others.",
            "Output exactly these six sections once each, in this exact order, with English prose only: "
            "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music.",
            # 同一条防呆：用户自定义提示词里是中文名字（人物/物品），模型很容易照抄进英文，
            # 一混中文整条就被校验判废（2026-10-01 修六字段失败时一并加上）。
            "Never write Chinese characters anywhere in the output - not even a name. Refer to people and items in "
            "English only (the subject, the named subject, the protagonist, the product, and so on).",
            "subject_definitions must define <Picture 1> neutrally as the supplied storyboard image used as a visual "
            "reference; do not call it a locked first frame unless the user asked for that."
            + (
                " It must also declare " + ", ".join(subject_pictures)
                + " as the attached subject reference picture" + ("s" if len(subject_pictures) > 1 else "")
                + ": the subject's identity or defining form, material, colours, clothing and equipment come exclusively "
                "from those pictures - never invent a different person or object, and never swap which picture belongs to which subject."
                # 只对旁白漫剧加这句：别的模块（数字人/电商/音乐MV）关模板时的提示词保持原样，一个字不动。
                if subject_pictures and project.get("module_type") == "narrative_comic" else ""
            ),
        ]
        if subject_role == "product":
            picture = "<Picture 2>" if identity_bound else "<Picture 1>"
            rules.append(
                "<Subject 1> is the product shown in " + picture + "; its shape, colour, material, proportions, "
                "texture and branding come exclusively from " + picture + ", and every repeated unit is the same "
                "single product. Write <Subject 1> (S1) consistently, and never add any person, face, body, "
                "presenter or spokesperson unless the user's own description explicitly asks for one."
            )
        elif pov:
            rules.append(
                _NARRATIVE_POV_EN + " " +
                "The protagonist is the off-screen camera and must never be rendered as a visible character. "
                + (
                    "Every attached <Picture 2> and later picture is a visible supporting subject only, never the off-screen protagonist; "
                    "preserve each supporting subject's own identity from its corresponding picture."
                    if subject_pictures else
                    "No supporting-subject identity picture is attached; use only people and objects already visible in <Picture 1>."
                )
            )
        elif identity_bound:
            rules.append(
                "<Subject 1> is the protagonist whose identity and appearance come exclusively from <Picture 2>; "
                "write <Subject 1> (S1) and keep that Speaker ID consistent."
            )
        elif lip_sync:
            rules.append(
                "<Subject 1> is the person visible in <Picture 1>; take the facial identity, hairstyle, clothing "
                "and body from <Picture 1> and keep them stable. Write <Subject 1> (S1) and keep that Speaker ID "
                "consistent."
            )
        if lip_sync:
            rules.append(
                "<Audio 1> is the supplied audio and drives <Subject 1>'s mouth and lip movement; write "
                "\"<Audio 1>: fully_copy\" in retention_analysis."
            )
        elif audio_reference:
            rules.append(
                "<Audio 1> is the supplied audio reused as the clip's final audio track; write "
                "\"<Audio 1>: fully_copy\" in retention_analysis."
            )
        else:
            # 这一段没有挂任何音频参考（漫剧 / 音乐MV纯音乐镜 / 音乐MV场景镜）：
            # narrative_mode 与 silent_visual 采样前已经把 ref_audio 全部移除，提示词里
            # 一旦出现 <Audio ...>，模型就会对着不存在的音轨做口型或生成人声。
            rules.append(
                "No audio reference is attached to this clip. Never write, mention, quote or define any "
                "\"<Audio ...>\" tag in any section and in any letter case, and never describe mouth or lip "
                "movement driven by an audio reference. overall_soundscape must describe only the sounds the "
                "user's own description calls for, in plain prose, without any reference label."
            )
        rules.append("detailed_description must start with \"[Shot 1]\" and follow the user's own action and camera description.")
        rules.append("overall_soundscape and non_diegetic_music must reflect only what the user described.")
        rules.append("Never render subtitles, captions, on-screen text, logos or watermarks.")
        rules.append("Total length must not exceed 7000 characters. Output only the final prompt, with no explanation and no Markdown fences.")
        system = "\n".join(rules)
        user = f"Current user description (sole source of intent):\n{source}"
        result = _normalize_h3_section_headings(
            # 这是"把用户自己的中文提示词转成六字段英文"，纯翻译/格式化：关掉隐藏思考。
            _englishize_zh(_clean_model_text(self.chat(
                system, user, temperature=0.15, max_tokens=24000, no_thinking=True,
            )))
        )
        if not self._custom_template_prompt_valid(result, lip_sync=lip_sync, audio_reference=audio_reference):
            retry = (
                user
                + "\n\nThe previous answer failed validation. Regenerate from the user description above only. Use the exact "
                "six section names in the exact order, once each, English prose only, detailed_description starting with "
                "\"[Shot 1]\", and only these reference labels: " + label_line + "."
                + (" Include <Subject 1>, (S1) and \"<Audio 1>: fully_copy\"." if lip_sync else "")
                + ("" if audio_reference else " This clip has no audio reference: delete every \"<Audio ...>\" tag and all of its wording from every section.")
            )
            result = _normalize_h3_section_headings(
                _englishize_zh(_clean_model_text(self.chat(
                    system, retry, temperature=0.06, max_tokens=24000, no_thinking=True,
                )))
            )
        if not self._custom_template_prompt_valid(result, lip_sync=lip_sync, audio_reference=audio_reference):
            raise RuntimeError("已关闭内置模板，但当前提示词未能转成合格的 MiniMax H3 六字段英文，请检查提示词后重试本镜")
        return _fit_h3_prompt(result)

    def optimize_h3_prompt(
        self,
        project: dict[str, Any],
        shot: dict[str, Any],
        identity_bound: bool | None = None,
        project_dir: Path | None = None,
        use_llm: bool = True,
    ) -> str:
        if identity_bound is None:
            identity_bound = (
                should_bind_subject_reference(project, shot)
                if project.get("module_type") == "narrative_comic" else
                bool(shot.get("subject_reference") or project.get("character_reference"))
            )
        if shot.get("builtin_template_off"):
            # 用户手动关闭本镜内置模板：不再套任何锁构图/锁运镜/锁画风/闭口规则，
            # 只保留工作流与校验必需的最小六字段骨架。
            lip_sync, audio_reference = _custom_template_audio_flags(project, shot)
            # 多主体（旁白漫剧）：把"这一镜实际挂了几张主体图"传给最小骨架，
            # 否则它只会声明 <Picture 2>，勾了两位主体时 <Picture 3> 就没被提到。
            if project.get("module_type") == "narrative_comic":
                subject_ref_count = len(video_subject_refs(project, shot, project_dir, limit=8))
            else:
                subject_ref_count = 1 if identity_bound else 0
            return self._custom_template_h3_prompt(
                project, shot,
                identity_bound=bool(identity_bound),
                lip_sync=lip_sync,
                audio_reference=audio_reference,
                duration=float(shot.get("duration") or 4.0),
                subject_ref_count=subject_ref_count,
            )
        if project.get("module_type") == "music_mv" and shot.get("mv_instrumental") and shot.get("shot_type", "character") == "character":
            return self._music_mv_instrumental_h3_prompt(project, shot)
        if project.get("module_type") == "narrative_comic":
            if self.configured() and use_llm:
                try:
                    return self._narrative_h3_llm(project, shot, identity_bound, project_dir)
                except Exception:
                    pass
            return self._narrative_h3_prompt(project, shot, identity_bound, project_dir)
        action = _clean_model_text(str(shot.get("video_prompt") or "")).strip()
        if not action:
            action = self._fallback_video_prompt(shot)
        shot["h3_fallback"] = False
        if self.configured() and use_llm:
            try:
                return self._interactive_h3_llm(project, shot, identity_bound=identity_bound, project_dir=project_dir)
            except Exception:
                shot["h3_fallback"] = True
                # Leave a deterministic local fallback (below) so a long / mixed
                # Chinese prompt that the text/vision model cannot shape into a
                # valid six-field + audio contract still yields a usable H3 prompt
                # instead of failing the whole shot.
                pass

        action = re.sub(r"^全程持续准确中文口型[。.]?", "", action).strip()
        if re.search(r"[\u4e00-\u9fff]", action):
            # Honest offline fallback for the fixed local Chinese placeholder.
            # Arbitrary edited Chinese is translated only by the strict LLM
            # path above and is never copied verbatim into an English prompt.
            action = (
                "The presenter first looks toward the current main visual with a responsive expression, then uses one clear pointing or presenting gesture while the gaze follows the indicated chart, number, arrow, paper or illustration already visible in the approved frame. The presenter returns the gaze to the audience, lowers the gesture naturally and holds a stable final expression."
            )
        if identity_bound:
            return _fit_h3_prompt(
                "subject_definitions:\n"
                "<Picture 1> is the approved storyboard and exact first-frame composition for [Shot 1].\n"
                "<Subject 1> is the speaking presenter whose authoritative facial identity, facial structure, hairstyle, clothing and body identity come from <Picture 2>; <Picture 1> controls only the opening pose, framing, environment and spatial layout.\n"
                "<Audio 1> is the complete supplied audio segment for <Subject 1> (S1) and defines the exact vocal timing and performance boundaries.\n\n"
                "summary:\n[keyframe completion + reference generation + audio reuse] Begin exactly from <Picture 1>, preserve <Subject 1> from <Picture 2>, and perform one continuous lip-synced shot with <Audio 1>.\n\n"
                "retention_analysis:\n"
                "<Picture 1> ([Shot 1] first frame): fully_preserved - preserve the approved opening composition, pose, environment, props and camera position.\n"
                "<Subject 1> (appears in [Shot 1]): fully_preserved - preserve the exact facial identity, facial proportions, hairstyle, clothing and body identity from <Picture 2>; if the face is initially hidden, tiny or seen from behind, reveal the same referenced face when it turns toward camera without blending or inventing a new identity.\n"
                "<Audio 1>: fully_copy - reuse the complete supplied audio as the target video's final synchronized speech track.\n\n"
                "detailed_description:\nThe shot begins exactly from <Picture 1>. [Shot 1] "
                f"<Subject 1> (S1) performs the supplied speech while retaining the identity from <Picture 2>. {action} "
                "Whenever the head turns, the face becomes larger, or previously hidden facial features become visible, reconstruct them exclusively from <Picture 2> with stable eyes, nose, mouth, jawline, age and skin appearance. "
                "The lips and lower-face muscles remain synchronized with <Audio 1>. The camera stays continuous and stable, and the opening environment and spatial relationships from <Picture 1> remain coherent.\n\n"
                "overall_soundscape:\nRetain the environmental and non-musical sounds already contained in <Audio 1>; introduce no additional dialogue.\n\n"
                "non_diegetic_music:\nRetain only music already present in <Audio 1>; add no new non-diegetic music."
            )[:7000]
        return (
            "subject_definitions:\n"
            "<Subject 1> is the speaking presenter and composition shown in <Picture 1>, preserving the visible facial identity, hairstyle, clothing, accessories, body proportions, props, framing, and spatial relationships."
            "\n<Audio 1> is the complete supplied audio segment for <Subject 1> (S1) and defines the exact vocal timing and performance boundaries.\n\n"
            "summary:\n[reference generation + audio reuse] One continuous uncut speaking performance preserves the approved storyboard composition while <Subject 1> (S1) performs in precise synchronization with <Audio 1>.\n\n"
            "retention_analysis:\n<Subject 1>: fully_preserved - the visible identity, appearance, composition, props, and spatial relationships from <Picture 1> are retained."
            "\n<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete final audio track.\n\n"
            "detailed_description:\nThe target remains visually consistent with the approved storyboard and reference relationships. [Shot 1] "
            f"<Subject 1> (S1) performs the complete spoken activity present in <Audio 1>. {action} "
            "The lips, jaw, cheeks, lower-face muscles, breathing pauses, restrained expression, eye movement, and subtle head-and-shoulder motion remain synchronized with every audible phoneme, syllable, pause, emphasis, and change in speaking rhythm. "
            "During silence the mouth closes or rests naturally. The camera remains stable in one continuous uncut shot with no reframing. When <Audio 1> reaches its real boundary, the mouth relaxes naturally and the approved final composition is held without inventing additional speech or action.\n\n"
            "overall_soundscape:\nThe environmental, breathing, and non-musical sounds already present in <Audio 1> are retained as part of the reused signal. No additional sound effects or dialogue are introduced.\n\n"
            "non_diegetic_music:\nAny music already contained in <Audio 1> is retained only as part of the reused source signal. No additional non-diegetic music is introduced."
        )

    def _music_mv_empty_h3_prompt(self, project: dict[str, Any], shot: dict[str, Any]) -> str:
        """确定性的"无主体"H3 提示词：音乐MV纯场景/细节/背影镜头，不出现人物、不做口型。"""
        return (
            "subject_definitions:\n"
            "<Subject 1> is the scene / object / back view shown in <Picture 1> — its composition, scene setting, "
            "lighting and props are the subject. No human character, person, face, body or hands appear anywhere; "
            "(S1) is an empty silent scene role with no visible speaker and no lip-sync.\n"
            "<Audio 1> is the supplied song segment, kept only as a continuous background audio track; it does not drive any visible speaker.\n\n"
            "summary:\n"
            "[reference generation + audio reuse] A fixed-camera music-video shot that preserves <Picture 1> exactly; "
            "no person, no face, no lip-sync; <Audio 1> plays continuously as background audio.\n\n"
            "retention_analysis:\n"
            "<Picture 1>: fully_preserved — the composition, scene, props and lighting of <Picture 1> are preserved exactly; no person or hand is introduced.\n"
            "<Audio 1>: fully_copy — the song segment is reused 1:1 as continuous background audio, with no speaker and no lip-sync.\n\n"
            "detailed_description:\n"
            "[Shot 1] Camera fixed but with a gentle slow push-in (no other movement, no cuts); the segment holds the exact <Picture 1> scene / detail / back-view composition, props and lighting for its whole duration. "
            "No human character, person, face, body or hand appears at any point, and no lip-sync is applied. "
            "<Audio 1> plays continuously as background audio while the scene stays exactly as framed in <Picture 1>.\n\n"
            "overall_soundscape:\n"
            "<Audio 1>: fully_copy — the song segment plays continuously as background audio; no added dialogue or extra sound effects.\n\n"
            "non_diegetic_music:\n"
            "Retain only music already present in <Audio 1>; add no new non-diegetic music."
        )

    @staticmethod
    def _music_mv_closed_chinese(shot: dict[str, Any] | None = None) -> str:
        """前奏/间奏/尾奏镜头的中文动作提示词：闭口不唱，但动作、环境与运镜要丰富。

        以前这一镜是固定短句（"嘴部与下颌保持静止…镜头缓慢推进"），用户看到的就是
        人物站桩、背景冻住。现在保留"全程闭口"的硬约束，按镜头序号轮换动作与运镜，
        前奏/间奏不再是一模一样的静止镜头。
        """
        index = 0
        if shot:
            try:
                index = max(0, int(shot.get("index") or 0))
            except (TypeError, ValueError):
                index = 0
        actions = (
            "角色自然走动几步，重心随音乐轻轻起伏，手臂放松摆动，眼神扫过周围环境里的光与物；",
            "角色原地随节奏轻轻点头、肩膀微动，抬手整理衣领或头发，动作连贯自然；",
            "角色转身或缓步走过场景，一边走一边环顾四周，姿态放松、呼吸自然；",
            "角色倚靠或坐下，手指随节拍轻敲身旁的桌面、扶手或乐器，身体随音乐轻晃；",
            "角色与身边的人或环境自然互动（点头、示意、递放物件），眼神交流后自然收回；",
            "角色拿起或放下乐器、麦克风等身边物件，动作从容，视线在物件与场景之间自然移动；",
        )
        cameras = (
            "镜头缓慢推进，机位稳定不晃动；",
            "镜头缓慢横移，跟随角色的小幅移动；",
            "镜头轻微后拉，让更多环境进入画面；",
            "镜头保持机位，只做极轻微的手持呼吸感；",
        )
        return (
            "本镜为纯音乐段落（前奏/间奏/尾奏），角色不演唱：嘴唇自然闭合，"
            "全程不张口、不作任何发音口型，下颌不做发音动作。"
            + actions[index % len(actions)]
            + "背景环境与光影保持自然变化，画面不僵死、不像暂停画面。"
            + cameras[index % len(cameras)]
            + "保持同一角色、同一服装、同一场景与光线，一镜到底；不出现字幕、文字、Logo、水印。"
        )

    def _music_mv_instrumental_h3_prompt(self, project: dict[str, Any], shot: dict[str, Any]) -> str:
        # The approved storyboard already contains the character identity and closed expression.
        # A second expression sheet can reintroduce an open-mouth performance.
        # 前奏/间奏镜头只有在"完全静止"时用户才会看到人物站桩、背景冻住，所以这里保留
        # 闭口的硬约束（嘴唇闭合、下颌不做发音动作、不作任何口型），同时按镜头序号轮换
        # 动作与运镜，让纯音乐段落依然有正常、连贯的表演。
        index = 0
        try:
            index = max(0, int(shot.get("index") or 0))
        except (TypeError, ValueError):
            index = 0
        actions = (
            "<Subject 1> walks a few relaxed steps, weight shifting gently with the music, arms swinging naturally, gaze drifting across the lit surroundings",
            "<Subject 1> stays in place and nods lightly with the rhythm, shoulders easing, one hand rising to tidy the collar or the hair",
            "<Subject 1> turns and strolls slowly through the scene, glancing around with an easy, breathing posture",
            "<Subject 1> leans or sits down, fingers tapping the nearby surface, armrest or instrument with the beat while the body sways gently",
            "<Subject 1> interacts naturally with a nearby person or prop — a nod, a gesture, handing something over — then the gaze settles back on the scene",
            "<Subject 1> picks up or sets down an instrument, microphone or nearby prop with unhurried hands, the eyes moving between the object and the surroundings",
        )
        cameras = (
            "The camera pushes in slowly, steady and without shake",
            "The camera glides sideways slowly, following the small movement of <Subject 1>",
            "The camera pulls back slightly so more of the environment enters the frame",
            "The camera stays locked off with only a faint handheld breathing motion",
        )
        return (
            "subject_definitions:\n"
            "<Subject 1> is the character in <Picture 1>.\n\n"
            "summary:\n"
            "[reference generation] An instrumental passage of the song: <Subject 1> does not sing, the lips stay naturally closed, "
            "while the body keeps rich, continuous, unhurried natural movement through the whole shot.\n\n"
            "retention_analysis:\n"
            "<Picture 1>: fully_preserved - same character, hairstyle, closed-mouth facial expression, clothing, scene, lighting and framing.\n\n"
            "detailed_description:\n"
            f"[Shot 1] {actions[index % len(actions)]}. "
            "The mouth stays gently closed for the entire shot: the lips remain a single soft closed line, the jaw never performs any speaking or singing motion, "
            "and there is no lip-sync, no mouth shape, no visible singing and no whispered lyrics at any moment. "
            "The background environment and lighting keep a subtle natural life so the frame never looks frozen or paused. "
            f"{cameras[index % len(cameras)]}. One continuous take, no cuts and no transitions.\n\n"
            "overall_soundscape:\n"
            "Ambient room tone only; no dialogue and no added music.\n\n"
            "non_diegetic_music:\n"
            "N/A"
        )

    def _interactive_h3_llm(
        self,
        project: dict[str, Any],
        shot: dict[str, Any],
        *,
        identity_bound: bool,
        project_dir: Path | None = None,
    ) -> str:
        """Translate the finalized current Chinese motion prompt to H3 English."""
        action = _clean_model_text(str(shot.get("video_prompt") or "")).strip()
        if not action:
            raise ValueError("请先生成或填写当前中文动作提示词")
        rules = read_resource_text(H3_RULES_PATH)
        is_music = project.get("module_type") == "music_mv"
        is_music_empty = is_music and str(shot.get("shot_type") or "") in {"scene", "special"}
        is_music_instrumental = (
            is_music
            and str(shot.get("shot_type") or "") == "character"
            and bool(shot.get("mv_instrumental"))
        )
        if is_music_empty:
            # 纯场景/细节/背影镜头：不绑定人物、不做口型，使用确定性的"无主体"H3 提示词，
            # 避免 LLM 把人物硬塞进空镜、或口型对不上。
            return self._music_mv_empty_h3_prompt(project, shot)
        if is_music_instrumental:
            # 人物在画面、但本段是纯音乐/前奏/间奏：人物全程闭口、不唱，使用确定性提示词，
            # 避免 H3 在前奏开头动嘴。
            return self._music_mv_instrumental_h3_prompt(project, shot)
        role_map_hint = (
            "这是纯场景 / 细节 / 背影镜头。<Picture 1> 是已确认分镜和目标视频首帧，仅作为画面、构图、场景与光影权威；"
            "画面中不得出现可辨认的人物主体或人物脸部，<Subject 1> 不得出现；若画面含局部手部、物件或背影，仅作为细节元素，不作为角色。"
            if is_music_empty else (
                "用户上传了 2 张参考图。<Picture 1> 是已确认分镜和目标视频首帧，严格保持其构图、背景、姿态与镜头位置；"
                "<Picture 2> 是角色身份与主体画风（渲染样式）的唯一权威，定义 <Subject 1> 的脸部结构、发型、服装、身份与画风。"
                "如果 <Picture 2> 是卡通/吉祥物/3D/插画角色，<Subject 1> 就保持该画风，绝不改写成真人摄影皮肤，也不整体压成另一种插画；"
                "如果 <Picture 2> 是真人照片，就保持真人质感。背景/环境质感按分镜与画风设置，不影响主体画风。"
                "即使 <Picture 1> 只有背影、远景或小脸，人物转身或脸部变大时也必须从 <Picture 2> 恢复同一张脸与同一画风，禁止混脸、换脸、新造五官或改变渲染样式。"
                if identity_bound else
                "用户上传了 1 张参考图（<Picture 1>）。默认按 [单角色] 处理："
                "<Picture 1> 提供角色 1，定义为 <Subject 1>。"
            )
        )
        story_tags = (
            "[无主体][无人物][保持参考构图][固定镜头]" if is_music_empty else
            "[单角色][角色1发声][保持参考构图][丰富运镜]" if is_music else
            "[单角色][角色1发声][保持参考构图][固定镜头]"
        )
        user_story = f"{story_tags} {action}"
        user = (
            f"{role_map_hint}\n\n当前最终中文动作提示词（这是动作、视线、表情、互动和结束状态的唯一来源）：\n"
            f"{user_story}\n\n"
            "请将当前中文中的每一个具体动作、视线转移、表情变化、身体重心、手势、已有画面元素互动和结束状态忠实转换到六字段英文的 detailed_description。"
            "不得概括成通用表演，不得省略、替换或新增动作；画面内原有中文文字可放在英文双引号中保持原文。"
            + (
                (
                    "<Picture 1> 是分镜首帧与场景/构图权威：视频首帧与 <Picture 1> 完全一致，构图、景别、相机距离、背景与光线完全锁定；"
                    "镜头全程不切镜、不跳切、一镜到底，固定机位但镜头缓慢拉近(缓推)；这是纯场景/细节/背影镜头，画面中不得出现可辨认的人物主体或人物脸部，<Subject 1> 不得出现；"
                    "若画面含局部手部、物件或背影，仅作为细节元素。"
                    "<Audio 1> 是完整歌曲音频，作为连续背景音；不涉及人物口型，不驱动任何角色张口。"
                    if is_music_empty else (
                        "<Picture 1> 是分镜首帧与构图权威：视频首帧与 <Picture 1> 完全一致，构图、景别、相机距离、人物占比、背景与光线完全锁定；"
                        "镜头全程不切镜、不跳切、一镜到底；可在分镜首帧构图内做连续的镜头运动（缓推/横移/环绕/后拉/俯仰/手持微晃），机位在正/侧/微俯/微仰间变化，但不得改变构图、景别、机位、人物占比，绝不硬切、转场或中途换机位。 "
                        "<Audio 1> 是完整歌曲音频，驱动 <Subject 1> (S1) 的唱歌口型，口型完全由 <Audio 1> 的实际人声驱动："
                        "仅有人声演唱处才逐字张口唱歌，纯音乐/前奏/间奏/尾奏处嘴唇闭合、不唱不张嘴，绝不因提示词被要求全程张嘴；不得转写或新增歌词。"
                        if is_music else
                "<Audio 1> 是完整旁白音频，驱动 <Subject 1> (S1) 的准确口型；不得转写或新增台词。"
                "口型必须持续、主动、逐字同步：<Subject 1> 的嘴唇、下颌、下半脸要与 <Audio 1> 的每个音素、音节、音节与音节之间的衔接、"
                "停顿和重音逐一对应，做到整段积极张嘴说话，而不是抿嘴或微张不动；凡 <Audio 1> 存在语音处，嘴部必须持续做清晰的口型动作，"
                "绝不全程闭合、不张嘴、或只做一次微张后保持不变；只有 <Audio 1> 真正静音或停顿处嘴部才自然合拢休息；"
                    )
                )
            )
            + "不要参考图中闭口/微张的静止嘴型状态，也不要让人物看着像念经、读稿或嘴型僵硬。"
            "只输出最终六字段英文提示词，不要解释。"
        )
        vision_images: list[Path] = []
        if project_dir is not None:
            # 只传分镜图 + 身份图，严格对应 <Picture 1> 分镜/首帧、<Picture 2> 身份。
            for rel in (shot.get("image"), project.get("character_reference")):
                if rel:
                    candidate = project_dir / str(rel)
                    if candidate.is_file() and candidate not in vision_images:
                        vision_images.append(candidate)
        _images = vision_images or None
        try:
            _h3 = self.chat(rules, user, temperature=0.12, max_tokens=24000, concurrency_mode="bulk", images=_images)
        except Exception:
            # 视觉模型不能看图时回退到纯文本，避免整段 H3 失败。
            _images = None
            _h3 = self.chat(rules, user, temperature=0.12, max_tokens=24000, concurrency_mode="bulk", images=None)
        result = _englishize_zh(_clean_model_text(_h3))
        if not _valid_interactive_h3_prompt(result):
            leaked_cn = re.findall(r"[\u4e00-\u9fff]{1,10}", re.sub(r'"[^"\n]*"', "", result))
            leaked = "、".join(sorted(set(leaked_cn)))[:120] if leaked_cn else ""
            retry = (
                user
                + "\n上一次输出不合格。重新逐项覆盖当前中文动作，不得使用通用兜底段落；必须全英文（仅双引号内原有画面文字可保留中文），严格包含并依次排列六字段，包含 <Subject 1>、<Audio 1>、(S1) 与 <Audio 1>: fully_copy，总长不超过 7000 字符。"
                + (f"\n注意：你上一版残留了中文（{leaked}），请把中文全部翻译成英文后再输出。" if leaked else "")
            )
            result = _englishize_zh(_clean_model_text(self.chat(
                rules, retry, temperature=0.05, max_tokens=24000,
                concurrency_mode="bulk", images=_images,
            )))
        if not _valid_interactive_h3_prompt(result):
            raise RuntimeError("当前中文动作转 H3 官方英文失败，已保留中文且未生成通用兜底，请重试该镜头")
        return result

    def _narrative_h3_llm(
        self,
        project: dict[str, Any],
        shot: dict[str, Any],
        identity_bound: bool,
        project_dir: Path | None = None,
    ) -> str:
        """Ask the model for one shot-specific English action paragraph, then wrap
        it in the deterministic no-music / closed-mouth / reference-locked schema.
        Generating the whole 6-field envelope is unreliable and forces generic
        fallback, so a short action paragraph is far more robust."""
        pov = narrative_pov_mode(project)
        visible_prompt = _clean_model_text(str(shot.get("video_prompt") or "")).strip()
        shot["h3_fallback"] = False
        if not visible_prompt:
            raise ValueError("请先生成或填写当前中文动作提示词")
        # Environment-only shots need a deterministic no-subject envelope.
        # A generic six-field LLM frequently reintroduces Subject 1 merely
        # because the project has a global character reference.
        if video_environment_only(project, shot, project_dir):
            return self._narrative_h3_prompt(project, shot, False, project_dir)
        # 2026-10-01：已经翻好、而且中文没变过 → 直接复用缓存，不再打一次（用户重复点
        #「优化提示词格式」、或生成视频前重建六字段外壳时，这一下省掉一次调用）。
        cached_action = _clean_model_text(str(shot.get("video_prompt_h3") or "")).strip()
        cached_source = _clean_model_text(str(shot.get("video_prompt_h3_source") or "")).strip()
        if cached_action and cached_source == visible_prompt and _valid_narrative_action_text(cached_action):
            shot["h3_fallback"] = False
            return self._narrative_h3_prompt(project, shot, identity_bound, project_dir)
        duration = max(0.5, min(15.0, float(shot.get("duration") or 4.0)))
        system = (
            "你是 MiniMax H3 电影漫剧的英文动作设计师。把用户的中文镜头动作转换成一段 100-220 词、只描述动作/视线/表情/运镜/环境响应的英文段落，供 H3 的 detailed_description 使用。\n"
            "硬性规则：\n"
            "- 只输出这一段英文动作，不要任何字段名、Markdown、标题、解释、JSON 或中文。\n"
            # 2026-10-01：主体名字是中文（"霸王龙""姜维"），模型很容易顺手把名字照抄进英文段落，
            # 一旦混入中文整段就会被判不合格、退回通用动作。这里明确要求用英文指代。
            "- 主体一律用英文指代（the subject / the protagonist / the named subject 之类），禁止写任何中文名字或中文词。\n"
            "- 主体身份、服装、场景、构图、光影由参考图锁定；动作段落只写可执行的表演（动作、神态、身体重心、物体互动、环境响应）与摄影（运镜、景别、机位）。\n"
            "- 所有角色始终自然闭口：嘴唇合拢、下颌不做发音动作；情绪靠眼睛、眉毛、头部、姿态、手势、重心和距离表达；禁止说话、口型、张嘴、silent speech 或任何发声。\n"
            "- 动作在开场 0.2 秒内启动，以 normal-to-brisk、利落、不拖沓的节奏连续完成；禁止 slow motion、长时间停顿、缓慢预备。\n"
            "- 严禁 Arc Shot、orbit、circle around、惯性推进和结尾聚焦脸部；结尾落在动作结果、人物关系、道具或环境变化。\n"
        )
        if pov:
            system = (
                "Write one 100-220 word English first-person visual action paragraph for MiniMax H3. "
                "The camera is the unseen viewer's eyes. Describe what appears ahead, how the gaze or view changes, "
                "and how visible objects or companions respond. Preserve the events in the current Chinese text, "
                "but convert any third-person description of the viewpoint owner's body into its observable first-person result. "
                "Output only concrete shot action, without headings, JSON, Chinese, generic rules or lists of forbidden features. "
                "Visible characters stay silent with closed mouths; describe environment and physical sounds only. "
                + _NARRATIVE_POV_ACTION_RULE_ZH
            )
        user = (
            f"镜头旁白语义（只用于理解，不要写入提示词）：{shot.get('narration', '')}\n"
            f"本镜成片时长：{duration:.1f} 秒。\n"
            "当前最终中文动作提示词（这是动作、表情、运镜、环境变化的唯一来源）：\n"
            f"{visible_prompt}\n"
            "逐项忠实转换上述中文里每一个具体动作、视线、表情、身体重心、物体互动和摄影方案；"
            "不得概括成通用表演，不得省略、替换或新增。只输出那一段英文动作。"
        )
        if pov:
            user = (
                f"本镜旁白语义：{shot.get('narration', '')}\n成片时长：{duration:.1f} 秒。\n"
                f"画外视点主人：{str(project.get('subject_description') or _NARRATIVE_POV_UNSPECIFIED_SUBJECT_ZH).strip()}。\n"
                f"当前中文动作：{visible_prompt}\n"
                "只输出眼前可见景物与事件结果的英文动作段。将主角自身姿态改成主观视野变化，"
                "不要逐字翻译模板禁用项，不在镜头前新增视点主角。"
            )
        def _ask(images_: list[Path] | None) -> str:
            # 把中文动作翻成英文是纯翻译，不需要思考（glm 的隐藏思考只会白烧 token）。
            raw = self.chat(system, user, temperature=0.35, max_tokens=1800, concurrency_mode="bulk",
                            images=images_, no_thinking=True)
            text = _clean_model_text(raw).strip()
            json_match = re.search(r'"(?:en|action|description)"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.I)
            if json_match:
                text = json_match.group(1).replace('\\"', '"').replace('\\n', ' ')
            text = re.sub(r"^(?:here(?: is|'s)? the (?:english )?(?:description|action|video)?\s*[:：])", "", text, flags=re.I).strip()
            text = re.sub(r"<[^>]+>", "", text)
            text = re.sub(r"\(s\d+\)", "", text, flags=re.I)
            return text.strip().strip('"').strip()

        # 2026-10-01：这一步只是"把已经写好的中文翻成英文"，中文那一步才是看着分镜图写的。
        # 以前这里也把分镜图/身份图一起发过去 → 带图请求更容易超时或返回中文，
        # 于是又走一次"无图重试"，**每个镜头在这步要花两次调用**（用户看到"四五页 API 记录、
        # 七八分钟才进第三步"就是这个）。现在固定纯文本一次成型；只有真遇上传输错误
        # 或输出不合格时，才再补一次（绝不无声翻倍）。
        action = ""
        for attempt in range(2):
            try:
                action = _ask(None)
            except Exception:
                action = ""
                continue
            if _valid_narrative_action_text(action):
                break
        if _valid_narrative_action_text(action):
            shot["video_prompt_h3"] = action
            shot["video_prompt_h3_source"] = visible_prompt
            shot["h3_fallback"] = False
            return self._narrative_h3_prompt(project, shot, identity_bound, project_dir)
        # 动作生成失败：回退到确定性命中（内部用通用动作模板，保证六字段与无音乐）。
        shot["video_prompt_h3"] = ""
        shot["video_prompt_h3_source"] = ""
        shot["h3_fallback"] = True
        return self._narrative_h3_prompt(project, shot, identity_bound, project_dir)

    def _narrative_environment_h3_prompt(
        self,
        project: dict[str, Any],
        shot: dict[str, Any],
    ) -> str:
        """Build an environment-only H3 prompt with no subject identity binding."""
        pov = narrative_pov_mode(project)
        visible_prompt = _clean_model_text(str(shot.get("video_prompt") or "")).strip()
        stored_source = _clean_model_text(str(shot.get("video_prompt_h3_source") or "")).strip()
        action = _clean_model_text(str(shot.get("video_prompt_h3") or "")).strip()
        fallback_action = (
            "Begin exactly from <Picture 1> and reproduce it faithfully: keep the composition, background, props and any characters already visible in the storyboard exactly as they are (same appearance, clothing, count and positions). "
            "Use one very slow, smooth, continuous push-in (dolly-in) from <Picture 1>'s framing, with only subtle natural motion of elements already visible. "
            "Do not add, remove or replace anyone; never introduce the persistent protagonist or any new person, new identity, new face, new object, street-level view, cut or transition."
        )
        if not action or stored_source != visible_prompt or not _valid_narrative_action_text(action):
            action = ""
            if visible_prompt and self.configured():
                system = (
                    "Convert the current Chinese shot motion prompt into one concise English motion-and-camera paragraph. "
                    "Picture 1 is the only visual authority: reproduce its composition, background, props and any characters already visible in it exactly; those people are supporting characters and must be kept as shown (same appearance, clothing, count and positions) — do not add, remove or replace anyone. "
                    "Do NOT invent or render the persistent protagonist, and do NOT introduce any new person, new identity or new face. "
                    "Use one very slow, smooth, continuous push-in (dolly-in) from Picture 1's framing; keep the location, composition, background structure, era and lighting, and never reveal a wider or street-level new view. "
                    "Preserve the exact camera position, lens, framing, perspective, architecture, terrain, era, weather, time of day, light direction, color temperature, shadows, exposure and palette. "
                    "Describe only subtle movement of elements already visible in Picture 1. Never invent a street-level view, new object, new light source, cut, transition or location. "
                    "Output strict JSON only: {\"en\":\"one English paragraph\"}."
                )
                if pov:
                    system += " " + _NARRATIVE_POV_EN
                try:
                    data = _extract_json(self.chat(
                        system,
                        f"Current Chinese prompt:\n{visible_prompt}",
                        temperature=0.05,
                        max_tokens=2400,
                        concurrency_mode="bulk",
                        no_thinking=True,
                    ))
                    action = _clean_model_text(str(data.get("en") or "")) if isinstance(data, dict) else ""
                except Exception:
                    action = ""
            if not _valid_narrative_action_text(action):
                action = fallback_action
            shot["video_prompt_h3"] = action
            shot["video_prompt_h3_source"] = visible_prompt
        action = re.sub(r"<[^>]+>", "", action)
        action = re.sub(r"\(s\d+\)", "", action, flags=re.I)
        action = re.sub(r"\bsub(?:ject)?\s*\d+\b", "", action, flags=re.I)
        action = re.sub(r"\s{2,}", " ", action).strip()
        action = action[:2400]
        visual_style = (
            "The video must follow the approved storyboard <Picture 1> as the sole visual and medium authority "
            "(its composition, palette, medium, lighting and proportions). The medium wording here is only a helper "
            "and must never conflict with or override the storyboard."
        )
        return _fit_h3_prompt(
            "subject_definitions:\n"
            "<Picture 1> is the approved storyboard and exact target-video first frame for [Shot 1], defining the complete composition, camera position, lens, perspective, scale, architecture or terrain, era, weather, time of day, lighting, shadows, exposure, palette, props, spatial layout, AND any characters already visible in it. No separate character or identity reference is used for this shot.\n\n"
            "summary:\n"
            "[keyframe completion] Animate one continuous shot beginning exactly from <Picture 1>, faithfully preserving its composition, background, props and any characters already visible in it; do not reveal the protagonist or introduce any new person.\n\n"
            "retention_analysis:\n"
            "<Picture 1> ([Shot 1] first frame): fully_preserved - preserve the exact frame-zero composition, viewpoint, lens, background geometry, depth, materials, weather, time of day, light direction and color, shadows, exposure, contrast, palette AND every character already visible in <Picture 1> (same appearance, clothing, count and positions) throughout.\n\n"
            "detailed_description:\n"
            f"The target uses {visual_style}. {_NARRATIVE_POV_EN + ' ' if pov else ''}[Shot 1] Begin exactly from <Picture 1>. "
            "Reproduce <Picture 1> faithfully: keep the composition, background, props and every character already visible in the storyboard exactly as shown (supporting characters — same appearance, clothing, count and positions), and do not add, remove, replace or re-identify anyone. "
            "Do not render the persistent protagonist and do not invent a new identity, new face, new person, animal or object. "
            f"Motion and camera: {action} "
            "Picture 1 overrides every conflicting word. "
            "Hold the storyboard's exact opening composition and then apply one very slow, smooth, continuous push-in (dolly-in) that stays inside Picture 1's scene; never pull back, descend into a street-level view, cut, transition, morph, enter another location, or invent any building, road, room, object, light source, weather or background element. "
            "Preserve the exact time of day, light direction, color temperature, shadow placement, exposure and color grade. No human voice, dialogue, narration, intelligible words, subtitles, captions, logos or watermarks.\n\n"
            "overall_soundscape:\n"
            # 声音两块按官方写法收口（2026-09-26）：漫剧是"全程无对白、所有人闭口"的旁白片，
            # 没有台词要给模型生成时，H3 很容易自己补一层配乐；而漫剧这条链会**保留模型原声**
            # （只丢掉人声那一轨），配乐就一路留到成片。长篇剧情实测没有这层铺底，靠的就是：
            # non_diegetic_music 填官方约定值 N/A（官方指南：无观众可听的配乐即写 N/A），
            # 并在 overall_soundscape 里点名"只有画面里看得见的来源才允许发声"。
            # 注意：这两个字段里不能出现中文、<d> 或 (S1)，否则 _narrative_h3_validation_errors 直接判不合格。
            "Subtle diegetic ambience only, and only from environmental elements visibly present in <Picture 1> - for example wind, water, rain, snow, fire, ground and debris, cloth, wood, stone, metal, mechanisms and natural room tone. Name only what the visible scene can actually produce, and leave real quiet wherever nothing in the scene produces sound. No human or animal voice, speech, narration, dialogue, singing, crowd sound, radio, TV or phone audio. No musical instrument, melody, chord, harmonic pad, drone, sub-bass bed, drum, percussion, beat, rhythm or score of any kind.\n\n"
            "non_diegetic_music:\n"
            "N/A"
        )[:7000]

    def _narrative_h3_prompt(
        self,
        project: dict[str, Any],
        shot: dict[str, Any],
        identity_bound: bool,
        project_dir: Path | None = None,
    ) -> str:
        pov = narrative_pov_mode(project)
        if not pov and (video_environment_only(project, shot, project_dir) or (
            not pov
            and visual_subject_result(project, shot, project_dir) is None
            and shot_type_of(shot) in {"scene", "special"}
            and not identity_bound
        )):
            return self._narrative_environment_h3_prompt(project, shot)
        visible_prompt = _clean_model_text(str(shot.get("video_prompt") or "")).strip()
        stored_source = _clean_model_text(str(shot.get("video_prompt_h3_source") or "")).strip()
        action = _clean_model_text(str(shot.get("video_prompt_h3") or "")).strip()
        unsafe_cached_action = not _valid_narrative_action_text(action)
        if not action or stored_source != visible_prompt or unsafe_cached_action:
            camera_fallbacks = (
                "Use a stable medium-wide static shot with a locked camera position and lens; keep the character-to-environment relationship readable and never push toward a face.",
                "Use one brief, decisive lateral truck or parallel tracking move with foreground parallax; end on the spatial consequence of the action rather than a facial close-up.",
                "Use one quick but smooth pull-back with a slight rise to reveal environmental danger, group relationships or a landmark without lingering; end on the newly revealed information.",
                "Use one prompt, precise pan or tilt motivated by gaze or an off-frame cue; preserve the spatial axis and end on the observed subject, prop or response.",
                "Use a brisk low tracking move to emphasize footsteps, weight transfer and ground response while keeping the complete performance readable.",
                "Hold a two-shot or ensemble composition and use one small but decisive lateral reframe between participants; never orbit or finish on one person's face.",
                "Use one brief push and prompt focus transfer toward a hand, prop or environmental change; end on plot evidence rather than a face.",
                "Use one quick diagonal linear dolly with foreground-background parallax; keep the path linear, never arc or orbit, and preserve the direction of travel at the end.",
            )
            _camera_index = max(1, int(shot.get("index") or 1))
            _camera_revision = max(0, int(shot.get("video_prompt_revision") or 0))
            _shot_type = shot_type_of(shot)
            if pov:
                camera_fallback = _CAMERA_POV[(_camera_index - 1 + _camera_revision) % len(_CAMERA_POV)][1]
            elif _shot_type == "special":
                camera_fallback = _CAMERA_PUSH_IN[((_camera_index - 1) // 4 + _camera_revision) % len(_CAMERA_PUSH_IN)][1]
            elif _shot_type == "scene":
                camera_fallback = _CAMERA_SCENE_STABLE[((_camera_index - 1) // 4 + _camera_revision) % len(_CAMERA_SCENE_STABLE)][1]
            else:
                camera_fallback = camera_fallbacks[(_camera_index - 1 + _camera_revision) % len(camera_fallbacks)]
            fallback_action = (
                "Every person, animal and object visible from the protagonist's viewpoint begins in the exact positions shown in <Picture 1>. Build a story-specific emotional and physical response with readable changes in gaze, brows, head direction, posture, distance and interaction; supporting characters react independently instead of remaining expressionless. "
                "Every visible character keeps the mouth naturally closed with joined lips and no jaw articulation for speech, including during implied conversation, argument, calling out, laughter, crying or surprise. "
                "Action begins within the first 0.2 seconds and proceeds at a decisive normal-to-brisk pace, completing the main physical beat before the final brief hold, without slow motion, prolonged stillness or drawn-out preparation. "
                f"{camera_fallback} Only subjects and environmental elements already visible in <Picture 1> may move naturally."
            )
            if visible_prompt and bool(shot.get("video_prompt_user_edited")) and self.configured():
                system = (
                    "You convert the user's CURRENT Chinese MiniMax H3 motion prompt into one faithful English action-and-camera paragraph. "
                    "Use only the current prompt in the user message; never reuse any earlier version. Preserve every concrete action, gaze, expression, body-weight shift, physical interaction, camera move, environmental motion and sound cue. "
                    "Do not add audible dialogue, narration, singing, subtitles, music, a new location, a new prop, a new light source, new weather, a cut or a transition. Every visible character must keep the mouth naturally closed with joined lips and no jaw articulation for speech; discard any request for open-mouth or lip-sync performance. "
                    "Preserve expressive eyes, brows, head direction, posture, gesture, weight and interaction. Keep the action decisive and normal-to-brisk with no slow motion, prolonged stillness or drawn-out preparation. Never add an Arc Shot, orbit, circle-around move, automatic face push-in or facial close-up ending. "
                    "Picture 1 remains the exact first frame and sole authority for the scene, composition and lighting. Output strict JSON only: {\"en\":\"one natural English paragraph\"}."
                )
                if pov:
                    system = (
                        "Convert the current Chinese text into one concrete English first-person visual action paragraph. "
                        "The camera is the off-screen viewer's eyes. Preserve the event and describe the outward view, "
                        "gaze changes, parallax and visible responses. Convert third-person body descriptions of the viewer "
                        "into their first-person visual consequences. Do not copy template rules or forbidden-feature lists. "
                        "Other visible characters stay silent and naturally closed-mouth. Output strict JSON: {\"en\":\"visual action\"}. "
                        + _NARRATIVE_POV_ACTION_RULE_ZH
                    )
                user = (
                    "Translate and faithfully restructure this current edited motion prompt for the detailed_description action portion:\n"
                    f"{visible_prompt}\n\n"
                    "Return the current prompt only. Do not mention translation and do not output the six H3 section headings."
                )
                try:
                    data = _extract_json(self.chat(system, user, temperature=0.1, max_tokens=3200))
                    translated = _clean_model_text(str(data.get("en") or "")) if isinstance(data, dict) else ""
                except Exception as exc:
                    raise RuntimeError(f"当前漫剧动作提示词转换失败：{exc}") from exc
                translated_invalid = (
                    not _valid_narrative_action_text(translated)
                )
                if translated_invalid:
                    raise RuntimeError("当前漫剧动作提示词转换结果不完整，未覆盖旧英文提示词，请重试")
                action = translated
            else:
                action = fallback_action
            # Cache only an English action that is proven to originate from
            # the currently visible prompt. Editing the Chinese prompt makes
            # this source mismatch and therefore forces a fresh conversion.
            shot["video_prompt_h3"] = action
            shot["video_prompt_h3_source"] = visible_prompt
        # 去掉模型偶尔混入的 H3 专用标签/发声者标记（<Audio N>/<Subject N>/<Picture N>/(S1) 等），
        # 否则能过动作校验，但包进六字段会被 _valid_narrative_h3_prompt 判不合格。
        action = re.sub(r"<[^>]+>", "", action)
        action = re.sub(r"\(s\d+\)", "", action, flags=re.I)
        action = re.sub(r"\bsub(?:ject)?\s*\d+\b", "", action, flags=re.I)
        action = re.sub(r"\baudio\s*\d+\b", "", action, flags=re.I)
        action = re.sub(r"\s{2,}", " ", action).strip()
        if pov:
            action = action.replace(_NARRATIVE_POV_EN, "").replace(_NARRATIVE_POV_MOTION_EN, "").strip()
        action = action[:2800]
        visual_style = (
            "The video must follow the approved storyboard <Picture 1> as the sole visual and medium authority "
            "(its composition, palette, medium, lighting and proportions). The medium wording here is only a helper "
            "and must never conflict with or override the storyboard."
        )
        # 旁白漫剧的"多主体"（2026-10-01）：这一镜的旁白点名了哪几位主体，视频就挂哪几张
        # 参考图（<Picture 2> 起），提示词里的编号必须与真正挂上去的图一致 ——
        # 图对了、视频又画错的根源就是这两处编号对不上。没有多主体时退回原来的单主体写法。
        named_subject_refs = video_subject_refs(project, shot, project_dir, limit=8) if identity_bound else []
        pov_definition = (
            _NARRATIVE_POV_EN
            if pov else ""
        )
        if named_subject_refs:
            definitions: list[str] = []
            retentions: list[str] = []
            for offset, (name, _path) in enumerate(named_subject_refs, start=1):
                picture = offset + 1
                # 注意：这里**绝对不能**把主体名字（中文）写进英文提示词 ——
                # _narrative_h3_validation_errors() 要求正文纯英文，混进中文会被判
                # "英文正文含中文"整条作废（2026-10-01 用户报的"英文格式全部失败"就是这个）。
                # 哪张图是哪位主体，靠 <Picture N> 的位置说清楚就够了。
                definitions.append(
                    f"<Subject {offset}> is the named subject shown in <Picture {picture}>: its face or defining form, "
                    f"material, colours, clothing and equipment come exclusively from <Picture {picture}>. A named subject "
                    "may be a person, an animal, an object, a vehicle or a place - keep exactly the identity shown there "
                    "and never re-imagine it as a human."
                )
                retentions.append(
                    f"<Subject {offset}> (appears in [Shot 1]): fully_preserved - preserve the exact identity or defining "
                    f"form, material, colours and identifying features from <Picture {picture}>; never blend, replace or redesign it."
                )
            scene_index = len(named_subject_refs) + 1
            identity_definition = " ".join(definitions)
            identity_retention = "\n".join(retentions)
            identity_instruction = (
                "Each <Picture 2> and later picture is only the identity, material and wardrobe authority for the named "
                "subject it belongs to; it must not replace the environment from <Picture 1>, and its pose, expression, "
                "mouth shape or open-mouth state must not be copied. "
            )
            identity_locked = (
                "The named subjects' identities or defining forms, materials, colours, clothing and equipment are DEFINED "
                "EXCLUSIVELY by <Picture 1> (where visible) and their own reference pictures; the action prose must never "
                "name, imply or introduce a different subject, outfit, object or species."
            )
        elif pov:
            scene_index = 2
            identity_definition = (
                "The first-person camera and off-screen protagonist are not visible subjects. "
                "Do not create an on-screen protagonist identity from any unattached character reference."
            )
            identity_retention = (
                "The protagonist remains off-screen throughout [Shot 1]. Preserve only the visible first-person viewpoint, "
                "plus species-appropriate hands, paws or forelimbs only when the action makes them visible."
            )
            identity_instruction = (
                "Any supporting character already visible in <Picture 1> remains visible and may be treated as a supporting subject, "
                "but must not be re-identified as the off-screen protagonist. "
            )
            identity_locked = (
                "Never render the protagonist's face, hair, back, shoulders, reflection, portrait or third-person body. "
                "Do not infer a protagonist appearance from text or unattached references. "
            )
        else:
            scene_index = 2
            identity_definition = (
                "<Subject 1> is the persistent protagonist whose face or defining form, hair, body proportions, clothing, identifying features AND visual rendering style come exclusively from <Picture 2>. "
                "If <Picture 2> is a cartoon / mascot / 3D / painted character, the subject keeps exactly that style and is never rendered as a photorealistic human; if it is a photograph, the subject stays photographic. "
                "The live-action / illustration style toggle controls only the background/environment, not the subject's own style."
                if identity_bound else
                "<Subject 1> is the persistent protagonist visible in <Picture 1>, preserving the exact visible identity, form, clothing and identifying features."
            )
            identity_retention = (
                "<Subject 1> (appears in [Shot 1]): fully_preserved - preserve the exact identity, face or defining form, hair, body proportions, clothing and identifying features from <Picture 2>; never blend, replace or redesign the protagonist."
                if identity_bound else
                "<Subject 1> (appears in [Shot 1]): fully_preserved - preserve the exact visible identity, form, clothing and identifying features from <Picture 1>."
            )
            identity_instruction = (
                "Use <Picture 2> only as the protagonist identity and clothing authority; it must not replace the environment from <Picture 1>, and its pose, expression, mouth shape or open-mouth state must not be copied. "
                if identity_bound else ""
            )
            identity_locked = (
                "The protagonist's identity, face, hair, body, clothing, outfit, occupation, accessories and props are DEFINED EXCLUSIVELY by <Picture 1> (and <Picture 2> when provided); "
                "the action prose must never name, imply or introduce a different subject, outfit, occupation, species or any new visible object. "
            )
        picture_scope = (
            "<Picture 1> and " + ", ".join(f"<Picture {index}>" for index in range(2, scene_index))
            if named_subject_refs else
            ("<Picture 1> and <Picture 2>" if identity_bound else "<Picture 1>")
        )
        task_type = (
            "[first-person POV keyframe completion + reference generation]"
            if pov and identity_bound else
            "[first-person POV keyframe completion]"
            if pov else
            "[keyframe completion + reference generation]"
            if identity_bound else
            "[keyframe completion]"
        )
        summary_retention = (
            "preserving the eye-level first-person viewpoint, the visible supporting characters and the scene state"
            if pov else
            "preserving <Subject 1> and keeping the scene state"
        )
        if pov:
            # The first-frame composition is an anchor, not a camera lock for
            # the whole clip. Keep this envelope separate from ordinary shots.
            return _fit_h3_prompt(
                "subject_definitions:\n"
                "<Picture 1> is the exact opening POV frame and authority for the existing place, visual medium, "
                "identities, geometry, lighting and props. Its framing and poses apply to frame zero; "
                "the viewpoint and characters may then move according to the action.\n"
                f"{identity_definition}\n{pov_definition}\n"
                f"<Subject {scene_index}> is the established scene and lighting from <Picture 1>.\n\n"
                f"summary:\n{task_type} Begin exactly from <Picture 1>, then perform the story through the "
                "protagonist's embodied gaze, movement and interaction in one continuous POV shot. No audible speech.\n\n"
                "retention_analysis:\n"
                "<Picture 1> ([Shot 1] first frame): fully_preserved - preserve the exact opening image, "
                "then allow physical parallax, changing gaze and motivated movement within the same real space.\n"
                f"{identity_retention}\n"
                f"<Subject {scene_index}>: fully_preserved - preserve scene geometry, existing props, visual medium, "
                "time of day and lighting; do not replace the scene.\n\n"
                "detailed_description:\n[Shot 1] "
                f"{_NARRATIVE_POV_MOTION_EN} "
                f"The following action determines this shot's specific events and gaze targets: {action} "
                f"Keep identities, species, clothing and props consistent with {picture_scope}. "
                "Existing visible characters may enter or leave the field of view as the protagonist turns or moves; "
                "they react naturally to the interaction. Maintain real spatial continuity and the existing location, "
                "not frozen framing or frozen poses. No cut, scene change, slow motion, subtitle, caption, logo or watermark. "
                "Every visible character keeps the mouth closed with no speech articulation.\n\n"
                "overall_soundscape:\nOnly diegetic ambience and synchronized physical sounds from the visible scene "
                "and actions, such as appropriate footsteps, touch, cloth and object contact. Preserve quiet when appropriate. "
                "No intelligible voice, speech, narration, dialogue, singing or background music.\n\n"
                "non_diegetic_music:\nN/A"
            )[:7000]
        return _fit_h3_prompt(
            "subject_definitions:\n"
            "<Picture 1> is the approved storyboard and exact target-video first frame for [Shot 1], including its complete composition, location, ground material, background geometry, era, weather, lighting, shadows, exposure, palette, props and spatial layout.\n"
            f"{identity_definition}\n"
            f"{pov_definition}\n"
            f"<Subject {scene_index}> is the complete persistent scene and lighting state defined by <Picture 1>.\n\n"
            f"summary:\n{task_type} Animate one continuous cinematic shot with no audible human voice, beginning exactly from <Picture 1>, {summary_retention} and keeping <Subject {scene_index}> unchanged for the entire clip.\n\n"
            "retention_analysis:\n"
            "<Picture 1> ([Shot 1] first frame): fully_preserved - use the exact image as frame zero and preserve its composition, camera position, pose and spatial relationships.\n"
            f"{identity_retention}\n"
            f"<Subject {scene_index}> (appears throughout [Shot 1]): fully_preserved - preserve the exact location, ground and surface materials, vegetation or architecture, background objects, era, weather, light direction and color, shadows, exposure, contrast and palette throughout the entire video; no scene replacement or transformation is allowed.\n\n"
            "detailed_description:\n"
            f"The target uses {visual_style}. [Shot 1] The shot begins exactly from <Picture 1>, which remains the sole scene, composition and lighting authority from beginning to end. {identity_instruction}"
            f"{_NARRATIVE_POV_EN + ' ' + _NARRATIVE_POV_MOTION_EN if pov else ''} "
            f"{identity_locked} "
            f"The following prose describes ONLY movement, gaze, weight shift, object interaction and camera: {action} "
            "If that action prose contains a conflicting mouth, voice, slow-motion, orbit or face-ending instruction, ignore the conflicting phrase and follow the authoritative performance and camera rules below. "
            f"If any action prose conflicts with a visible subject or a visible fact in {picture_scope}, discard that conflicting prose and follow the reference, including the subject's clothing, outfit and occupation. Never render any subject, outfit, occupation or object that is not shown in {picture_scope}. "
            "Do not cut, transition or morph into another location. Do not invent or replace floors, walls, buildings, rooms, doors, windows, roads, furniture, props, light sources, weather or background objects. "
            "Preserve the original ground texture, background geometry, depth, time of day, light direction, color temperature, shadow placement, exposure and color grade. Follow the camera strategy in the action prose exactly; a stable camera is valid. Never use an Arc Shot, orbit, circle around a character, automatic face push-in or face-focused ending. "
            "Every visible character keeps the mouth naturally closed with joined lips and no jaw articulation for speech. Closed-mouth performance remains expressive through the eyes, brows, head direction, posture, gestures, weight and interpersonal distance. Action begins promptly within the first 0.2 seconds and proceeds at a decisive normal-to-brisk pace, completing the main physical beat before a brief final hold, without slow motion, prolonged stillness or drawn-out preparation. No human voice or intelligible words are audible. Do not render subtitles, captions, speech bubbles, interface text, logos or watermarks.\n\n"
            # 同上（漫剧普通镜头版）：官方格式里非画面音乐字段没有配乐就写 N/A，
            # 环境声那一块要点名"只允许画面里看得见的来源"，并把乐器/旋律/音垫/鼓点写死为错误。
            "overall_soundscape:\nDiegetic ambience and physical sound only, and only from sources visibly present in <Picture 1> or actions visibly performed in [Shot 1] - for example wind, water, rain, snow, fire, ground and debris, footsteps, cloth and leather, wood, stone, metal, mechanisms, breath and natural room tone. Name only what the visible scene can actually produce, and leave real quiet wherever nothing in the scene produces sound. No human or animal voice, speech, narration, dialogue, intelligible words, singing, crowd chatter, radio, TV or phone audio. No musical instrument, melody, chord, harmonic pad, drone, sub-bass bed, drum, percussion, beat, rhythm or score of any kind.\n\n"
            "non_diegetic_music:\nN/A"
        )[:7000]

    def optimize_basic_video_prompt(
        self, prompt: str, mode: str, *, duration: float = 15.0,
        image_count: int = 0, audio_count: int = 0,
    ) -> str:
        """Convert one basic-video intent into the matching official H3 English schema."""
        source = _clean_model_text(prompt)
        if not source:
            raise ValueError("请先填写视频提示词")
        allowed = {"text_to_video", "first_frame", "last_frame", "first_last", "multi_reference"}
        if mode not in allowed:
            raise ValueError("基础视频模式无效")
        safe_duration = max(4.0, min(15.0, float(duration)))
        safe_images = max(0, min(4, int(image_count)))
        safe_audios = max(0, min(4, int(audio_count)))
        if not self.configured():
            raise RuntimeError("请先配置文本模型 API，再使用 MiniMax H3 官方英文格式优化。可在右上角“设置”中配置 API。")

        base_contracts = {
            "text_to_video": (
                "T2VA: start directly with exactly these three fields in this order: "
                "integrated_multimodal_description, overall_soundscape, non_diegetic_music. "
                "The very first characters of your output must be the field name "
                "\"integrated_multimodal_description:\", with its body beginning on that same line. "
                "Never put a title, a preamble, a Markdown heading or a bare \"[Shot 1]\" line above that field name; "
                "write the \"[Shot 1]\" marker inside the integrated_multimodal_description body instead. "
                "Do not mention any Picture, Audio, reference asset, or image-alignment instruction."
            ),
            "first_frame": (
                "I2VA: the exact first line must be 'For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced.' Then one blank line and exactly the three Base fields "
                "integrated_multimodal_description, overall_soundscape, non_diegetic_music in that order. "
                "Treat <Picture 1> as the real first frame and preserve its visible style, composition, identity, clothing, objects and spatial relationships."
            ),
            "first_last": (
                "FL2VA: the exact first line must follow 'How the reference pictures align with the target video — "
                f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the {safe_duration:.2f}-second mark of the target video.' "
                "Replace N with the actual final shot number; use Shot 1 when the clip is continuous. Then one blank line and exactly the three Base fields "
                "integrated_multimodal_description, overall_soundscape, non_diegetic_music. Describe a visible continuous path from Picture 1 to Picture 2 and land exactly on Picture 2 at the end."
            ),
            "last_frame": (
                "L2VA: the exact first line must follow 'How the reference pictures align with the target video — "
                f"<Picture 1> (from [Shot N]) aligns with the {safe_duration:.2f}-second mark of the target video.' "
                "Replace N with the actual final shot number; use Shot 1 when the clip is continuous. Then one blank line and exactly the three Base fields "
                "integrated_multimodal_description, overall_soundscape, non_diegetic_music. Infer a plausible earlier state and converge exactly on Picture 1 at the end."
            ),
        }
        if mode == "multi_reference":
            picture_labels = ", ".join(f"<Picture {index}>" for index in range(1, safe_images + 1)) or "none"
            audio_labels = ", ".join(f"<Audio {index}>" for index in range(1, safe_audios + 1)) or "none"
            contract = (
                "Ref2VA/full-reference: output exactly these six sections in this order and never rename or omit one: "
                "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music. "
                f"The actually attached image labels are {picture_labels}; the actually attached audio labels are {audio_labels}. "
                "Define and use every actually attached label exactly once in subject_definitions and give every label a compatible retention_analysis line. "
                "Do not invent additional Picture or Audio labels. If the user's text does not specify a reference's role, preserve only its visible defining content "
                "without guessing unseen identity, clothing, objects, scene details, words, voice, music or rhythm. Use a correct summary prefix such as "
                "[reference generation], adding [audio reference] only when audio is attached. detailed_description should normally contain 350-500 English words."
            )
        else:
            contract = base_contracts[mode]
        system = (
            "You are a MiniMax H3 official-format prompt writer. Convert the user's current intent into one production-ready English prompt "
            "for one independent 4-15 second video. Translate descriptive Chinese into natural English while preserving every concrete subject, "
            "action, expression, camera, environment, lighting and sound fact. Convert abstract motion into a visible causal action path. "
            "Use one continuous [Shot 1] by default; only add [Shot 2] or later with strictly increasing 'At MM:SS.mmm' cut times when the user explicitly requests cuts. "
            "[Shot 1] never has a timestamp. Use natural official camera terms such as Push In, Pull Out, Pan, Truck, Tilt, Arc Shot or Tracking Shot only when supported by the intent. "
            "Do not invent dialogue, lyrics, subtitles, logos, watermarks or visible text. Keep dialogue or explicitly requested visible text in its original language. "
            "Place synchronized visible/diegetic events in the timeline, ambience and physical sounds in overall_soundscape, and audience-only music in non_diegetic_music. "
            "Write N/A for non_diegetic_music when no background score is requested. Output only the final official English prompt, without Markdown, title, explanation, Chinese version or character-count note. "
            "The result must be no longer than 7000 Unicode characters.\n\n"
            f"MODE CONTRACT:\n{contract}"
        )
        user = (
            f"Target duration: {safe_duration:.2f} seconds.\n"
            f"Actual attached reference images: {safe_images}.\n"
            f"Actual attached reference audios: {safe_audios}.\n"
            f"Current user prompt (this is the sole source of intent):\n{source}"
        )
        heading_fields = _H3_FIELDS if mode == "multi_reference" else _H3_BASE_FIELDS
        result = _normalize_section_headings(
            self.chat(system, user, temperature=0.18, max_tokens=24000), heading_fields
        )
        valid = (
            _valid_h3_prompt(result)
            and all(f"<Picture {index}>" in result for index in range(1, safe_images + 1))
            and all(f"<Audio {index}>" in result for index in range(1, safe_audios + 1))
            if mode == "multi_reference"
            else _valid_h3_base_prompt(result, mode, safe_duration)
        )
        if not valid:
            retry = (
                user
                + "\n\nYour previous response failed the official schema validation. Regenerate from the current user prompt only, "
                "obey the MODE CONTRACT exactly, include every required field once in order, use only English descriptive prose, "
                "and output no Markdown or explanation."
            )
            result = _normalize_section_headings(
                self.chat(system, retry, temperature=0.08, max_tokens=24000), heading_fields
            )
            valid = (
                _valid_h3_prompt(result)
                and all(f"<Picture {index}>" in result for index in range(1, safe_images + 1))
                and all(f"<Audio {index}>" in result for index in range(1, safe_audios + 1))
                if mode == "multi_reference"
                else _valid_h3_base_prompt(result, mode, safe_duration)
            )
        if not valid:
            raise RuntimeError("AI 返回内容不符合当前 MiniMax H3 官方英文格式，已保留原提示词，请重试")
        return result


ai_service = AIService()
