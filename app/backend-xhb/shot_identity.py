from __future__ import annotations

from pathlib import Path
from typing import Any

from .narrative_visual import selection as visual_subject_selection, result_for as visual_subject_result


IDENTITY_MODES = {"auto", "bind", "none"}

# 漫剧镜头类型编排：按「一张四宫格」为单位排布，而不是按整片镜头序号循环。
# 每 4 镜为一格：第 1 格人物、第 2 格人物、第 3 格特殊、第 4 格人物。
# 用户要求第 1 格不再固定为“场景空镜”（空镜容易出无主体/跳人的视频 bug），
# 改成和 2/4 一样的“绑定人物”镜头；景别不限，靠景别变化保持丰富。
# 整体比例约 75% 人物 / 25% 特殊（特殊为物体特写、眼神特写、动作局部或第一人称 POV）。
_SHOT_TYPE_QUAD = ("character", "character", "special", "character")


def assign_shot_types(shots: list[dict[str, Any]]) -> None:
    """Tag every shot with a deterministic character/scene/special type."""
    for index, shot in enumerate(shots):
        # 2026-10-01：拆分时那次轻量 AI 判定（主角镜/场景镜/细节镜）会把结果写进
        # shot_type。这里只要已经有合法类型就尊重它，否则每次读盘/保存都会按位置
        # 重算一遍，AI 判定当场被冲掉（这正是"改了看不到效果"的那类坑）。
        if str(shot.get("shot_type") or "").strip().lower() in {"character", "scene", "special"}:
            continue
        # 用镜头编号的「组内位置」决定类型，保证每 4 镜一组都按
        # [场景, 人物, 特殊, 人物] 排布，视觉上隔开、不疲劳。
        try:
            shot_index = int(shot.get("index") or index + 1) - 1
        except (TypeError, ValueError):
            shot_index = index
        shot["shot_type"] = _SHOT_TYPE_QUAD[shot_index % len(_SHOT_TYPE_QUAD)]


def shot_type_of(shot: dict[str, Any]) -> str:
    value = str(shot.get("shot_type") or "").strip().lower()
    if value in {"character", "scene", "special"}:
        return value
    raw_index = shot.get("index")
    if raw_index is not None:
        # 兼容旧镜头：缺失类型时按镜头序号的组内位置兜底，与 assign_shot_types 一致。
        try:
            index = int(raw_index) - 1
            return _SHOT_TYPE_QUAD[index % len(_SHOT_TYPE_QUAD)]
        except (TypeError, ValueError):
            pass
    # 没有可用序号时不硬猜为 scene（避免误关身份绑定）；按故事板措辞推断环境/人物。
    return "scene" if narrative_environment_only(shot) else "character"

_NO_VISIBLE_SUBJECT_MARKERS = (
    "空旷无人", "空无一人", "画面无人", "无人物", "没有人物", "无人出现",
    "不出现人物", "不出现角色", "禁止人物", "纯环境", "环境空镜", "空镜头",
    "街巷无人", "街道无人", "坊门紧闭", "无人影", "无行人", "无人烟", "不见人影",
)
_ENVIRONMENT_FOCUS_MARKERS = (
    "环境特写", "环境镜头", "建立镜头", "风景镜头", "城市全景", "建筑全景",
    "鸟瞰", "俯瞰", "航拍", "全城远景", "天空特写", "云层特写", "物件特写",
)
_PROTAGONIST_MARKERS = (
    "主角", "主人公", "女主", "男主", "角色主体", "主体人物",
)
_PROTAGONIST_NEGATIONS = (
    "无主角", "没有主角", "不出现主角", "主角不上镜", "主角不露面",
    "不出现主要人物", "无主要人物", "主角远离镜头", "无需主角", "无主人公",
)
_BACKGROUND_PEOPLE_MARKERS = (
    "背景路人", "远处路人", "模糊人影", "远处人影", "背景人群", "远处人群",
)


def subject_reference_mode(shot: dict[str, Any]) -> str:
    mode = str(shot.get("subject_reference_mode") or "auto").strip().lower()
    return mode if mode in IDENTITY_MODES else "auto"


def _protagonist_present(text: str) -> bool:
    """True only when a protagonist is asserted, not negated (e.g. 无主角/不上镜)."""
    cleaned = text
    for neg in _PROTAGONIST_NEGATIONS:
        cleaned = cleaned.replace(neg, "无主体占位")
    return any(marker in cleaned for marker in _PROTAGONIST_MARKERS)


def narrative_environment_only(shot: dict[str, Any]) -> bool:
    """Classify only explicit storyboard intent; narration is deliberately ignored."""
    # 2026-09-29：旁白漫剧第二步点了「去人物」的镜头 —— 分镜图已经是纯场景了，
    # 这里直接判成"纯环境"，于是两件事同时成立：
    #   * 中文提示词走"只允许画面已有环境元素轻微变化"那一支（英文是从中文翻的，跟着走）；
    #   * should_bind_subject_reference() 在"自动"模式下也不会再绑主角身份图。
    if shot.get("person_removed"):
        return True
    text = " ".join((
        str(shot.get("title") or ""),
        str(shot.get("static_prompt") or ""),
    ))
    if any(marker in text for marker in _NO_VISIBLE_SUBJECT_MARKERS):
        return True
    has_protagonist = _protagonist_present(text)
    if any(marker in text for marker in _BACKGROUND_PEOPLE_MARKERS) and not has_protagonist:
        return True
    return any(marker in text for marker in _ENVIRONMENT_FOCUS_MARKERS) and not has_protagonist


# ---------------------------------------------------------------- 旁白漫剧：多主体
# 2026-10-01 用户需求：除了第一张「主体参考图」（主叙事主体），用户还能再添加任意多个
# 主体，每个都能命名；名字会出现在文案里，于是"哪一镜该出现谁"可以直接按名字分配，
# 不需要额外一次模型调用。主体不限于人物 —— 罗盘、信物、坐骑、甚至一个固定场景都行，
# 所以这里所有措辞都是"主体"，不要写死"人物"。


# 别名里出现这些词时，它们指的是"叙事主体/视角"而不是某个具体主体对应的画面事实，
# 所以只在人物镜头里算命中；场景/特殊镜头按设计"不锁主角"，不能被"你/主角"又把主角塞回去。
_PRONOUN_TERMS = (
    "你", "您", "我", "咱", "自己", "咱们", "我们", "你们", "他", "她", "它",
    "他们", "她们", "主角", "主人公", "男主", "女主", "第一人称", "叙事主体",
)


def _split_aliases(value: Any) -> list[str]:
    """把别名输入框拆成词条：中英文逗号、顿号、分号、斜杠都算分隔符。"""
    text = str(value or "")
    for separator in ("，", "、", "；", ";", "/", "|", "｜"):
        text = text.replace(separator, ",")
    parts = [item.strip() for item in text.split(",")]
    return [item for item in parts if item and len(item) <= 12]


def subject_entries(project: dict[str, Any]) -> list[dict[str, Any]]:
    """这个项目里"起了名字的主体"：[{name, image, aliases}, ...]。

    第一个是第一步那张「主体参考图」（只有在用户给它起了名字时才参与分配），
    后面跟着用户逐个添加的额外主体。顺序就是界面上的顺序 —— 挂图和写提示词
    共用这一个顺序，保证"第几张图是哪位"永远不会对错人。

    aliases 是用户自己填的别名（例如穿越文案用"你/我"称呼主角）。别名允许 1 个字，
    因为是用户显式指定的；而名字本身仍要求 ≥2 字，避免单字在正常文案里误命中。
    """
    entries: list[dict[str, Any]] = []
    primary_name = str(project.get("character_reference_name") or "").strip()
    primary_image = str(project.get("character_reference") or "").strip()
    if project.get("module_type") == "narrative_comic" and primary_image and not primary_name:
        primary_name = "主体参考图"
    if primary_name and primary_image:
        entries.append({
            "name": primary_name,
            "image": primary_image,
            "aliases": _split_aliases(project.get("character_reference_aliases")),
        })
    for item in project.get("extra_subjects") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        image = str(item.get("image") or "").strip()
        if name and image:
            entries.append({"name": name, "image": image, "aliases": _split_aliases(item.get("aliases"))})
    return entries


def narrative_pov_mode(project: dict[str, Any] | None) -> bool:
    """Strict first-person POV applies only to narrative-comic projects."""
    return bool(
        project
        and project.get("module_type") == "narrative_comic"
        and project.get("narrative_pov_mode") is True
    )


def visible_subject_entries(project: dict[str, Any]) -> list[dict[str, Any]]:
    """Subjects that may appear in-frame.

    In narrative POV mode the persistent primary subject is the camera / viewpoint,
    not a visible character. Extra named subjects remain visible and can still be
    matched and bound normally.
    """
    entries = subject_entries(project)
    if not narrative_pov_mode(project):
        return entries
    primary_image = str(project.get("character_reference") or "").strip()
    if primary_image and entries and str(entries[0].get("image") or "") == primary_image:
        return entries[1:]
    return entries


def project_visible_subject_names(project: dict[str, Any] | None) -> list[str]:
    return [entry["name"] for entry in visible_subject_entries(project or {})]


def named_subjects(project: dict[str, Any]) -> list[tuple[str, str]]:
    """[(名字, 图片相对路径), ...]（别名不参与这里的输出，只参与匹配）。"""
    return [(entry["name"], entry["image"]) for entry in subject_entries(project)]


def _subject_match_text(shot: dict[str, Any]) -> str:
    return " ".join((
        str(shot.get("narration") or ""),
        str(shot.get("title") or ""),
        str(shot.get("static_prompt") or ""),
        str(shot.get("video_prompt") or ""),
    ))


def shot_subject_selection(shot: dict[str, Any]) -> list[str] | None:
    """第三步用户手动勾选的"本镜要挂哪几位主体"。

    返回 None = 没手动选过（走自动判定）；返回列表（**可以是空数组**）= 用户说了算：
    空数组表示"这一镜只挂分镜图，不挂任何主体图"。
    """
    value = shot.get("subject_selection")
    if not isinstance(value, list):
        return None
    return [str(item).strip() for item in value if str(item).strip()]


def shot_subject_names(project: dict[str, Any], shot: dict[str, Any],
                       respect_selection: bool = False) -> list[str]:
    """这一镜的文案里点名了哪些主体（直接按名字匹配，顺序=界面上的顺序）。

    优先级：拆分时模型看过整份脚本后的"归因"结果（镜头上的 ``matched_subjects``，
    配 ``project.subject_attribution_key`` 校验是否过期）＞ 逐字匹配。
    归因能认出"文案用 你/我/他/它/主公 指代谁"这种写法；逐字匹配只认名字和用户填的别名。

    只认 2 个字以上的名字（别名不受这个限制），避免"明""云"这种单字被误命中；
    文案用"你/我"称呼主角时，靠用户给该主体填的别名命中 —— 但场景/特殊镜头里
    这类代词不算数（那类镜头本来就不该把主角画进去）。
    一个都没点名就返回空列表，调用方据此回落到原来的单主体逻辑。

    ``respect_selection=True``（第三步视频挂图用）时，用户手动勾选优先于上面两条；
    ``False``（第二步四宫格生图用）时忽略手动选择 —— 手选只作用于视频，不动出图。
    """
    entries = visible_subject_entries(project)
    order = [entry["name"] for entry in entries]
    if respect_selection:
        # 第三步用户手动勾选的"本镜要挂哪几位主体"（可为空数组=只挂分镜图）。
        selection = shot_subject_selection(shot)
        if selection is not None:
            wanted = {str(item) for item in selection}
            return [name for name in order if name in wanted]
        if project.get("module_type") == "narrative_comic" and subject_reference_mode(shot) == "auto":
            visible = visual_subject_selection(project, shot)
            if visible is not None:
                wanted = set(visible)
                return [name for name in order if name in wanted]
    if order and str(project.get("subject_attribution_key") or "") == subject_signature(project):
        attributed = shot.get("matched_subjects")
        if isinstance(attributed, list):
            wanted = {str(item) for item in attributed}
            return [name for name in order if name in wanted]
    text = _subject_match_text(shot)
    if not text:
        return []
    pronoun_blind = shot_type_of(shot) in {"scene", "special"}
    matched_names: list[str] = []
    for entry in entries:
        name = str(entry["name"])
        terms = ([name] if len(name) >= 2 else []) + list(entry["aliases"])
        for term in terms:
            if not term or term not in text:
                continue
            if pronoun_blind and term != name and term in _PRONOUN_TERMS:
                continue
            if name not in matched_names:
                matched_names.append(name)
            break
    return matched_names


def group_subject_refs(project: dict[str, Any], shots: list[dict[str, Any]] | None,
                       limit: int = 3, respect_selection: bool = False) -> list[tuple[str, str]]:
    """这一组（或这一镜）要额外挂的主体图：[(名字, 相对路径), ...]。

    出图和提示词必须共用这一个函数 —— 否则"第几张图是哪位主体"就会对不上，
    模型会把 A 的脸画到 B 身上。
    """
    wanted: list[str] = []
    for shot in shots or []:
        for name in shot_subject_names(project, shot, respect_selection=respect_selection):
            if name not in wanted:
                wanted.append(name)
    if not wanted:
        return []
    picked = [(name, image) for name, image in named_subjects(project) if name in wanted]
    return picked[: max(0, int(limit))]


def video_subject_refs(project: dict[str, Any], shot: dict[str, Any],
                       project_dir: Path | None = None,
                       limit: int = 8) -> list[tuple[str, Path]]:
    """第三步视频要额外挂的主体图：[(名字, 绝对路径), ...]。

    与 jobs._video_references 共用同一个判断；project_dir 给了就顺带校验文件存在，
    保证"提示词里写的 <Picture 2> 是谁"和真正挂上去的图完全一致。

    例外：文案写了"幼年 / 长大后 / 蜕变"这类不同时期或形态的镜头不挂参考图 ——
    参考图是当下的样貌，挂上去会把分镜图里的幼年形态硬掰回去（用户手动设成
    bind 的仍然优先，用户说了算）。
    """
    mode = subject_reference_mode(shot)
    # 用户明确说了"这一镜不绑身份图"（含点过「去人物」的镜头）→ 一张主体图都不挂；
    # 没说过的，才按"不同时期不挂参考图"这条自动规则处理。
    if mode == "none":
        return []
    visual = visual_subject_selection(project, shot, project_dir)
    if (
        mode != "bind"
        and shot_subject_selection(shot) is None
        and visual is None
        and _period_shift_for_project(project, shot)
    ):
        return []
    # 多主体是"旁白漫剧"专属功能：别的模块（数字人/音乐MV/电商/长篇剧情）一律不参与，
    # 免得哪天这些字段意外出现在别的项目里，把别人的挂图顺序带偏。
    if project.get("module_type") != "narrative_comic":
        return []
    resolved: list[tuple[str, Path]] = []
    # respect_selection=True：第三步用户手动勾选的"本镜挂哪几位主体图"优先（可为空 = 只挂分镜图）。
    for name, base_relative in group_subject_refs(project, [shot], limit=limit, respect_selection=True):
        # 这一镜单独换过的图（第三步头像上的「替换」）优先；文件丢了就回落到第一步那张。
        overrides = shot.get("subject_reference_overrides")
        override = str(overrides.get(name) or "").strip() if isinstance(overrides, dict) else ""
        if project_dir is None:
            resolved.append((name, Path(override or base_relative)))
            continue
        candidate: Path | None = None
        if override:
            preferred = Path(project_dir) / override
            if preferred.is_file():
                candidate = preferred
        if candidate is None:
            fallback = Path(project_dir) / base_relative
            if fallback.is_file():
                candidate = fallback
        if candidate is None:
            continue
        resolved.append((name, candidate))
    return resolved


def storyboard_reference_order(project: dict[str, Any]) -> tuple[str, str]:
    """挂给生图 API 的基础参考图顺序（风格图优先）。提示词里的编号必须照这个算。"""
    return (
        ("style_reference", "character_reference")
        if project.get("style_reference") else
        ("character_reference", "style_reference")
    )


def storyboard_subject_budget(base_count: int, image_limit: int) -> int:
    """这一组四宫格最多还能挂几张主体图。

    生图模型对参考图数量有限制（千问 2.0 只有 3 张，GPT 系列能到 10 张），
    所以按模型上限算预算；再对总量封顶 5 张，避免主体图把画风/身份参考挤淡。
    """
    total_cap = min(int(image_limit), 5)
    return max(0, min(4, total_cap - int(base_count)))


# 文案里明确写了"主体处在另一个时期/形态"的标记。命中后这一镜不再把参考图当成
# 不可改变的形态权威（例如蛋 → 幼年 → 成年），视频阶段也不再把参考图当身份锚。
#
# 分成两类是因为它们的语法位置不一样：
#   * 阶段词（幼年/青年/老年…）多是定语，必须紧贴承指主体的词才算（"幼年的我"），
#     否则"幼年商人从我身边走过"会被误判成主角变小了；
#   * 变化词（破壳/蜕变/长大后…）是主体的动作或时间跳跃，同一镜里出现承指主体的词即可。
_PERIOD_STAGE_MARKERS = (
    "幼年", "幼崽", "幼体", "童年", "小时候", "少年", "青年", "中年", "老年", "暮年",
    "成年体", "成熟体", "婴儿", "孩童", "青春", "垂老", "初生", "新生", "成年",
)
_PERIOD_ACTION_MARKERS = (
    "破壳", "孵化", "蜕变", "进化", "退化", "长大", "变成大人", "长大成人", "成年后",
    "多年后", "十年后", "数年后", "几年后", "半年后", "次年", "翌年",
)
PERIOD_SHIFT_MARKERS = _PERIOD_STAGE_MARKERS + _PERIOD_ACTION_MARKERS


_FIRST_PERSON_MARKERS = ("我", "咱", "自己", "第一人称", "叙事主体")


def project_subject_names(project: dict[str, Any] | None) -> list[str]:
    """项目里所有起了名字的主体名（多主体分配与"时期判定"共用）。"""
    return [name for name, _image in named_subjects(project or {})]


def attribution_says_no_subject(project: dict[str, Any], shot: dict[str, Any]) -> bool:
    """拆分时模型对**这一镜**的归因结果是"一位已命名主体都不出现"。

    2026-10-01 用户报的："明显不是主角、在讲别人的剧情，却写着绑定了孙权"。
    归因（matched_subjects）是模型看着整份脚本逐镜判的；它说这一镜不涉及任何
    已命名主体时，第三步就不该再把主叙事主体的身份图挂上去。
    只有归因有效（指纹对得上）时才认这条；没有归因的老项目行为不变。
    """
    order = project_subject_names(project)
    if not order:
        return False
    if str(project.get("subject_attribution_key") or "") != subject_signature(project):
        return False
    attributed = shot.get("matched_subjects")
    if not isinstance(attributed, list):
        return False
    wanted = {str(item) for item in attributed}
    return not any(name in wanted for name in order)


def subject_signature(project: dict[str, Any] | None) -> str:
    """主体名单的指纹（名字 + 别名）。

    2026-10-01："这一镜涉及哪几位主体"是拆分时让模型看过整份脚本后判定的，存在镜头上的
    `matched_subjects` 里。用户后来改了名字/别名/加了主体 → 这份判定就过期了，必须忽略它
    回落到逐字匹配，否则会拿旧名单去挂新图。
    """
    entries = subject_entries(project or {})
    legacy = "|".join(
        f'{entry["name"]}~{",".join(entry["aliases"])}' for entry in entries
    )
    # 关闭 POV 时必须保持 2026-10-01 起的旧指纹逐字不变，否则已有项目的
    # subject_attribution_key 会全部失效，并临时回落到逐字主体匹配。
    return f"pov=1|{legacy}" if narrative_pov_mode(project) else legacy


def shot_period_shift(shot: dict[str, Any], subject_names: list[str] | None = None,
                      include_generic_anchors: bool = True,
                      require_anchor_nearby: bool = False) -> bool:
    """这一镜的文案是否明确要求主体处在"另一个时期/形态"。

    命中后：第二步允许这一格按文案写体型/年龄/当时衣装（参考图只锁识别特征），
    第三步自动不绑参考图（否则会把成年样貌硬套回幼年镜头）。

    判定要求"时间词"和"承指主角的词"**贴在一起**（前后 5 个字内）才算 ——
    "幼年的我""我长大后"算；"幼年商人从我身边走过"不算，因为变的是路人不是主体。
    """
    text = " ".join((
        str(shot.get("narration") or ""),
        str(shot.get("title") or ""),
    ))
    if not text:
        return False
    anchors = (
        list(_PROTAGONIST_MARKERS) + list(_FIRST_PERSON_MARKERS)
        if include_generic_anchors else []
    )
    anchors += [name for name in (subject_names or []) if name]
    if require_anchor_nearby:
        window = 3
        for marker in PERIOD_SHIFT_MARKERS:
            start = text.find(marker)
            while start >= 0:
                around = text[max(0, start - window): start + len(marker) + window]
                if any(anchor in around for anchor in anchors):
                    return True
                start = text.find(marker, start + 1)
        return False
    if any(marker in text for marker in _PERIOD_ACTION_MARKERS) and any(
        anchor in text for anchor in anchors
    ):
        return True
    window = 3
    for marker in _PERIOD_STAGE_MARKERS:
        start = text.find(marker)
        while start >= 0:
            around = text[max(0, start - window): start + len(marker) + window]
            if any(anchor in around for anchor in anchors):
                return True
            start = text.find(marker, start + 1)
    return False


def _period_shift_for_project(project: dict[str, Any], shot: dict[str, Any]) -> bool:
    """POV 的“我/主角”变化属于镜头视点，不应误删额外可见主体参考图。"""
    if narrative_pov_mode(project):
        return shot_period_shift(
            shot,
            project_visible_subject_names(project),
            include_generic_anchors=False,
            require_anchor_nearby=True,
        )
    return shot_period_shift(shot, project_subject_names(project))


def should_bind_subject_reference(project: dict[str, Any], shot: dict[str, Any]) -> bool:
    """Resolve the per-shot auto/manual identity policy."""
    pov = narrative_pov_mode(project)
    if pov:
        identity_available = bool(visible_subject_entries(project))
    else:
        identity_available = bool(shot.get("subject_reference") or project.get("character_reference"))
        if project.get("module_type") == "narrative_comic":
            identity_available = identity_available or bool(named_subjects(project))
    if not identity_available:
        return False
    mode = subject_reference_mode(shot)
    if mode == "none":
        return False
    if project.get("module_type") == "narrative_comic":
        picked = shot_subject_selection(shot)
        if picked is not None:
            return bool(set(picked) & set(project_visible_subject_names(project)))
    if mode == "bind":
        return True
    # A legacy per-shot upload is an explicit user choice even before the mode
    # field existed. New uploads also set mode=bind at the API boundary.
    if shot.get("subject_reference") and not pov:
        return True
    if project.get("module_type") == "narrative_comic":
        visible = visual_subject_selection(project, shot)
        if visible is not None:
            return bool(visible)
        # 场景/特殊镜头按定义不锁定主角身份，除非手动设为 bind。
        if shot_type_of(shot) in {"scene", "special"}:
            return False
        # 2026-10-01：文案明确写了"幼年/成年/蜕变"这类不同时期或形态的镜头，
        # 参考图只锁识别特征、不锁体型与服装，所以视频阶段也不再把参考图当身份锚
        #（否则成年样貌会被硬套回幼年镜头）。用户手动设成 bind 的仍然优先。
        if _period_shift_for_project(project, shot):
            return False
        # 拆分时模型已经判定"这一镜不涉及任何已命名主体"（旁白在讲别人/讲环境）→
        # 不要再把主叙事主体的身份图挂上去（用户报的"讲别人的剧情却绑定了孙权"）。
        if attribution_says_no_subject(project, shot):
            return False
        return not narrative_environment_only(shot)
    if project.get("module_type") == "music_mv":
        # 音乐MV：自动按镜头类型判定——纯场景/细节镜头不绑主体(避免把脸塞进空镜)，人物镜头才绑定。
        # 玩家仍可在"视频主体一致性"里手动改成 绑定/不绑定。
        if shot_type_of(shot) in {"scene", "special"}:
            return False
        return not narrative_environment_only(shot)
    return True


def subject_reference_reason(project: dict[str, Any], shot: dict[str, Any]) -> str:
    mode = subject_reference_mode(shot)
    if narrative_pov_mode(project) and mode == "auto" and not visible_subject_entries(project):
        return "POV模式：主叙事主体是镜头视点，不绑定其身份图"
    if mode == "none":
        return "手动设为不绑定人物身份图"
    if mode == "bind":
        return "手动强制绑定人物身份图" if should_bind_subject_reference(project, shot) else "没有可用的人物身份图"
    if project.get("module_type") == "narrative_comic":
        if shot_subject_selection(shot) is not None:
            return "按本镜手动选择绑定主体图" if should_bind_subject_reference(project, shot) else "本镜手动选择为空，不绑定主体图"
        visual = visual_subject_result(project, shot)
        if visual is not None:
            if visual.get("state") != "ready":
                return str(visual.get("message") or "图像识别尚未完成，暂不自动绑定")
            names = visual_subject_selection(project, shot) or []
            return ("按分镜图识别：" + "、".join(names) + ("；"+visual["message"] if visual.get("message") else "")) if names else "分镜图中未识别到已上传主体，本镜不绑定主体图"
    if project.get("module_type") == "narrative_comic" and _period_shift_for_project(project, shot):
        return "本镜文案是不同时期/形态，按分镜图呈现，不锁参考图"
    if project.get("module_type") == "narrative_comic" and attribution_says_no_subject(project, shot):
        return "本镜讲的是别人/环境，自动判定不涉及已命名主体，不绑定主角图"
    if project.get("module_type") == "music_mv" and shot_type_of(shot) in {"scene", "special"}:
        return "自动判定为纯环境、空镜或细节镜头，不绑定人物身份图"
    if narrative_environment_only(shot):
        return "自动判定为纯环境、空镜或无人镜头"
    return "自动判定为可辨认主角镜头" if should_bind_subject_reference(project, shot) else "没有可用的人物身份图"


def video_environment_only(project: dict[str, Any], shot: dict[str, Any], root: Path | None = None) -> bool:
    """Visual identity evidence affects video prompts, never storyboard generation."""
    if project.get("module_type") == "narrative_comic" and not shot.get("person_removed"):
        if visual_subject_selection(project, shot, root):
            return False
        result = visual_subject_result(project, shot, root)
        if result is not None and result.get("state") == "ready" and result.get("scene_only") is not None:
            return bool(result["scene_only"])
    return narrative_environment_only(shot)
