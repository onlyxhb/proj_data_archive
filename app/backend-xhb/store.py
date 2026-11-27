from __future__ import annotations
from .h3_pipeline import normalize_h3, project_h3

import json
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import LAST_PROJECT_PATH, PROJECTS_DIR, atomic_json_write
from .text import repair_mojibake
from .shot_identity import assign_shot_types


PROJECT_VERSION = 2
PROJECT_FILE = "project.json"

# 「旧快照保护」保护的字段：提示词是用户最怕被抹掉的东西（抹掉后还会被当成
# "用户手动编辑过"，后续自动重写也会跳过它）；后面三个是纯用户开关，长任务不会有意改。
_PROMPT_FIELDS = (
    "video_prompt", "optimized_prompt", "optimized_prompt_source",
    "video_prompt_h3", "video_prompt_h3_source",
)
_PROTECTED_TOGGLES = ("builtin_template_off", "seed_locked", "subject_reference_mode")


def _refill_group_images(project: dict[str, Any], directory: Path) -> bool:
    """组已经标成"已生成"，但组里还有镜头没有分镜图 —— 用现成的四宫格补切出来。

    背景（2026-09-28 用户卡在第二步）：四宫格生成是"先写图、再到 checkpoint、
    最后才切图并写回 JSON"。中途被取消时四宫格文件已经落盘，但切图那一步没跑；
    之后 :func:`_reconcile_media` 只按"文件在不在"把组恢复成 complete，
    这几个镜头就永远没有 ``image`` —— 前端「确认分镜，进入漫剧制作」要求
    "每个镜头都有图"，于是按钮永远是灰的，用户再也进不了第三步。

    四宫格就在磁盘上，补切一次即可，不用重新生图（也不花额度）。切不动就原样返回，
    让用户自己点「重新生成本组」，绝不把这里变成硬失败。
    """
    shots = project.get("shots") or []
    by_index = {
        int(item["index"]): item
        for item in shots
        if isinstance(item, dict) and item.get("index") is not None
    }
    changed = False
    for group in project.get("storyboard_groups") or []:
        if not isinstance(group, dict) or str(group.get("status") or "") != "complete":
            continue
        try:
            index = int(group["index"])
            indices = [int(value) for value in group.get("shot_indices") or []]
        except (KeyError, TypeError, ValueError):
            continue
        if not indices or len(indices) > 4:
            continue
        missing = [value for value in indices if value in by_index and
                   (not by_index[value].get("image") or
                    not (directory / str(by_index[value]["image"])).is_file())]
        if not missing:
            continue
        sheet = directory / str(group.get("sheet") or f"storyboards/group_{index:03d}.jpg")
        if directory.resolve() not in sheet.resolve().parents:
            continue
        if not sheet.is_file():
            continue
        try:
            # 延迟导入：store 是数据层，ai_service 会反过来依赖它，模块级导入会成环。
            from .ai_service import ai_service
            # A sheet may contain newer replacements than the old JPEG cells.
            # Split into temporary files; never overwrite a healthy neighbour.
            with tempfile.TemporaryDirectory(prefix="szy-refill-") as temporary:
                outputs = [Path(temporary) / f"{value}.jpg" for value in indices]
                ai_service.split_sheet(sheet, outputs)
                for value, output in zip(indices, outputs):
                    if value not in missing or not output.is_file():
                        continue
                    target = directory / "shots" / f"shot_{value:03d}" / "storyboard.jpg"
                    if directory.resolve() not in target.resolve().parents:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    staged = target.with_suffix(".recover.jpg")
                    shutil.copy2(output, staged)
                    staged.replace(target)
                    by_index[value]["image"] = target.relative_to(directory).as_posix()
                    changed = True
        except Exception:  # noqa: BLE001 - 补切失败保持原状，用户可以重新生成本组
            continue
    return changed


def _preserve_newer_prompts(incoming: dict[str, Any], disk: dict[str, Any]) -> int:
    """旧快照保护：只在"调用方手里的数据比磁盘旧"时，用磁盘上的提示词补回去。

    背景：长任务（视频 / 分镜 / 提示词）都是**任务开始时读一次项目**，之后每完成一步就把
    手里那份快照**整份写回**；同时前端自动保存、别的任务也在整份写。多个写手同时活着时
    "谁最后写谁赢"，旧快照就会把别人刚写好的提示词抹成空 —— 用户看到的是提示词
    "一会儿有一会儿没 / 切模块回来又变"（2026-09-27 连续替换三个分镜只活下来最后一个就是它）。

    判断方式：调用方带来的 revision 比磁盘上的旧 ⇒ 它是过期快照。此时规则**尽量窄**，只做两件事：
      * 该镜头的 `image_revision` 比磁盘旧 ⇒ 这份快照是"换分镜之前"的，那几段提示词已经作废
        → 提示词整段取磁盘的（既不让旧文本覆盖新的，也不让旧文本写回被清空的位置）；
      * 否则只保护"别把磁盘上非空的提示词抹成空"，其它情况一律不动 ——
        免得把过期快照里**合法的新内容**（比如刚重生的提示词、刚优化好的英文）压掉。
      * 用户开关（见 _PROTECTED_TOGGLES）在过期快照里一律取磁盘值。
    正常保存（前端 patch、换分镜、换图）都是"先读最新再写"，revision 不旧，完全不受影响。
    """
    kept = 0
    for key in ("shots", "ecom_segments"):
        disk_by_index = {
            int(item["index"]): item
            for item in disk.get(key) or []
            if isinstance(item, dict) and item.get("index") is not None
        }
        for item in incoming.get(key) or []:
            if not isinstance(item, dict) or item.get("index") is None:
                continue
            older = disk_by_index.get(int(item["index"]))
            if not older:
                continue
            # 快照是不是"换分镜之前"的：是的话它的提示词整段作废。
            stale_shot = int(item.get("image_revision") or 0) < int(older.get("image_revision") or 0)
            for field in _PROMPT_FIELDS:
                disk_value = older.get(field)
                if stale_shot:
                    if item.get(field) != disk_value:
                        item[field] = disk_value
                        kept += 1
                elif str(disk_value or "") and not str(item.get(field) or ""):
                    item[field] = older.get(field)
                    kept += 1
            if stale_shot or (str(older.get("video_prompt") or "") and not str(item.get("video_prompt") or "")):
                item["video_prompt_user_edited"] = older.get("video_prompt_user_edited", False)
            for field in _PROTECTED_TOGGLES:
                if field in older and item.get(field) != older.get(field):
                    item[field] = older.get(field)
    return kept


# Camera framing options for the e-commerce module (画面范围).
ECOM_FRAMING_OPTIONS = (
    "product_closeup",   # 产品特写
    "chest_up",          # 胸部以上
    "waist_up",          # 腰部以上（半身）
    "three_quarter",     # 大腿以上（3/4身）
    "knee_up",           # 膝盖以上
    "full_body",         # 全身
)

# 电商出图风格。空值 = 跟随上传的风格图；其余为固定风格，选定后忽略风格图。
ECOM_STYLE_OPTIONS = ("", "polished", "realistic")

# 早期版本导入项目时会在名字后面追加"（导入）"。客户嫌长，现在不再追加；
# 这里把历史项目名字里的后缀清掉（可能叠了多次），改名只在下次保存时落盘。
IMPORT_NAME_SUFFIX = "（导入）"


def strip_import_suffix(value: Any) -> str:
    cleaned = str(value or "").strip()
    while cleaned.endswith(IMPORT_NAME_SUFFIX):
        cleaned = cleaned[: -len(IMPORT_NAME_SUFFIX)].strip()
    return cleaned


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def safe_name(value: str, fallback: str = "未命名项目") -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", str(value or "")).strip()
    return (cleaned[:80] or fallback).strip()


def new_project(name: str = "未命名项目", module_type: str = "interactive_avatar") -> dict[str, Any]:
    module_type = module_type if module_type in {
        "interactive_avatar", "narrative_comic", "seamless_relay", "basic_video", "basic_image",
        "ecommerce", "music_mv", "same_style",
    } else "interactive_avatar"
    project_id = uuid.uuid4().hex[:12]
    timestamp = now_iso()
    return {
        "version": PROJECT_VERSION,
        "id": project_id,
        "name": safe_name(name),
        "module_type": module_type,
        "created_at": timestamp,
        "updated_at": timestamp,
        "revision": 0,
        "status": "draft",
        "step": 1,
        "recovered": False,
        # 每个项目独立保存：一键全自动拼完成片后要不要顺带把字幕识别并烧录好。
        # 默认开着（与旧版本界面上默认勾选一致），不想要的项目自己关掉即可。
        "auto_subtitle": True,
        "script": "",
        "audio": None,
        "audio_duration": 0.0,
        "style_mode": "live_action",
        "style_description": (
            "连续接龙视觉世界，保持同一材质、色板、光向、构图尺度与物体状态"
            if module_type == "seamless_relay" else
            "电影级叙事漫剧，史诗自然光，微观与宏观尺度交替，具有明确时代与环境氛围"
            if module_type == "narrative_comic" else
            ""
        ),
        "subject_description": "",
        "style_reference_summary": "",
        "character_reference": None,
        "style_reference": None,
        "relay_skill": "none",
        "relay_reference_images": [],
        "relay_reference_audios": [],
        "relay_copy": "",
        "relay_script": "",
        "relay_story_description": "",
        "basic_video_mode": "text_to_video",
        "basic_video_slot_index": 1,
        "basic_video_slots": default_basic_video_slots() if module_type == "basic_video" else {},
        "basic_prompt": "",
        "basic_optimized_prompt": "",
        "basic_optimized_source": "",
        "basic_duration": 5.0,
        "basic_reference_images": [],
        "basic_reference_audios": [],
        "basic_video_result": None,
        "basic_image_prompt": "",
        "basic_image_references": [],
        "basic_image_result": None,
        "basic_image_slots": default_basic_image_slots() if module_type == "basic_image" else {},
        "global_prompt": "",
        "shots": [],
        "storyboard_groups": [],
        "product_reference": None,
        "ecom_grid": [],
        "ecom_grid_sheet": None,
        "ecom_selected_index": None,
        "ecom_selected_image": None,
        "ecom_framing": "waist_up",
        "ecom_style": "",
        "ecom_segments": [],
        "ecom_video": None,
        "ecom_final_revision": 0,
        "same_style": {},
        "generation": {
            "aspect": "16:9" if module_type in {"seamless_relay", "basic_video", "basic_image"} else "9:16",
            "resolution": "720p",
            "h3": normalize_h3(None),
            "steps": 8,
            "lora_strength": 1.0,
            "video_quality": "balanced",
            "style_lora": {"id": "cinematic_v04", "enabled": False, "strength": 0.2},
            "auto_concat": True,
            "state": "idle",
            "message": "尚未开始",
            "completed": 0,
            "total": 0,
            "active_shot": None,
        },
        "final_video": None,
    }


def default_basic_image_slots() -> dict[str, dict[str, Any]]:
    """Nine independent basic-image generation slots (1-9) with their own state."""
    return {
        str(slot): {
            "index": slot,
            "prompt": "",
            "aspect": "16:9",
            "count": 1,
            "references": [],
            "results": [],
            "error": "",
            "generating": False,
            "dirty": False,
        }
        for slot in range(1, 10)
    }


def ensure_basic_image_slots(project: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a filled 9-slot dict for a basic-image project, migrating legacy data."""
    module_type = project.get("module_type")
    raw = project.get("basic_image_slots")
    if module_type != "basic_image":
        if not isinstance(raw, dict):
            project["basic_image_slots"] = {}
        return project.get("basic_image_slots") or {}
    if not isinstance(raw, dict) or not raw:
        slots = default_basic_image_slots()
        project["basic_image_slots"] = slots
    else:
        slots = raw
    for slot in range(1, 10):
        key = str(slot)
        entry = slots.get(key)
        if not isinstance(entry, dict):
            slots[key] = {
                "index": slot, "prompt": "", "aspect": "16:9", "count": 1,
                "references": [], "results": [], "error": "", "generating": False,
            }
        else:
            entry.setdefault("index", slot)
            entry.setdefault("prompt", "")
            entry.setdefault("aspect", "16:9")
            entry.setdefault("count", 1)
            entry.setdefault("references", [])
            entry.setdefault("results", [])
            entry.setdefault("error", "")
            entry.setdefault("generating", False)
            entry.setdefault("dirty", False)
    # Migrate a pre-slots single-shot project into slot 1 when slot 1 is still
    # empty. Idempotent: once slot 1 holds the user's data it will never be
    # overwritten again, and a brand-new project has no legacy fields to move.
    slot1 = slots["1"]
    legacy_prompt = str(project.get("basic_image_prompt") or "")
    legacy_refs = [dict(item) for item in (project.get("basic_image_references") or []) if isinstance(item, dict)]
    legacy_result = project.get("basic_image_result")
    if (legacy_prompt or legacy_refs or legacy_result) and not (slot1.get("prompt") or slot1.get("references") or slot1.get("results")):
        if legacy_prompt:
            slot1["prompt"] = legacy_prompt
        if legacy_refs:
            slot1["references"] = legacy_refs
        if legacy_result:
            slot1["results"] = [{"path": legacy_result}]
    project["basic_image_slots"] = slots
    return slots


BASIC_VIDEO_MODES = ("text_to_video", "first_frame", "last_frame", "first_last", "multi_reference")


def _basic_video_slot(slot: int) -> dict[str, Any]:
    return {
        "index": slot,
        "prompt": "",
        "optimized_prompt": "",
        "optimized_source": "",
        "duration": 5.0,
        "references": [],
        "audios": [],
        "videos": [],
        "result": None,
        "error": "",
        "generating": False,
        "dirty": False,
    }


def default_basic_video_slots() -> dict[str, dict[str, dict[str, Any]]]:
    """Basic-video slots: every mode owns three independent slots (1-3)."""
    return {
        mode: {str(slot): _basic_video_slot(slot) for slot in range(1, 4)}
        for mode in BASIC_VIDEO_MODES
    }


def ensure_basic_video_slots(project: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Return a filled per-mode 3-slot dict, migrating legacy single-slot data."""
    module_type = project.get("module_type")
    raw = project.get("basic_video_slots")
    if module_type != "basic_video":
        if not isinstance(raw, dict):
            project["basic_video_slots"] = {}
        return project.get("basic_video_slots") or {}
    if not isinstance(raw, dict) or not raw:
        slots = default_basic_video_slots()
        project["basic_video_slots"] = slots
    else:
        slots = raw
    for mode in BASIC_VIDEO_MODES:
        mode_slots = slots.get(mode)
        if not isinstance(mode_slots, dict) or not mode_slots:
            mode_slots = {str(s): _basic_video_slot(s) for s in range(1, 4)}
            slots[mode] = mode_slots
        for s in range(1, 4):
            key = str(s)
            entry = mode_slots.get(key)
            if not isinstance(entry, dict):
                mode_slots[key] = _basic_video_slot(s)
            else:
                entry.setdefault("index", s)
                entry.setdefault("prompt", "")
                entry.setdefault("optimized_prompt", "")
                entry.setdefault("optimized_source", "")
                entry.setdefault("duration", 5.0)
                entry.setdefault("references", [])
                entry.setdefault("audios", [])
                entry.setdefault("videos", [])
                entry.setdefault("result", None)
                entry.setdefault("error", "")
                entry.setdefault("generating", False)
                entry.setdefault("dirty", False)
                entry["duration"] = max(4, min(15, round(float(entry.get("duration") or 5))))
    # Migrate a pre-slot project into the first slot of its current mode when
    # that slot is still empty. Idempotent and never clobbers existing data.
    active_mode = str(project.get("basic_video_mode") or "text_to_video")
    if active_mode not in slots:
        active_mode = "text_to_video"
    slot1 = slots[active_mode]["1"]
    legacy_prompt = str(project.get("basic_prompt") or "")
    legacy_opt = str(project.get("basic_optimized_prompt") or "")
    legacy_src = str(project.get("basic_optimized_source") or "")
    legacy_dur = float(project.get("basic_duration") or 5.0)
    legacy_imgs = [dict(item) for item in (project.get("basic_reference_images") or []) if isinstance(item, dict)]
    legacy_audios = [dict(item) for item in (project.get("basic_reference_audios") or []) if isinstance(item, dict)]
    legacy_result = project.get("basic_video_result")
    has_legacy = (legacy_prompt or legacy_opt or legacy_imgs or legacy_audios or legacy_result)
    slot1_empty = not (slot1.get("prompt") or slot1.get("optimized_prompt") or slot1.get("references") or slot1.get("audios") or slot1.get("result"))
    if has_legacy and slot1_empty:
        if legacy_prompt:
            slot1["prompt"] = legacy_prompt
        if legacy_opt:
            slot1["optimized_prompt"] = legacy_opt
        if legacy_src:
            slot1["optimized_source"] = legacy_src
        if legacy_dur:
            slot1["duration"] = legacy_dur
        if legacy_imgs:
            slot1["references"] = legacy_imgs
        if legacy_audios:
            slot1["audios"] = legacy_audios
        if legacy_result:
            slot1["result"] = legacy_result
    project["basic_video_slots"] = slots
    return slots


def _normalize(project: dict[str, Any], recover_running: bool = False) -> dict[str, Any]:
    result = new_project(
        project.get("name") or "未命名项目",
        project.get("module_type") or "interactive_avatar",
    )
    result.update(deepcopy(project))
    result["name"] = safe_name(strip_import_suffix(result.get("name")))
    result["version"] = PROJECT_VERSION
    result.setdefault("shots", [])
    result.setdefault("storyboard_groups", [])
    result.setdefault("relay_reference_images", [])
    result.setdefault("relay_reference_audios", [])
    # 旁白漫剧的"多主体"（2026-10-01 用户需求）：
    # 除了主叙事主体（character_reference，第一张「主体参考图」），用户还可以再添加任意
    # 多个主体，每个都能命名 —— 名字会出现在文案里，第二步出图、第三步出视频就按名字
    # 把对应主体图喂给模型。主体不限于人物：物品（罗盘/信物）、坐骑、甚至一个固定场景
    # 都行，所以这里的字段和文案一律叫"主体"，不要写死"人物"。
    result.setdefault("extra_subjects", [])
    result["character_reference_name"] = str(result.get("character_reference_name") or "").strip()[:40]
    # 别名：用户填的"其它叫法"（穿越文案常把主角写成"你/我"，这里填上就能命中）。
    result["character_reference_aliases"] = str(result.get("character_reference_aliases") or "").strip()[:120]
    cleaned_subjects: list[dict[str, Any]] = []
    for item in result.get("extra_subjects") or []:
        if not isinstance(item, dict) or not item.get("image"):
            continue
        raw_id = re.sub(r"[^0-9a-zA-Z_-]+", "", str(item.get("id") or ""))[:32]
        cleaned_subjects.append({
            "id": raw_id or uuid.uuid4().hex[:8],
            "name": str(item.get("name") or "").strip()[:40],
            "aliases": str(item.get("aliases") or "").strip()[:120],
            "image": str(item["image"]),
        })
    result["extra_subjects"] = cleaned_subjects
    result.setdefault("relay_skill", "none")
    result.setdefault("relay_copy", "")
    result.setdefault("relay_script", "")
    result.setdefault("relay_story_description", "")
    if result.get("module_type") == "narrative_comic" and result.get("narrative_pov_mode") is True:
        result["narrative_pov_mode"] = True
    else:
        result.pop("narrative_pov_mode", None)
    result.setdefault("basic_video_mode", "text_to_video")
    result.setdefault("basic_video_slot_index", 1)
    result.setdefault("basic_video_slots", {})
    result.setdefault("basic_prompt", "")
    result.setdefault("basic_optimized_prompt", "")
    result.setdefault("basic_optimized_source", "")
    result.setdefault("basic_duration", 5.0)
    result.setdefault("basic_reference_images", [])
    result.setdefault("basic_reference_audios", [])
    result.setdefault("basic_video_result", None)
    result.setdefault("basic_image_prompt", "")
    result.setdefault("basic_image_references", [])
    result.setdefault("basic_image_result", None)
    result.setdefault("basic_image_slots", {})
    ensure_basic_image_slots(result)
    ensure_basic_video_slots(result)
    result.setdefault("product_reference", None)
    result.setdefault("ecom_grid", [])
    result.setdefault("ecom_grid_sheet", None)
    result.setdefault("ecom_selected_index", None)
    result.setdefault("ecom_selected_image", None)
    result.setdefault("ecom_framing", "waist_up")
    result.setdefault("ecom_style", "")
    result.setdefault("ecom_segments", [])
    result.setdefault("ecom_video", None)
    result.setdefault("ecom_final_revision", 0)
    for segment in result["ecom_segments"]:
        if not isinstance(segment, dict):
            continue
        segment.setdefault("builtin_template_off", False)
        segment.setdefault("seed_locked", True)
        for field in ("narration", "video_prompt", "optimized_prompt", "error"):
            if isinstance(segment.get(field), str):
                segment[field] = repair_mojibake(segment[field])
        if recover_running and segment.get("status") in {"running", "queued"}:
            segment["status"] = "pending"
            segment["error"] = "上次运行中断，等待续跑"
            result["recovered"] = True
    result.setdefault("same_style", {})
    if recover_running and result["same_style"].get("status") in {"running", "queued", "optimizing"}:
        result["same_style"]["status"] = "interrupted"
        result["same_style"]["error"] = "上次任务中断，可重新生成"
        result["recovered"] = True
    result.setdefault("generation", {})
    result.setdefault("final_video_stale", False)
    generation = new_project()["generation"]
    generation["h3"] = project_h3(result.get("generation") or {})
    generation.update(result.get("generation") or {})
    if recover_running and generation.get("state") == "running":
        generation["state"] = "interrupted"
        generation["message"] = "检测到上次任务中断，可从未完成镜头继续"
        result["recovered"] = True
    result["generation"] = generation
    if result.get("module_type") == "narrative_comic" and isinstance(result.get("shots"), list):
        assign_shot_types(result["shots"])
    # 四宫格分组：任务被取消 / 软件被杀掉时，线程不见了但 JSON 里还写着 running，
    # 前端的「生成全部四宫格」「重新生成本组」「导入本地四宫格」会一直灰着点不动
    # （2026-09-28 用户报的 bug：重生四宫格后在生成队列里取消，按钮全灭）。
    # 注意"重生"的组本来就有 sheet，所以不能只按"缺 sheet"来判断，得直接看状态本身。
    for group in result["storyboard_groups"]:
        if not isinstance(group, dict) or not recover_running:
            continue
        if group.get("status") == "running":
            group["status"] = "complete" if group.get("sheet") else "pending"
            group["error"] = ""
            result["recovered"] = True
    for shot in result["shots"]:
        shot.setdefault("video_stale", False)
        shot.setdefault("builtin_template_off", False)
        shot.setdefault("seed_locked", True)
        # 旁白漫剧第二步「去人物」：这一镜的分镜图已经是纯场景（提示词按纯环境写、不绑主角）。
        shot.setdefault("person_removed", False)
        mode = str(shot.get("subject_reference_mode") or "auto").strip().lower()
        shot["subject_reference_mode"] = mode if mode in {"auto", "bind", "none"} else "auto"
        # 第三步手动勾选的"本镜挂哪几位主体图"（多主体，仅旁白漫剧用）：
        # 缺失/非法一律丢弃（=走自动判定）；合法值是最多 4 个名字的数组，空数组表示只挂分镜图。
        selection = shot.get("subject_selection")
        if isinstance(selection, list):
            shot["subject_selection"] = [str(item).strip() for item in selection if str(item).strip()][:8 if result.get("module_type") == "narrative_comic" else 4]
        else:
            shot.pop("subject_selection", None)
        # 第三步"这一镜单独换过的主体图"：{主体名: 图片相对路径}（只作用于视频挂图）。
        overrides = shot.get("subject_reference_overrides")
        if isinstance(overrides, dict):
            cleaned_overrides = {
                str(name).strip()[:40]: str(path)
                for name, path in list(overrides.items())[:8 if result.get("module_type") == "narrative_comic" else 4]
                if str(name).strip() and str(path).strip()
            }
            if cleaned_overrides:
                shot["subject_reference_overrides"] = cleaned_overrides
            else:
                shot.pop("subject_reference_overrides", None)
        else:
            shot.pop("subject_reference_overrides", None)
        for field in ("title", "narration", "static_prompt", "video_prompt", "optimized_prompt", "error"):
            if isinstance(shot.get(field), str):
                shot[field] = repair_mojibake(shot[field])
        if recover_running and shot.get("status") in {"running", "queued"}:
            shot["status"] = "pending"
            shot["error"] = "上次运行中断，等待续跑"
            result["recovered"] = True
        # image_running（「重做这一格」/「单独生成这一格」）以前没人复位：任务被取消后
        # 这一格会一直显示"并发生图中"，缩略图上传和「重做这一格」也就永远点不动。
        if recover_running and shot.get("status") == "image_running":
            shot["status"] = "complete" if shot.get("video") else "pending"
            shot["error"] = "上次分镜重做中断，可再点一次"
            result["recovered"] = True
    return result


class ProjectStore:
    def __init__(self, root: Path = PROJECTS_DIR) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        # Alternate stores (tests, imports, maintenance tools) must keep their
        # "last project" marker inside their own root. Writing every store's
        # marker to the production data directory can reintroduce test state
        # after an otherwise clean release.
        self.last_project_path = (
            LAST_PROJECT_PATH
            if self.root.resolve() == PROJECTS_DIR.resolve()
            else self.root / ".last_project.txt"
        )
        self._lock = threading.RLock()
        # A running/queued state only means "crashed" on the first read after
        # this backend process starts. Re-applying recovery on every polling
        # GET used to interrupt healthy jobs while they were still running.
        self._recovery_checked: set[str] = set()

    def project_dir(self, project_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{4,64}", project_id or ""):
            raise ValueError("项目 ID 无效")
        return self.root / project_id

    def create(self, name: str = "未命名项目", module_type: str = "interactive_avatar") -> dict[str, Any]:
        with self._lock:
            project = new_project(name, module_type)
            directory = self.project_dir(project["id"])
            for child in (
                "assets", "storyboards", "shots", "audio", "final",
                "basic_refs", "basic_results", "ecom",
            ):
                (directory / child).mkdir(parents=True, exist_ok=True)
            self.save(project)
            self.set_last(project["id"])
            return project

    def save(self, project: dict[str, Any], bump_revision: bool = True) -> dict[str, Any]:
        with self._lock:
            normalized = _normalize(project)
            directory = self.project_dir(normalized["id"])
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / PROJECT_FILE
            disk: dict[str, Any] = {}
            if path.exists():
                try:
                    disk = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    disk = {}
            disk_revision = int(disk.get("revision", 0) or 0)
            if disk_revision and int(normalized.get("revision", 0) or 0) < disk_revision:
                # 过期快照回写：不许把别人刚写好的提示词抹掉（见 _preserve_newer_prompts）。
                _preserve_newer_prompts(normalized, disk)
                # Background workers must not restore an older project's H3 setup.
                # Update the caller too: it keeps saving the same snapshot after this.
                if isinstance(disk.get("generation", {}).get("h3"), dict):
                    current_h3 = deepcopy(disk["generation"]["h3"])
                    normalized["generation"]["h3"] = current_h3
                    project.setdefault("generation", {})["h3"] = deepcopy(current_h3)
            normalized["updated_at"] = now_iso()
            if bump_revision:
                # max(自己, 磁盘) + 1：旧快照回写时 revision 只能往前走，不能倒退
                # （倒退会让后面的过期判断失灵）。
                normalized["revision"] = max(int(normalized.get("revision", 0)), disk_revision) + 1
            atomic_json_write(path, normalized)
            self._recovery_checked.add(normalized["id"])
            self.set_last(normalized["id"])
            # Do not replace nested objects in the caller. Background jobs keep
            # references to a shot/group while saving intermediate progress; a
            # clear()+deepcopy() here made those references stale, so generated
            # files existed on disk while their paths were never persisted.
            project["revision"] = normalized["revision"]
            project["updated_at"] = normalized["updated_at"]
            return deepcopy(normalized)

    def update(self, project_id: str, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Atomically load-mutate-save one project for concurrent background jobs."""
        with self._lock:
            project = self.load(project_id)
            mutator(project)
            return self.save(project)

    def load(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            path = self.project_dir(project_id) / PROJECT_FILE
            if not path.exists():
                raise FileNotFoundError("项目不存在")
            raw = json.loads(path.read_text(encoding="utf-8"))
            recover_running = project_id not in self._recovery_checked
            normalized = _normalize(raw, recover_running=recover_running)
            self._recovery_checked.add(project_id)
            changed = self._reconcile_media(project_id, normalized)
            if changed or normalized != raw:
                atomic_json_write(path, normalized)
            self.set_last(project_id)
            return normalized

    def _reconcile_media(self, project_id: str, project: dict[str, Any]) -> bool:
        """Recover media paths after a crash or an interrupted metadata save."""
        directory = self.project_dir(project_id)
        changed = False
        for shot in project.get("shots") or []:
            shot_dir = directory / "shots" / f'shot_{int(shot["index"]):03d}'
            storyboard = shot_dir / "storyboard.jpg"
            video = shot_dir / "video.mp4"
            concat_video = shot_dir / "video_for_concat.mp4"
            audio = shot_dir / "audio.wav"
            if storyboard.exists() and not shot.get("image"):
                shot["image"] = storyboard.relative_to(directory).as_posix()
                changed = True
            if video.exists() and not shot.get("video") and not shot.get("video_stale"):
                shot["video"] = video.relative_to(directory).as_posix()
                shot["status"] = "complete"
                changed = True
            if concat_video.exists() and not shot.get("concat_video") and not shot.get("video_stale"):
                shot["concat_video"] = concat_video.relative_to(directory).as_posix()
                changed = True
            if audio.exists() and not shot.get("audio_segment") and not shot.get("video_stale"):
                shot["audio_segment"] = audio.relative_to(directory).as_posix()
                changed = True
        for group in project.get("storyboard_groups") or []:
            sheet = directory / "storyboards" / f'group_{int(group["index"]):03d}.jpg'
            if sheet.exists() and not group.get("sheet"):
                group["sheet"] = sheet.relative_to(directory).as_posix()
                group["status"] = "complete"
                group["error"] = ""
                changed = True
        # 2026-09-28 用户卡在第二步的根因：**组生成到一半被取消**时，四宫格文件已经落盘，
        # 但"把四宫格切成 4 张分镜图"那一步没跑；上面那段恢复又只按"文件在不在"把组标成
        # complete，于是这几个镜头**永远没有 image** —— 前端「确认分镜，进入漫剧制作」
        # 要求"每个镜头都有图"，按钮就永远是灰的，用户再也进不了第三步。
        # 四宫格就在磁盘上，这里直接补切一次（不重新生图、不花额度）。
        if _refill_group_images(project, directory):
            changed = True
        final = directory / "final" / "final_video.mp4"
        if final.exists() and not project.get("final_video") and not project.get("final_video_stale"):
            project["final_video"] = final.relative_to(directory).as_posix()
            changed = True
        basic_video = directory / "basic_results" / "video.mp4"
        if basic_video.exists() and not project.get("basic_video_result"):
            project["basic_video_result"] = basic_video.relative_to(directory).as_posix()
            changed = True
        # Recover per-slot basic-video results from their own output folders so
        # a slot keeps its video even if the pointer was lost or the app restarted.
        for mode, mode_slots in (project.get("basic_video_slots") or {}).items():
            if not isinstance(mode_slots, dict):
                continue
            for key, slot in mode_slots.items():
                if not isinstance(slot, dict):
                    continue
                slot_video = directory / "basic_results" / f"{mode}_{key}" / "video.mp4"
                if slot_video.exists() and not slot.get("result"):
                    slot["result"] = slot_video.relative_to(directory).as_posix()
                    changed = True
        basic_image = directory / "basic_results" / "image.jpg"
        if basic_image.exists() and not project.get("basic_image_result"):
            project["basic_image_result"] = basic_image.relative_to(directory).as_posix()
            changed = True
        if project.get("module_type") == "ecommerce":
            ecom_dir = directory / "ecom"
            sheet = ecom_dir / "grid_sheet.jpg"
            if sheet.exists() and not project.get("ecom_grid_sheet"):
                project["ecom_grid_sheet"] = sheet.relative_to(directory).as_posix()
                changed = True
            for index in range(1, 5):
                cell = ecom_dir / f"grid_{index}.jpg"
                if cell.exists() and not any(
                    item and int(item.get("index") or 0) == index
                    for item in project.get("ecom_grid") or []
                ):
                    project.setdefault("ecom_grid", []).append(
                        {"index": index, "path": cell.relative_to(directory).as_posix()}
                    )
                    changed = True
            for segment in project.get("ecom_segments") or []:
                if not isinstance(segment, dict):
                    continue
                seg_dir = ecom_dir / f"segment_{int(segment['index']):03d}"
                video = seg_dir / "video.mp4"
                concat = seg_dir / "video_for_concat.mp4"
                if video.exists() and not segment.get("video"):
                    segment["video"] = video.relative_to(directory).as_posix()
                    segment["status"] = "complete"
                    changed = True
                if concat.exists() and not segment.get("concat_video"):
                    segment["concat_video"] = concat.relative_to(directory).as_posix()
                    changed = True
            final = ecom_dir / "final_video.mp4"
            if final.exists() and not project.get("ecom_video"):
                project["ecom_video"] = final.relative_to(directory).as_posix()
                changed = True
        if changed:
            completed = sum(1 for shot in project.get("shots") or [] if shot.get("video"))
            project.setdefault("generation", {})["completed"] = completed
        return changed

    def patch(self, project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        protected = {
            "id", "version", "created_at", "revision",
            "basic_reference_images", "basic_reference_audios", "basic_image_references",
            "basic_video_result", "basic_image_result", "same_style",
        }
        with self._lock:
            project = self.load(project_id)
            module_type = project.get("module_type")
            if "mv_vocal_start_second" in changes:
                from .music_timing import intro_lengths
                value = changes["mv_vocal_start_second"]
                intro_lengths(value)
                changes = dict(changes)
                changes["mv_vocal_start_second"] = None if value in (None, "") else int(value)

            if module_type == "basic_video":
                new_mode = str(changes.get("basic_video_mode") or project.get("basic_video_mode") or "text_to_video")
                if new_mode not in BASIC_VIDEO_MODES:
                    new_mode = "text_to_video"
                project["basic_video_mode"] = new_mode
                project["basic_video_slot_index"] = max(
                    1, min(3, int(changes.get("basic_video_slot_index") or project.get("basic_video_slot_index") or 1))
                )
                incoming_video_slots = changes.get("basic_video_slots")
                if isinstance(incoming_video_slots, dict):
                    existing = ensure_basic_video_slots(project)
                    for mode_key, mode_slots in incoming_video_slots.items():
                        if mode_key not in existing or not isinstance(mode_slots, dict):
                            continue
                        for key, value in mode_slots.items():
                            if key not in existing[mode_key] or not isinstance(value, dict):
                                continue
                            slot = existing[mode_key][key]
                            new_prompt = str(value.get("prompt", slot.get("prompt") or ""))
                            new_opt = str(value.get("optimized_prompt", slot.get("optimized_prompt") or ""))
                            new_src = str(value.get("optimized_source", slot.get("optimized_source") or ""))
                            new_dur = float(value.get("duration", slot.get("duration") or 5.0))
                            source_changed = new_prompt != (slot.get("prompt") or "")
                            duration_changed = new_dur != float(slot.get("duration") or 5.0)
                            # 改提示词/时长/官方英文时不再清掉已生成视频，只标脏：
                            # 旧视频保留在结果区直到用户重新生成，避免"改一下字就消失"。
                            slot["dirty"] = bool(
                                source_changed
                                or new_opt != (slot.get("optimized_prompt") or "")
                                or duration_changed
                                or slot.get("dirty")
                            )
                            if source_changed:
                                # Duration edits preserve the user's English draft.
                                # Mark the previous video dirty without deleting prose.
                                new_opt = ""
                                new_src = ""
                            slot["prompt"] = new_prompt
                            slot["optimized_prompt"] = new_opt
                            slot["optimized_source"] = new_src
                            slot["duration"] = max(4, min(15, round(new_dur)))
                    project["basic_video_slots"] = existing
            elif module_type == "basic_image":
                prompt_changed = "basic_image_prompt" in changes and str(changes["basic_image_prompt"]) != str(project.get("basic_image_prompt") or "")
                generation_changed = "generation" in changes and changes["generation"] != project.get("generation")
                if prompt_changed or generation_changed:
                    project["basic_image_result"] = None
                incoming_slots = changes.get("basic_image_slots")
                if isinstance(incoming_slots, dict):
                    existing = ensure_basic_image_slots(project)
                    for key, value in incoming_slots.items():
                        if key not in existing or not isinstance(value, dict):
                            continue
                        slot = existing[key]
                        new_prompt = str(value.get("prompt", slot.get("prompt") or ""))
                        new_aspect = str(value.get("aspect", slot.get("aspect") or "16:9"))
                        new_count = int(value.get("count", slot.get("count") or 1) or 1)
                        if new_prompt != (slot.get("prompt") or "") or new_aspect != (slot.get("aspect") or "16:9"):
                            # 改提示词/比例时保留旧结果，仅标脏；旧图不清空、不删文件。
                            slot["dirty"] = True
                        slot["prompt"] = new_prompt
                        slot["aspect"] = new_aspect
                        slot["count"] = max(1, min(8, new_count))
                    project["basic_image_slots"] = existing
            elif module_type == "ecommerce":
                incoming_segments = changes.get("ecom_segments")
                if isinstance(incoming_segments, list):
                    previous_by_index = {
                        int(segment["index"]): segment
                        for segment in project.get("ecom_segments") or []
                        if isinstance(segment, dict) and segment.get("index") is not None
                    }
                    invalidated = 0
                    for incoming in incoming_segments:
                        if not isinstance(incoming, dict) or incoming.get("index") is None:
                            continue
                        previous = previous_by_index.get(int(incoming["index"])) or {}
                        previous_prompt = str(previous.get("video_prompt") or "")
                        current_prompt = str(incoming.get("video_prompt") or "")
                        prompt_changed = current_prompt != previous_prompt
                        optimized_changed = (
                            str(incoming.get("optimized_prompt") or "")
                            != str(previous.get("optimized_prompt") or "")
                        )
                        template_off_changed = (
                            bool(incoming.get("builtin_template_off"))
                            != bool(previous.get("builtin_template_off"))
                        )
                        if prompt_changed or template_off_changed:
                            if (
                                template_off_changed
                                or str(incoming.get("optimized_prompt") or "") == str(previous.get("optimized_prompt") or "")
                            ):
                                incoming["optimized_prompt"] = ""
                            incoming["optimized_prompt_source"] = ""
                            incoming["optimized_prompt_context"] = ""
                            incoming["video_prompt_inference_failed"] = False
                            incoming["prompt_error"] = ""
                        if prompt_changed or optimized_changed or template_off_changed:
                            if previous.get("video") or previous.get("concat_video") or previous.get("status") == "complete":
                                invalidated += 1
                            incoming.update({
                                "video": None, "concat_video": None,
                                "audio_segment": None, "status": "pending", "error": "",
                            })
                    if invalidated:
                        project["ecom_video"] = None
                        project.setdefault("generation", {}).update({
                            "state": "idle",
                            "message": f"提示词已修改；{invalidated} 个旧视频等待重做",
                            "completed": sum(
                                1 for segment in incoming_segments
                                if isinstance(segment, dict) and segment.get("status") == "complete" and segment.get("video")
                            ),
                            "active_shot": None,
                        })
                    # Timing is derived from H3's integer/17-frame grid and must
                    # remain immutable. A client-side decimal edit would make the
                    # visible tail differ from the latent tail used downstream.
                    normalized_segments: list[dict[str, Any]] = []
                    for segment in incoming_segments:
                        if not isinstance(segment, dict):
                            continue
                        previous = previous_by_index.get(int(segment.get("index") or 0)) or {}
                        for field in (
                            "start", "end", "duration", "h3_duration", "h3_native_duration",
                            "h3_context_overlap", "h3_tail_trim",
                        ):
                            if field in previous:
                                segment[field] = previous[field]
                        normalized_segments.append(segment)
                    project["ecom_segments"] = normalized_segments
                if "ecom_framing" in changes:
                    new_framing = changes["ecom_framing"]
                    old_framing = project.get("ecom_framing")
                    if old_framing != new_framing:
                        # Framing changes the generated 四宫格 composition, so wipe
                        # the grid and every downstream result.
                        project["ecom_grid"] = []
                        project["ecom_grid_sheet"] = None
                        project["ecom_selected_index"] = None
                        project["ecom_selected_image"] = None
                        project["ecom_segments"] = []
                        project["ecom_video"] = None
                        project["ecom_final_revision"] = 0
                        project["step"] = 1
                        project["status"] = "draft"
                        project.setdefault("generation", {}).update({
                            "state": "idle",
                            "message": "画面范围已修改，请重新生成四宫格",
                            "completed": 0, "total": 0, "active_shot": None,
                        })
                if "ecom_style" in changes:
                    new_style = str(changes["ecom_style"] or "")
                    old_style = str(project.get("ecom_style") or "")
                    if old_style != new_style:
                        # Style fixes the look and overrides the uploaded style image,
                        # so wipe the grid and every downstream result.
                        project["ecom_grid"] = []
                        project["ecom_grid_sheet"] = None
                        project["ecom_selected_index"] = None
                        project["ecom_selected_image"] = None
                        project["ecom_segments"] = []
                        project["ecom_video"] = None
                        project["ecom_final_revision"] = 0
                        project["step"] = 1
                        project["status"] = "draft"
                        project.setdefault("generation", {}).update({
                            "state": "idle",
                            "message": "出图风格已修改，请重新生成四宫格",
                            "completed": 0, "total": 0, "active_shot": None,
                        })
                # 一键同款：用户改的每段"带货动作提示词 / 官方英文 / 模板开关 / 种子锁"
                # 以前只活在前端内存里，切个项目就没了（2026-10-01 排查"一刷新就丢"时发现）。
                # 这里按 index 合并"可编辑字段"，绝不动后端管的上传件、生成结果和成片。
                incoming_replicate = changes.get("ecom_replicate")
                if isinstance(incoming_replicate, dict):
                    incoming_segments_r = incoming_replicate.get("template_segments")
                    if isinstance(incoming_segments_r, list):
                        replicate = project.setdefault("ecom_replicate", {})
                        editable_fields = (
                            "video_prompt", "optimized_prompt", "optimized_prompt_source",
                            "builtin_template_off", "seed_locked", "prompt_error",
                        )
                        for item in replicate.get("template_segments") or []:
                            if not isinstance(item, dict) or item.get("index") is None:
                                continue
                            match = next(
                                (
                                    candidate for candidate in incoming_segments_r
                                    if isinstance(candidate, dict) and candidate.get("index") == item.get("index")
                                ),
                                None,
                            )
                            if not match:
                                continue
                            for field in editable_fields:
                                if field in match:
                                    item[field] = match[field]
            for key, value in changes.items():
                if key not in protected:
                    if key in {"basic_image_slots", "basic_video_slots"}:
                        continue
                    if key in {"ecom_grid", "ecom_grid_sheet", "ecom_selected_index",
                               "ecom_selected_image", "ecom_segments", "ecom_video",
                               "ecom_replicate"}:
                        continue
                    if key == "shots" and isinstance(value, list):
                        previous_by_index = {
                            int(shot["index"]): shot for shot in project.get("shots") or []
                            if shot.get("index") is not None
                        }
                        invalidated_video_count = 0
                        for incoming in value:
                            if not isinstance(incoming, dict) or incoming.get("index") is None:
                                continue
                            for computed_field in (
                                "subject_reference_effective",
                                "subject_reference_reason",
                                "environment_only",
                            ):
                                incoming.pop(computed_field, None)
                            previous = previous_by_index.get(int(incoming["index"])) or {}
                            if project.get("module_type") == "narrative_comic":
                                if "visual_subject_match" in previous:
                                    incoming["visual_subject_match"] = deepcopy(previous["visual_subject_match"])
                                else:
                                    incoming.pop("visual_subject_match", None)
                            mode = str(incoming.get("subject_reference_mode") or "auto").strip().lower()
                            incoming["subject_reference_mode"] = mode if mode in {"auto", "bind", "none"} else "auto"
                            previous_mode = str(previous.get("subject_reference_mode") or "auto").strip().lower()
                            reference_mode_changed = incoming["subject_reference_mode"] != previous_mode
                            previous_prompt = str(previous.get("video_prompt") or "")
                            current_prompt = str(incoming.get("video_prompt") or "")
                            prompt_changed = current_prompt != previous_prompt
                            optimized_changed = (
                                str(incoming.get("optimized_prompt") or "")
                                != str(previous.get("optimized_prompt") or "")
                            )
                            template_off_changed = (
                                bool(incoming.get("builtin_template_off"))
                                != bool(previous.get("builtin_template_off"))
                            )
                            # 多主体（旁白漫剧）：第三步手动勾选的"本镜挂哪几位主体图"。
                            # 只保留项目里真实存在的主体名；变化了就把六字段外壳作废、旧视频标脏。
                            selection_changed = False
                            if "subject_selection" in incoming:
                                roster = {str(item.get("name") or "").strip()
                                          for item in project.get("extra_subjects") or [] if isinstance(item, dict)}
                                primary_name = str(project.get("character_reference_name") or "").strip()
                                if project.get("module_type") == "narrative_comic" and project.get("character_reference") and not primary_name:
                                    primary_name = "主体参考图"
                                if primary_name:
                                    roster.add(primary_name)
                                raw_selection = incoming.get("subject_selection")
                                cleaned_selection = (
                                    [name for name in (str(item).strip() for item in raw_selection if str(item).strip())
                                     if name in roster][:8 if project.get("module_type") == "narrative_comic" else 4]
                                    if isinstance(raw_selection, list) else (None if project.get("module_type") == "narrative_comic" else [])
                                )
                                incoming["subject_selection"] = cleaned_selection
                                previous_selection = previous.get("subject_selection")
                                previous_cleaned = (
                                    [str(item).strip() for item in previous_selection if str(item).strip()]
                                    if isinstance(previous_selection, list) else None
                                )
                                selection_changed = cleaned_selection != previous_cleaned
                                if selection_changed:
                                    # 挂图变了 → 六字段里的 <Subject N>/<Picture N> 也要重建；
                                    # 中文/英文动作段本身没变（video_prompt_h3 缓存保留，不重复收费）。
                                    incoming["optimized_prompt"] = ""
                                    incoming["optimized_prompt_source"] = ""
                            # 第三步"这一镜单独换过的主体图"（{主体名: 图片路径}）也一样：
                            # 换了图就作废外壳 + 旧视频，但保留动作段缓存。
                            if "subject_reference_overrides" in incoming:
                                raw_overrides = incoming.get("subject_reference_overrides")
                                if isinstance(raw_overrides, dict):
                                    cleaned_overrides = {
                                        str(name).strip()[:40]: str(path).strip()
                                        for name, path in list(raw_overrides.items())[:8 if project.get("module_type") == "narrative_comic" else 4]
                                        if str(name).strip() and str(path).strip()
                                    }
                                else:
                                    cleaned_overrides = {}
                                incoming["subject_reference_overrides"] = cleaned_overrides
                                previous_overrides = previous.get("subject_reference_overrides")
                                previous_overrides = previous_overrides if isinstance(previous_overrides, dict) else {}
                                if cleaned_overrides != previous_overrides:
                                    selection_changed = True
                                    incoming["optimized_prompt"] = ""
                                    incoming["optimized_prompt_source"] = ""
                            if prompt_changed or reference_mode_changed or template_off_changed:
                                # Never allow an old English result or hidden
                                # narrative translation to survive a change to
                                # the visible source prompt. This is enforced
                                # server-side for both creation modules.
                                if (
                                    reference_mode_changed
                                    or template_off_changed
                                    or str(incoming.get("optimized_prompt") or "") == str(previous.get("optimized_prompt") or "")
                                ):
                                    incoming["optimized_prompt"] = ""
                                incoming["optimized_prompt_source"] = ""
                                # 只有"中文提示词本身被改过"才丢掉英文动作段缓存：
                                # 单纯切换绑定/勾选主体时它是有效的（外壳重建要用它，
                                # 也让"换绑图"这一步 0 次 API 调用就恢复英文）。
                                if prompt_changed or template_off_changed:
                                    incoming["video_prompt_h3"] = ""
                                    incoming["video_prompt_h3_source"] = ""
                                if prompt_changed:
                                    incoming["video_prompt_user_edited"] = True
                                incoming["video_prompt_inference_failed"] = False
                                incoming["prompt_error"] = ""
                            if (prompt_changed or optimized_changed or reference_mode_changed
                                    or template_off_changed or selection_changed):
                                if previous.get("video") or previous.get("concat_video") or previous.get("status") == "complete":
                                    invalidated_video_count += 1
                                incoming.update({
                                    "video": None,
                                    "concat_video": None,
                                    "audio_segment": None,
                                    "prompt_id": None,
                                    "video_stale": True,
                                    "status": "pending",
                                    "error": "",
                                })
                        if invalidated_video_count:
                            project["final_video"] = None
                            project["final_video_stale"] = True
                            project.setdefault("generation", {}).update({
                                "state": "idle",
                                "message": f"提示词已修改；{invalidated_video_count} 个旧视频等待重做",
                                "completed": sum(
                                    1 for shot in value
                                    if shot.get("status") == "complete" and shot.get("video")
                                ),
                                "active_shot": None,
                            })
                    if key == "ecom_framing":
                        project["ecom_framing"] = (
                            value if value in ECOM_FRAMING_OPTIONS else project.get("ecom_framing", "waist_up")
                        )
                    elif key == "ecom_style":
                        project["ecom_style"] = (
                            value if value in ECOM_STYLE_OPTIONS else ""
                        )
                    else:
                        project[key] = safe_name(value) if key == "name" else value
            return self.save(project)

    def delete(self, project_id: str) -> dict[str, Any]:
        """Delete one exact project tree and return a safe replacement project."""
        with self._lock:
            directory = self.project_dir(project_id).resolve()
            root = self.root.resolve()
            if directory.parent != root or not (directory / PROJECT_FILE).is_file():
                raise FileNotFoundError("项目不存在")
            shutil.rmtree(directory)
            self._recovery_checked.discard(project_id)
            remaining = self.list()
            if remaining:
                replacement = self.load(remaining[0]["id"])
                self.set_last(replacement["id"])
                return replacement
            return self.create("我的第一个数字人项目", "interactive_avatar")

    def mutate(self, project_id: str, updater: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Apply a narrow update atomically so concurrent shot jobs cannot overwrite each other."""
        with self._lock:
            project = self.load(project_id)
            updater(project)
            return self.save(project)

    def clear_step(self, project_id: str, step: int) -> dict[str, Any]:
        """Clear one workflow stage and all dependent outputs inside one project."""
        if step not in {1, 2, 3}:
            raise ValueError("步骤无效")
        with self._lock:
            project = self.load(project_id)
            directory = self.project_dir(project_id).resolve()

            def empty_folder(name: str, keep: set[str] | None = None) -> None:
                folder = (directory / name).resolve()
                if directory not in folder.parents:
                    raise ValueError("清空目录超出项目范围")
                folder.mkdir(parents=True, exist_ok=True)
                for child in folder.iterdir():
                    if keep and child.name in keep:
                        continue
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink(missing_ok=True)

            if project.get("module_type") in {"basic_video", "basic_image"}:
                for name in ("basic_refs", "basic_results"):
                    empty_folder(name)
                project.update({
                    "basic_prompt": "", "basic_optimized_prompt": "", "basic_optimized_source": "",
                    "basic_duration": 5.0, "basic_reference_images": [], "basic_reference_audios": [],
                    "basic_video_result": None, "basic_image_prompt": "",
                    "basic_image_references": [], "basic_image_result": None,
                    "step": 1, "status": "draft", "recovered": False,
                })
                if project.get("module_type") == "basic_image":
                    slots = ensure_basic_image_slots(project)
                    for entry in slots.values():
                        entry.update({
                            "prompt": "", "aspect": "16:9", "count": 1,
                            "references": [], "results": [], "error": "", "generating": False,
                        })
                    project["basic_image_slots"] = slots
                elif project.get("module_type") == "basic_video":
                    slots = ensure_basic_video_slots(project)
                    for mode in slots.values():
                        for entry in mode.values():
                            entry.update({
                                "prompt": "", "optimized_prompt": "", "optimized_source": "",
                                "duration": 5, "references": [], "audios": [], "videos": [],
                                "result": None, "error": "", "generating": False,
                            })
                    project["basic_video_slots"] = slots
                project.setdefault("generation", {}).update({
                    "state": "idle", "message": "当前模块已清空", "completed": 0,
                    "total": 0, "active_shot": None,
                })
                return self.save(project)

            if project.get("module_type") == "seamless_relay":
                if step == 1:
                    for name in ("audio", "relay_refs", "shots", "final"):
                        empty_folder(name)
                    project.update({
                        "script": "", "audio": None, "audio_duration": 0.0,
                        "relay_reference_images": [], "relay_reference_audios": [],
                        "relay_copy": "", "relay_script": "", "relay_story_description": "",
                        "global_prompt": "", "shots": [], "final_video": None,
                        "step": 1, "status": "draft", "recovered": False,
                    })
                else:
                    for name in ("shots", "final"):
                        empty_folder(name)
                    for shot in project.get("shots") or []:
                        shot.update({
                            "video": None, "concat_video": None, "status": "pending",
                            "error": "", "attempts": 0,
                        })
                    project.update({
                        "final_video": None, "step": 2, "status": "planned", "recovered": False,
                    })
                generation = project.setdefault("generation", {})
                generation.update({
                    "state": "idle", "message": "当前步骤已清空", "completed": 0,
                    "total": len(project.get("shots") or []), "active_shot": None,
                })
                return self.save(project)

            if project.get("module_type") == "ecommerce":
                if step == 1:
                    for name in ("audio", "assets", "shots", "final", "ecom"):
                        empty_folder(name)
                    project.update({
                        "script": "", "audio": None, "audio_duration": 0.0,
                        "character_reference": None, "style_reference": None,
                        "product_reference": None,
                        "style_reference_summary": "", "global_prompt": "",
                        "ecom_grid": [], "ecom_grid_sheet": None,
                        "ecom_selected_index": None, "ecom_selected_image": None,
                        "ecom_segments": [], "ecom_video": None,
                        "ecom_final_revision": 0,
                        "step": 1, "status": "draft", "recovered": False,
                    })
                elif step == 2:
                    empty_folder("ecom")
                    project.update({
                        "ecom_grid": [], "ecom_grid_sheet": None,
                        "ecom_selected_index": None, "ecom_selected_image": None,
                        "ecom_segments": [], "ecom_video": None,
                        "ecom_final_revision": 0,
                        "step": 2, "status": "draft", "recovered": False,
                    })
                else:
                    # Keep the confirmed grid image; drop only per-segment videos
                    # and the assembled final video so the user can re-run prompts
                    # without re-picking a cell.
                    ecom_dir = (directory / "ecom").resolve()
                    if directory not in ecom_dir.parents:
                        raise ValueError("清空目录超出项目范围")
                    if ecom_dir.exists():
                        for child in ecom_dir.iterdir():
                            if child.is_dir() and child.name.startswith("segment_"):
                                shutil.rmtree(child)
                            elif child.name == "final_video.mp4":
                                child.unlink(missing_ok=True)
                    for segment in project.get("ecom_segments") or []:
                        segment.update({
                            "video_prompt": "", "optimized_prompt": "",
                            "optimized_prompt_source": "", "optimized_prompt_context": "",
                            "video": None, "concat_video": None, "audio_segment": None,
                            "status": "pending", "error": "", "attempts": 0,
                        })
                    project.update({
                        "ecom_video": None, "ecom_final_revision": 0,
                        "step": 3, "status": "planned", "recovered": False,
                    })
                generation = project.setdefault("generation", {})
                generation.update({
                    "state": "idle", "message": "当前步骤已清空", "completed": 0,
                    "total": len(project.get("ecom_segments") or []), "active_shot": None,
                })
                return self.save(project)

            if step == 1:
                for name in ("audio", "assets", "storyboards", "shots", "final"):
                    empty_folder(name)
                project.update({
                    "script": "", "audio": None, "audio_duration": 0.0,
                    "character_reference": None, "style_reference": None,
                    "subject_description": "",
                    "style_reference_summary": "", "global_prompt": "",
                    "shots": [], "storyboard_groups": [], "final_video": None,
                    "step": 1, "status": "draft", "recovered": False,
                })
            elif step == 2:
                for name in ("storyboards", "shots", "final"):
                    empty_folder(name)
                for shot in project.get("shots") or []:
                    shot.update({
                        "static_prompt": "", "video_prompt": "", "video_prompt_user_edited": False,
                        "optimized_prompt": "", "image": None, "video": None, "concat_video": None,
                        "audio_segment": None, "status": "pending", "error": "", "attempts": 0,
                    })
                for group in project.get("storyboard_groups") or []:
                    group.update({"sheet": None, "status": "pending", "error": ""})
                project.update({"final_video": None, "step": 2, "status": "planned", "recovered": False})
            else:
                empty_folder("final")
                shots_root = (directory / "shots").resolve()
                if directory not in shots_root.parents:
                    raise ValueError("镜头目录超出项目范围")
                for shot in project.get("shots") or []:
                    shot_dir = (shots_root / f'shot_{int(shot["index"]):03d}').resolve()
                    if shots_root not in shot_dir.parents:
                        raise ValueError("镜头目录超出项目范围")
                    if shot_dir.exists():
                        image = (directory / str(shot.get("image") or "")).resolve()
                        for child in shot_dir.iterdir():
                            # Uploaded replacements keep their real suffix.
                            # Clearing video work must retain that actual image.
                            keep_image = directory in image.parents and (child.resolve() == image or child.resolve() in image.parents)
                            if child.name != "storyboard.jpg" and not keep_image:
                                if child.is_dir():
                                    shutil.rmtree(child)
                                else:
                                    child.unlink(missing_ok=True)
                    shot.update({
                        "video_prompt": "", "video_prompt_user_edited": False,
                        "optimized_prompt": "", "video": None, "concat_video": None,
                        "audio_segment": None, "status": "pending", "error": "", "attempts": 0,
                    })
                project.update({"final_video": None, "step": 3, "status": "video_prompts_ready", "recovered": False})

            generation = project.setdefault("generation", {})
            generation.update({
                "state": "idle", "message": "当前步骤已清空", "completed": 0,
                "total": len(project.get("shots") or []), "active_shot": None,
            })
            return self.save(project)

    def list(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._lock:
            for path in self.root.glob(f"*/{PROJECT_FILE}"):
                try:
                    item = _normalize(json.loads(path.read_text(encoding="utf-8")))
                    completed = sum(1 for shot in item["shots"] if shot.get("status") == "complete")
                    rows.append({
                        "id": item["id"],
                        "name": item["name"],
                        "updated_at": item["updated_at"],
                        "status": item["status"],
                        "step": item["step"],
                        "shot_count": len(item["shots"]),
                        "completed": completed,
                        "module_type": item.get("module_type", "interactive_avatar"),
                    })
                except (OSError, ValueError, json.JSONDecodeError, KeyError):
                    continue
        rows.sort(key=lambda row: row["updated_at"], reverse=True)
        return rows

    def set_last(self, project_id: str) -> None:
        self.last_project_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_project_path.write_text(project_id, encoding="utf-8")

    def last(self) -> dict[str, Any] | None:
        try:
            project_id = self.last_project_path.read_text(encoding="utf-8").strip()
            return self.load(project_id) if project_id else None
        except (OSError, ValueError, FileNotFoundError, json.JSONDecodeError):
            listed = self.list()
            return self.load(listed[0]["id"]) if listed else None

    def media_path(self, project_id: str, relative: str) -> Path:
        base = self.project_dir(project_id).resolve()
        target = (base / relative).resolve()
        if target != base and base not in target.parents:
            raise ValueError("媒体路径无效")
        return target

    def export_archive(self, project_id: str, destination: Path) -> Path:
        project_dir = self.project_dir(project_id)
        if not (project_dir / PROJECT_FILE).exists():
            raise FileNotFoundError("项目不存在")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for path in project_dir.rglob("*"):
                if path.is_file() and path.suffix != ".tmp":
                    archive.write(path, Path("shuziren-project") / path.relative_to(project_dir))
        return destination

    def import_archive(self, archive_path: Path) -> dict[str, Any]:
        with self._lock, zipfile.ZipFile(archive_path, "r") as archive:
            members = archive.infolist()
            manifest_member = next(
                (item for item in members if Path(item.filename).name == PROJECT_FILE), None
            )
            if manifest_member is None:
                raise ValueError("不是有效的数字人项目文件")
            raw = json.loads(archive.read(manifest_member).decode("utf-8"))
            project = _normalize(raw, recover_running=True)
            old_id = project.get("id", "")
            project["id"] = uuid.uuid4().hex[:12]
            # 导入的项目沿用原名（不再追加"（导入）"）；只有名字已经存在时才加个数字，
            # 免得下拉列表里两条一模一样分不清。
            base_name = strip_import_suffix(project.get("name")) or "项目"
            taken = {row.get("name") for row in self.list()}
            project["name"] = safe_name(base_name)
            if project["name"] in taken:
                for index in range(2, 1000):
                    candidate = safe_name(f"{base_name} {index}")
                    if candidate not in taken:
                        project["name"] = candidate
                        break
            project["created_at"] = now_iso()
            project["updated_at"] = project["created_at"]
            project["revision"] = 0
            project["recovered"] = True
            destination = self.project_dir(project["id"])
            destination.mkdir(parents=True, exist_ok=False)
            prefix = Path(manifest_member.filename).parent
            for member in members:
                member_path = Path(member.filename)
                try:
                    relative = member_path.relative_to(prefix)
                except ValueError:
                    continue
                if str(relative) in {"", "."} or member.is_dir() or relative.name == PROJECT_FILE:
                    continue
                target = (destination / relative).resolve()
                if destination.resolve() not in target.parents:
                    raise ValueError("项目压缩包包含非法路径")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            # Stored paths are always project-relative, so an ID change needs no path rewrite.
            if old_id and old_id == project["id"]:
                project["id"] = uuid.uuid4().hex[:12]
            self.save(project)
            return project


project_store = ProjectStore()
