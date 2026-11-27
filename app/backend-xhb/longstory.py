"""长篇剧情模块：一段故事 -> AI 拆成多段 H3 提示词 -> 逐段生成（latent 接力）-> 整片拼接。

和既有模块的关系（沿用三条铁律）：
1. 本文件是新增文件；除 main.py 里两行注册外，不改任何旧模块代码；
2. 生成时整批共用一次 runtime_limits.video_gate，和本地视频生成互斥，不抢显存；
3. 接口全部挂在 /api/longstory/* 下，天然落在 main.py 免费白名单之外（未激活即锁）。

为什么能"无限时长"：H3 单次只能出 4-15 秒，长片靠接力——每一段都用上一段末尾的 AV
latent 作为运动上下文（Motion-Context），工作流里 202 节点会裁掉隐藏的重叠头，
所以各段直接拼起来就是连续的片子；音轨由模型逐段原生生成，天然接续。

AI 拆段统一使用剧情模板；旧项目的 mode 字段仅兼容保留。
实际采样、分辨率与文武 LoRA 由右侧 H3 设置独立控制。
"""
from __future__ import annotations
from .h3_pipeline import normalize_h3, project_h3, adapt_h3_graph

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
import contextlib
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import numpy as np
from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .ai_service import ai_service
from .config import DATA_DIR, FFMPEG, RESOURCES_DIR, atomic_json_write, read_resource_text
from .jobs import job_manager
from .licensing import license_manager
from .story_prompt_validation import (DIALOGUE, dialogue_key, dialogue_occurrence_counts,
                                      indexed_items, quoted_lines, single_prompt, source_dialogues,
                                      source_dialogue_lines, validate_dialogues,
                                      validate_material_refs)
from .longstory_audio import (clean_leading_fragment, detect_leading_fragment,
                              guard_head_voice, guard_silent_segment)
from .ref_images import prepare_reference_image
from .runtime_limits import video_gate
from .local_model_lifecycle import release_local_models_before_video
from .story_continuity import (context_slot, require_previous_context, voice_reference_prompt,
                               repair_speech_prompt, planning_time_rules)
from . import longstory_materials


router = APIRouter(prefix="/api/longstory", tags=["longstory"])

LONGSTORY_DIR = DATA_DIR / "longstory"
PROJECTS_DIR = LONGSTORY_DIR / "projects"
UPLOADS_DIR = LONGSTORY_DIR / "uploads"
OUT_DIR = LONGSTORY_DIR / "out"
CONTEXT_DIR = "h3_context/longstory"

WORKFLOW_FIRST = RESOURCES_DIR / "workflows" / "h3_chain_ref2v_segment1.json"
WORKFLOW_CONTINUE = RESOURCES_DIR / "workflows" / "h3_chain_ref2v_continue.json"
RULES_PATH = RESOURCES_DIR / "prompts" / "h3_ref2va_rules.txt"
# 拆段固定使用原剧情模板，不再按旧项目的 mode 字段切换。
SKILL_PATH = RESOURCES_DIR / "prompts" / "h3_drama_skill.md"

# 一次调用最多写几段：每段六段结构约 1300 字 ≈ 1000 tokens，6 段 ≈ 8k tokens，
# 离 max_tokens=16000 留足余量（段数多就分批调用，避免"一次写完被截断"）。
# 每批写几段：批越大单次输出越长、越容易撞输出上限；实测 4 段一批时进度能
# 4/12 → 8/12 → 12/12 地长出来，单批也还在模型舒适区。
PLAN_BATCH = 4
# 同时跑几批：每批都拿着完整的分段规划，彼此独立，所以可以并发；
# 取 2 是保守值（再多容易撞上文字模型的并发/限速）。
PLAN_CONCURRENCY = 2

# 大纲这一步**开着思考**（分段规划质量靠它），所以预算要给够：
# GLM 这类推理模型写大纲时能思考 3 万字以上，6000 的预算会被思考吃光，
# 正文只剩半截 —— 用户看到的就是"AI 返回的分段结果不是合法 JSON，请重试"。
# 实测：6000 → 思考写完、正文 0 字（finish_reason=length）；
#       24000 → 思考 3.4 万字 + 正文 1000 字，正常结束、JSON 完整。
OUTLINE_TOKENS = 32000
# 一次让模型规划多少段。段数再多，思考长度并不会按段数线性增长，但 40 段一起规划
# 真的会把 32000 的预算写完（2026-09-20 量到：思考 42937 字、正文 0 字、finish_reason=length，
# 耗时 6.6 分钟还是失败）。所以超过这个数就分批规划，每批把上一批的收尾 brief 带过去。
OUTLINE_GROUP = 10

MAX_SEGMENTS = 40
MIN_SEGMENT_SECONDS, MAX_SEGMENT_SECONDS = 4.0, 15.0
MAX_REF_IMAGES = 9          # H3 条件节点 ref_images 自增槽位上限
MAX_REF_AUDIOS = 3          # 同上：ref_audios 上限
SEGMENT_MODES = ("chain", "multi_reference", "tail_first")

# 视频参数和其它模块共用同一套取值，界面上就是"图2 面板"里那几排按钮。
VIDEO_QUALITIES = ("full", "balanced", "pruned")
ALLOWED_STEPS = (4, 6, 8, 10)
# 21:9 是 H3 的 ResolutionSelector 自带选项（"21:9 (Ultrawide)"），宽高按目标像素自动算：
# 480p≈960x416、0.6MP≈1184x512。加在列表里和其它比例一样只是一个按钮。
ASPECT_CHOICES = ("16:9", "9:16", "21:9", "1:1", "3:4", "4:3")
RESOLUTION_CHOICES = ("360p", "480p", "540p", "720p", "900p", "1080p")

# 旧项目生成兼容元数据；AI 拆段始终使用 drama，不再提供题材选择。
PRESETS: dict[str, dict[str, Any]] = {
    "drama": {
        "label": "剧情模式",
        "hint": "以人物表演、对白和情绪推进为主；采样与 LoRA 在右侧独立设置，默认一采6步、二采4步",
        "loras": [("H3\\MysticXXX_MMH3-V1.safetensors", 0.5)],
        "megapixels": 0.5,
        "steps": 10,
        "add_source_as_reference": False,
        "rules": "每段结尾只交代本段的表演收束，人物情绪与关系要能顺着下一段继续；对白写在场景描述里，保持人物声线一致。",
    },
    "action": {
        "label": "动作模式",
    # 剧情/动作模式都会套"低 sigma 精修"（后台步数会比这里选的多 1~2 步），
        # 这句说明就是给用户对账用的：为什么选 10 步、命令窗口显示 11 步。
        "hint": "以招式、走位和打击节奏为主，默认不编对白；复杂武戏建议开启武戏 LoRA 并用6＋6步",
        "loras": [("H3\\wushu_spatial_physics_v2_1000_pruned.safetensors", 0.3),
                  ("H3\\H3_Combat_V2.safetensors", 0.75)],
        "megapixels": 0.6,
        "steps": 8,
        "add_source_as_reference": True,
        "rules": ("动作设计要具体到招式、身法与打击点；除最后一段外，每段必须停在动作进行中的"
                  "攻防瞬间（禁止收势、定格、对峙），让下一段顺着动作惯性接续；整片的胜负与"
                  "收势只在最后一段落定；默认不写对白和旁白，声音来自画面里的真实动作；"
                  "但用户故事里明确写出的台词必须逐字保留（按官方格式写成 <d>[Chinese] 原文</d>，"
                  "并标出说话人），不许自己新增对白或旁白。"),
    },
}

_LOCK = threading.RLock()
_SEGMENT_PREVIEW_LOCKS: dict[str, Any] = {}
_RUNNING: dict[str, threading.Thread] = {}
# 每个项目当前正在跑的 ComfyUI prompt_id：点"停止生成"时用它精准打断自己这一段，
# 不带 prompt_id 的 /interrupt 是全局中断，会把别的模块正在渲染的任务一起打断。
_ACTIVE_PROMPTS: dict[str, str] = {}
# 动作模式要不要走"低 sigma 精修"。None=还没试过，True/False=上次结果。
_SIGMA_REFINER_OK: bool | None = None


def _mark_sigma_refiner_missing() -> None:
    """ComfyUI 报 missing_node_type(H3SigmaRefiner) 时记下来：这一批后续段直接走旧采样。"""
    global _SIGMA_REFINER_OK
    _SIGMA_REFINER_OK = False
    print("[longstory] ComfyUI 里没有 H3SigmaRefiner 节点，剧情/动作模式已退回多速率采样", flush=True)


def _apply_h3_sigma_refiner(workflow: dict[str, Any], steps: int) -> bool:
    """把多速率采样换成"低 sigma 精修"那套 sigma 安排。

    这套不用 MultiRate 采样，而是：
        KSamplerSelect(euler) + BasicScheduler(beta, steps)
        + ExtendIntermediateSigmas(+1 步 @0.75→0.70) + H3SigmaRefiner(+1 步, 0.7→0)
    其中 H3SigmaRefiner 是第三方自定义节点，
    它自己的说明写得很直白："解决高速运动边缘像素颗粒与闪烁"——「在低噪点区（低 Sigma）
    局部加密采样步长，消解运动物体的边缘像素颗粒」。我们原来的多速率采样没有这一段，
    所以快动作容易出现颗粒/拖影。

    只有模板确实还是 MultiRate 采样时才改；返回是否改过。
    """
    if any(n.get("class_type") == "SelfLiftH3Sampler" for n in workflow.values()):
        return False
    sampler_id = None
    multi_id = None
    for node_id, node in workflow.items():
        if node.get("class_type") == "SamplerCustomAdvanced":
            sampler_id = str(node_id)
            inputs = node.get("inputs") or {}
            for key in ("sampler", "sigmas"):
                source = inputs.get(key)
                if isinstance(source, list) and str(source[0]) in workflow \
                        and workflow[str(source[0])].get("class_type") == "MiniMaxH3MultiRateSamplerEXPT8":
                    multi_id = str(source[0])
    if sampler_id is None or multi_id is None:
        return False
    model_source = None
    lora_id = None
    for node_id, node in workflow.items():
        if node.get("class_type") == "Power Lora Loader (rgthree)":
            lora_id = str(node_id)
            model_source = [str(node_id), 0]
    if model_source is None:
        model_source = (workflow[multi_id].get("inputs") or {}).get("model")
        if not isinstance(model_source, list):
            return False
    next_id = max((int(i) for i in workflow if str(i).isdigit()), default=900) + 1
    scheduler_id, extend_id, refiner_id, select_id = (str(next_id), str(next_id + 1),
                                                     str(next_id + 2), str(next_id + 3))
    workflow[scheduler_id] = {
        "class_type": "BasicScheduler",
        "inputs": {"model": model_source, "scheduler": "beta", "steps": int(steps), "denoise": 1.0},
        "_meta": {"title": "长片 beta 调度"},
    }
    workflow[extend_id] = {
        "class_type": "ExtendIntermediateSigmas",
        "inputs": {"sigmas": [scheduler_id, 0], "steps": 1, "start_at_sigma": 0.75,
                   "end_at_sigma": 0.70, "spacing": "cosine"},
        "_meta": {"title": "长片 补一步 sigma"},
    }
    workflow[refiner_id] = {
        "class_type": "H3SigmaRefiner",
        "inputs": {"sigmas": [extend_id, 0], "extra_steps": 1, "start_at_sigma": 0.7,
                   "end_at_sigma": 0.0, "spacing": "cosine"},
        "_meta": {"title": "长片 低 sigma 精修（快动作去颗粒）"},
    }
    workflow[select_id] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "euler"},
        "_meta": {"title": "长片 euler 采样器"},
    }
    workflow[sampler_id]["inputs"]["sampler"] = [select_id, 0]
    workflow[sampler_id]["inputs"]["sigmas"] = [refiner_id, 0]
    for node in workflow.values():
        if node.get("class_type") not in {"BasicGuider", "CFGGuider"}:
            continue
        inputs = node.get("inputs") or {}
        source = inputs.get("model")
        if isinstance(source, list) and str(source[0]) == multi_id:
            inputs["model"] = model_source
    workflow.pop(multi_id, None)
    return True


# ---------------------------------------------------------------- 存储

def _ensure_dirs() -> None:
    for path in (LONGSTORY_DIR, PROJECTS_DIR, UPLOADS_DIR, OUT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _reset_interrupted_projects() -> int:
    """软件重启后，把上次"正在生成/排队/正在停止"的项目收成"被中断"。

    任务线程随进程一起没了，但项目 JSON 里还写着 running —— 界面上按钮会一直灰着
    （用户实测：跑了一半关掉软件，再打开就点不动"生成未完成分段并拼接"）。分段本身
    不动，用户点一下继续就行。
    """
    reset = 0
    for path in PROJECTS_DIR.glob("*.json"):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        generation = project.get("generation") or {}
        plan = project.get("plan_status") or {}
        dirty = False
        if str(generation.get("status") or "") in {"queued", "running", "cancelling"}:
            project["generation"] = {"status": "idle", "progress": 0.0,
                                     "message": "上次生成被中断（软件重启过），继续点「生成未完成分段并拼接」即可",
                                     "active_index": None}
            dirty = True
        if str(plan.get("state") or "") in {"queued", "running"}:
            done = sum(1 for item in project.get("segments") or [] if item.get("status") == "done")
            project["plan_status"] = {"state": "cancelled" if not (project.get("segments") or [])
                                       else "done", "done": done,
                                       "total": len(project.get("segments") or []),
                                       "message": "上次 AI 拆段被中断，可以再点一次"}
            project["plan_cancel"] = True
            dirty = True
        # 排队中的「重跑本段」是内存里的线程列表，软件一关就没了 —— 留 JSON 里的话，
        # 界面上那一段会永远显示"排队中"、按钮点不动。启动时清掉，用户重新点一次即可。
        if project.get("queued_reruns"):
            project["queued_reruns"] = []
            dirty = True
        if dirty:
            atomic_json_write(path, project)
            reset += 1
    return reset


def _project_path(project_id: str) -> Path:
    return PROJECTS_DIR / f"{project_id}.json"


def _segment_id(project_id: str, index: int, context_index: int) -> str:
    """Stable display identity that, unlike the display index, never changes on insert."""
    return uuid.uuid5(uuid.NAMESPACE_URL,
                      f"longstory:{project_id}:{index}:{context_index}").hex[:16]


def _segment_mode(value: Any) -> str:
    mode = str(value or "chain").strip().lower()
    return mode if mode in SEGMENT_MODES else "chain"


def _segment_duration(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        seconds = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    if not int(MIN_SEGMENT_SECONDS) <= seconds <= int(MAX_SEGMENT_SECONDS):
        return None
    return seconds


def _migrate_project(project: dict[str, Any]) -> dict[str, Any]:
    """Add stable segment metadata without changing the legacy graph defaults.

    Existing projects had only a mutable display ``index``. Their original
    Motion-Context filenames used that same number, so the first migration
    pins ``context_index`` to the original index. Later inserts get a new high
    context index and never renumber an existing context file.
    """
    segments = [item for item in project.get("segments") or [] if isinstance(item, dict)]
    segments.sort(key=lambda item: (int(item.get("index") or 0), len(str(item.get("segment_id") or ""))))
    reserved_context = {
        int(item.get("context_index"))
        for item in segments
        if str(item.get("context_index") or "").isdigit() and int(item.get("context_index")) >= 1
    }
    next_context = max(reserved_context | {0, len(segments)}) + 1
    seen_context: set[int] = set()
    used_ids: set[str] = set()
    for position, item in enumerate(segments, start=1):
        item["index"] = position
        raw_context = item.get("context_index")
        context_index = int(raw_context) if str(raw_context or "").isdigit() else position
        if context_index < 1 or context_index in seen_context:
            while next_context in reserved_context or next_context in seen_context:
                next_context += 1
            context_index = next_context
            next_context += 1
        item["context_index"] = int(context_index)
        seen_context.add(int(context_index))
        segment_id = str(item.get("segment_id") or "").strip()
        if not segment_id or segment_id in used_ids:
            segment_id = _segment_id(str(project.get("id") or "project"), position, int(context_index))
        item["segment_id"] = segment_id
        used_ids.add(segment_id)
        item["mode"] = _segment_mode(item.get("mode"))
        item["duration"] = _segment_duration(item.get("duration"))
    project["segments"] = segments
    # The former context-noise experiment is retired. Projects that opted in
    # while testing fall back to the proven legacy relay graph.
    project["chain_engine"] = "legacy"
    return project


def load_project(project_id: str) -> dict[str, Any]:
    path = _project_path(project_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        return _migrate_project(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"项目文件损坏：{exc}") from exc


def save_project(project: dict[str, Any]) -> dict[str, Any]:
    _migrate_project(project)
    project["updated_at"] = time.time()
    atomic_json_write(_project_path(project["id"]), project)
    return project


def _refresh_partial_plan(project: dict[str, Any]) -> None:
    if (project.get("plan_status") or {}).get("state") != "partial":
        return
    segments = project.get("segments") or []
    failed = [str(item["index"]) for item in segments if item.get("plan_error")]
    message = ("第 " + "、".join(failed) + " 段需完善，其他段落已保留") if failed else "分段提示词已就绪"
    project["plan_status"].update(state="partial" if failed else "done",
                                  done=len(segments) - len(failed), message=message)
    project["plan_note"] = message if failed else ""


def _new_project(name: str, mode: str, story: str) -> dict[str, Any]:
    now = time.time()
    preset = PRESETS["drama"]
    return {
        "id": uuid.uuid4().hex[:12],
        "name": (name or "未命名长片").strip()[:60],
        "mode": "drama",
        "chain_engine": "legacy",
        "story": story or "",
        "segment_seconds": 8.0,
        "aspect": "16:9",
        "resolution": "480p",
        # 旧项目质量字段仅作兼容保留，实际生成统一由 h3 参数选择融合采样。
        # 没存过这个字段的老项目也按均衡版走；想更快可以在右侧面板切剪枝版。
        "video_quality": "balanced",
        "h3": normalize_h3({"two_pass": False}),
        "steps": int(preset["steps"]),
        "lora_strength": 1.0,
        "refs": {"images": [], "audios": []},
        "segments": [],
        "created_at": now,
        "updated_at": now,
        "generation": {"status": "idle", "progress": 0.0, "message": "", "active_index": None},
        "output_name": "",
    }


def _preset(project: dict[str, Any]) -> dict[str, Any]:
    return PRESETS.get(str(project.get("mode") or "drama"), PRESETS["drama"])


def _quality(project: dict[str, Any]) -> str:
    value = str(project.get("video_quality") or "balanced").strip().lower()
    return value if value in VIDEO_QUALITIES else "balanced"


def _steps(project: dict[str, Any]) -> int:
    """步数：用户选过就用用户选的，没选过（老项目）回落到本题材的推荐步数。"""
    fallback = int(_preset(project)["steps"])
    try:
        value = int(project.get("steps") or fallback)
    except (TypeError, ValueError):
        return fallback
    return value if value in ALLOWED_STEPS else fallback


def _lora_strength(project: dict[str, Any]) -> float:
    try:
        value = float(project.get("lora_strength", 1.0))
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, min(2.0, value))


def _unload_after_shot() -> bool:
    """每段之间要不要卸载模型：读的是全软件共用那一份设置。"""
    try:
        return bool(_settings().get("unload_model_after_shot", False))
    except Exception:  # noqa: BLE001 - 读不到设置就按关闭处理（保持原来更快的行为）
        return False


def _ref_images(project: dict[str, Any]) -> list[Path]:
    items = project.get("refs", {}).get("images", [])
    return [Path(item["path"]) for item in items if Path(item["path"]).is_file()][:MAX_REF_IMAGES]


def _ref_audios(project: dict[str, Any]) -> list[Path]:
    items = project.get("refs", {}).get("audios", [])
    return [Path(item["path"]) for item in items if Path(item["path"]).is_file()][:MAX_REF_AUDIOS]


# ---------------------------------------------------------------- ComfyUI

def _settings() -> dict[str, Any]:
    from .comfy import comfy_client  # 局部导入：避免模块级循环依赖

    return comfy_client.settings()


def _comfy_url() -> str:
    return str(_settings().get("comfy_url") or "http://127.0.0.1:8188").rstrip("/")


def _copy_input(path: Path, prefix: str) -> str:
    input_dir = Path(_settings().get("comfy_input_dir")
                     or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "input"))
    input_dir.mkdir(parents=True, exist_ok=True)
    name = f"ls_{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}{path.suffix.lower()}"
    shutil.copy2(path, input_dir / name)
    return name


def _copy_input_voice(path: Path, prefix: str) -> str:
    """参考音色送进 ComfyUI 之前，先剪掉开头那段静音/气声底噪。

    做法是挂上去之前先跑一遍
        silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15
    再喂给 ComfyUI。第 1 段是从零起手（不走接力），H3 会把参考音频开头那 0.2~0.4 秒的
    lead-in 在成片开头"再演一遍"——听感就是我们看到的吸气声/半句残音。剪掉参考音频的
    lead-in，成片开头就干净了；第 2 段起是接着上一段的 latent 续写，本来就没有这个问题。
    处理失败就退回原文件，绝不能让参考音色用不了。
    """
    input_dir = Path(_settings().get("comfy_input_dir")
                     or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "input"))
    input_dir.mkdir(parents=True, exist_ok=True)
    name = f"ls_{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.wav"
    target = input_dir / name
    try:
        result = subprocess.run(
            [str(FFMPEG), "-y", "-v", "error", "-i", str(path), "-af",
             "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15",
             "-map_metadata", "-1", "-c:a", "pcm_s16le", str(target)],
            capture_output=True, timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:  # noqa: BLE001 - 处理失败就退回原文件
        result = None
    if result is not None and result.returncode == 0 and target.is_file() and target.stat().st_size > 0:
        return name
    target.unlink(missing_ok=True)
    return _copy_input(path, prefix)


def _submit(workflow: dict[str, Any]) -> str:
    release_local_models_before_video()
    def post_prompt():
        return requests.post(f"{_comfy_url()}/api/prompt", json={"prompt": workflow}, timeout=60)

    try:
        response = post_prompt()
    except requests.ConnectionError as exc:
        # ComfyUI 可能刚被前一次大模型任务带崩，或还在启动。先自动拉起一次，
        # 避免把原始 8188 Connection refused 直接甩到分段状态里。
        from .comfy import comfy_client

        connected, message = comfy_client.reconnect()
        if not connected:
            raise RuntimeError(f"ComfyUI 未能启动：{message}") from exc
        response = post_prompt()
    if response.status_code >= 400:
        raise RuntimeError(f"ComfyUI 提交失败（{response.status_code}）：{response.text[:300]}")
    prompt_id = (response.json() or {}).get("prompt_id")
    if not prompt_id:
        raise RuntimeError("ComfyUI 没有返回 prompt_id")
    from .render_progress import render_progress
    prefix = str(workflow.get("92", {}).get("inputs", {}).get("filename_prefix") or "")
    owner_id = prefix.removeprefix("longstory_").rsplit("_", 1)[0] if prefix.startswith("longstory_") else ""
    render_progress.register(str(prompt_id), workflow, (f"longstory:{owner_id}", owner_id))
    return str(prompt_id)


def _interrupt(prompt_id: str | None = None) -> None:
    """让 ComfyUI 中断**自己这一条**提示词；不传 prompt_id 就只释放模型（不做全局中断）。

    重要：ComfyUI 的 /interrupt 不带 prompt_id 时是"全局中断"，会把当时正在跑的任何任务打断 ——
    别的模块（超清重塑 / 基础视频 / 数字人）正在渲染时，长篇剧情这边点取消就会误伤它们。
    所以这里只在明确知道自己的 prompt_id 时才中断。
    """
    try:
        if prompt_id:
            requests.post(f"{_comfy_url()}/interrupt", json={"prompt_id": prompt_id}, timeout=5)
    except requests.RequestException:
        pass
    try:
        requests.post(f"{_comfy_url()}/free", json={"unload_models": True, "free_memory": False}, timeout=10)
    except requests.RequestException:
        pass


def _is_stopping(project: dict[str, Any]) -> bool:
    """用户点过"停止生成"没有：cancelling = 正在停，cancelled = 已经停住。"""
    return str(project.get("generation", {}).get("status") or "") in {"cancelling", "cancelled"}


def _take_queued_reruns(project_id: str) -> list[int]:
    """取走"排队中的单独重跑本段"请求（用户在上一段还在跑的时候点的），按点击顺序返回。"""
    with _LOCK:
        project = load_project(project_id)
        queue = [int(value) for value in (project.get("queued_reruns") or [])]
        if queue:
            project["queued_reruns"] = []
            save_project(project)
    return queue


def _finish_cancelled(project_id: str, project: dict[str, Any] | None = None) -> None:
    """把项目状态落成"已停止生成"（保留已完成的段落与进度）。"""
    current = project if project is not None else load_project(project_id)
    progress = float((current.get("generation") or {}).get("progress") or 0.0)
    # 点停止 = 这个项目整个停下来：还在排队的"重跑本段"必须一起清掉，
    # 否则停了以后队列里的段还会自己接着跑（用户实测过的 bug）。
    current["queued_reruns"] = []
    current["generation"] = {"status": "cancelled", "progress": round(progress, 1),
                             "message": "已停止生成", "active_index": None}
    save_project(current)


def _wait_for_video(prompt_id: str, project_id: str) -> Path:
    output_dir = Path(_settings().get("comfy_output_dir")
                      or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "output"))
    deadline = time.time() + int(_settings().get("comfy_timeout") or 7200)
    while time.time() < deadline:
        # 必须每次重新读盘：点"停止生成"改的是项目文件里的状态。以前这里只看进函数时那份内存
        # 副本，所以取消要等这一整段跑完才被发现 —— 用户看到的就是"点了停止还在继续生成"。
        if _is_stopping(load_project(project_id)):
            _interrupt(prompt_id)
            raise RuntimeError("已取消")
        try:
            response = requests.get(f"{_comfy_url()}/history/{prompt_id}", timeout=30)
            entry = (response.json() or {}).get(prompt_id) if response.ok else None
        except (requests.RequestException, ValueError):
            entry = None
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error" or status.get("completed") is False:
                from .comfy import workflow_failure_message
                raise RuntimeError(workflow_failure_message("长篇剧情", status))
            for node_output in (entry.get("outputs") or {}).values():
                if not isinstance(node_output, dict):
                    continue
                # core SaveVideo 把结果放在 images 键里，VHS 放在 gifs 里，两个都要看
                for key in ("videos", "gifs", "images"):
                    for item in node_output.get(key) or []:
                        if not isinstance(item, dict) or not item.get("filename"):
                            continue
                        candidate = output_dir / str(item.get("subfolder") or "") / str(item["filename"])
                        if candidate.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"} and candidate.exists():
                            if candidate.stat().st_size > 0:
                                return candidate
        time.sleep(2)
    raise TimeoutError("等待长片分段生成超时")


# ---------------------------------------------------------------- 分段注入

def _safe_prompt(text: str) -> str:
    """给"用户手写/手改的提示词"用：能按六段结构解析就规范化，解析不了就原样用。

    用户明确要求"分段提示词可以手改"，所以生成/保存这两条路**绝不因为格式拦人** ——
    H3 本来就同时接受官方六段结构和自由文本。（AI 拆段那条路仍然严格校验，
    那里的六段结构是"成片不出字幕/不出乱语音"的前提。）
    """
    raw = str(text or "").strip()
    if not raw:
        return raw
    try:
        return single_prompt(raw)
    except ValueError:
        return raw


def prompt_has_dialogue(prompt: str) -> bool:
    """提示词里有没有真台词（<d>[语言] …</d>）。"""
    return bool(re.search(r"<d>\s*\[", str(prompt or "")))


def strip_audio_refs(prompt: str) -> str:
    """去掉提示词里对参考音频的引用，但保留角色定义行。

    不挂音色参考的时候必须一起去掉，否则提示词还在说"声线参考 <Audio 1>"，
    跟实际喂进去的东西对不上（条件节点那边也没有对应音频）。
    """
    lines: list[str] = []
    for line in str(prompt or "").splitlines():
        if re.match(r'^\s*<Audio\s+\d+>\s*[:：]', line):
            continue
        line = re.sub(
            r'[；;]?\s*音色参考\s*<Audio\s+\d+>[^。\n]*。?',
            '',
            line,
        )
        line = re.sub(r'<Audio\s+\d+>', '', line)
        line = re.sub(r'[ \t]+([，。；])', r'\1', line)
        lines.append(line)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines))


def drop_silent_voice_refs(prompt: str, audio_names: list[str]) -> tuple[list[str], str]:
    """Keep only voices used by roles that actually speak in this segment.

    The speech markers are repaired from literal ``<d>`` dialogue before this
    function is called. This remains prompt-driven rather than semantic role
    recognition: if the text model binds the wrong ``<Audio N>`` number to the
    speaking Subject, no filename heuristic can infer the intended person.
    """
    if not audio_names or not prompt:
        return audio_names, prompt
    pieces = re.split(r'(<d>.*?</d>)', prompt, flags=re.S | re.I)
    metadata = ''.join(pieces[::2])
    referenced = {int(value) for value in re.findall(r'<Audio\s+(\d+)>', metadata)}
    section = re.search(
        r'(?ims)^\s*subject_definitions\s*[:：](.*?)(?=^\s*'
        r'(?:summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)'
        r'\s*[:：]|\Z)',
        metadata,
    )
    definitions = section[1] if section else metadata.split('summary:', 1)[0]
    speaking: set[int] = set()
    silent: set[int] = set()
    for block in re.split(r'(?m)(?=^[ \t]*<Subject\s+\d+>)', definitions):
        if not re.match(r'\s*<Subject\s+\d+>', block):
            continue
        refs = {int(value) for value in re.findall(r'<Audio\s+(\d+)>', block)}
        if '不开口说话' in block:
            silent |= refs
        elif '开口说话' in block:
            speaking |= refs
    available = set(range(1, len(audio_names) + 1))
    drop = ((silent - speaking) | (available - referenced if referenced else set())) & available
    if not drop:
        return audio_names, prompt
    kept = [value for value in range(1, len(audio_names) + 1) if value not in drop]
    mapping = {old: new for new, old in enumerate(kept, start=1)}
    dropped_tag = "__AUDIO_DROPPED__"

    def rewrite(match: re.Match) -> str:
        old = int(match.group(1))
        return f"<Audio {mapping[old]}>" if old in mapping else dropped_tag

    for i in range(0, len(pieces), 2):
        lines: list[str] = []
        for line in pieces[i].splitlines(keepends=True):
            standalone = re.match(r'^\s*<Audio\s+(\d+)>\s*[:：]', line)
            if standalone and int(standalone[1]) in drop:
                continue
            line = re.sub(
                r'音色参考\s*<Audio\s+(\d+)>[^。\n]*。?',
                lambda match: '' if int(match[1]) in drop else match[0],
                line,
            )
            lines.append(line)
        text = ''.join(lines)
        text = re.sub(r'<Audio\s+(\d+)>', rewrite, text)
        text = re.sub(r'使用\s*' + dropped_tag + r'\s*作为音色参考', '不使用音色参考', text)
        text = text.replace(dropped_tag, '')
        text = re.sub(r'(?m)^\s*<Audio\s*>\s*[:：][^\n]*$\n?', '', text)
        text = re.sub(r'[ \t]+([，。；])', r'\1', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        pieces[i] = text
    return [audio_names[value - 1] for value in kept], ''.join(pieces)


def repair_speech_marks(prompt: str) -> str:
    """Shared planner/submission repair; literal dialogue remains unchanged."""
    return repair_speech_prompt(prompt)


def audio_refs_for_prompt(prompt: str, audio_names: list[str]) -> tuple[list[str], str]:
    """Compute the exact voice refs sent by both UI state and the H3 workflow."""
    repaired = repair_speech_marks(prompt)
    if not audio_names:
        return [], strip_audio_refs(repaired)
    if not prompt_has_dialogue(repaired):
        return [], strip_audio_refs(repaired)
    return drop_silent_voice_refs(repaired, audio_names)


def story_line_text(value: str) -> str:
    """把大纲 lines 里的一项还原成"纯台词"。

    AI 经常照抄官方格式，写成 `<d>[男主] 现在认输，还来得及。</d>` 或
    `[Chinese]孔明，今日你休想走出此帐！`。校验必须先把外壳脱掉再比对，
    否则会把**正确的台词**当成"故事里没有的台词"拦下来（用户连续遇到两次）。
    """
    text = str(value or "")
    fenced = re.search(r'<d>(.*?)</d>', text, re.S)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    text = re.sub(r'^\[[^\]\n]{1,24}\]\s*', '', text)      # [男主] / [Chinese] / [司马懿]
    return text.strip('“”"\' \t')


def match_story_line(text: str, story_lines: dict[str, str]) -> str | None:
    """把模型写的一句台词对回故事里的原句（允许差一两个字/标点）。"""
    key = dialogue_key(text)
    if not key:
        return None
    if key in story_lines:
        return story_lines[key]
    # 标点或个别字不同：用"包含"关系找唯一候选，找到就用故事原句（后面按原句强校验）
    hits = [line for line_key, line in story_lines.items()
            if len(line_key) >= 4 and (line_key in key or key in line_key)]
    return hits[0] if len(hits) == 1 else None


def _log_head_clean(project_id: str, index: int, text: str) -> None:
    """把"第 1 段开头残音清理"的结果写进日志，方便事后对账（窗口输出看不到时用）。"""
    try:
        folder = LONGSTORY_DIR / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(folder / "head_clean.log", "a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {project_id} 第{index}段 {text}\n")
    except Exception:  # noqa: BLE001 - 日志写不进去不影响出片
        pass


def clean_first_segment_head(video: Path, project_id: str, index: int) -> float | None:
    """第 1 段成片后，把开头那点气声/半字残音清掉。

    模型偶尔会在开口前先吐一口气（用户遇到两次）。第 2 段起开头是接力来的，
    动它会破坏接缝，所以只处理第 1 段。
    文件可能还被引擎占着（刚写完），所以失败后等一会儿再试几次。
    """
    last_error = ""
    for attempt in range(4):
        try:
            removed = clean_leading_fragment(video)
            if removed is not None:
                _log_head_clean(project_id, index, f"已清理 0~{removed:.2f}s")
                print(f"[longstory] 第 1 段开头残音已清理（0~{removed:.2f}s）", flush=True)
            else:
                _log_head_clean(project_id, index, "检测正常，无需清理")
            return removed
        except Exception as exc:  # noqa: BLE001 - 清理失败不影响出片
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 + attempt * 1.5)
    _log_head_clean(project_id, index, f"清理失败（{last_error}）")
    print(f"[longstory] 第 1 段开头残音清理失败：{last_error}", flush=True)
    return None


def run_audio_guard(action, *, attempts: int = 4, delay: float = 1.5):
    """跑一次音频兜底（段首杂音/无台词段人声）。

    刚生成完的视频文件可能还被引擎占着，压音会失败 —— 所以失败后等一会儿重试几次，
    把最后一次的异常抛给调用方去记日志（否则就是"什么都没发生"，用户还会听到那句杂音）。
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(delay + attempt * delay)
    raise RuntimeError(f"{type(last_error).__name__}: {last_error}" if last_error else "未知错误")


def _segment_at(project: dict[str, Any], index: int) -> dict[str, Any] | None:
    return next((item for item in project.get("segments") or []
                 if int(item.get("index") or 0) == int(index)), None)


def _previous_segment(project: dict[str, Any], index: int) -> dict[str, Any] | None:
    ordered = sorted(project.get("segments") or [], key=lambda item: int(item.get("index") or 0))
    position = next((position for position, item in enumerate(ordered)
                     if int(item.get("index") or 0) == int(index)), -1)
    if position > 0:
        return ordered[position - 1]
    if position < 0:
        earlier = [item for item in ordered if int(item.get("index") or 0) < int(index)]
        return earlier[-1] if earlier else None
    return None


def _extract_tail_frame(project: dict[str, Any], segment: dict[str, Any]) -> str:
    """Copy the real last frame of the preceding delivered video into ComfyUI input."""
    video = Path(str(segment.get("video_path") or ""))
    if not video.is_file():
        raise RuntimeError("上一段还没有可用的成片，无法提取尾帧")
    input_dir = Path(_settings().get("comfy_input_dir")
                     or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "input"))
    input_dir.mkdir(parents=True, exist_ok=True)
    name = f"ls_tail_{project['id']}_{int(segment.get('index') or 0):03d}_{uuid.uuid4().hex[:8]}.png"
    target = input_dir / name
    result = subprocess.run(
        [str(FFMPEG), "-y", "-v", "error", "-sseof", "-0.20", "-i", str(video),
         "-frames:v", "1", "-update", "1", "-q:v", "2", str(target)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"提取上一段尾帧失败：{result.stderr[-180:]}")
    return name


def _inject_segment(project: dict[str, Any], *, segment: dict[str, Any] | None = None,
                    index: int | None = None, prompt: str, duration: float,
                    seed: int, image_names: list[str], audio_names: list[str]) -> dict[str, Any]:
    """把一段提示词、素材和接力索引注进 H3 接力工作流。"""
    from .comfy import (ASPECT_RATIOS, RESOLUTIONS, apply_four_step_acceleration,
                        apply_model_unload_policy, apply_video_quality)
    from .style_lora import is_acceleration_lora

    if segment is None:
        segment = _segment_at(project, int(index or 0))
    if segment is None:
        segment = {"index": int(index or 1), "context_index": int(index or 1),
                   "mode": "chain", "duration": None}
    index = int(segment.get("index") or index or 0)
    mode = _segment_mode(segment.get("mode"))
    previous = _previous_segment(project, index)
    is_chain = mode == "chain" and previous is not None
    workflow = json.loads(read_resource_text(WORKFLOW_CONTINUE if is_chain else WORKFLOW_FIRST))
    preset = _preset(project)
    factor = 1.25 if project.get("mode") == "drama" else 1.5
    base = RESOLUTIONS.get(str(project.get("resolution") or "480p"), RESOLUTIONS["480p"])
    steps = _steps(project)

    # The legacy workflow defaults to Ref2VA. Independent multi-reference and
    # tail-first clips use the same first-segment graph but no loaded context.
    if not is_chain and mode == "tail_first" and previous is not None:
        tail_name = _extract_tail_frame(project, previous)
        workflow["939"] = {
            "inputs": {"image": tail_name},
            "class_type": "LoadImage",
            "_meta": {"title": "上一段真实尾帧"},
        }
        workflow["154"]["inputs"]["first_frame"] = ["939", 0]
        workflow["154"]["inputs"]["task_type"] = "auto"

    # 参考图：工作流里固定 3 个槽位，超出的用自建 LoadImage 节点补；
    # 没提供的槽位必须整条拆掉，否则 LoadImage 拿到空路径会直接抛 av 错误（实测）。
    for position, node_id in enumerate(("137", "142", "143")):
        if node_id not in workflow:
            continue
        if position < len(image_names):
            workflow[node_id]["inputs"]["image"] = image_names[position]
        else:
            workflow.pop(node_id, None)
            workflow["154"]["inputs"].pop(f"ref_images.ref_image_{position}", None)
    for position in range(3, len(image_names)):
        node_id = str(890 + position)
        workflow[node_id] = {
            "inputs": {"image": image_names[position]},
            "class_type": "LoadImage",
            "_meta": {"title": f"长片参考图 {position + 1}"},
        }
        workflow["154"]["inputs"][f"ref_images.ref_image_{position}"] = [node_id, 0]
    # 参考音色（可选）：临时挂 LoadAudio 节点，接到条件节点的 ref_audios 槽位上。
    # 只有**这一段真的有台词**（提示词里带 <d>…</d>）才挂 —— 见下面的说明。
    #
    # 本段没有台词时不能挂：模型拿到"有人在说话"的参考音频就会自己开口，
    # 即兴编出提示词里没有的台词。《地下打拳》（动作模式）实测：
    #   第 1 段没写台词，成片里冒出"现在认输还来得及"；
    #   第 2 段更离谱，冒出"废话太多了"+"主之灯段时期的机器人"（后半句就是用户听到的乱说话）。
    # 武戏这条链本来就不挂音频参考，这里保持一致。
    if audio_names and not prompt_has_dialogue(prompt):
        audio_names = []
        prompt = strip_audio_refs(prompt)
    # Re-assert explicit story bindings first (without guessing ambiguous
    # mappings), then send only voices bound to roles that actually speak.
    # Speech marks are rebuilt from literal <d> dialogue first; UI state uses
    # this same helper so the checkbox area matches the submitted graph.
    prompt = prepare_audio_prompt(project, prompt)
    audio_names, prompt = audio_refs_for_prompt(prompt, audio_names)
    for position, audio_name in enumerate(audio_names):
        node_id = str(880 + position)
        workflow[node_id] = {
            "inputs": {"audio": audio_name},
            "class_type": "LoadAudio",
            "_meta": {"title": f"长片角色音色 {position + 1}"},
        }
        workflow["154"]["inputs"][f"ref_audios.ref_audio_{position}"] = [node_id, 0]

    # T8 currently hard-disables the Hybrid keyframe+reference ordering used
    # by this ComfyUI build. Tail-first therefore runs as pure I2VA: the real
    # previous tail frame is the first frame and no extra image/audio media is
    # attached to the conditioning node.
    if mode == "tail_first":
        for key in list(workflow["154"]["inputs"]):
            if not (key.startswith("ref_images.ref_image_")
                    or key.startswith("ref_audios.ref_audio_")):
                continue
            connection = workflow["154"]["inputs"].pop(key)
            if isinstance(connection, list) and connection:
                old_id = str(connection[0])
                if old_id != "939" and workflow.get(old_id, {}).get("class_type") in {"LoadImage", "LoadAudio"}:
                    workflow.pop(old_id, None)
        image_names = []
        audio_names = []
        prompt = strip_audio_refs(repair_speech_marks(prompt))

    # 提交给模型前统一纠正"开口说话 / 不开口说话"标记：被要求说话却没有台词时，
    # 模型会即兴乱编语音（用户实测的"人物乱说话"），这里按"有没有 <d> 台词"把标记钉死。
    # 注意：这里写的秒数**就是用户要的每段秒数**，别自作主张多要 ——
    # （MiniMaxH3FiniteSegmentFinalize 同样是"要多少生成多少"），
    # 接龙段开头那 22 帧重叠由节点剪掉，每段自然比标称短约 0.92 秒。
    # 曾经"把被剪掉的 22 帧补回来"（多要 0.92 秒）⇒ 模型多出空档，会冒出一个莫名其妙的音节
    # （《外星人对话》第 4 段实测，whisper 听成 "SARS"），已改回上面的写法。
    workflow["138"]["inputs"]["value"] = voice_reference_prompt(
        repair_speech_marks(prompt), bool(audio_names))
    workflow["132"]["inputs"]["value"] = float(duration)
    workflow["129"]["inputs"]["noise_seed"] = int(seed)
    # 没有任何参考素材时必须走 T2VA：条件节点对 Ref2VA 有硬校验
    # （"REF2VA requires at least one reference media input"，实测报错）。
    workflow["154"]["inputs"]["task_type"] = (
        "I2VA" if mode == "tail_first"
        else "Ref2VA" if (image_names or audio_names) else "T2VA"
    )
    workflow["115"]["inputs"]["aspect_ratio"] = ASPECT_RATIOS.get(str(project.get("aspect") or "16:9"),
                                                                  ASPECT_RATIOS["16:9"])
    workflow["115"]["inputs"]["megapixels"] = round(base * factor, 3)
    workflow["153"]["inputs"]["video_steps"] = steps
    workflow["153"]["inputs"]["audio_steps"] = steps
    workflow["154"]["inputs"]["add_source_as_reference"] = bool(preset["add_source_as_reference"])

    # LoRA：题材 LoRA 在前，保留工作流自带的 turbo
    lora_inputs = workflow["151"]["inputs"]
    turbo = None
    for key in list(lora_inputs):
        if isinstance(lora_inputs[key], dict) and "turbo" in str(lora_inputs[key].get("lora", "")).lower():
            turbo = lora_inputs.pop(key)
    for slot, (lora, strength) in enumerate(preset["loras"], start=1):
        lora_inputs[f"lora_{slot}"] = {"on": True, "lora": lora, "strength": float(strength)}
    if turbo:
        lora_inputs[f"lora_{len(preset['loras']) + 1}"] = turbo

    workflow["92"]["inputs"]["filename_prefix"] = f"longstory_{project['id']}_{index:03d}"
    context_prefix = f"{CONTEXT_DIR}/{project['id']}/clip"
    context_index = int(segment.get("context_index") or index)
    if not is_chain:
        workflow["160"]["inputs"].update({"filename_prefix": context_prefix, "clip_index": context_index})
    else:
        previous_context_index = int(previous.get("context_index") or previous.get("index") or 0)
        workflow["200"]["inputs"].update({
            "latent_path": context_slot(project["id"], previous_context_index),
            "clip_index": previous_context_index,
        })
        workflow["203"]["inputs"].update({
            "filename_prefix": context_prefix,
            "clip_index": context_index,
        })
        # Keep the decoded context head that the video trim discards. It is
        # already generated: no extra model pass, and provides real AV overlap.
        workflow["910"] = {"class_type": "SaveAudio", "inputs": {
            "audio": ["121", 0], "filename_prefix": f"h3_context/longstory/{project['id']}/audio_{index:03d}"}}

    # 视频质量 / 加速步数 / 加速 LoRA 强度 / 镜头间卸载模型：直接复用别的模块那一套注入，
    # 所以长片里的"满血版""4步"和别处是同一个意思。质量要先换主模型，四步 LoRA 才认得对。
    workflow = apply_video_quality(workflow, _quality(project))
    workflow = apply_four_step_acceleration(workflow, steps)
    for key, slot in list(workflow["151"]["inputs"].items()):
        if (isinstance(slot, dict) and key.startswith("lora_")
                and is_acceleration_lora(slot.get("lora"))):
            slot["strength"] = _lora_strength(project)
    workflow = adapt_h3_graph(workflow, project_h3(project), relay=True)
    if mode == "chain" and workflow["125"]["class_type"] == "SelfLiftH3Sampler":
        # Keep first-pass motion on the native grid. Only the second pass
        # follows the previous final-resolution frames.
        workflow["125"]["inputs"]["relay_native_low"] = True
    return apply_model_unload_policy(workflow, _unload_after_shot())


def _segment_preview(project: dict[str, Any], index: int, video: Path) -> Path:
    """Show the same story seam stabilization used by composition, on a copy."""
    ordered = sorted(project.get("segments") or [], key=lambda item: int(item.get("index") or 0))
    position = next((position for position, item in enumerate(ordered)
                     if int(item.get("index") or 0) == int(index)), -1)
    if position > 0:
        previous_segment = ordered[position - 1]
    elif position < 0:
        earlier = [item for item in ordered if int(item.get("index") or 0) < int(index)]
        previous_segment = earlier[-1] if earlier else None
    else:
        previous_segment = None
    if previous_segment is None:
        return video
    raw_previous = str(previous_segment.get("video_path") or "")
    if not raw_previous or not Path(raw_previous).is_file():
        return video
    paths = [Path(raw_previous), video]
    key = uuid.uuid5(uuid.NAMESPACE_URL, f"{project['id']}:{index}").hex
    with _LOCK:
        lock = _SEGMENT_PREVIEW_LOCKS.setdefault(key, threading.Lock())
    try:
        with lock:
            def signature():
                return [{"path": str(path.resolve()), "mtime_ns": path.stat().st_mtime_ns,
                         "bytes": path.stat().st_size} for path in paths]

            source = signature()
            project_key = uuid.uuid5(uuid.NAMESPACE_URL, str(project["id"])).hex
            directory = OUT_DIR / "segment_previews" / project_key / f"{index:03d}"
            stamp = directory / "preview_source.json"
            corrected = directory / "segment_002_stable.mp4"
            try:
                cached = json.loads(stamp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            if cached.get("version") == 1 and cached.get("source") == source:
                if not cached.get("corrected"):
                    return video
                if corrected.is_file():
                    return corrected
            from .relay_color import stabilize_relay
            result = stabilize_relay(paths, directory, str(FFMPEG), strategy="story")[-1]
            if signature() != source:
                return video  # A concurrent rerun changed a source; never cache stale output.
            atomic_json_write(stamp, {"version": 1, "source": source,
                                      "corrected": result != video})
            return result
    except Exception as exc:  # The preview must remain playable if correction fails.
        _log_error(f"longstory segment {index} preview stabilization", exc)
        return video


def _prune_segment_previews(project_id: str) -> None:
    """Discard only derived previews when their story project is cleared/deleted."""
    base = OUT_DIR / "segment_previews"
    directory = base / uuid.uuid5(uuid.NAMESPACE_URL, str(project_id)).hex
    try:
        if (directory.is_symlink() or directory.is_junction()
                or not directory.resolve().is_relative_to(base.resolve())):
            raise ValueError("Unexpected story preview cache path")
        if directory.is_dir():
            shutil.rmtree(directory)
    except (OSError, ValueError) as exc:
        _log_error("longstory preview cache cleanup", exc)


def _concat_segments(parts: list[Path], out_path: Path, audio_contexts=None,
                     modes: list[str] | None = None) -> None:
    """局部接缝稳色 + 续接段首帧修正；用视频帧时钟重新拼接原生音轨。"""
    from .relay_color import stabilize_relay
    from .story_concat import concat_native

    # 续接段（第 2 段起）的第 0 帧偶尔是模型起手的"另一版画面"——亮闪或黑一下。
    # 这个函数早就写好了，但一直没人调用（全后端搜不到调用处），所以用户反复反馈
    # "镜头 3 开头还是闪"。这里接上：只在确实偏移（|全帧亮度差| > 1.5）的段动手。
    work_dir = OUT_DIR / "color_stabilized" / out_path.stem
    try:
        # Independent / tail-first cuts are real edits. Stabilizing across those
        # cuts would soften or shift the incoming shot, so stabilize only each
        # contiguous legacy-chain run.
        labels = modes or ["chain"] * len(parts)
        stabilized: list[Path] = []
        run_start = 0
        while run_start < len(parts):
            run_end = run_start + 1
            while (labels[run_start] == "chain" and run_end < len(parts)
                   and labels[run_end] == "chain"):
                run_end += 1
            group = list(parts[run_start:run_end])
            for part in group[1:]:
                try:
                    fix_first_frame_offset(part)
                except Exception:  # noqa: BLE001 - correction must not block composition
                    pass
            if len(group) == 1:
                stabilized.extend(group)
            else:
                group_dir = work_dir / f"run_{run_start + 1:03d}"
                stabilized.extend(stabilize_relay(group, group_dir, str(FFMPEG), strategy="story"))
            run_start = run_end
    except Exception as exc:
        # Preserve a diagnostic instead of silently hiding color-processing failures.
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "color_error.txt").write_text(str(exc), encoding="utf-8")
        stabilized = list(parts)
    concat_native(stabilized, out_path, str(FFMPEG), audio_contexts=audio_contexts)


def _first_frame_offset(video: Path, probe: int = 5) -> float | None:
    """量"续接段第 1 帧"比后面几帧亮多少（0~255 的亮度差）；量不出来返回 None。"""
    result = subprocess.run(
        [str(FFMPEG), "-v", "error", "-i", str(video), "-frames:v", str(probe),
         "-vf", "scale=64:36", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    data = np.frombuffer(result.stdout, dtype=np.uint8)
    per_frame = 64 * 36 * 3
    frames = data[: (data.size // per_frame) * per_frame].reshape(-1, 36, 64, 3).astype(np.float32)
    if frames.shape[0] < 3:
        return None
    luma = frames.mean(axis=(1, 2, 3))
    return float(luma[0] - np.median(luma[1:]))


def _first_frame_correction(video: Path, probe: int = 5) -> tuple[list[float], list[float]] | None:
    """算出让"第 0 帧"贴近后面几帧的逐通道增益/偏移（轻偏移用，不改像素结构）。

    克隆法（把第 0 帧换成第 1 帧）能压掉亮闪，但会留下两帧几乎相同 = 41ms 的停顿，
    轻偏移时那一下停顿反而更明显。轻偏移只需要把第 0 帧的亮度和色偏拉到与后面几帧
    一致就够，这里用最小二乘拟合一条 y = gain*x + offset。
    """
    result = subprocess.run(
        [str(FFMPEG), "-v", "error", "-i", str(video), "-frames:v", str(probe),
         "-vf", "scale=64:36", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    data = np.frombuffer(result.stdout, dtype=np.uint8)
    per_frame = 64 * 36 * 3
    frames = data[: (data.size // per_frame) * per_frame].reshape(-1, 36, 64, 3).astype(np.float64)
    if frames.shape[0] < 3:
        return None
    first = frames[0].reshape(-1, 3)
    rest = np.median(frames[1:], axis=0).reshape(-1, 3)
    gains: list[float] = []
    offsets: list[float] = []
    for channel in range(3):
        x, y = first[:, channel], rest[:, channel]
        if x.std() < 1e-6:
            gain = 1.0
        else:
            gain = float(np.clip(np.polyfit(x, y, 1)[0], 0.90, 1.10))
        offset = float(np.clip(y.mean() - gain * x.mean(), -12.0, 12.0))
        gains.append(gain)
        offsets.append(offset)
    return gains, offsets


def fix_first_frame_offset(
    video: Path, threshold: float = 1.5, *, soft_limit: float | None = None
) -> float | None:
    """续接段（第 2 段起）的第 0 帧偶尔和紧随的帧不一致 —— 亮闪或"黑一下"都会出现。

    实测（都是同一套流水线的真实成片）：
      - 《地下打拳》第 2 段第 0 帧 66.8、后面几帧 52.9~55.6（三通道都 +13）→ 开场亮闪；
      - 《地下打拳》第 3 段第 0 帧 41.0、后面几帧 43.5~44.8（-2.8）→ 开场"黑一下"；
      - 而且这不是整体变暗：分块量出来是"背景暗 5~6 级、主体反而亮 4~5 级"，
        所以整体提亮（eq）修不掉 —— 第 0 帧本来就是模型起手的另一版画面。

    做法：**把第 0 帧替换成第 1 帧**（select 丢掉第 0 帧 + tpad 克隆新的第 1 帧）：
    帧数、时间轴、音频全部不变，画面在接缝处连续；代价只是开头有一帧 41ms 的"停顿"，
    在镜头切换处基本看不出来。只对确实偏移（|全帧差| > 1.5）的段动手，正常段完全不动。
    """
    if not video.is_file():
        return None
    offset = _first_frame_offset(video)
    if offset is None or abs(offset) <= threshold:
        return None
    # The same hook is used by uploaded-video upscaling; retain its frame rate.
    from fractions import Fraction
    probe = Path(FFMPEG).with_name("ffprobe.exe" if str(FFMPEG).endswith(".exe") else "ffprobe")
    info = subprocess.run(
        [str(probe), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "json", str(video)],
        capture_output=True, check=True, timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    fps = Fraction(json.loads(info.stdout)["streams"][0]["r_frame_rate"])
    if fps <= 0:
        return None
    temporary = video.with_name(video.stem + ".flashfix.mp4")
    correction = _first_frame_correction(video) if (
        soft_limit is not None and abs(offset) <= soft_limit
    ) else None
    if correction is not None:
        gains, offsets = correction
        # Timeline-enable the RGB correction on frame 0. A split/overlay
        # round trip biases its brightness; a one-frame concat duplicates PTS.
        channels = "".join(
            f"{name}='clip(val*{gain:.6f}+{shift:.4f},0,255)':"
            for name, gain, shift in zip("rgb", gains, offsets)
        ).rstrip(":")
        filters = (
            f"[0:v]lutrgb={channels}:enable='eq(n,0)',setpts=N/({fps}*TB)[out]"
        )
        result = subprocess.run(
            [str(FFMPEG), "-y", "-v", "error", "-i", str(video),
             "-filter_complex", filters, "-map", "[out]", "-map", "0:a?",
             "-r", str(fps), "-fps_mode", "cfr",
             "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
             "-c:a", "copy", str(temporary)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        result = subprocess.run(
            [str(FFMPEG), "-y", "-v", "error", "-i", str(video),
             "-vf", f"select='gte(n,1)',setpts=N/({fps}*TB),tpad=start=1:start_mode=clone,setpts=N/({fps}*TB)",
             "-r", str(fps), "-fps_mode", "cfr",
             "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
             "-c:a", "copy", str(temporary)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    if result.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        return None
    temporary.replace(video)
    return offset


def _output_state(project: dict[str, Any]) -> dict[str, Any]:
    """整片是不是"落后于分段"：任一段的成品比整片新，就说明该重拼一次。

    真实踩坑：有一次生成跑到一半被中断（第 3 段只写了 48 字节），拼接那一步没跑到，
    于是"分段全是新的、整片还是上一版"，用户看到的是旧整片的接缝问题。这里算个标记，
    界面可以直接提示"点只拼接已有分段重拼"，不用靠猜。
    """
    output = Path(str(project.get("output_path") or ""))
    if not output.is_file():
        return {"output_stale": False, "output_version": ""}
    try:
        stat = output.stat()
    except OSError:
        return {"output_stale": False, "output_version": ""}
    output_time = stat.st_mtime
    # 界面拼 ?v= 用的版本号：整片每次重拼都写一个新文件名，极短时间内还可能同名，
    # 所以把 mtime_ns 也带上。URL 一变，播放器才会重新取流（否则会混读新旧两份文件、黑一下）。
    version = f"{output.name}:{stat.st_mtime_ns}"
    newest = 0.0
    for item in project.get("segments") or []:
        if item.get("status") != "done":
            continue
        path = Path(str(item.get("video_path") or ""))
        if not path.is_file():
            continue
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return {"output_stale": bool(project.get("output_timeline_changed")) or newest > output_time + 1.0,
            "output_version": version}


def _timeline_seams(out_path: Path) -> list[float]:
    """从拼接时写的 `.timeline.json` 算出接缝时间（各段时长累加）。没有就返回空。"""
    timeline = out_path.with_suffix(".timeline.json")
    if not timeline.is_file():
        return []
    try:
        entries = json.loads(timeline.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    seams: list[float] = []
    cursor = 0.0
    for entry in entries[:-1]:
        try:
            cursor += float((entry or {}).get("duration") or 0.0)
        except (TypeError, ValueError):
            return []
        if cursor > 0:
            seams.append(round(cursor, 3))
    return seams


def _prune_outputs(project_id: str, keep: Path | None = None) -> int:
    """清掉这个项目以前拼出来的整片（含带时间戳的历次版本）。

    只是"尽力而为"：正在被播放器读的那个文件在 Windows 上删不掉（WinError 32），
    这时就留着，下次拼接/清空时再删 —— 绝不能因为删文件失败影响出片。
    整片的 `.timeline.json`（拼接时写的时间轴）跟着它那一版一起删，别留下孤儿文件。
    保留策略：**当前这一版 + 上一版**。删太干净会出现"播放器正在播的文件被换掉"——
    同一个 URL 先给旧文件的数据、后给新文件的数据，播放器就会黑一下、声音抖一下。
    """
    removed = 0
    candidates = list(OUT_DIR.glob(f"*_{project_id}*.mp4")) \
        + list(OUT_DIR.glob(f"*_{project_id}*.timeline.json"))
    if keep is not None:
        # 保留：keep 自己、与它同版本的 timeline、以及"上一个版本"（按修改时间取最近的另一版）
        keep_names = {keep.name, f"{keep.stem}.timeline.json"}
        others = sorted((path for path in OUT_DIR.glob(f"*_{project_id}*.mp4")
                         if path.name != keep.name and path.is_file()),
                        key=lambda item: item.stat().st_mtime, reverse=True)
        if others:
            previous = others[0]
            keep_names.add(previous.name)
            keep_names.add(f"{previous.stem}.timeline.json")
        candidates = [path for path in candidates if path.name not in keep_names]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _log_error(context: str, exc: BaseException | None = None) -> None:
    """把异常写进 data/errors.log。

    用户那边只有一个黑窗口，一关就什么日志都没了 —— 出问题时至少要能在文件里回查
    （界面上的红字以前只有"请求失败 (500)"，根本不知道哪一步挂了）。
    超过 1MB 只保留最后 200KB，避免日志无限长。
    """
    try:
        path = DATA_DIR / "errors.log"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {context} =====\n")
            handle.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                         if exc is not None else traceback.format_exc())
        if path.stat().st_size > 1024 * 1024:
            kept = path.read_text(encoding="utf-8", errors="replace")[-200_000:]
            path.write_text("…（较早的日志已截断）…\n" + kept, encoding="utf-8")
    except Exception:  # noqa: BLE001 - 记日志失败绝不能影响业务
        pass


@contextlib.contextmanager
def _video_slot(project_id: str):
    """占显卡名额，但"等待期间"要能响应停止生成。

    video_gate 只有一个名额，而它的 acquire() 是死等：用户点了取消，这个线程还卡在
    "等别的视频任务放名额"上，界面就一直显示"正在停止"，非要等别的模块的视频跑完才停
    （用户实测）。这里改成"每秒问一次名额 + 顺便看一眼有没有点停止"，取消就直接告诉调用方放弃。
    """
    while not video_gate.acquire(timeout=1.0):
        if _is_stopping(load_project(project_id)):
            yield False
            return
    try:
        yield True
    finally:
        video_gate.release()


def _run_generation(project_id: str, indexes: list[int], concat_after: bool) -> None:
    project = load_project(project_id)
    generation = project.setdefault("generation", {})
    # 占住全局视频名额：我们用的是同一把显存门（video_gate），但长篇剧情不在 job_manager 里跑，
    # 不占位的话别的模块的视频任务会被放行成"运行中"、然后卡在门外空等（看着像两条一起跑）。
    hold = None
    try:
        ref_images = [_copy_input(path, f"ref_{project_id[:6]}_{position + 1}")
                      for position, path in enumerate(_ref_images(project))]
        voice_inputs: dict[tuple[str, int, int], str] = {}
        segments = project.get("segments") or []
        # 用工作列表而不是固定 for：用户在等待期间点"重跑本段"会排进来（按点击顺序接着跑）。
        work = list(indexes)
        position = 0
        total = max(1, len(work))
        hold = job_manager.hold_video_slot(project_id, str(project.get("name") or "长篇剧情"))
        with _video_slot(project_id) as got_slot:
            # 等名额时被取消：名额没拿到就直接收成"已停止生成"，不再往下跑（也就不会卡着"正在停止"）
            if not got_slot:
                _finish_cancelled(project_id)
                return
            while True:
                # 用户在等待期间点的「重跑本段」：按点击顺序接到工作列表后面。
                # 统一在循环开头取（不再只在"每段跑完"那一下取），这样"最后一段跑完、
                # 正在拼接"这段时间里点的重跑也不会被漏在队列里没人跑。
                # 顺序很重要：**必须先取队列再 load_project**。_take_queued_reruns 会把队列
                # 落盘清空，如果先 load 再取，手里那份旧数据一旦 save 回去就把刚取走的项写了回来
                # —— 自检里实测会变成同一段无限重跑。
                for queued in _take_queued_reruns(project_id):
                    if queued not in work:
                        work.append(queued)
                        total += 1
                if not work:
                    break
                index = work.pop(0)
                position += 1
                project = load_project(project_id)
                if _is_stopping(project):
                    _finish_cancelled(project_id, project)
                    return
                segment = _segment_at(project, index)
                if segment is None:
                    continue
                project["generation"] = {
                    "status": "running",
                    "progress": round(position / total * 96.0, 1),
                    # 这里的 position/total 是"批次里的第几段"，index 是分段序号；
                    # 以前写的是 position+1，单段重跑时会出现"正在生成第 2 段（2/1）"这种怪文案。
                    "message": f"正在生成第 {index} 段（{position}/{total}）",
                    "active_index": index,
                }
                save_project(project)
                duration = float(_segment_duration(segment.get("duration"))
                                 or project.get("segment_seconds") or 8.0)
                duration = max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, duration))
                # Refresh voices when this segment starts, including queued reruns.
                # Reuse preprocessing only while the source file version is unchanged.
                segment_images = ref_images
                voice_paths = _ref_audios(project)
                if "materials" in segment:
                    chosen = longstory_materials.selected_refs(project, segment)
                    segment_images = [_copy_input(Path(item["path"]), f"seg_{project_id[:6]}_{index}_{n}")
                                      for n, item in enumerate(chosen["images"], 1)]
                    voice_paths = [Path(item["path"]) for item in chosen["audios"]]
                ref_audios = []
                for voice_index, path in enumerate(voice_paths, start=1):
                    info = path.stat()
                    key = (str(path), info.st_mtime_ns, info.st_size)
                    if key not in voice_inputs:
                        voice_inputs[key] = _copy_input_voice(path, f"voice_{project_id[:6]}_{voice_index}")
                    ref_audios.append(voice_inputs[key])
                workflow = _inject_segment(
                    project, segment=segment, prompt=_safe_prompt(str(segment.get("prompt") or "")),
                    duration=duration, seed=int(time.time() * 1000) % (2 ** 31),
                    image_names=segment_images, audio_names=ref_audios,
                )
                prompt_id = ""
                try:
                    output_dir = Path(_settings().get("comfy_output_dir")
                                      or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "output"))
                    if (_segment_mode(segment.get("mode")) == "chain"
                            and _previous_segment(project, index) is not None):
                        require_previous_context(project, index, output_dir)
                    # Audio numbering in the submitted copy is local to this run.
                    # Keep the project's original voice references for future reruns.
                    # 剧情（文戏）和动作（武戏）都走"低 sigma 精修"——六份工作流
                    # （文戏/武戏/长片文戏段1+续接段/长片武戏段1+续接段）全都有这一步，
                    # 我们当初只接到了动作模式，剧情模式属于漏接。ComfyUI 没装这个节点时
                    # 提交会报 missing_node_type，这里自动退回原来的多速率采样，不让用户卡住。
                    plain_workflow = None
                    if (str(project.get("mode") or "drama") in {"drama", "action"}
                            and _SIGMA_REFINER_OK is not False):
                        candidate = json.loads(json.dumps(workflow))
                        if _apply_h3_sigma_refiner(candidate, _steps(project)):
                            plain_workflow = workflow
                            workflow = candidate
                    try:
                        prompt_id = _submit(workflow)
                    except RuntimeError as exc:
                        if plain_workflow is None or "H3SigmaRefiner" not in str(exc):
                            raise
                        _mark_sigma_refiner_missing()
                        workflow = plain_workflow
                        prompt_id = _submit(workflow)
                    _ACTIVE_PROMPTS[project_id] = prompt_id
                    video = _wait_for_video(prompt_id, project_id)
                    # 第 1 段是从零起手（没有上一段的接力状态），模型偶尔会在开口前先吐一口气声/
                    # 半个字（用户两次遇到）。这里用现成的检测+清理工具兜掉；第 2 段起开头是接力来的，
                    # 动它会破坏接缝，所以只处理第 1 段。
                    if index == 1:
                        clean_first_segment_head(video, project_id, index)
                    # 段首若冒出"和提示词无关的人声"（模型即兴发声音），把那一小段压掉。
                    # 用户实测：正台词在第 4 秒、开头 1.6 秒先来一句没有的词，就是这个。
                    try:
                        expected_lines = re.findall(r'<d>\s*\[[^\]\n]+\]\s*(.*?)\s*</d>',
                                                    str(workflow["138"]["inputs"]["value"]), re.S)
                        # 上一段的台词也传进去：如果上一句没说完、这一段开头接着说的"续说"，
                        # 那属于正常台词（模型把一句跨了两段），不能被当成杂音压掉。
                        previous = _previous_segment(project, index)
                        previous_lines = re.findall(r'<d>\s*\[[^\]\n]+\]\s*(.*?)\s*</d>',
                                                    str((previous or {}).get("prompt") or ""), re.S)
                        if expected_lines:
                            muted = run_audio_guard(
                                lambda: guard_head_voice(video, expected_lines,
                                                         previous_lines=previous_lines))
                            if muted is not None:
                                _log_head_clean(project_id, index, f"段首杂音已压掉 0~{muted:.2f}s")
                                print(f"[longstory] 第 {index} 段段首杂音已压掉（0~{muted:.2f}s）", flush=True)
                        else:
                            # 无台词段仍可能把“低声吩咐/小声问”之类的动作说明说成台词。
                            # 提示词先清理语言行为，再做一次保守的两遍 ASR 兜底：
                            # 只压掉长度>=3字且>=0.5秒的清晰识别段，最多3秒；
                            # 未识别到人声时完全不动环境音。
                            muted = run_audio_guard(lambda: guard_silent_segment(video))
                            if muted:
                                spans = "、".join(f"{start:.2f}~{end:.2f}s" for start, end in muted)
                                _log_head_clean(project_id, index, f"无台词段额外人声已压掉：{spans}")
                                print(f"[longstory] 第 {index} 段无台词额外人声已压掉（{spans}）", flush=True)
                            else:
                                _log_head_clean(project_id, index, "无台词段：未检测到清晰额外人声")
                    except Exception as exc:  # noqa: BLE001 - 兜底失败不影响出片
                        _log_head_clean(project_id, index, f"段首杂音检查跳过（{type(exc).__name__}: {exc}）")
                    # Prepare a display copy; raw AV context remains the generation source.
                    if _segment_mode(segment.get("mode")) == "chain":
                        _segment_preview(project, index, video)
                    context_path = context_slot(project_id, int(segment.get("context_index") or index))
                    context_mtime = (output_dir / context_path).stat().st_mtime_ns
                    # Preserve generated frames and audio. A luminance difference is
                    # not proof of a bad frame; audio energy cannot identify gibberish.
                    # Composition owns motion-aware color and aligned audio repair.
                    audio_context = None
                    if (_segment_mode(segment.get("mode")) == "chain"
                            and _previous_segment(project, index) is not None):
                        history = requests.get(f"{_comfy_url()}/history/{prompt_id}", timeout=30)
                        history.raise_for_status()
                        saved = history.json()[prompt_id]["outputs"]["910"]["audio"][0]
                        audio_path = output_dir / saved.get("subfolder", "") / saved["filename"]
                        if not audio_path.is_file():
                            raise RuntimeError("接龙重叠音频保存失败")
                        audio_context = {"path": str(audio_path), "trim_seconds":
                            int(workflow["201"]["inputs"]["context_length"])/float(workflow["202"]["inputs"]["fps"]),
                            "video_path": str(video)}

                except Exception as exc:  # noqa: BLE001 - 单段失败不该毁掉整批
                    project = load_project(project_id)
                    target = next((item for item in project["segments"]
                                   if int(item.get("index", 0)) == index), None)
                    # 用户点了"停止生成"：不要把它当成"这一段失败"，否则下面会把 cancelled 覆盖成
                    # failed，循环继续跑下一段（用户实测就是这样：点了停止还在往下生成）。
                    cancelled = ("已取消" in str(exc) or _is_stopping(project))
                    if target is not None:
                        if cancelled:
                            target["status"] = "pending"        # 没跑完，退回待生成，方便下次继续
                            target["error"] = ""
                        else:
                            target["status"] = "failed"
                            target["error"] = str(exc)[:300]
                    project["generation"] = {
                        "status": "cancelled" if cancelled else "failed",
                        "progress": round(position / total * 96.0, 1),
                        "message": ("已停止生成" if cancelled else f"第 {index} 段失败：{str(exc)[:120]}"),
                        "active_index": index,
                    }
                    save_project(project)
                    if cancelled:
                        return          # 整批停住，不再往下生成
                    return  # Downstream depends on this exact successful AV state.
                finally:
                    if prompt_id:
                        _ACTIVE_PROMPTS.pop(project_id, None)
                project = load_project(project_id)
                target = next((item for item in project["segments"]
                               if int(item.get("index", 0)) == index), None)
                if target is not None:
                    target["status"] = "done"
                    target["error"] = ""
                    target["video_path"] = str(video)
                    target["context_path"] = context_path
                    target["context_mtime_ns"] = context_mtime
                    target["audio_context"] = audio_context
                if _is_stopping(project):
                    # 停止请求是在这一段渲染途中进来的：这一段既然已经出片就留着，
                    # 但绝不能再把状态改回 running 接着生成后面的段（用户实测的 bug）。
                    _finish_cancelled(project_id, project)
                    return
                project["generation"] = {
                    "status": "running",
                    "progress": round((position + 1) / total * 96.0, 1),
                    "message": f"第 {index} 段已完成",
                    "active_index": index,
                }
                save_project(project)

            project = load_project(project_id)
            if _is_stopping(project):
                _finish_cancelled(project_id, project)
                return
            # 拼接用"凡是有成片文件的段"，按分段顺序 —— **不能只看 status == done**。
            # 用户实测：单独重跑第 2 段后（第 3/4 段被上游标成 stale，视频文件其实都还在），
            # 最终合成只拼了前两段，整片莫名少了 2 个镜头（19 秒）。stale 只表示"接的是旧的上游"，
            # 镜头本身是完整的，必须留在整片里；想更连贯再点「重跑本段及后续」。
            done = []
            for item in sorted(project.get("segments") or [], key=lambda row: int(row.get("index", 0))):
                raw = str(item.get("video_path") or "")
                if not raw:
                    continue
                if Path(raw).is_file():
                    done.append(Path(raw))
            if concat_after and len(done) >= 1:
                project["generation"] = {"status": "running", "progress": 97.0,
                                         "message": "正在拼接整片", "active_index": None}
                save_project(project)
                # 项目名允许随便改，但落盘文件名不能带 Windows 非法字符（否则拼接直接失败）。
                safe_name = re.sub(r'[\\/:*?"<>|\r\n]+', "_", str(project.get("name") or "")).strip()[:60]
                out_name = f"{safe_name or '长片'}_{project['id']}.mp4"          # 界面显示 / 下载用的名字
                # 真正落盘的文件名带时间戳：拼接**不再覆盖上一版整片**。
                # 原因（用户实测）：以前每拼一次都原地重写同一个文件，用户正开着播放器看整片时
                # 文件被截断重写，画面直接归零/消失。现在写成新版本，正在播的那份保持可读，
                # 界面下次轮询自动指向新版；旧版本随后尽力清理（被占用就留着，下次再删）。
                out_path = OUT_DIR / f"{safe_name or '长片'}_{project['id']}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
                if len(done) == 1:
                    shutil.copy2(done[0], out_path)
                else:
                    # done 已经按分段顺序排好了，不要再按文件名排（否则第 10 段会排到第 2 段前面）
                    ordered = done
                    contexts = {item.get("video_path"): item.get("audio_context") for item in project["segments"]}
                    audio_contexts = [contexts.get(str(path)) for path in ordered]
                    audio_contexts = [item if item and item.get("video_path") == str(path) else None
                                      for path, item in zip(ordered, audio_contexts)]
                    by_path = {str(item.get("video_path")): item for item in project["segments"]
                               if item.get("video_path")}
                    modes = [_segment_mode((by_path.get(str(path)) or {}).get("mode")) for path in ordered]
                    _concat_segments(ordered, out_path, audio_contexts, modes)
                # 接缝处的音频由 story_concat.concat_native 的"平滑波形"负责（另一端 AI 的实现：
                # 两端采样点做对称偏移 + 三次曲线衔接，避免环境声被压成静音）。
                # 这里**不要**再加任何"补声/抬增益"后处理 —— 实测会变成回声或忽大忽小的抽吸感。
                project = load_project(project_id)
                project["output_name"] = out_name
                project["output_path"] = str(out_path)
                project.pop("output_timeline_changed", None)
                save_project(project)  # 必须立刻落盘：下面还会重载一次项目
                _prune_outputs(project_id, out_path)
        project = load_project(project_id)
        if _is_stopping(project):
            _finish_cancelled(project_id, project)
            return
        finished = sum(1 for item in project["segments"] if item.get("status") == "done")
        # 被上游标成 stale 的段（视频还在、要重跑才更连贯）在状态行里说清楚：
        # 界面上那条黄色提示条已经去掉了，这条消息是用户唯一能看到"还有几段待更新"的地方。
        stale_count = sum(1 for item in project["segments"] if item.get("status") == "stale")
        project["generation"] = {
            "status": "done" if finished else "failed",
            "progress": 100.0,
            "message": (f"已完成 {finished} 段" + (f"，另有 {stale_count} 段待更新（整片已用现有镜头合成）"
                                                    if stale_count else "") if finished
                        else (project["generation"].get("message") or "生成失败")),
            "active_index": None,
        }
        save_project(project)
    except Exception as exc:  # noqa: BLE001 - 任务线程必须把错误落到项目状态上
        project = load_project(project_id)
        if _is_stopping(project):
            _finish_cancelled(project_id, project)
        else:
            project["generation"] = {"status": "failed", "progress": 0.0,
                                     "message": str(exc)[:300], "active_index": None}
            save_project(project)
    finally:
        if hold is not None:
            hold.release()
        with _LOCK:
            _RUNNING.pop(project_id, None)
        # 兜底：万一队列是在"拼接/写状态"这段收尾时间里进来的（线程已经不再取队列了），
        # 这里再取一次并重新起一个线程，不能让用户点的「重跑本段」永远停在"排队中"。
        leftover = _take_queued_reruns(project_id)
        if leftover and not _is_stopping(load_project(project_id)):
            retry = threading.Thread(target=_run_generation, args=(project_id, leftover, concat_after),
                                     name=f"longstory-{project_id}", daemon=True)
            with _LOCK:
                _RUNNING[project_id] = retry
            retry.start()


# ---------------------------------------------------------------- AI 拆段

def _extract_json(text: str) -> Any:
    """从模型输出里抠出 JSON（容忍 ```json 围栏和前后闲聊）。"""
    cleaned = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", cleaned, re.S)
    if fenced:
        cleaned = fenced.group(1).strip()
    start = min((pos for pos in (cleaned.find("{"), cleaned.find("[")) if pos >= 0), default=-1)
    if start < 0:
        raise RuntimeError("AI 没有返回可解析的分段结果，请重试")
    for end in range(len(cleaned), start, -1):
        try:
            return json.loads(cleaned[start:end])
        except ValueError:
            continue
    raise RuntimeError("AI 返回的分段结果不是合法 JSON，请重试")


def _looks_truncated(text: str) -> bool:
    """解析失败时判断"是不是写到一半被截断"（用来给重试带上明确提示）。

    这类失败几乎都是**输出预算被思考吃掉**：GLM 这类推理模型会先写一大段
    隐藏思考，6000 tokens 的预算能思考 9000 字、正文只剩半截，整份 JSON 就解析不了。
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return not cleaned.rstrip("`").rstrip().endswith(("}", "]", "\"", "`"))


def _salvage_segments(text: str) -> list[dict[str, Any]]:
    """从**被截断**的 JSON 里抢救出已经完整的那些分段。

    一屏故事 + 二三十段时，模型输出可能撞到 max_tokens 被截断，
    整份 JSON 解析不了 —— 这时按大括号配对扫出每个完整的 {"index": …} 对象，
    能救几段是几段，比整批失败好（用户看到的提示里会写明"已截断"）。
    """
    cleaned = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", cleaned, re.S)
    if fenced:
        cleaned = fenced.group(1)
    start = cleaned.find('"segments"')
    if start < 0:
        return []
    items: list[dict[str, Any]] = []
    depth = 0
    item_start = -1
    in_string = False
    escaped = False
    for position in range(start, len(cleaned)):
        char = cleaned[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                item_start = position
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and item_start >= 0:
                try:
                    candidate = json.loads(cleaned[item_start:position + 1])
                except ValueError:
                    candidate = None
                if isinstance(candidate, dict) and str(candidate.get("prompt") or "").strip():
                    items.append(candidate)
                item_start = -1
            elif depth < 0:
                break
    # A truncated final JSON string still contains a reviewable prompt. Keep it
    # as an incomplete draft; never treat repaired JSON as a validated segment.
    if depth > 0 and item_start >= 0:
        tail = cleaned[item_start:]
        number = re.search(r'"index"\s*:\s*(\d+)', tail)
        field = re.search(r'"prompt"\s*:\s*"', tail)
        if number and field:
            value = tail[field.end():]
            try:
                value, _ = json.JSONDecoder().raw_decode('"' + value)
            except ValueError:
                # An unfinished escape (including \\uXXXX) may occupy the end.
                for trim in range(min(6, len(value))):
                    try:
                        value = json.loads('"' + (value[:-trim] if trim else value) + '"')
                        break
                    except ValueError:
                        continue
                else:
                    value = ""
            if str(value).strip():
                items.append({"index": int(number[1]), "prompt": value, "_incomplete": True})
    return items


def _plan_common(project: dict[str, Any]) -> str:
    """拆段共用的背景：参考资料 + 题材模板 + 格式与语言规则。"""
    preset = PRESETS["drama"]
    try:
        rules = read_resource_text(RULES_PATH)
    except Exception:  # noqa: BLE001 - 规则文件读不到也要能用
        rules = ""
    try:
        skill = read_resource_text(SKILL_PATH)
    except Exception:  # noqa: BLE001 - 模板读不到时退回只有规则文件的提示词
        skill = ""
    return (
        f"{rules}\n\n---\n\n"
        + (f"【拆解模板（{preset['label']}，按它组织每一段的内容与写法）】\n{skill}\n\n---\n\n" if skill else "")
    )


_OPENING_CUT_RULE = "在首个可见帧立即切景，不得延续上一帧的机位。"


def _plan_opening_rules() -> str:
    return (
        "【段首切镜规则（优先于模板中的默认无缝承接要求）】用户在故事或补充要求中明确指定某段开头"
        "切镜/切景/换场景时，该段从首个可见帧直接进入指定的新机位，不先播放旧机位，不叠化。"
        "大纲在对应段写 opening_cut: true，并把指定的新机位写进入段状态；未指定段首切镜则为 false，"
        "保持原来的无缝承接，不把段内后续切镜误当成段首切镜，也不自行新增段首切镜。"
        "写完整提示词时，只在该段 detailed_description 的 [Shot 1] 正文最前面写"
        f"「{_OPENING_CUT_RULE}」，summary 同步直接从新机位描述，不能又要求先延续旧机位。"
        "这句话只放在 [Shot 1] 正文，不在 detailed_description 的开头总述或 [Shot 2] 等后续镜头重复。\n"
        "【切镜的空间连续性】同一场景和连续剧情中，换机位只改变观察角度/景别，保留人物真实空间位置、"
        "相互距离、朝向、视线、持物和动作阶段，不重复已完成动作，不让人物凭空换位。"
        "反打后画面左右可以随新机位自然变化，不能为固定画面左右而交换人物实际位置。"
        "只有用户剧情明确换场景、换人物或跳时间时，才按新剧情重建对应状态，不把旧场景人物硬塞进新画面。\n"
    )


def _reinforce_opening_cut(prompt: str, requested: bool = False) -> str:
    """Reinforce an explicit opening cut only in an AI-planned first shot."""
    detail = re.search(r"(?im)^detailed_description\s*:", prompt)
    if not detail:
        return prompt
    end = re.search(r"(?im)^(?:overall_soundscape|non_diegetic_music)\s*:", prompt[detail.end():])
    limit = detail.end() + end.start() if end else len(prompt)
    shot = re.search(r"(?im)^[ \t]*\[Shot[ \t]+1\][ \t]*(?:\r?\n[ \t]*)*", prompt[detail.end():limit])
    if not shot:
        return prompt
    start = detail.end() + shot.end()
    later = re.search(r"(?im)^[ \t]*\[Shot[ \t]+\d+\]", prompt[start:limit])
    first = prompt[start:start + later.start() if later else limit]
    # Old outline responses may omit opening_cut; accept an explicit opening
    # cut already at the start of Shot 1, never a cut later in that shot.
    direct = re.match(r"(?:切[镜景]|硬切|(?:立即|直接)(?:切[镜景]|硬切))", first.lstrip())
    if not requested and not direct and _OPENING_CUT_RULE not in first:
        return prompt
    # The AI may repeat the literal rule in the field preamble; keep its one
    # actionable copy in Shot 1 while preserving the rest of the scene text.
    prefix = prompt[:detail.end()] + prompt[detail.end():start].replace(_OPENING_CUT_RULE, "")
    if _OPENING_CUT_RULE in first:
        return prefix + prompt[start:]
    return prefix + _OPENING_CUT_RULE + " " + prompt[start:]


def _plan_style_rules(project: dict[str, Any]) -> str:
    """每段提示词的格式与硬性规则（大纲调用与分批调用都会带上）。"""
    preset = PRESETS["drama"]
    seconds = float(project.get("segment_seconds") or 8.0)
    return (
        f"【本片题材规则】{preset['rules']}\n"
        f"{planning_time_rules(project)}"
        f"{_plan_opening_rules()}"
        "【每段提示词的格式（MiniMax H3 官方六段结构，成片不出字幕的关键）】\n"
        "字段名固定用英文、顺序固定，正文用中文：\n"
        "subject_definitions:\n"
        "summary:\n"
        "retention_analysis:\n"
        "detailed_description:\n"
        "overall_soundscape:\n"
        "non_diegetic_music:\n"
        "【语言（覆盖上面资料里任何关于语言的说明）】字段名与编号标记（<Subject N>、<Picture N>、"
        "<Audio N>、<Video N>、[Shot N]）用英文/编号，其余正文一律用中文；"
        "人物名用故事里的原始写法（一般是中文），严禁转成拼音。\n"
        "【硬性规则】\n"
        "1. 台词用 <d>[Chinese]\"原文\"</d> 包裹，只写在 detailed_description 对应镜头处（是配音，不是字幕）；\n"
        "   says: 后面必须紧接着换行写 <d>[Chinese]…</d>；人物名用故事里的原始写法，不要转拼音；\n"
        "2. overall_soundscape 只写环境声 / 动作声 / 角色音色，严禁放台词或任何带内容的引语；\n"
            "3. 画面里严禁出现字幕、文字、水印、Logo、角标，detailed_description 也不要描述文字元素；\n"
        "4. subject_definitions 里每个角色的声线句尾**必须逐字照抄下面两种之一**（判断标准只有一个："
        "detailed_description 里有没有给这个角色写 <d>…</d> 台词）：\n"
        "   · 这个角色本段有台词 → 句尾照抄「（本段开口说话）」；\n"
        "   · 这个角色本段没有台词 → 句尾照抄「（本段不开口说话）」——这个「不」字不能漏，"
        "写成「本段开口说话」会让模型在没台词的情况下自己乱编语音。\n"
        "   整段一句台词都没有时，另外在 overall_soundscape 末尾逐字写上"
        "「全程无任何语音：无对白、无旁白、无画外音，画面无字幕、无任何文字」，"
        "non_diegetic_music 无配乐按官方写法填 N/A；\n"
        "5. 素材编号**只以【素材】清单为准**：清单里有的（<Picture N> / <Audio N>）才能引用，"
        "清单里没有的编号一律不许出现；一份素材都没上传时，提示词里不得出现 <Picture N>、<Audio N>、"
        "\"图1\"\"音1\"这类编号（模板示例里的图1/图2/图3 只是示例，不是你要写的编号）。"
        "有素材时也不得自己发明编号、不得按出场顺序臆断。注意 <Subject N> 是**本段画面里第 N 个主体**"
        "（人物/群体/环境），与上传了几张图无关，每段各自从 1 开始编号；\n"
        f"6. detailed_description 用 [Shot 1] [Shot 2] … 按时间顺序写满本段 {seconds:.0f} 秒。\n"
        "7. 模板中的画面禁止项保留，但声音限制必须与本段台词一致；有 <d> 台词时不得写全程无语音、无对白或角色全程闭嘴；\n"
        "8. 台词预算是上限而非必须填满的字数，原文未指定的话一律不添加，不得为凑时长填充语言。\n"
        "   先按自然语速为台词留足时间（中文约每秒3至5字），再安排动作；不得把十余字台词塞进1秒。"
        "允许调整原文时间标注，保持当前每段秒数；切镜分别写 [Shot N]，不要一边写连续不切镜一边安排多次切镜。\n"
        "9. 参考音频是角色音色参考，不是成片音轨。summary 用 audio reference，"
        "retention_analysis 的 <Audio N> 用 reference；禁止 audio reuse、fully_copy 或复制原录音台词/配乐。\n"
        "   用户明确写出的角色—参考图—音色编号是全片固定对应关系，每段沿用，不能按本段出场顺序重新编号。"
        "没有绑定音色的路人、孩子或追兵使用自然声线描述，绝不借用其他角色的 <Audio N>。"
        "输出前逐行核对 subject_definitions、retention_analysis 与 says 的角色是否一致。\n"
        "10. 接龙分段不等于切镜。未明确要求段首切镜时，下一段开头先承接上一段实际末尾的机位、人物左右位置、朝向、"
        "持物与动作阶段，先完成正在发生的动作，再引入新的招式或运镜。前后各约1秒避免额外切镜、"
        "闪白、曝光/白平衡重置。用户明确要求段首切镜时，按【段首切镜规则】从首个可见帧切入新机位，"
        "不适用先延续旧机位或段首1秒不切镜的要求；段内后续切镜保留原定时机。\n"
        "11. 交接点交代持续环境声、脚步/打击的动作阶段；不重演上一段已完成的动作，不重复台词，"
        "不把一句话拆到两个生成段里，不以淡出或突然静音结束非末段。\n"
        "12. 说话必须在段末**之前**结束：有台词的段落，台词最晚在本段结束前 1 秒说完，并在台词后面写清"
        "「说完闭口、嘴唇闭合、不再出声」，之后再只有环境声与动作声；没有台词的段落整段人物闭口不出声。"
        "原因：下一段是**接着本段的画面与声音状态**继续生成的（接力），本段结尾还在说话，下一段就会顺着"
        "继续说 —— 实测会出现提示词里根本没有的「乱说话」（《地下打拳》第 2 段结尾还在说，第 3 段开头就"
        "跟着念了一段没有写过的词）。\n"
        "13. 台词**宁早不晚**：先把台词排在本段前半段说完（最晚不超过本段的三分之二处），"
        f"{seconds:.0f} 秒的段落按第 1 秒到第 {max(1.0, seconds - 2.0):.0f} 秒之间说完来安排镜头，"
        "不要先写一大段动作、把台词留到最后两秒才开口；段尾留出 1 秒以上的安静收势"
        "（只有环境声与动作声）。理由同第 12 条：台词压在段尾，接力生成时会顺着继续说。\n"
        "14. 【开场·严禁念提示词】本段从 0 秒开始就只允许画面里的声音（环境声、动作声、人群声）。"
        "**严禁把 subject_definitions / summary / retention_analysis 里的文字当开场对白或旁白念出来**"
        "（成片开头念出角色定义是最常见的「乱说话」）；也严禁在段首发拟声词、含糊碎语、半句话。"
        "有台词时，台词紧接在 detailed_description 里第一个 <d> 处开始说，不要在前面即兴加词；"
        "本段开场不需要人声时，明确写清开场只有环境声与动作声。\n"
        "15. 【段尾·严禁即兴人声】除 <d> 台词外，全段不得出现任何语言性人声：不念提示词、不念镜头说明、"
        "不发无意义的音节或拟声词；呼喝、喘息这类表演只用无词的气息与呼吸表达，不得形成可辨认的词句。"
        "台词说完必须闭口，段尾保持安静。\n"
        "16. 【没有台词的段落】除了在 overall_soundscape 里逐字写「全程无任何语音：无对白、无旁白、"
        "无画外音、无哼唱」，描述动作时**不要使用含有说话语义的词**（宣布、喊出、吼道、报出、念出、"
        "高呼、齐呼…）—— 这类词会让模型给角色配上人声。改成纯动作写法：举手示意、打手势、摇头、"
        "抬手制止、张嘴但不出声等。例：把「裁判冲进擂台宣布比赛结束」写成"
        "「裁判冲进擂台，举起手臂向观众示意比赛结束（只做动作、不出声）」。\n"
        "【外层输出要求】只输出一个 JSON 对象，不要解释、不要 Markdown 围栏，格式：\n"
        '{"cast": {"角色名": "一句话人物锚点"}, '
        '"segments": [{"index": 1, "title": "本段中文小标题", "prompt": "上面那种六段结构的中文提示词"}]}\n'
        "title 用中文小标题（10 字以内）；prompt 里就是完整的六段结构正文（六段齐全、缺一不可），"
        "JSON 字符串里换行请写成 \\n。"
    )


def _plan_user(project: dict[str, Any], extra_note: str) -> str:
    return (
        f"【故事】\n{project.get('story') or ''}\n\n"
        f"【素材】\n" + _plan_material_text(project)
        + (f"\n\n【补充要求】\n{extra_note}" if extra_note else "")
    )


def _plan_outline_system(project: dict[str, Any], count: int, *,
                         start: int = 1, end: int | None = None,
                         previous: list[dict[str, Any]] | None = None) -> str:
    """第一步：只要"人物表 + 分段梗概"。

    段数多时**分批规划**（见 OUTLINE_GROUP）：一次让模型规划 40 段，思考能写到 4 万字以上，
    把输出预算吃光、正文一个字都吐不出来（真实测到过）。所以每次只规划十来段，
    并把上一批最后几段的 brief 带过去保证衔接。
    """
    preset = PRESETS["drama"]
    seconds = float(project.get("segment_seconds") or 8.0)
    end = end if end is not None else count
    chunked = (start, end) != (1, count)
    scope = (f"这次只需要第 {start} 到第 {end} 段（全片一共 {count} 段，每段 {seconds:.0f} 秒）"
             if chunked else f"把用户给的故事拆成 {count} 段，每段 {seconds:.0f} 秒")
    carried = ""
    if previous:
        carried = ("【已经规划好的前几段（用作衔接，不要重复它们的剧情）】\n"
                   + "\n".join(f"  第 {item['index']} 段《{item.get('title')}》：{item.get('brief')}"
                               for item in previous)
                   + "\n本批的第一段必须紧接上面最后一段的出段状态往下写。\n")
    return (
        f"你是长片导演兼编剧。先不要写完整提示词，只做**分段规划**：{scope}，前后段要能自然衔接。\n"
        f"【本片题材规则】{preset['rules']}\n"
        f"{planning_time_rules(project)}"
        f"{_plan_opening_rules()}"
        f"{carried}"
        "每个 brief 包含入段和出段的连续性状态：机位、人物左右位置/朝向、动作进行到哪一步、"
        "光线与持续声音。未指定段首切镜时，相邻 brief 的出段/入段状态必须一致；"
        "同场景段首切镜时保留人物真实站位和动作阶段，机位与景别按用户指定切换；"
        "换场景/人物按剧情新状态，不强求与旧场景一致。快动作尽量在可辨认的动作阶段交接。\n"
        "【输出要求】只输出一个 JSON 对象，不要解释、不要 Markdown 围栏：\n"
        '{"cast": {"角色名": "一句话人物锚点"}, "segments": [{"index": 1, "title": "本段中文小标题", '
        '"in_state": "入段状态：机位/景别、每个角色在画面左右的位置与朝向、动作进行到哪一步、光线、持续声音", '
        '"opening_cut": false, "brief": "本段剧情梗概：发生什么、关系怎么变、结尾落点（2-3 句）", '
        '"out_state": "出段状态：机位/景别、每个角色在画面左右的位置与朝向、动作停在哪个可辨认阶段、光线、持续声音", '
        '"lines": ["本段必须逐字保留的故事台词"]}]}\n'
        "in_state / out_state 必须逐项写全；opening_cut 只用 JSON 布尔 true/false，"
        "只有用户明确指定该段开头切镜时为 true，段内后续切镜不算。\n"
        "lines 只填**故事里带引号的原话**（逐字照抄，不要改写、不要自己编），放在它发生的剧情位置那一段；"
        "故事里每一句带引号的台词都必须出现且只出现一次（一段可以有多句），某段没有台词就写 []。\n"
        + (f"段数必须正好是 {end-start+1} 段，index 从 {start} 连续编号到 {end}，title 不超过 10 个字。"
           if chunked else
           f"段数必须正好是 {count} 段，index 从 1 连续编号，title 不超过 10 个字。")
    )


def _plan_batch_system(project: dict[str, Any]) -> str:
    """第二步：按批写完整提示词（每段六段结构 + 模板固定尾部）。"""
    return (
        f"{_plan_common(project)}"
        f"你是长片导演兼编剧。下面是这份长片的**全部分段规划**，你这次只负责其中指定的那几段：\n"
        "每段都要能独立成片、又和前后段自然衔接。\n"
        f"{_plan_style_rules(project)}"
        "【本次任务】只写用户指定的那几段（有几段就几段，不要多写或少写），index 用它给定的序号，"
        "剧情严格落在对应的 brief 内，不要提前演后面的段落。\n"
        "【外层输出要求】只输出一个 JSON 对象，不要解释、不要 Markdown 围栏，格式：\n"
        '{"segments": [{"index": 1, "title": "本段中文小标题", "prompt": "完整的六段结构中文提示词"}]}\n'
        "每个 prompt 只能含一套六段字段，各字段恰好一次；不得拼入相邻段或多个候选版本。"
        "每句台词前独立一行写对应 <Subject N> (SN) says:，与人物定义一致。"
        "prompt 里六段齐全、缺一不可，JSON 字符串里换行请写成 \\n。"
    )


def _plan_brief_text(briefs: list[dict[str, Any]]) -> str:
    lines = []
    for item in briefs:
        lines.append(f"{int(item.get('index', 0))}. {item.get('title') or ''}"
                     f"｜{item.get('brief') or ''}"
                     + ("\n【段首切镜】该段首个可见帧切镜，只强化 [Shot 1]。" if item.get("opening_cut") is True else ""))
    return "\n".join(lines)


def _plan_batch_user(project: dict[str, Any], briefs: list[dict[str, Any]], start: int, end: int,
                     extra_note: str) -> str:
    story = str(project.get("story") or "")
    return (
        f"【故事原文】\n{story}\n\n"
        f"【全部分段规划（共 {len(briefs)} 段，你只需要写第 {start}-{end} 段）】\n{_plan_brief_text(briefs)}\n\n"
        f"【素材】\n" + _plan_material_text(project)
        + (f"\n\n【补充要求】\n{extra_note}" if extra_note else "")
        + f"\n\n请只输出第 {start} 到第 {end} 段的完整六段结构提示词（JSON）。"
    )


def _explicit_voice_bindings(project: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Only trust explicit, unambiguous role labels in the user's story."""
    story = str(project.get("story") or "")
    image_count = len(project.get("refs", {}).get("images", []))
    audio_count = len(project.get("refs", {}).get("audios", []))
    roles: dict[str, set[int]] = {}
    for match in re.finditer(r'([^\s，,。；;：:（）()\n]{1,16})音色参考(?:音频|音)?\s*([1-3])(?!\d)', story):
        roles.setdefault(match[1], set()).add(int(match[2]))
    bindings = []
    for role, voices in roles.items():
        pictures = {int(m[1]) for m in re.finditer(re.escape(role) + r'参考图\s*([1-9])(?!\d)', story)}
        if len(voices) == len(pictures) == 1:
            picture, audio = next(iter(pictures)), next(iter(voices))
            if picture <= image_count and audio <= audio_count:
                bindings.append((role, picture, audio))
    return bindings


def _pin_planned_voices(prompt: str, project: dict[str, Any]) -> str:
    """Correct new AI drafts against explicit user bindings, never infer a role.

    Both its name AND its Picture reference must agree before correcting a
    definition. Manual prompts and per-segment material remapping do not use this.
    """
    bindings = _explicit_voice_bindings(project)
    section = ""
    lines = []
    for line in prompt.splitlines(keepends=True):
        heading = re.match(r'^(subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)\s*:', line)
        if heading:
            section = heading[1]
        matches = []
        if section == "subject_definitions" and re.match(r'^\s*<Subject\s+\d+>', line):
            matches = [audio for role, picture, audio in bindings
                       if role in line and re.search(r'<Picture\s+' + str(picture) + r'>', line)]
        elif section == "retention_analysis" and re.match(r'^\s*<Audio\s+\d+>', line):
            matches = [audio for role, _, audio in bindings if role in line]
        if len(set(matches)) == 1:
            line = re.sub(r'<Audio\s+\d+>', f'<Audio {matches[0]}>', line)
        lines.append(line)
    return "".join(lines)


def prepare_audio_prompt(project: dict[str, Any], prompt: str) -> str:
    """Apply only unambiguous user-declared role/picture/audio bindings."""
    return _pin_planned_voices(str(prompt or ""), project)


def _plan_material_text(project: dict[str, Any]) -> str:
    refs = []
    for position, item in enumerate(project.get("refs", {}).get("images", []), start=1):
        label = str(item.get('label') or '用途未标明')
        refs.append(f"<Picture {position}>：{label}；文件名：{item.get('name') or ''}")
        if re.fullmatch(r'角色\s*\d+', label):
            refs.append("该名称只是默认槽位标签，不代表故事里的第几个人物；不得按人物出场顺序臆断绑定。")
    for position, item in enumerate(project.get("refs", {}).get("audios", []), start=1):
        refs.append(f"<Audio {position}>：{item.get('label') or '用途未标明'}；文件名：{item.get('name') or ''}")
    bindings = _explicit_voice_bindings(project)
    if bindings:
        refs.append("【原文明确指定的固定对应（不得按出场顺序调换）】")
        refs.extend(f"{role}：<Picture {picture}>，音色 <Audio {audio}>" for role, picture, audio in bindings)
    return "\n".join(refs) if refs else "无（纯文生，不要引用任何图片或音频编号）"


def _plan_note(project: dict[str, Any], note: str) -> None:
    project["plan_note"] = note


def _dialogue_validation_warnings(segments: list[dict[str, Any]], story: str,
                                  briefs: list[dict[str, Any]]) -> tuple[dict[int, list[str]], list[str]]:
    """Collect longstory-only content issues without turning them into fatal errors."""
    warnings: dict[int, list[str]] = {}
    unresolved: list[str] = []

    def add(index: int, message: str) -> None:
        values = warnings.setdefault(index, [])
        if message not in values:
            values.append(message)

    expected_counts: dict[str, int] = {}
    for key in source_dialogues(story):
        expected_counts[key] = expected_counts.get(key, 0) + 1
    display_lines = {dialogue_key(line): line for line in source_dialogue_lines(story)}

    actual_counts: dict[str, int] = {}
    actual_segments: dict[str, list[int]] = {}
    actual_display: dict[str, str] = {}
    for segment in segments:
        index = int(segment.get("index") or 0)
        for match in DIALOGUE.finditer(str(segment.get("prompt") or "")):
            text = match.group(1).strip()
            key = dialogue_key(text)
            actual_counts[key] = actual_counts.get(key, 0) + 1
            actual_segments.setdefault(key, []).append(index)
            actual_display.setdefault(key, text)

    for key, count in actual_counts.items():
        allowed = max(1, expected_counts.get(key, 0))
        if count <= allowed:
            continue
        indices = list(dict.fromkeys(actual_segments.get(key) or []))
        where = "、".join(f"第 {index} 段" for index in indices)
        text = actual_display.get(key, display_lines.get(key, key))
        message = (f"台词“{text}”共出现 {count} 次，原文需要 {allowed} 次；"
                   f"请检查 {where}，只保留剧情对应的位置。")
        for index in indices:
            add(index, message)

    actual_keys = set(actual_counts)
    for key in expected_counts:
        if any(key in got or got in key for got in actual_keys):
            continue
        text = display_lines.get(key, key)
        targets = [
            int(item["index"])
            for item in briefs
            if any(dialogue_key(line) == key for line in (item.get("lines") or []))
        ]
        if targets:
            for index in targets:
                add(index, f"原文台词“{text}”没有出现在这一段；"
                           "请检查 detailed_description 里的 <d> 台词。")
        else:
            unresolved.append(text)

    # Cross-segment duplicates are handled above. This pass adds speaker and other
    # local prompt issues, each attached to the exact segment that triggered it.
    for segment in segments:
        index = int(segment.get("index") or 0)
        try:
            validate_dialogues([segment], story, complete=False)
        except ValueError as exc:
            message = str(exc)
            if not message.startswith("台词重复出现："):
                add(index, "提示词内容提醒：" + message)

    return warnings, unresolved


def _run_plan(project_id: str, story: str, count: int, extra_note: str, run_id: str = "",
              retry_index: int | None = None) -> None:
    """Keep completed segments; retry broken segments without discarding their siblings."""
    run_id = run_id or uuid.uuid4().hex
    audit = LONGSTORY_DIR / "plan_audits" / project_id / run_id
    audit.mkdir(parents=True, exist_ok=True)
    project = load_project(project_id)
    if not project.get("plan_run_id"):
        project["plan_run_id"] = run_id
        save_project(project)
    project["story"] = story
    (audit / "previous_segments.json").write_text(
        json.dumps(project.get("segments") or [], ensure_ascii=False, indent=2), encoding="utf-8")
    (audit / "request.json").write_text(json.dumps({"story": story, "segment_count": count,
        "segment_seconds": project.get("segment_seconds"), "mode": "drama",
        "extra_note": extra_note, "retry_index": retry_index}, ensure_ascii=False, indent=2), encoding="utf-8")

    class Cancelled(Exception):
        pass

    def update(state, done, message, segments=None, note=""):
        with _LOCK:
            current = load_project(project_id)
            if current.get("plan_run_id") != run_id or current.get("plan_cancel"):
                raise Cancelled()
            current["plan_status"] = {"state": state, "done": done, "total": count, "message": message}
            current["plan_note"] = message if state == "failed" else note
            if segments is not None:
                current["segments"] = segments
                current["cast"] = project.get("cast", {})
                current["plan_briefs"] = project.get("plan_briefs", [])
                current["plan_basis"] = project.get("plan_basis", {})
                current["plan_extra_note"] = extra_note
                current["generation"] = {"status": "idle", "progress": 0.0, "message": "", "active_index": None}
            save_project(current)

    def request_checked(label, system, user, check, *, tokens, no_thinking=False, raw_sink=None):
        error = ""
        retry_hint = "【上次结果校验没通过，请完整重写本次要求的内容】"
        for attempt in range(2):
            current = load_project(project_id)
            if current.get("plan_cancel") or current.get("plan_run_id") != run_id:
                raise Cancelled()
            # 第二次尝试：预算翻倍。思考开关保持调用方的设定（大纲开思考、写分段关思考）——
            # 失败原因多是"输出被截断"，翻倍预算比改思考开关更对症。
            attempt_tokens = tokens if attempt == 0 else min(max(tokens * 2, tokens + 4000), 32000)
            attempt_no_thinking = no_thinking
            request = user + (f"\n{retry_hint}\n{error}" if error else "")
            (audit / f"{label}_{attempt+1}_input.txt").write_text(system+"\n\n"+request, encoding="utf-8")
            raw = ai_service.chat(system=system, user=request, temperature=0.4,
                                  max_tokens=attempt_tokens, no_thinking=attempt_no_thinking)
            (audit / f"{label}_{attempt+1}_raw.txt").write_text(raw, encoding="utf-8")
            if raw_sink is not None:
                raw_sink.append(raw)
            try:
                return check(_extract_json(raw))
            except (ValueError, RuntimeError, TypeError) as exc:
                error = str(exc)
                if _looks_truncated(raw):
                    error += "（上次输出写到一半就断了，像是被输出上限截断）"
                    retry_hint = ("【上次输出没写完（被输出上限截断）：请把思考压到最简，"
                                  "然后一次性完整输出本次要求的全部内容，不要省略任何一段】")
                (audit / f"{label}_{attempt+1}_error.txt").write_text(error, encoding="utf-8")
        raise RuntimeError(error)

    try:
        update("running", 0, "正在规划分段…")
        def check_outline(data, start, end):
            items = indexed_items(data, start, end)
            if any(not str(item.get("brief") or item.get("summary") or "").strip() for item in items):
                raise ValueError("每段都必须有完整的 brief 分段规划")
            # lines：本段必须逐字保留的故事台词。必须是故事里出现过的引号内容（允许没有说话动词的写法），
            # 且同一句只能归一段。模型常把官方标记（<d>…</d>、[角色名]）一起抄进来，这里先脱壳再比对；
            # 对不回故事原句的（多半是它自己加的台词）直接忽略，不因此整份失败。
            # 可分配的故事台词 = 引号内容 ∪ 显式标记（【台词】…）——两者都算"故事原文"，
            # 否则整篇只用【台词】标记写的故事，大纲分配的台词会被当成"故事里没有"而丢掉。
            assignable = list(quoted_lines(story)) + [line for line in source_dialogue_lines(story)
                                                      if line not in quoted_lines(story)]
            story_lines = {dialogue_key(line): line for line in assignable}
            # 一句台词能归几段：看它在故事原文里出现几次。复读/呼应的句子（诸葛亮两次说同一句）
            # 本来就要分给两段，旧规则"一句只能一段"会把这种项目判死，重试也永远失败。
            allowed_times = dialogue_occurrence_counts(story)
            seen: dict[str, int] = {}
            accepted: dict[int, list[str]] = {}
            for item in items:
                kept: list[str] = []
                for raw in (item.get("lines") or []):
                    text = story_line_text(raw)
                    canonical = match_story_line(text, story_lines)
                    if canonical is None:
                        continue
                    key = dialogue_key(canonical)
                    limit = max(1, int(allowed_times.get(key, 1)))
                    if seen.get(key, 0) >= limit:
                        raise ValueError(
                            f"同一句台词被分到了两段：{canonical}" if limit <= 1 else
                            f"同一句台词被分到的段数超过了它在文案里出现的次数（文案里共 {limit} 次）：{canonical}")
                    seen[key] = seen.get(key, 0) + 1
                    kept.append(canonical)
                accepted[int(item["index"])] = kept
            plan = []
            for item in items:
                # 入段/出段是接龙不闪不跳的关键：模型给了就拼进 brief 一起交给"写提示词"那一步，
                # 没给也不拦（老习惯的纯梗概照样能用）。
                parts = []
                if str(item.get("in_state") or "").strip():
                    parts.append("【入段】" + str(item["in_state"]).strip())
                parts.append("【本段】" + str(item.get("brief") or item.get("summary")).strip())
                if str(item.get("out_state") or "").strip():
                    parts.append("【出段】" + str(item["out_state"]).strip())
                lines = accepted.get(int(item["index"]), [])
                if lines:
                    parts.append("【本段必须逐字包含的台词】" + "；".join(lines))
                plan.append({"index": item["index"],
                             "title": str(item.get("title") or f"第 {item['index']} 段")[:60],
                             "brief": "\n".join(parts),
                             "opening_cut": item.get("opening_cut") is True,
                             "lines": lines})
            return data, plan
        # 大纲**开着思考**（分段规划的质量靠它）。段数多就分几批规划：
        # 一次规划 40 段时，思考能把 32000 的预算写光、正文一个字都没有（量到过）。
        plan_user = _plan_user(project, extra_note)
        briefs = list(project.get("plan_briefs") or []) if retry_index else []
        cast = dict(project.get("cast") or {}) if retry_index else {}
        for group_start in range(1, count + 1, OUTLINE_GROUP):
            if retry_index:
                break
            group_end = min(count, group_start + OUTLINE_GROUP - 1)
            label = "outline" if (group_start, group_end) == (1, count) else f"outline_{group_start}_{group_end}"
            data, part = request_checked(label,
                _plan_outline_system(project, count, start=group_start, end=group_end,
                                     previous=briefs[-2:] if briefs else None),
                plan_user,
                lambda payload, s=group_start, e=group_end: check_outline(payload, s, e),
                # 大纲**关思考**（见 OUTLINE_TOKENS 上面的说明）：开思考要等 60 秒到几分钟，
                # 40 段时还会被服务器掐断或把预算写光；关思考 + in_state/out_state 必填字段，
                # 13 秒返回且衔接信息更齐。想改回开思考，把 no_thinking 去掉即可。
                tokens=OUTLINE_TOKENS, no_thinking=True)
            if isinstance(data, dict):
                cast.update({str(key): value for key, value in (data.get("cast") or {}).items()})
            briefs.extend(part)
            if group_end < count:
                update("running", 0, f"已规划 {len(briefs)}/{count} 段，正在继续规划后面的段落…")
        project["cast"] = cast
        project["plan_briefs"] = briefs
        project["plan_basis"] = {"story": story, "segment_seconds": project.get("segment_seconds"),
                                 "refs": _plan_material_text(project)}
        update("running", 0, f"已规划 {count} 段，正在写提示词并校验…")
        ranges = [(start, min(count, start+PLAN_BATCH-1)) for start in range(1, count+1, PLAN_BATCH)]
        if retry_index:
            ranges = [(retry_index, retry_index)]

        def normalize_segment(item: dict[str, Any]) -> dict[str, Any]:
            """把模型给的一段对象过一遍格式/标记/素材校验，转成项目里的分段结构。"""
            prompt = single_prompt(str(item.get("prompt") or item.get("text") or ""))
            prompt = _pin_planned_voices(prompt, project)
            opening_cut = any(int(entry["index"]) == int(item["index"])
                              and entry.get("opening_cut") is True for entry in briefs)
            prompt = _reinforce_opening_cut(prompt, requested=opening_cut)
            prompt = repair_speech_marks(prompt)
            prompt = voice_reference_prompt(prompt, bool(project.get("refs", {}).get("audios")))
            if 'refs' in project:
                validate_material_refs(prompt, project['refs'])
            return {"index": int(item["index"]),
                    "title": str(item.get("title") or f"第 {item['index']} 段")[:60],
                    "prompt": single_prompt(prompt), "status": "pending", "video_path": "", "error": ""}

        def expected_lines(index: int) -> list[str]:
            """这一段"必须逐字包含"的台词（大纲分配好的）。"""
            item = next((entry for entry in briefs if int(entry.get("index") or 0) == index), None)
            return [str(line) for line in (item or {}).get("lines") or []]

        def draft(index, prompt="", error="本段提示词尚未完成，请重新拆本段或手动编写。"):
            brief = next(item for item in briefs if int(item["index"]) == index)
            return {"index": index, "title": brief["title"], "prompt": prompt,
                    "draft_preview": str(brief.get("brief") or "本段尚未收到可用提示词，请重新拆本段。"),
                    "status": "pending", "video_path": "", "error": "", "plan_error": error[:250]}

        working = {int(item["index"]): item for item in (project.get("segments") or [])} if retry_index else {
            index: draft(index) for index in range(1, count + 1)}

        def write_batch(start, end, hint="", tag=""):
            raws: list[str] = []
            def check_batch(data):
                output = [normalize_segment(item) for item in indexed_items(data, start, end)]
                for item in output:
                    text = dialogue_key(item["prompt"])
                    missed = [line for line in expected_lines(int(item["index"])) if dialogue_key(line) not in text]
                    if missed:
                        raise ValueError(f"第 {item['index']} 段漏了必须保留的台词：" + "；".join(missed))
                return output
            try:
                return request_checked(f"batch_{start}_{end}{tag}", _plan_batch_system(project),
                    _plan_batch_user(project, briefs, start, end, (hint + "\n" + extra_note).strip()),
                    check_batch, tokens=16000, no_thinking=True, raw_sink=raws)
            except Cancelled:
                raise
            except Exception as exc:
                failure = str(exc)
            # Recover complete siblings on BOTH sides of a bad segment, from either attempt.
            recovered, drafts = {}, {}
            for raw in raws:
                candidates = _salvage_segments(raw)
                numbers = [str(item.get("index")) for item in candidates]
                for item in candidates:
                    try:
                        index = int(item.get("index") or 0)
                        if not start <= index <= end:
                            continue
                        drafts[index] = str(item.get("prompt") or item.get("text") or "")
                        if item.get("_incomplete"):
                            continue
                        if numbers.count(str(item.get("index"))) != 1:
                            continue
                        recovered[index] = normalize_segment(item)
                    except (ValueError, RuntimeError, TypeError):
                        continue
            for index in range(start, end + 1):
                if index in recovered:
                    continue
                if start != end:
                    update("running", sum(not item.get("plan_error") for item in working.values()),
                           f"第 {index} 段需补写，正在单独重试；已完成段落会保留")
                    repaired = write_batch(index, index, hint + "\n【仅重写本段，修正：" + failure[:250] + "】",
                                           tag + "_repair")[0]
                    if repaired.get("plan_error") and not repaired["prompt"]:
                        repaired["prompt"] = drafts.get(index, "")
                    recovered[index] = repaired
                else:
                    recovered[index] = draft(index, drafts.get(index, ""), failure)
            return [recovered[index] for index in range(start, end + 1)]

        def run_batches(hint: str = "", tag: str = "", indexes: list[int] | None = None) -> list[dict[str, Any]]:
            use = [(index, index) for index in indexes] if indexes is not None else ranges
            with ThreadPoolExecutor(max_workers=PLAN_CONCURRENCY) as pool:
                pending = [pool.submit(write_batch, start, end, hint, tag) for start, end in use]
                for future in as_completed(pending):
                    for item in future.result():
                        old = working.get(item["index"], {})
                        if not old.get("plan_error") and old.get("prompt"):
                            required = expected_lines(int(item["index"]))
                            missed = lambda prompt: sum(dialogue_key(line) not in dialogue_key(prompt) for line in required)
                            if item.get("plan_error") or missed(item["prompt"]) > missed(old["prompt"]):
                                continue
                        if item.get("plan_error") and not item["prompt"] and old.get("prompt"):
                            item["prompt"] = old["prompt"]
                        working[item["index"]] = item
                    ready = sum(not item.get("plan_error") for item in working.values())
                    update("running", ready, f"已完成 {ready}/{count} 段，提示词已保存",
                           sorted(working.values(), key=lambda item: item["index"]))
            return sorted(working.values(), key=lambda item: item["index"])

        # 大纲如果漏分配了某句台词，第一步写提示词时就把这几句"挂"在要求里，
        # 比等到最后校验失败再补要省一轮（真的漏了还有后面的重写兜底）。
        assigned = {dialogue_key(line) for item in briefs for line in (item.get("lines") or [])}
        unassigned = [line for line in source_dialogue_lines(story)
                      if dialogue_key(line) not in assigned]
        first_hint = ("【下面这些故事台词大纲没有分配到具体段，但它们必须逐字出现在"
                      "剧情位置对应的那一段（用 <d>[Chinese] 原文</d>），一句都不能少】\n"
                      + "；".join(unassigned)) if unassigned else ""
        segments = run_batches(first_hint, tag="" if not unassigned else "_cover")
        wanted: list[str] = []
        try:
            validate_dialogues(segments, story)
        except ValueError as exc:
            # 只有"原文台词漏写"值得再定向重写；台词重复等提醒不再整份失败。
            missed = [part.strip() for part in str(exc).split("遗漏原文台词：")[-1].split("；")
                      if part.strip()] if "遗漏原文台词：" in str(exc) else []
            wanted = [line for line in source_dialogue_lines(story)
                      if dialogue_key(line) in set(missed)]

        retry_dialogue = [int(item["index"]) for item in segments
                          if not item.get("plan_error") and any(
                              dialogue_key(line) not in dialogue_key(item["prompt"])
                              for line in expected_lines(int(item["index"])))] if wanted and not retry_index else []
        if retry_dialogue:
            update("running", 0, "有故事原文里的台词没写进去，正在按原句重写…")
            segments = run_batches("【上一轮把故事原文里的台词漏掉了，这一轮必须逐字写进"
                                   "对应剧情位置的那一段（用 <d>[Chinese] 原文</d>），"
                                   "一句都不能少、不许改写】\n" + "；".join(wanted), tag="_rerun", indexes=retry_dialogue)
            try:
                validate_dialogues(segments, story)
            except ValueError as second:
                missed = [part.strip() for part in str(second).split("遗漏原文台词：")[-1].split("；")
                          if part.strip()] if "遗漏原文台词：" in str(second) else []
                wanted = [line for line in wanted if dialogue_key(line) in set(missed)]
                if wanted:
                    # 还是漏：最后改成一段一个请求；若仍不完整，后续只提示问题段。
                    update("running", 0, "还有台词没写进去，改成一段一段重写…")
                    segments = run_batches("【全片必须逐字包含故事原文里的这些台词，"
                                           "哪一段的剧情位置属于它就写在那一段的 detailed_description 里；"
                                           "一段只写一段的剧情，不要漏】\n" + "；".join(wanted),
                                           tag="_rerun2", indexes=retry_dialogue)
                    try:
                        validate_dialogues(segments, story)
                    except ValueError:
                        pass

        warnings, unresolved = _dialogue_validation_warnings(segments, story, briefs)
        for segment in segments:
            if retry_index and int(segment["index"]) != retry_index:
                continue
            segment_warnings = warnings.get(int(segment.get("index") or 0))
            if segment_warnings:
                segment["validation_warnings"] = segment_warnings
            else:
                segment.pop("validation_warnings", None)

        (audit / "accepted.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
        note_parts: list[str] = []
        failed = [item["index"] for item in segments if item.get("plan_error")]
        if failed:
            note_parts.append("已保留拆分结果。第 " + "、".join(map(str, failed))
                              + " 段需完善，可修改草稿或单独重试，无需整篇重新拆分。")
        if warnings:
            note_parts.append(f"有 {len(warnings)} 段带提示词提醒；提醒不阻止生成，请逐段查看。")
        if unresolved:
            note_parts.append("全片未找到这些原文台词，且无法自动定位到具体段："
                              + "；".join(f"“{line}”" for line in unresolved))
        if warnings or unresolved:
            message = f"已拆成 {count} 段；有提示词提醒，可逐段查看后再生成"
        else:
            message = f"已拆成 {count} 段，结构与台词校验通过"
        if failed:
            message = f"已保留 {count} 段；{len(failed)} 段需完善"
        update("partial" if failed else "done", count - len(failed), message, segments, note=" ".join(note_parts))
    except Cancelled:
        return
    except Exception as exc:
        (audit / "failure.txt").write_text(str(exc), encoding="utf-8")
        # 台词挤不下是长片最常见的一种"拆分失败"：明确告诉用户怎么改，而不是只丢一句内部报错。
        message = str(exc)[:250]
        if "遗漏原文台词" in str(exc):
            seconds = float(project.get("segment_seconds") or 8)
            message += (f"（这段故事里的台词，按每段 {seconds:.0f} 秒排不下 或 被漏写。"
                        "可以把「每段秒数」调大一点、或把段数加一段，再点一次拆分）")
        try:
            update("failed", 0, f"拆分未通过校验，原有分段已保留：{message}")
        except Cancelled:
            pass


# ---------------------------------------------------------------- 接口

@router.get("/status")
def longstory_status() -> dict[str, Any]:
    comfy_online = False
    try:
        comfy_online = requests.get(f"{_comfy_url()}/system_stats", timeout=5).ok
    except requests.RequestException:
        comfy_online = False
    return {
        "comfy_online": comfy_online,
        "ai_configured": bool(ai_service.configured()),
        "limits": {"min_seconds": MIN_SEGMENT_SECONDS, "max_seconds": MAX_SEGMENT_SECONDS,
                   "max_segments": MAX_SEGMENTS},
        "running": sorted(_RUNNING.keys()),
        # 右侧"生成设置"面板的取值和其它模块保持一致（现成参数，不另立一套）。
        "options": {
            "aspects": list(ASPECT_CHOICES),
            "resolutions": list(RESOLUTION_CHOICES),
            "qualities": [{"value": "fusion", "label": "H3 融合版", "hint": "b25–49，SelfLift 两阶段采样"}],
            "steps": list(ALLOWED_STEPS),
        },
    }


@router.get("/projects")
def list_projects() -> list[dict[str, Any]]:
    _ensure_dirs()
    items: list[dict[str, Any]] = []
    for path in PROJECTS_DIR.glob("*.json"):
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items.append({
            "id": project.get("id"), "name": project.get("name"), "mode": project.get("mode"),
            "updated_at": project.get("updated_at"), "segment_count": len(project.get("segments") or []),
            "done": sum(1 for item in project.get("segments") or [] if item.get("status") == "done"),
            "output_name": project.get("output_name") or "",
            # 分段比整片新（例如上次生成中途被中断）时给界面一个提示位
            **_output_state(project),
            # 生成队列要看"谁在跑、谁在排"，所以列表也带上进度。
            "generation": project.get("generation") or {},
        })
    items.sort(key=lambda item: item.get("updated_at") or 0, reverse=True)
    return items


@router.post("/projects")
def create_project(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    _ensure_dirs()
    project = _new_project(str(payload.get("name") or ""), str(payload.get("mode") or "drama"),
                           str(payload.get("story") or ""))
    return save_project(project)


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    project = load_project(project_id)
    # Older failed plans may predate draft_preview. Expose their outline for
    # review without saving it as a generated prompt or changing project data.
    briefs = {int(item["index"]): item for item in project.get("plan_briefs") or []}
    for segment in project.get("segments") or []:
        if segment.get("plan_error") and not str(segment.get("prompt") or "").strip():
            if segment.get("manual"):
                segment["draft_preview"] = str(segment.get("draft_preview") or "")
            else:
                brief = briefs.get(int(segment["index"]), {})
                segment["draft_preview"] = str(segment.get("draft_preview") or brief.get("brief")
                                               or "本段尚未收到可用提示词，请重新拆本段。")
    return {**project, "h3": project_h3(project), **_output_state(project)}


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = load_project(project_id)
    if "h3" in payload:
        try:
            project["h3"] = normalize_h3(payload["h3"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    for key in ("name", "story", "aspect", "resolution"):
        if key in payload:
            project[key] = payload[key]
    if "name" in payload:
        project["name"] = str(payload["name"]).strip()[:60] or project["name"]
    if "video_quality" in payload:
        value = str(payload["video_quality"] or "").strip().lower()
        if value not in VIDEO_QUALITIES:
            raise HTTPException(status_code=400, detail=f"视频质量只支持 {list(VIDEO_QUALITIES)}")
        project["video_quality"] = value
    if "steps" in payload:
        try:
            value = int(payload["steps"])
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail=f"步数只支持 {list(ALLOWED_STEPS)}") from None
        if value not in ALLOWED_STEPS:
            raise HTTPException(status_code=400, detail=f"步数只支持 {list(ALLOWED_STEPS)}")
        project["steps"] = value
    if "lora_strength" in payload:
        try:
            project["lora_strength"] = max(0.0, min(2.0, float(payload["lora_strength"])))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="加速 LoRA 强度必须是 0-2 之间的数字") from None
    if "segment_seconds" in payload:
        value = float(payload["segment_seconds"] or 8.0)
        value = float(int(round(max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, value)))))
        if value != float(project.get("segment_seconds") or 0):
            for item in project.get("segments") or []:
                if item.get("duration") is None and item.get("status") == "done":
                    item["status"] = "stale"
                    item["error"] = ""
        project["segment_seconds"] = value
    return save_project(project)


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    project = load_project(project_id)
    if project_id in _RUNNING:
        raise HTTPException(status_code=400, detail="正在生成中，请先停止")
    _project_path(project_id).unlink(missing_ok=True)
    # 只删"本项目的上传素材"，并且要跳过还被别的项目引用的文件。
    # 之前这里是无条件 unlink：只要两个项目引用同一个文件（导入项目、复制项目、
    # 我这边做测试时复用素材都会这样），删掉其中一个项目就会把另一个项目的素材一起删掉。
    others: set[str] = set()
    for other in PROJECTS_DIR.glob("*.json"):
        if other.stem == project_id:
            continue
        try:
            data = json.loads(other.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in longstory_materials.all_refs(data):
            if item.get("path"):
                others.add(str(Path(item["path"]).resolve()).lower())
    for item in longstory_materials.all_refs(project):
        path = Path(item.get("path") or "")
        if not str(path) or not path.is_file():
            continue
        if UPLOADS_DIR.resolve() not in path.resolve().parents:
            continue          # 不是本模块上传目录里的文件，一律不动
        if str(path.resolve()).lower() in others:
            continue          # 还有别的项目在用，不能删
        path.unlink(missing_ok=True)
    _prune_outputs(project_id)   # 每次拼接产生的历次整片版本也一起收掉
    _prune_segment_previews(project_id)
    return {"ok": True}


@router.post("/projects/{project_id}/refs/{kind}")
async def upload_ref(project_id: str, kind: str, file: UploadFile = File(...),
                     slot: int = 0, label: str = "") -> dict[str, Any]:
    if kind not in {"images", "audios"}:
        raise HTTPException(status_code=400, detail="素材类型只支持 images / audios")
    _ensure_dirs()
    project = load_project(project_id)
    previous_refs = longstory_materials.project_ref_ids(project)
    suffix = Path(file.filename or "").suffix.lower()
    allowed = ({".png", ".jpg", ".jpeg", ".webp", ".bmp"} if kind == "images"
               else {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"})
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型：{suffix or '未知'}")
    raw = UPLOADS_DIR / f"{project_id}_{kind}_{slot}_{uuid.uuid4().hex[:6]}{suffix}"
    with raw.open("wb") as handle:
        while chunk := await file.read(1 << 20):
            handle.write(chunk)
    size_info = None
    if kind == "images":
        # 参考图统一走常驻尺寸保护：超过（长边 2048 / 2.4MP）才缩，只缩不放。
        target = raw.with_suffix(".png")
        try:
            size_info = prepare_reference_image(raw, target)
        finally:
            # 只在"源文件和目标不是同一个文件"时删掉临时上传件：
            # 上传的本来就是 .png 时 raw.with_suffix(".png") == raw，这里一删就把刚压好的图删没了
            #（用户实测：传 PNG 参考图后卡片还在、图却 404，就是这个原因）。
            if target != raw:
                raw.unlink(missing_ok=True)
    else:
        target = raw
    entry = {"slot": int(slot), "label": (label or "").strip() or
             f"{'角色' if kind == 'images' else '音色'}{int(slot) + 1}",
             "name": Path(file.filename or target.name).name, "path": str(target)}
    if size_info:
        entry["size"] = {"original": list(size_info["original"]), "final": list(size_info["final"]),
                         "compressed": bool(size_info["compressed"])}
    items = [item for item in project.setdefault("refs", {}).setdefault(kind, [])
             if int(item.get("slot", -1)) != int(slot)]
    if kind == "images" and len(items) >= MAX_REF_IMAGES:
        raise HTTPException(status_code=400, detail=f"参考图最多 {MAX_REF_IMAGES} 张")
    if kind == "audios" and len(items) >= 3:
        raise HTTPException(status_code=400, detail="参考音色最多 3 条（H3 条件节点的上限）")
    old = next((item for item in project.get("refs", {}).get(kind, [])
                if int(item.get("slot", -1)) == int(slot)), None)
    entry["id"] = longstory_materials.material_id(old, kind) if old else longstory_materials.material_id(entry, kind)
    if old and not longstory_materials.segment_uses_path(project, old["path"]):
        Path(old["path"]).unlink(missing_ok=True)
    items.append(entry)
    project["refs"][kind] = sorted(items, key=lambda item: int(item.get("slot", 0)))
    longstory_materials.sync_project_refs(project, previous_refs, kind)
    save_project(project)
    return project


@router.delete("/projects/{project_id}/refs/{kind}/{slot}")
def delete_ref(project_id: str, kind: str, slot: int) -> dict[str, Any]:
    if kind not in {"images", "audios"}:
        raise HTTPException(status_code=400, detail="素材类型只支持 images / audios")
    project = load_project(project_id)
    previous_refs = longstory_materials.project_ref_ids(project)
    items = project.setdefault("refs", {}).setdefault(kind, [])
    keep = []
    for item in items:
        if int(item.get("slot", -1)) == int(slot):
            if not longstory_materials.segment_uses_path(project, item["path"]):
                Path(item["path"]).unlink(missing_ok=True)
        else:
            keep.append(item)
    project["refs"][kind] = keep
    longstory_materials.sync_project_refs(project, previous_refs, kind)
    save_project(project)
    return project


@router.get("/projects/{project_id}/refs/{kind}/{slot}/file")
def ref_file(project_id: str, kind: str, slot: int) -> FileResponse:
    """给界面预览用：参考图直接当图片显示，参考音色直接试听。"""
    project = load_project(project_id)
    item = next((entry for entry in project.get("refs", {}).get(kind, [])
                 if int(entry.get("slot", -1)) == int(slot)), None)
    if not item or not Path(item["path"]).is_file():
        raise HTTPException(status_code=404, detail="素材不存在")
    return FileResponse(item["path"])


@router.post("/projects/{project_id}/plan")
def plan(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    with _LOCK:
        return _submit_plan(project_id, payload)


@router.post("/projects/{project_id}/manual-plan")
def manual_plan(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Create empty editable rows without calling an API or inventing story text."""
    with _LOCK:
        project = load_project(project_id)
        if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="这个项目正在拆分中，请稍候或先停止拆分")
        if project_id in _RUNNING:
            raise HTTPException(status_code=409, detail="请先停止该项目的视频生成，再重新分段")
        try:
            count = int(payload.get("segment_count") or 0)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="段数必须是数字") from exc
        if count <= 0:
            raise HTTPException(status_code=400, detail="段数至少为 1")
        count = min(MAX_SEGMENTS, count)
        note = str(payload.get("note") or "").strip()[:500]
        project["segments"] = [
            {
                "index": index,
                "title": f"手动分段 {index}",
                "prompt": "",
                "status": "pending",
                "video_path": "",
                "error": "",
                "plan_error": "请输入本段提示词，或点击“本镜素材”直接填写并替换",
                "draft_preview": "",
                "manual": True,
            }
            for index in range(1, count + 1)
        ]
        project["plan_mode"] = "manual"
        project["plan_status"] = {
            "state": "done", "done": count, "total": count,
            "message": f"已手动创建 {count} 个空白分段",
        }
        project["plan_cancel"] = False
        project["plan_run_id"] = f"manual-{uuid.uuid4().hex}"
        project["plan_briefs"] = []
        project["plan_basis"] = {
            "story": str(project.get("story") or ""),
            "segment_seconds": project.get("segment_seconds"),
            "refs": _plan_material_text(project),
            "manual_note": note,
        }
        project["plan_extra_note"] = note
        project["plan_note"] = (
            "已创建手动分段。每段提示词默认为空；项目参考图和参考音频会在本镜素材中默认勾选。"
        )
        project["relay_note"] = None
        return save_project(project)


def _submit_plan(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = load_project(project_id)
    if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="这个项目正在拆分中，请稍候或先停止拆分")
    story = str(payload.get("story") or project.get("story") or "").strip()
    if project_id in _RUNNING:
        raise HTTPException(status_code=409, detail="请先停止该项目的视频生成，再重新拆段")
    if len(story) < 20:
        raise HTTPException(status_code=400, detail="请先写一段故事（至少 20 个字）")
    if not ai_service.configured():
        raise HTTPException(status_code=400, detail="还没有配置 RunningHub API Key，请到设置里填写后再用 AI 拆段")
    count = int(payload.get("segment_count") or 0)
    nominal = float(project.get("segment_seconds") or 8.0)
    if payload.get("segment_seconds"):
        nominal = float(payload["segment_seconds"])
    total = float(payload.get("total_seconds") or 0.0)
    low, high = int(MIN_SEGMENT_SECONDS), int(MAX_SEGMENT_SECONDS)
    if count <= 0:
        count = max(1, round((total or nominal * 1) / max(MIN_SEGMENT_SECONDS, nominal)))
    count = max(1, min(MAX_SEGMENTS, count))
    retry_index = payload.get("retry_index")
    if retry_index is not None:
        try:
            retry_index = int(retry_index)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="分段编号无效") from exc
        target = next((item for item in project.get("segments") or [] if item.get("index") == retry_index), None)
        if not target or not target.get("plan_error"):
            raise HTTPException(status_code=400, detail="这段无需补写，请直接编辑提示词")
        if target.get("materials"):
            raise HTTPException(status_code=400, detail="本镜素材已调整，请在「本镜素材」里转换新剧情，或手动修改本段提示词")
        basis = project.get("plan_basis") or {}
        if (len(project.get("plan_briefs") or []) != len(project.get("segments") or [])
                or not project.get("plan_briefs") or story != basis.get("story")
                or nominal != basis.get("segment_seconds")
                or _plan_material_text(project) != basis.get("refs")):
            raise HTTPException(status_code=400, detail="故事、时长或参考素材已变化，请重新拆分剧情")
        count = len(project["segments"])
    project["story"] = story
    # 每段秒数听用户的：左边那个输入框设成几秒，每段就是几秒（H3 只支持 4-15 的整数秒）。
    # 「目标时长」只决定**拆几段**（段数 = 目标 ÷ 每段秒数，四舍五入，再由前端传上来），
    # 所以 38 秒和 42 秒在"每段 10 秒"下都是 4 段（约 40 秒）——界面那行会把合计写出来，
    # 想更接近目标就调每段秒数或把目标跳过下一个档（45 秒 → 5 段）。
    project["segment_seconds"] = float(int(round(max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, nominal)))))
    # 旧客户端传来的 mode 不再选择模板，也不改写旧项目的生成兼容字段。
    # 拆段改成后台任务：段数多时（十几二十几段）不会再卡一个几分钟的 HTTP 请求，
    # 也不会因为"一次写完"撞 max_tokens 被截断 —— 先规划分段，再每 PLAN_BATCH 段一次调用。
    # 前端本来就是 4 秒轮询项目，所以能边拆边看到段数长出来。
    project["plan_status"] = {"state": "queued", "done": 0, "total": count, "message": "排队中"}
    project["plan_cancel"] = False
    # 重新拆分后分段会被整批替换，之前"某段是单独重跑的"那条提示就没意义了，
    # 留着会让用户在拆分时看到莫名其妙的横幅（用户实测就是这个）。
    if not retry_index:
        project["relay_note"] = None
    run_id = uuid.uuid4().hex
    project["plan_run_id"] = run_id
    save_project(project)
    with _LOCK:
        thread = threading.Thread(target=_run_plan,
                                  args=(project_id, story, count,
                                        str(project.get("plan_extra_note") or "") if retry_index
                                        else str(payload.get("extra_note") or ""), run_id, retry_index),
                                  name=f"longstory-plan-{project_id}", daemon=True)
        thread.start()
    return load_project(project_id)


@router.post("/projects/{project_id}/plan/cancel")
def cancel_plan(project_id: str) -> dict[str, Any]:
    project = load_project(project_id)
    project["plan_cancel"] = True
    if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
        project["plan_status"] = {"state": "cancelled", "done": 0, "total": 0, "message": "已停止拆分"}
    return save_project(project)


@router.patch("/projects/{project_id}/segments/{index}")
def patch_segment(project_id: str, index: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = load_project(project_id)
    if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="请等待拆分完成或先停止拆分，再编辑本段")
    target = next((item for item in project.get("segments") or []
                   if int(item.get("index", 0)) == int(index)), None)
    if target is None:
        raise HTTPException(status_code=404, detail="分段不存在")
    if "prompt" in payload:
        # 手改的提示词不因为"格式不是六段结构"被拦下（可以只改一句台词、改一个动作）
        incoming = _safe_prompt(str(payload["prompt"]))
        # 手动拆分是用户自己维护提示词，保存时必须原样回显，不能把内置的
        # “本段没有台词……”语音守卫写进正文（用户删掉后会被再次补回）。
        # 生成提交前仍由 _inject_segment 执行同一套语音修复，安全逻辑不缺席。
        if not target.get("manual"):
            incoming = repair_speech_marks(incoming)
        old_prompt = str(target.get("prompt") or "")
        # 只有提示词真的改了才把已生成的段落退回"待生成"：
        # 之前点一下输入框再点走（blur）就会把状态打回，用户看到的"点一下就变待生成"就是这个。
        if incoming != old_prompt:
            # 提醒针对的是拆分时那一版提示词；用户手改后不能继续展示旧问题。
            target.pop("validation_warnings", None)
            if incoming.strip():
                target.pop("plan_error", None)
                _refresh_partial_plan(project)
        if incoming != old_prompt and target.get("status") == "done":
            target["status"] = "stale"
        target["prompt"] = incoming
        if "materials" in target or "material_prompt_source" in target:
            target["material_prompt_source"] = {"prompt": incoming, "basis": longstory_materials.selected_ids(longstory_materials.pool(project, target))}
    if "title" in payload:
        target["title"] = str(payload["title"])[:60]
    graph_changed = False
    if "mode" in payload:
        mode = str(payload["mode"] or "").strip().lower()
        if mode not in SEGMENT_MODES:
            raise HTTPException(status_code=400, detail="分段模式无效")
        graph_changed |= mode != _segment_mode(target.get("mode"))
        target["mode"] = mode
    if "duration" in payload:
        raw_duration = payload["duration"]
        duration = _segment_duration(raw_duration)
        if raw_duration not in (None, "") and duration is None:
            raise HTTPException(status_code=400, detail="分段时长必须是 4–15 秒的整数")
        graph_changed |= duration != _segment_duration(target.get("duration"))
        target["duration"] = duration
    if graph_changed:
        _mark_dependency_stale(project.get("segments") or [], int(index))
    if payload.get("accept_plan_draft"):
        if not str(target.get("prompt") or "").strip():
            raise HTTPException(status_code=400, detail="这段还没有提示词，请先补写或重新拆本段")
        target.pop("plan_error", None)
        _refresh_partial_plan(project)
    return save_project(project)


@router.post("/projects/{project_id}/segments")
def insert_segment(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """Insert one user-authored segment after a display index; null appends."""
    project = load_project(project_id)
    if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="请等待拆分完成或先停止拆分，再插入分段")
    if project_id in _RUNNING:
        raise HTTPException(status_code=409, detail="请先停止生成，再插入分段")
    segments = sorted(project.get("segments") or [], key=lambda item: int(item.get("index") or 0))
    if len(segments) >= MAX_SEGMENTS:
        raise HTTPException(status_code=400, detail=f"最多 {MAX_SEGMENTS} 段")
    after_raw = payload.get("after_index")
    try:
        after_index = int(after_raw) if after_raw is not None else len(segments)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="插入位置无效") from exc
    if segments and not any(int(item.get("index") or 0) == after_index for item in segments):
        raise HTTPException(status_code=404, detail="插入位置不存在")
    mode = str(payload.get("mode") or "chain").strip().lower()
    if mode not in SEGMENT_MODES:
        raise HTTPException(status_code=400, detail="分段模式无效")
    duration = _segment_duration(payload.get("duration"))
    if payload.get("duration") not in (None, "") and duration is None:
        raise HTTPException(status_code=400, detail="分段时长必须是 4–15 秒的整数")
    context_index = max(int(project.get("removed_context_index") or 0),
                        max((int(item.get("context_index") or item["index"]) for item in segments), default=0)) + 1
    insert_at = next((position + 1 for position, item in enumerate(segments)
                      if int(item.get("index") or 0) == after_index), 0)
    segment = {
        "index": insert_at + 1,
        "segment_id": uuid.uuid4().hex[:16],
        "context_index": context_index,
        "title": str(payload.get("title") or f"新增分段 {insert_at + 1}")[:60],
        "prompt": _safe_prompt(str(payload.get("prompt") or "")),
        "status": "pending",
        "video_path": "",
        "error": "",
        "manual": True,
        "mode": mode,
        "duration": duration,
    }
    segments.insert(insert_at, segment)
    for position, item in enumerate(segments, start=1):
        item["index"] = position
    project["segments"] = segments
    _mark_downstream_stale(segments, insert_at + 1)
    project["generation"] = {"status": "idle", "progress": 0.0,
                             "message": "已插入分段，填写提示词后再生成本段",
                             "active_index": None}
    return save_project(project)


@router.delete("/projects/{project_id}/segments/{index}")
def delete_segment(project_id: str, index: int, segment_id: str | None = None) -> dict[str, Any]:
    with _LOCK:
        project = load_project(project_id)
        plan = project.get("plan_status") or {}
        if plan.get("state") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="请等待拆分完成或先停止拆分，再删除分段")
        if project_id in _RUNNING:
            raise HTTPException(status_code=409, detail="请先停止生成，再删除分段")
        segments = project["segments"]
        target = next((item for item in segments if item["index"] == index), None)
        if target is None:
            raise HTTPException(status_code=404, detail="分段不存在")
        if segment_id and target["segment_id"] != segment_id:
            raise HTTPException(status_code=409, detail="分段顺序已变动，请返回后重新选择")
        segments.remove(target)
        project["removed_context_index"] = max(int(project.get("removed_context_index") or 0),
                                               int(target["context_index"]))
        for position, item in enumerate(segments, start=1):
            item["index"] = position
        _mark_dependency_stale(segments, index)
        if project.get("plan_briefs"):
            project["plan_briefs"] = [
                {**item, "index": int(item["index"]) - int(int(item["index"]) > index)}
                for item in project["plan_briefs"] if int(item["index"]) != index
            ]
        if plan.get("state") in {"done", "partial"}:
            plan["total"] = len(segments)
            if plan["state"] == "done":
                plan["done"] = len(segments)
            _refresh_partial_plan(project)
        if project.get("output_path"):
            if segments:
                project["output_timeline_changed"] = True
            else:
                project.update(output_path="", output_name="")
                project.pop("output_timeline_changed", None)
        project["relay_note"] = None
        project["generation"] = {"status": "idle", "progress": 0.0,
                                 "message": "已删除分段", "active_index": None}
        save_project(project)
        return get_project(project_id)


def _mark_downstream_stale(segments: list[dict[str, Any]], first_index: int) -> int:
    """重生成上游后，把下游已完成的段标成 stale（需要重跑）。

    长片是"接力"：第 N+1 段用的是第 N 段末尾保存的画面/声音 latent。
    上游站位、表演一变，下游接着的就是旧上下文，所以这里也是
    `done --重roll上游--> stale（下游需重跑）`。返回被标记的段数。
    """
    marked = 0
    for item in segments:
        if int(item.get("index", 0)) > first_index and item.get("status") == "done":
            item["status"] = "stale"
            item["error"] = ""
            marked += 1
    return marked


def _mark_dependency_stale(segments: list[dict[str, Any]], first_index: int) -> int:
    """Mark the edited segment and every later dependent segment stale."""
    marked = 0
    for item in segments:
        if int(item.get("index", 0)) >= int(first_index) and item.get("status") == "done":
            item["status"] = "stale"
            item["error"] = ""
            marked += 1
    return marked


@router.post("/projects/{project_id}/generate")
def generate(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        license_manager.require_full_access("longstory_generate")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    project = load_project(project_id)
    if (project.get("plan_status") or {}).get("state") in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="请等待拆分完成或先停止拆分")
    segments = project.get("segments") or []
    if not segments:
        raise HTTPException(status_code=400, detail="请先用 AI 拆段，或手动写分段提示词")
    with _LOCK:
        wanted = payload.get("indexes")
        # 「只拼接已有分段」= 真的只拼接：**不能**用"哪些段还没完成"反推要生成什么。
        # 用户实测的坑（我自己也踩了一次）：还有 stale / 待生成的段时点这个按钮，
        # 后端会把那些段也拿去重新生成 —— 明明写的是"只拼接"，却偷偷跑起了显卡。
        concat_only = bool(payload.get("concat_only")) and bool(payload.get("concat_after", True))
        if concat_only:
            indexes = []
        elif wanted:
            indexes = [int(value) for value in wanted]
        else:
            indexes = [int(item["index"]) for item in segments
                       if item.get("status") != "done" or bool(payload.get("force"))]
        indexes = [value for value in indexes if any(int(item.get("index", 0)) == value for item in segments)]
        indexes = sorted(set(indexes))
        incomplete = [str(item["index"]) for item in segments
                      if item.get("index") in indexes and (item.get("plan_error") or not str(item.get("prompt") or "").strip())]
        if incomplete and not wanted:
            # Relay cannot skip a missing predecessor. Only submit the ready prefix.
            indexes = [index for index in indexes if index < min(map(int, incomplete))]
            if indexes:
                incomplete = []
        if incomplete:
            raise HTTPException(status_code=400, detail="第 " + "、".join(incomplete)
                                + " 段提示词需完善，请修改草稿或点「重新拆本段」；其他段落已保留")
        single = bool(wanted) and len(indexes) == 1
        if project_id in _RUNNING:
            # 正在生成时，允许再点"重跑本段"：**排到当前批次后面按顺序跑**（用户要求可并发点、
            # 但显卡只有一个，所以顺序排队）。整批生成/重跑及后续仍然不允许叠加。
            if not single:
                raise HTTPException(status_code=400, detail="这个项目正在生成中")
            queue = project.setdefault("queued_reruns", [])
            if indexes[0] not in queue:
                queue.append(indexes[0])
            project["generation"] = {**(project.get("generation") or {}),
                                     "queue_message": f"第 {indexes[0]} 段已排入队列"}
            save_project(project)
            return project
        project["queued_reruns"] = []
        first_segment = _segment_at(project, indexes[0]) if indexes else None
        if (first_segment is not None
                and _segment_mode(first_segment.get("mode")) == "chain"
                and _previous_segment(project, indexes[0]) is not None):
            output_dir = Path(_settings().get("comfy_output_dir")
                              or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "output"))
            try:
                require_previous_context(project, indexes[0], output_dir)
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        # 允许"只拼接"：indexes 为空但要求拼接时，直接把已完成的段拼成整片
        if not indexes and not concat_only:
            raise HTTPException(status_code=400, detail="没有需要生成的段落")
        # 重生成上游 → 下游必须跟着重跑：长片是靠"上一段末尾的画面/声音状态"接力的，
        # 上游站位/表演变了，下游接着的就是旧上下文（这就是 done --重roll上游--> stale 这条机制）。
        # 但"单独重跑本段"是用户明确只想动这一段：**不把后面的段打成 stale（那样界面会把
        # 已有视频藏起来，用户以为镜头没了）**，只在项目里记一条提示，界面照常显示旧视频。
        if wanted and not single:
            _mark_downstream_stale(segments, min(indexes))
        # 单独重跑 → 记一条提示（界面显示"因接龙逻辑，一起重跑可能更连贯"）；整批/及后续则清掉。
        # 「只拼接已有分段」没重跑任何段，就**别动**这条提示 —— 否则用户重拼一下，
        # 那句"这段是单独重跑的"就凭空消失了。
        if indexes:
            project["relay_note"] = {"from": indexes[0]} if single else None
        # active_index 一开始就写上第一个要跑的段：否则刚起步、还在等显卡名额（可能等好几分钟）时
        # 它是 None，界面就不知道该把哪一段的「重跑本段」变暗转圈 ——
        # 用户实测：点第 1 段的「重跑本段」界面毫无反应，而后来点的其它段（走排队分支）会变暗。
        project["generation"] = {"status": "queued", "progress": 0.0, "message": "排队中",
                                 "active_index": indexes[0] if indexes else None}
        save_project(project)
        thread = threading.Thread(target=_run_generation,
                                  args=(project_id, indexes, bool(payload.get("concat_after", True))),
                                  name=f"longstory-{project_id}", daemon=True)
        _RUNNING[project_id] = thread
        thread.start()
    return load_project(project_id)


@router.post("/projects/{project_id}/cancel")
def cancel(project_id: str) -> dict[str, Any]:
    project = load_project(project_id)
    # 生成线程还在跑就先落成"正在停止"：这样队列里这一行不会立刻消失（看着像"取消了但还在
    # 后台生成"），等线程真的收到中断、把状态收成 cancelled 之后才消失。
    with _LOCK:
        alive = project_id in _RUNNING
        # 停止后不再跑这个项目的任何一段：把排队中的"重跑本段"一起清空
        project["queued_reruns"] = []
    if alive:
        progress = float((project.get("generation") or {}).get("progress") or 0.0)
        project["generation"] = {"status": "cancelling", "progress": round(progress, 1),
                                 "message": "正在停止…（打断正在渲染的这一段）", "active_index": None}
    else:
        project["generation"] = {"status": "cancelled", "progress": 0.0, "message": "已停止生成",
                                 "active_index": None}
    save_project(project)
    # 只精准打断这个项目自己那一条提示词，不碰别的模块正在渲染的任务。
    _interrupt(_ACTIVE_PROMPTS.get(project_id))
    return project


@router.get("/projects/{project_id}/file")
def project_file(project_id: str) -> FileResponse:
    project = load_project(project_id)
    path = Path(project.get("output_path") or "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="还没有整片成品")
    return FileResponse(path, media_type="video/mp4",
                        filename=project.get("output_name") or path.name)


@router.get("/projects/{project_id}/segments/{index}/file")
def segment_file(project_id: str, index: int) -> FileResponse:
    project = load_project(project_id)
    segment = next((item for item in project.get("segments") or []
                    if int(item.get("index", 0)) == int(index)), None)
    if not segment or not segment.get("video_path") or not Path(segment["video_path"]).is_file():
        raise HTTPException(status_code=404, detail="这一段还没有生成结果")
    preview = _segment_preview(project, index, Path(segment["video_path"]))
    return FileResponse(preview, media_type="video/mp4", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- 项目导出 / 导入 / 清空
# 长篇剧情的素材、每段视频、整片分散在 uploads/、ComfyUI output、out/ 三处，
# 而且项目 JSON 里存的是**绝对路径**，所以导入导出不能复用普通模块那套（那是"一个项目一个目录"）。
# 这里的做法：导出时把 JSON 里的路径改写成包内相对名（files/xxx），文件按顺序放进包里；
# 导入时把新项目的 id 重新命名文件、再把路径写回新的绝对路径。
ARCHIVE_ROOT = "shuziren-longstory"
ARCHIVE_MANIFEST = "manifest.json"


def _safe_archive_name(value: Any, fallback: str = "长片项目") -> str:
    text = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(value or "")).strip().strip(".") or fallback
    return text[:60]


def _path_slots(project: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """项目里所有指向本地文件的字段，顺序固定（导出/导入两边必须一致）。"""
    slots: list[tuple[dict[str, Any], str]] = []
    refs = project.get("refs") or {}
    for kind in ("images", "audios"):
        for item in refs.get(kind) or []:
            if isinstance(item, dict) and item.get("path"):
                slots.append((item, "path"))
    for item in project.get("segments") or []:
        for kind in ("images", "audios"):
            for ref in (item.get("materials") or {}).get(kind, []):
                if isinstance(ref, dict) and ref.get("path"):
                    slots.append((ref, "path"))
        if isinstance(item, dict) and item.get("video_path"):
            slots.append((item, "video_path"))
            context = item.get("audio_context")
            if isinstance(context, dict) and context.get("path"):
                slots.append((context, "path"))
    if project.get("output_path"):
        slots.append((project, "output_path"))
    return slots


@router.get("/projects/{project_id}/export")
def export_project(project_id: str) -> FileResponse:
    """把一个长篇剧情项目打包成 .lszr（就是个 zip）下载。"""
    project = load_project(project_id)
    export_dir = LONGSTORY_DIR / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    destination = export_dir / f'{_safe_archive_name(project.get("name"))}.lszr'
    manifest = json.loads(json.dumps(project, ensure_ascii=False))
    written: dict[Path, str] = {}
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for index, (container, key) in enumerate(_path_slots(manifest), start=1):
            source = Path(str(container.get(key) or ""))
            if not source.is_file():
                container[key] = ""
                continue
            member = f"files/{index:03d}_{source.name}"
            # 同一个文件被多处引用时只写一份
            if source.resolve() not in written:
                archive.write(source, f"{ARCHIVE_ROOT}/{member}")
                written[source.resolve()] = member
            container[key] = written[source.resolve()]
        archive.writestr(f"{ARCHIVE_ROOT}/{ARCHIVE_MANIFEST}",
                         json.dumps(manifest, ensure_ascii=False, indent=1))
    return FileResponse(destination, filename=destination.name, media_type="application/zip")


@router.post("/import")
async def import_project(file: UploadFile = File(...)) -> dict[str, Any]:
    """导入一个 .lszr：素材/分段视频/整片重新落盘并改写路径，生成全新 id（和原项目共存）。"""
    _ensure_dirs()
    with tempfile.NamedTemporaryFile(suffix=".lszr", delete=False) as handle:
        temp_path = Path(handle.name)
        while chunk := await file.read(1 << 20):
            handle.write(chunk)
    try:
        try:
            archive = zipfile.ZipFile(temp_path)
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail="不是有效的长篇剧情项目文件（.lszr）") from exc
        with archive:
            members = {item.filename: item for item in archive.infolist()}
            manifest_member = next((item for item in archive.infolist()
                                    if Path(item.filename).name == ARCHIVE_MANIFEST), None)
            if manifest_member is None:
                raise HTTPException(status_code=400, detail="不是有效的长篇剧情项目文件（缺 manifest.json）")
            try:
                raw = json.loads(archive.read(manifest_member).decode("utf-8"))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"项目文件损坏：{exc}") from exc
            prefix = Path(manifest_member.filename).parent
            # zip 里的名字一律是正斜杠，Windows 上 str(Path(...)/"files/x.png") 会变成反斜杠，
            # 直接用它会查不到成员（导入后素材路径全空）—— 所以统一用 posix 形式拼。
            prefix_posix = prefix.as_posix()
            new_id = uuid.uuid4().hex[:12]
            project: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
            project["id"] = new_id
            project["name"] = _unique_name(str(project.get("name") or "导入的长片"))
            project["mode"] = str(project.get("mode") or "drama")
            if project["mode"] not in PRESETS:
                project["mode"] = "drama"
            project.setdefault("segment_seconds", 8.0)
            project.setdefault("aspect", "16:9")
            project.setdefault("resolution", "480p")
            project.setdefault("story", "")
            project.setdefault("refs", {"images": [], "audios": []})
            project.setdefault("segments", [])
            if not isinstance(project.get("segments"), list):
                project["segments"] = []

            def restore(container: dict[str, Any], key: str, destination: Path) -> None:
                value = str(container.get(key) or "")
                member = members.get(f"{prefix_posix}/{value}") if value.startswith("files/") else None
                if member is None:
                    container[key] = ""
                    return
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target, 1 << 20)
                container[key] = str(destination)

            for kind in ("images", "audios"):
                for item in (project.get("refs") or {}).get(kind) or []:
                    if not isinstance(item, dict):
                        continue
                    slot = int(item.get("slot") or 0)
                    suffix = Path(str(item.get("path") or "")).suffix or ("png" if kind == "images" else "mp3")
                    if not str(suffix).startswith("."):
                        suffix = f".{suffix}"
                    restore(item, "path", UPLOADS_DIR /
                            f"{new_id}_{kind}_{slot}_{uuid.uuid4().hex[:6]}{suffix}")
            for position, item in enumerate(project["segments"], start=1):
                if not isinstance(item, dict):
                    continue
                item["index"] = position
                for kind in ("images", "audios"):
                    for ref in (item.get("materials") or {}).get(kind, []):
                        suffix = Path(str(ref.get("path") or "")).suffix or (".png" if kind == "images" else ".wav")
                        restore(ref, "path", UPLOADS_DIR / f"{new_id}_material_{uuid.uuid4().hex}{suffix}")
                suffix = Path(str(item.get("video_path") or "")).suffix or ".mp4"
                if not str(suffix).startswith("."):
                    suffix = ".mp4"
                item.setdefault("status", "done")
                restore(item, "video_path", UPLOADS_DIR / f"{new_id}_seg_{position:03d}{suffix}")
                context = item.get("audio_context")
                if isinstance(context, dict):
                    restore(context, "path", UPLOADS_DIR / f"{new_id}_context_{position:03d}.flac")
                    context["video_path"] = item.get("video_path", "")
            out_suffix = Path(str(project.get("output_path") or "")).suffix or ".mp4"
            if not str(out_suffix).startswith("."):
                out_suffix = ".mp4"
            restore(project, "output_path",
                    OUT_DIR / f'{_safe_archive_name(project["name"])}_{new_id}{out_suffix}')
            if not project.get("output_path"):
                project["output_name"] = ""
            elif not project.get("output_name"):
                project["output_name"] = Path(project["output_path"]).name
            total = len(project["segments"])
            done = sum(1 for item in project["segments"]
                       if isinstance(item, dict) and item.get("status") == "done")
            project["generation"] = {"status": "idle", "progress": 0.0, "message": "", "active_index": None}
            project["plan_status"] = {"state": "done" if total else "idle", "done": done,
                                      "total": total, "message": "已导入"}
            project["plan_cancel"] = False
            project["created_at"] = time.time()
            save_project(project)
            return project
    finally:
        temp_path.unlink(missing_ok=True)


def _unique_name(name: str) -> str:
    base = _safe_archive_name(name, "导入的长片")
    taken = set()
    _ensure_dirs()
    for path in PROJECTS_DIR.glob("*.json"):
        try:
            taken.add(str(json.loads(path.read_text(encoding="utf-8")).get("name") or ""))
        except (OSError, ValueError):
            continue
    if base not in taken:
        return base
    for index in range(2, 1000):
        candidate = f"{base} {index}"
        if candidate not in taken:
            return candidate
    return f"{base} {uuid.uuid4().hex[:4]}"


@router.post("/projects/{project_id}/clear")
def clear_project(project_id: str) -> dict[str, Any]:
    """「清空本项目」：删掉分段提示词、每段视频和整片，保留项目名/故事/参考素材/画面与生成设置。"""
    project = load_project(project_id)
    with _LOCK:
        if project_id in _RUNNING:
            raise HTTPException(status_code=400, detail="这个项目正在生成，先点「停止生成」再清空")
    removed = 0
    locked: list[str] = []          # 删不掉的文件（被别的程序占用）
    # 删文件是"尽力而为"：任何一步失败都只记录下来，绝不能影响下面"把项目状态落成已清空"。
    # 用户实测过反过来的写法会造成中间态 —— 视频删掉了、分段提示词还留在项目里，
    # 而且接口报 500（红字"请求失败"），得再点一次才恢复一致。
    try:
        for item in project.get("segments") or []:
            path = Path(str((item or {}).get("video_path") or ""))
            if not path.is_file():
                continue
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                # Windows 上"正在被播放器/浏览器读着"的文件删不掉（WinError 32）：
                # 记下来告诉用户，下次清空/重拼时再删。
                locked.append(path.name)
        output = Path(str(project.get("output_path") or ""))
        if output.is_file():
            try:
                output.unlink(missing_ok=True)
                removed += 1
            except OSError:
                locked.append(output.name)
        # 拼接现在是"每次写一个新版本"，清空时要把历次版本一起收掉（被占用的留到下次）
        removed += _prune_outputs(project_id)
        _prune_segment_previews(project_id)
    except Exception as exc:  # noqa: BLE001 - 删文件出任何意外都不该让"清空"半途而废
        _log_error("清空项目时删文件失败", exc)
    project["segments"] = []
    project["output_path"] = ""
    project["output_name"] = ""
    project.pop("output_timeline_changed", None)
    project["generation"] = {"status": "idle", "progress": 0.0, "message": "", "active_index": None}
    project["plan_status"] = {"state": "idle", "done": 0, "total": 0, "message": ""}
    project["plan_cancel"] = False
    result = save_project(project)
    if locked:
        shown = "、".join(locked[:3]) + ("…" if len(locked) > 3 else "")
        result["clear_note"] = (
            f"分段与成片已从项目里清空；但有 {len(locked)} 个视频文件正被占用（{shown}），"
            "多半是播放器还开着——关掉播放器后再点一次清空、或者下次重新拼接时就会自动删掉。")
    return result


def reset_interrupted_projects_on_startup() -> int:
    """只在**真正对外服务的那个进程**启动时收尾上次的残留状态。

    以前这段是模块级直接调用的：只要有人（或误双击 start.bat）再拉起一个进程，
    import 阶段就会先跑一遍收尾，把磁盘上"正在生成"的项目改写成"被中断" ——
    而真正在跑的那个后台线程还在，于是用户看到的就是「队列里没有任务了，可显卡还在跑」，
    队列里的"取消"也点不动。现在改成由 app 的 startup 钩子调用：只有成功绑定端口、
    真正开始服务的进程才会收尾；抢端口失败的那个进程不会再动任何项目状态。
    """
    _ensure_dirs()
    return _reset_interrupted_projects()


router.include_router(longstory_materials.router)
