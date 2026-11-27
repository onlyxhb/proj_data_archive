from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import requests

from .style_lora import is_acceleration_lora
from .render_progress import render_progress
from .h3_pipeline import MODEL, TEXT_ENCODER, adapt_h3_graph
from .h3_timing import H3_CHAIN_CONTEXT_FRAMES
from .audio import audio_duration, cut_audio, pad_audio
from .local_model_lifecycle import release_local_models_before_video
from .config import (
    BASIC_I2V_WORKFLOW_PATH,
    BASIC_REF2V_WORKFLOW_PATH,
    BASIC_T2V_WORKFLOW_PATH,
    COMFY_ROOT,
    ECOM_CHAIN_CONTINUE_WORKFLOW_PATH,
    ECOM_CHAIN_SEGMENT1_WORKFLOW_PATH,
    FEIHOU_REMAKE_WORKFLOW_PATH,
    WORKFLOW_PATH,
    read_resource_text,
    release_id,
    settings_store,
)

ACCEL_LORA_NAME = "H3\\minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
FEIHOU_REMIX_ENHANCER_LORA = "H3\\FeiHou_H3_Remix_Enhancer_v1.safetensors"

# Windows 上起子进程（ffmpeg / ffprobe / ComfyUI 自己）不隐藏窗口就会闪黑框。
# 后台进程没有控制台时（无窗口方式拉起 launch.py）尤其明显：每跑一次 ffmpeg 就弹一个。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 视频质量（剪枝 / 均衡 / 满血）三档模型映射。
# 剪枝 = 当前默认包（pruned 主模型 + nvfp4 qwen + 旧 8 步 lora），保持完全不动。
# 均衡 = 剪枝视频模型/lora 不变，仅把语言模型换成更强的 qwen int8。
# 满血 = 满血主模型（int8 非剪枝）+ 满血 qwen int8 + 对应满血 768p 8 步 lora。
# 首尾帧(fl2va) 与 多参(ref2va) 分别对应用户自己放的满血文件。
_PRUNED_MAIN = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
_FULL_MAIN = {
    # 与工作流中现有剪枝 unet 一致，携带 diffusion_models 下的 minimax 子目录前缀。
    "fl2va": "minimax\\minimax_h3_fl2va_int8_convrot.safetensors",
    "ref2va": "minimax\\minimax_h3_ref2va_int8_convrot.safetensors",
}
_FULL_LORA = {
    "fl2va": "H3\\minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    "ref2va": "H3\\minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
}
_FOUR_STEP_LORA = {
    "fl2va": "H3\\minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors",
    "ref2va": "H3\\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
}
# 剪枝/均衡（pruned 主模型）专用的四步加速 LoRA
# （minimax_h3_turbo_v4_step600_ema_pruned，591MB，就是"只给剪枝模型用"的那个）。
# 满血模型继续用上面 _FOUR_STEP_LORA 里那两份 768p/v0.1 的四步 LoRA，行为不变。
_FOUR_STEP_LORA_PRUNED = "H3\\minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"


def _four_step_lora_for(workflow: dict[str, Any], kind: str) -> str:
    """4/6 步到底用哪份四步 LoRA：剪枝主模型用剪枝专用那份，满血用原来的。"""
    pruned = False
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        name = str(node.get("inputs", {}).get("unet_name") or "")
        if "pruned" in name.replace("\\", "/").rsplit("/", 1)[-1].lower():
            pruned = True
            break
    if pruned and (COMFY_ROOT / "models" / "loras" / Path(_FOUR_STEP_LORA_PRUNED)).is_file():
        return _FOUR_STEP_LORA_PRUNED
    return _FOUR_STEP_LORA[kind]


def apply_four_step_acceleration(workflow: dict[str, Any], steps: int) -> dict[str, Any]:
    """Only the new 4/6-step path changes adapters and distilled sampling.

    LightX2V attention/MLP adapters have the same target shapes on our full and
    pruned checkpoints (no incompatible AdaLN patches). Task families remain
    separate. Existing 8/10 and legacy step settings are untouched.
    """
    if any(n.get("inputs", {}).get("unet_name") == MODEL for n in workflow.values()):
        return workflow
    if int(steps) not in {4, 6}:
        return workflow
    kind = _quality_kind(workflow)
    lora = _four_step_lora_for(workflow, kind)
    if not (COMFY_ROOT / "models" / "loras" / Path(lora)).is_file():
        raise ValueError(f"四步加速 LoRA 缺失：{lora}")
    shift_video = 6.0 if kind == "fl2va" else 12.0
    for node in workflow.values():
        inputs = node.get("inputs", {})
        for key in ("lora", "lora_name"):
            if is_acceleration_lora(inputs.get(key)):
                inputs[key] = lora
        for key, slot in inputs.items():
            if key.startswith("lora_") and isinstance(slot, dict) and is_acceleration_lora(slot.get("lora")):
                slot["lora"] = lora
        if node.get("class_type") == "KSamplerSelect":
            inputs["sampler_name"] = "euler"
        elif node.get("class_type") == "BasicScheduler":
            inputs["scheduler"] = "simple"
        elif node.get("class_type") == "MiniMaxH3MultiRateSamplerEXPT8":
            inputs["shift_video"] = shift_video
            inputs["shift_audio"] = 3.0

    # Patch each terminal model consumer, after the LoRA/attention loaders.
    # T8's multirate sampler owns its shifts and needs no additional node.
    sources: dict[tuple, str] = {}
    for node in list(workflow.values()):
        if node.get("class_type") not in {"BasicGuider", "CFGGuider", "BasicScheduler"}:
            continue
        inputs = node.get("inputs", {})
        source = inputs.get("model")
        if not isinstance(source, list):
            continue
        key = tuple(source)
        if key not in sources:
            nid = str(max((int(i) for i in workflow if str(i).isdigit()), default=900) + 1)
            workflow[nid] = {
                "class_type": "MiniMaxH3SigmaShift",
                "inputs": {"model": source, "shift_video": shift_video, "shift_audio": 3.0},
                "_meta": {"title": "四步加速采样参数"},
            }
            sources[key] = nid
        inputs["model"] = [sources[key], 0]
    return workflow
_QEN_NVFP4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
_QWEN_INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"


def _quality_kind(workflow: dict[str, Any]) -> str:
    """Infer fl2va (首尾帧) vs ref2va (多参) from the workflow's UNetLoader."""
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        unet = node.get("inputs", {}).get("unet_name")
        if unet:
            name = str(unet).replace("\\", "/").rsplit("/", 1)[-1]
            if "ref2va" in name:
                return "ref2va"
            if "fl2va" in name:
                return "fl2va"
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        unet = node.get("inputs", {}).get("unet_name")
        if unet:
            name = str(unet).replace("\\", "/").rsplit("/", 1)[-1]
            if "ref2v" in name:
                return "ref2va"
            if "fl2v" in name:
                return "fl2va"
    return "ref2va"


def _pick_lora(kind: str, quality: str | None) -> str:
    """Return the 8-step acceleration LoRA for the given quality/kind."""
    q = str(quality or "").strip().lower()
    if q == "full":
        return _FULL_LORA.get(kind, _FULL_LORA["ref2va"])
    # pruned / balanced use the existing packaged LoRA.
    return ACCEL_LORA_NAME


def apply_video_quality(workflow: dict[str, Any], quality: str | None) -> dict[str, Any]:
    """All H3 task families use the same fusion checkpoint."""
    result = deepcopy(workflow)
    for node in result.values():
        inputs = node.get("inputs", {})
        if node.get("class_type") == "UNETLoader":
            inputs["unet_name"] = MODEL
        elif node.get("class_type") == "CLIPLoader":
            inputs["clip_name"] = TEXT_ENCODER
    return result


ASPECT_RATIOS = {
    "1:1": "1:1 (Square)",
    "2:3": "2:3 (Portrait Photo)",
    "3:2": "3:2 (Photo)",
    "3:4": "3:4 (Portrait Standard)",
    "4:3": "4:3 (Standard)",
    "9:16": "9:16 (Portrait Widescreen)",
    "16:9": "16:9 (Widescreen)",
    "21:9": "21:9 (Ultrawide)",
}
RESOLUTIONS = {"360p": 0.2, "480p": 0.4, "540p": 0.7, "720p": 0.9, "900p": 1.5, "1080p": 2.0}


def _find_node_by_class_type(workflow: dict[str, Any], class_types: tuple[str, ...]) -> tuple[str, dict[str, Any]]:
    """Return (node_id, node) for the first node matching any class type."""
    for node_id, node in workflow.items():
        if isinstance(node, dict) and node.get("class_type") in class_types:
            return node_id, node
    return "", {}


def apply_model_unload_policy(workflow: dict[str, Any], unload: bool) -> dict[str, Any]:
    """镜头之间是否卸载模型。

    六个工作流末尾都挂着 Comfyui-Memory_Cleanup 的两个末端节点：
    ``VRAMCleanup``（offload_model 卸载模型 + offload_cache 清显存缓存）和
    ``RAMCleanup``（额外固定 sleep(1)×retry_times，并刷掉 Windows 系统文件
    缓存，使下一次加载无法复用 mmap 页缓存）。

    ``unload=True`` 时一个字符都不动，和修改前逐字节一致；只有关闭时
    才做两件事：把 offload_model 置回 False（保留 offload_cache 清显存缓存），
    并移除 RAMCleanup。两个节点都是末端节点，没有别的节点消费它们的输出，
    按 class_type 查找而不是硬编码 id，所以六个工作流共用这一份逻辑。
    """
    if unload:
        return workflow
    for node_id in [
        node_id for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == "VRAMCleanup"
    ]:
        inputs = workflow[node_id].get("inputs")
        if isinstance(inputs, dict) and "offload_model" in inputs:
            inputs["offload_model"] = False
    for node_id in [
        node_id for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == "RAMCleanup"
    ]:
        workflow.pop(node_id, None)
    return workflow


def inject_chain_workflow(
    workflow: dict[str, Any],
    *,
    is_first: bool,
    prompt_mode: str = "multi_reference",
    prompt: str,
    reference_images: list[str],
    audio_name: str | None,
    extra_audio_names: list[str] | None = None,
    duration: float,
    aspect: str,
    resolution: str,
    seed: int,
    load_clip_index: int,
    save_clip_index: int,
    save_prefix: str,
    context_dir: str = "h3_context/ecom",
    chain: bool = True,
    steps: int = 8,
    lora_strength: float = 1.0,
    reference_audio: str | None = None,
    reference_video: str | None = None,
    reference_video_width: int = 0,
    reference_video_height: int = 0,
    motion_context_video: str | None = None,
    drive_video_audio: bool = False,
    audio_mode: str | None = None,
    source_as_reference: bool = True,
    exact_duration: bool = False,
    video_quality: str | None = None,
    style_lora: dict | None = None,
    h3: dict | None = None,
) -> dict[str, Any]:
    """Inject a reference-image H3 Ref2VA segment with optional Motion-Context chaining.

    With ``chain=True``: segment 1 uses the stock graph, later segments wire the
    previous clip's latent through MiniMaxH3MotionContext so consecutive 4-15s
    H3 clips continue the same motion, camera, subject and scene (无缝一镜到底).
    With ``chain=False`` every segment is an independent clip (each may change
    framing / move the camera), which is what a product showcase wants — a clean
    cut between segments is acceptable and even desirable.
    """
    if prompt_mode not in {
        "text_to_video", "first_frame", "last_frame", "first_last", "multi_reference",
    }:
        raise ValueError("接龙提示词模式无效")
    result = apply_video_quality(workflow, video_quality)

    for node in result.values():
        inputs = node.get("inputs", {})
        node_type = node.get("class_type")
        if node_type == "ResolutionSelector":
            inputs["aspect_ratio"] = ASPECT_RATIOS.get(aspect, ASPECT_RATIOS["9:16"])
            inputs["megapixels"] = RESOLUTIONS.get(resolution, RESOLUTIONS["480p"])
        elif node_type == "PrimitiveFloat":
            value = max(4.0, min(15.0, float(duration)))
            inputs["value"] = value if exact_duration else int(round(value))
        elif node_type == "PrimitiveStringMultiline":
            inputs["value"] = prompt
        elif node_type == "RandomNoise":
            inputs["noise_seed"] = int(seed)
        elif node_type == "SaveVideo":
            inputs["filename_prefix"] = save_prefix
        elif node_type == "MiniMaxH3MultiRateSamplerEXPT8":
            # Respect the project's configured inference step count ("LoRA 步数").
            inputs["video_steps"] = max(4, min(25, int(steps)))
            inputs["audio_steps"] = max(4, min(25, int(steps)))
        elif node_type == "Power Lora Loader (rgthree)":
            # rgthree Power Lora Loader 把每路 LoRA 的强度放在 lora_N["strength"] 里，
            # 需在此写入用户选定的 LoRA 强度，否则电商接龙的强度滑杆不会生效。
            for key, slot in list(inputs.items()):
                if (isinstance(slot, dict) and key.startswith("lora_")
                        and "strength" in slot and is_acceleration_lora(slot.get("lora"))):
                    slot["strength"] = max(0.0, min(2.0, float(lora_strength)))
        elif node_type == "MiniMaxH3MotionContext":
            if "context_length" in inputs and not isinstance(inputs["context_length"], str):
                inputs["context_length"] = str(inputs["context_length"])
            if "audio_context_length" in inputs and isinstance(inputs["audio_context_length"], str):
                try:
                    inputs["audio_context_length"] = int(inputs["audio_context_length"])
                except (TypeError, ValueError):
                    pass

    # Map reference images onto the LoadImage slots in order. <Picture 1> is the
    # chosen 带货主图 (identity + background + composition), then any bound
    # 人物图 / 产品图 / 风格图 references follow as extra identity/product/style
    # anchors. Unused slots keep the first image so ComfyUI never opens an empty
    # input path.
    load_image_ids = sorted(
        (
            str(node_id) for node_id, node in result.items()
            if isinstance(node, dict) and node.get("class_type") == "LoadImage"
        ),
        key=lambda node_id: int(node_id) if node_id.isdigit() else 10**9,
    )
    fallback = reference_images[0] if reference_images else ""
    for index, node_id in enumerate(load_image_ids):
        result[node_id]["inputs"]["image"] = (
            reference_images[index] if index < len(reference_images) else fallback
        )

    # Audio drives lip-sync. The normal chain receives a dedicated LoadAudio.
    # Video replication reuses the source segment's own audio, so it can wire the
    # VHS_LoadVideo outputs directly without creating a second copy.
    cond_id, cond_node = _find_node_by_class_type(result, ("MiniMaxH3AudioConditioningT8",))
    if cond_node:
        existing_ids = [int(node_id) for node_id in result if str(node_id).isdigit()]
        cond_inputs = cond_node["inputs"]
        next_id = (max(existing_ids) + 1) if existing_ids else 900
        # The legacy e-commerce graph ships with three picture slots, while the
        # H3 conditioning node accepts up to nine. Expand only when the current
        # job actually supplies more pictures so one- and three-image relay
        # graphs remain byte-for-byte compatible with their previous wiring.
        for index in range(len(load_image_ids), min(9, len(reference_images))):
            node_id = str(next_id)
            next_id += 1
            result[node_id] = {
                "inputs": {"image": reference_images[index]},
                "class_type": "LoadImage",
                "_meta": {"title": f"接龙参考图 {index + 1}"},
            }
            load_image_ids.append(node_id)
            cond_inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]
        if prompt_mode in {"first_frame", "last_frame", "first_last"}:
            required = 2 if prompt_mode == "first_last" else 1
            if len(reference_images) < required or len(load_image_ids) < required:
                raise ValueError("当前接龙模式缺少所需的首帧或尾帧图片")
            for key in list(cond_inputs):
                if key.startswith("ref_images.") or key in {"first_frame", "last_frame"}:
                    cond_inputs.pop(key, None)
            first_id = load_image_ids[0]
            result[first_id]["inputs"]["image"] = reference_images[0]
            if prompt_mode in {"first_frame", "first_last"}:
                cond_inputs["first_frame"] = [first_id, 0]
            if prompt_mode == "last_frame":
                cond_inputs["last_frame"] = [first_id, 0]
            elif prompt_mode == "first_last":
                last_id = load_image_ids[1]
                result[last_id]["inputs"]["image"] = reference_images[1]
                cond_inputs["last_frame"] = [last_id, 0]
            cond_inputs["task_type"] = {
                "first_frame": "I2VA", "last_frame": "L2VA", "first_last": "FL2VA",
            }[prompt_mode]
        elif prompt_mode == "text_to_video":
            for key in list(cond_inputs):
                if key.startswith("ref_images.") or key in {"first_frame", "last_frame"}:
                    cond_inputs.pop(key, None)
            cond_inputs["task_type"] = "T2VA"
        video_node_id = ""
        if reference_video:
            video_node_id = str(next_id)
            next_id += 1
            result[video_node_id] = {
                "inputs": {
                    "video": reference_video,
                    "force_rate": 24,
                    "custom_width": max(0, int(reference_video_width)),
                    "custom_height": max(0, int(reference_video_height)),
                    "frame_load_cap": 360,
                    "skip_first_frames": 0,
                    "select_every_nth": 1,
                },
                "class_type": "VHS_LoadVideo",
                "_meta": {"title": "复刻源视频参考"},
            }
            for key in list(cond_inputs):
                if (key.startswith("ref_videos.ref_video_")
                        or key.startswith("ref_video_audios.ref_video_audio_")):
                    cond_inputs.pop(key, None)
            cond_inputs["ref_videos.ref_video_0"] = [video_node_id, 0]
            if drive_video_audio:
                cond_inputs["ref_video_audios.ref_video_audio_0"] = [video_node_id, 2]
        audio_node_id = ""
        extra_audio_ids: list[str] = []
        if audio_name:
            audio_node_id = str(next_id)
            next_id += 1
            result[audio_node_id] = {
                "inputs": {"audio": audio_name},
                "class_type": "LoadAudio",
                "_meta": {"title": "带货参考配音"},
            }
        for audio_index, extra_audio_name in enumerate((extra_audio_names or [])[:2], 1):
            extra_audio_id = str(next_id)
            next_id += 1
            result[extra_audio_id] = {
                "inputs": {"audio": extra_audio_name},
                "class_type": "LoadAudio",
                "_meta": {"title": f"额外音色参考 {audio_index}"},
            }
            extra_audio_ids.append(extra_audio_id)
        if chain and len(reference_images) == 1:
            # Talking-head has one scene image, not three different references.
            for key in list(cond_inputs):
                if key.startswith("ref_images.ref_image_") and int(key.rsplit("_", 1)[1]) >= 1:
                    cond_inputs.pop(key)
        if not chain:
            # Independent product references must never become fixed keyframes.
            cond_inputs.pop("first_frame", None)
            cond_inputs.pop("last_frame", None)
            cond_inputs["task_type"] = "Ref2VA"
            for key in list(cond_inputs):
                if key.startswith("ref_images.ref_image_") and int(key.rsplit("_", 1)[1]) >= len(reference_images):
                    cond_inputs.pop(key)
        elif chain and not reference_images:
            # A text-only canvas root still saves Motion Context for later clips.
            cond_inputs.pop("first_frame", None)
            cond_inputs.pop("last_frame", None)
            cond_inputs["task_type"] = "Ref2VA" if reference_video else "T2VA"
            for key in list(cond_inputs):
                if key.startswith("ref_images.ref_image_"):
                    cond_inputs.pop(key)
        for key in list(cond_inputs):
            if key.startswith("ref_audios.ref_audio_") or key.startswith("drive_audio"):
                cond_inputs.pop(key, None)
        if drive_video_audio and video_node_id:
            cond_inputs["ref_audios.ref_audio_0"] = [video_node_id, 2]
            cond_inputs["drive_audio"] = [video_node_id, 2]
        elif audio_node_id:
            cond_inputs["ref_audios.ref_audio_0"] = [audio_node_id, 0]
            cond_inputs["drive_audio"] = [audio_node_id, 0]
            for audio_index, extra_audio_id in enumerate(extra_audio_ids, 1):
                cond_inputs[f"ref_audios.ref_audio_{audio_index}"] = [extra_audio_id, 0]
        if "audio_mode" in cond_inputs:
            resolved_audio_mode = (
                str(audio_mode).lower()
                if audio_mode is not None
                else ("lock_source" if audio_node_id or drive_video_audio else "native")
            )
            if resolved_audio_mode not in {"native", "reference_only", "lock_source", "remix_source"}:
                raise ValueError(f"不支持的音频驱动模式：{resolved_audio_mode}")
            if resolved_audio_mode != "native" and not (audio_node_id or drive_video_audio):
                raise ValueError(f"音频驱动模式 {resolved_audio_mode} 需要连接参考音频")
            cond_inputs["audio_mode"] = resolved_audio_mode
        if "add_source_as_reference" in cond_inputs:
            cond_inputs["add_source_as_reference"] = bool(source_as_reference)

    # Save every runnable segment, including a single-segment rerun. A later
    # full-project run can then continue from that saved latent even though the
    # single-segment run itself intentionally had no previous context to load.
    save_id, save_node = _find_node_by_class_type(result, ("MiniMaxH3MotionContextSaveLatent",))
    if save_node:
        save_node["inputs"]["clip_index"] = int(save_clip_index)
        # SaveLatent's folder_paths splits the prefix into subdir + filename,
        # so a trailing "/clip" puts the latent inside the shared context
        # directory where LoadLatent can scan for *_NNNNN.safetensors.
        save_node["inputs"]["filename_prefix"] = f"{context_dir}/clip"
    if chain and not is_first:
        load_id, load_node = _find_node_by_class_type(result, ("MiniMaxH3MotionContextLoadLatent",))
        if motion_context_video:
            _, context_node = _find_node_by_class_type(result, ("MiniMaxH3MotionContext",))
            if not load_node or not context_node:
                raise RuntimeError("缺少画布接龙所需的运动上下文节点")
            # A rendered tail is a pinned timeline prefix, not an ordinary reference video.
            result[load_id] = {
                "class_type": "VHS_LoadVideo",
                "inputs": {
                    "video": motion_context_video, "force_rate": 24, "custom_width": 0,
                    "custom_height": 0, "frame_load_cap": H3_CHAIN_CONTEXT_FRAMES,
                    "skip_first_frames": 0, "select_every_nth": 1,
                },
                "_meta": {"title": "上一段视频尾部"},
            }
            context_node["inputs"].pop("context_latent", None)
            context_node["inputs"]["context_frames"] = [load_id, 0]
        elif load_node:
            load_node["inputs"]["clip_index"] = int(load_clip_index)
            load_node["inputs"]["latent_path"] = context_dir
    return adapt_h3_graph(result, h3, relay=chain)


def h3_generation_duration(final_duration: float) -> float:
    """H3 accepts 4–15 s; final fractional duration is applied after render."""
    return round(max(4.0, min(15.0, float(final_duration))), 3)


def inject_workflow(
    workflow: dict[str, Any],
    prompt: str,
    image_names: list[str],
    audio_name: str,
    duration: float,
    aspect: str,
    resolution: str,
    steps: int,
    lora_strength: float,
    narrative_mode: bool = False,
    video_quality: str | None = None,
    style_lora: dict | None = None,
    silent_visual: bool = False,
    seed: int | None = None,
    h3: dict | None = None,
) -> dict[str, Any]:
    result = apply_video_quality(workflow, video_quality)
    if "115" in result:
        result["115"]["inputs"]["aspect_ratio"] = ASPECT_RATIOS.get(aspect, ASPECT_RATIOS["9:16"])
        result["115"]["inputs"]["megapixels"] = RESOLUTIONS.get(resolution, RESOLUTIONS["480p"])
    if "197" in result:
        result["197"]["inputs"]["text"] = prompt
    if "143" in result:
        result["143"]["inputs"]["audio"] = audio_name
    for node in result.values():
        inputs = node.get("inputs", {})
        if node.get("class_type") == "BasicScheduler" and "steps" in inputs:
            inputs["steps"] = max(4, min(25, int(steps)))
        elif (node.get("class_type") == "LoraLoaderModelOnly" and "strength_model" in inputs
              and is_acceleration_lora(inputs.get("lora_name"))):
            inputs["strength_model"] = max(0.0, min(2.0, float(lora_strength)))
        elif node.get("class_type") == "AudioCrop":
            inputs["start_time"] = "0:00"
            # The bundled legacy AudioCrop node parses the seconds component
            # with int(), so decimal mm:ss values fail before sampling starts.
            # Input audio is already cut to the exact shot duration; use a
            # ceil-rounded guard range here and trim video frames precisely later.
            total_seconds = max(1, int(math.ceil(duration)))
            minutes, seconds = divmod(total_seconds, 60)
            inputs["end_time"] = f"{minutes}:{seconds:02d}"
        elif node.get("class_type") == "RandomNoise" and seed is not None:
            # Per-shot seed override: None keeps the workflow's built-in fixed
            # seed (the default locked behaviour); an integer re-rolls the take.
            inputs["noise_seed"] = int(seed)
    minimax = result.get("136", {}).get("inputs", {})
    if silent_visual:
        for key in list(minimax):
            if key.startswith("ref_audios.ref_audio_"):
                minimax.pop(key)
        # Music is muxed from the source after render, never used as a mouth driver.
        result["125"]["inputs"]["latent_image"] = ["136", 1]
        result["195"]["inputs"]["audio"] = ["191", 0]
    if narrative_mode:
        # Narrative mode uses the uploaded audio only to calculate duration.
        # It must never become an H3 reference or a locked lip-sync source.
        for key in list(minimax):
            if key.startswith("ref_audios.ref_audio_"):
                minimax.pop(key, None)
        if "125" in result:
            result["125"]["inputs"]["latent_image"] = ["136", 1]
        result["910"] = {
            "inputs": {"samples": ["125", 0], "vae": ["120", 0]},
            "class_type": "VAEDecodeAudio",
            "_meta": {"title": "解码 H3 环境声"},
        }
        # H3 is still allowed to synthesize diegetic ambience and physical
        # effects, but its native audio can occasionally hallucinate speech.
        # Separate the generated soundtrack and deliberately discard only the
        # Vocals output (index 3). Recombining Bass, Drums and Other preserves
        # footsteps, impacts, doors, weather and room tone without muting the
        # whole shot.
        result["911"] = {
            "inputs": {
                "audio": ["910", 0],
                "chunk_fade_shape": "linear",
                "chunk_length": 10.0,
                "chunk_overlap": 0.1,
            },
            "class_type": "AudioSeparation",
            "_meta": {"title": "分离 H3 原声中的人声"},
        }
        result["912"] = {
            "inputs": {
                "audio1": ["911", 0],
                "audio2": ["911", 1],
                "merge_method": "add",
            },
            "class_type": "AudioMerge",
            "_meta": {"title": "合并低频与物理冲击声"},
        }
        result["913"] = {
            "inputs": {
                "audio1": ["912", 0],
                "audio2": ["911", 2],
                "merge_method": "add",
            },
            "class_type": "AudioMerge",
            "_meta": {"title": "合并无人物声的环境音轨"},
        }
        if "195" in result:
            result["195"]["inputs"]["audio"] = ["913", 0]
    for key in list(minimax):
        if key.startswith("ref_images.ref_image_"):
            connection = minimax.pop(key)
            if isinstance(connection, list) and connection:
                old_id = str(connection[0])
                if result.get(old_id, {}).get("class_type") == "LoadImage":
                    result.pop(old_id, None)
    for index, image_name in enumerate(image_names[:9 if narrative_mode else 3]):
        node_id = str(900 + index)
        result[node_id] = {
            "inputs": {"image": image_name},
            "class_type": "LoadImage",
            "_meta": {"title": f"数字人参考图 {index + 1}"},
        }
        minimax[f"ref_images.ref_image_{index}"] = [node_id, 0]
    return adapt_h3_graph(result, h3)


def inject_basic_video_workflow(
    workflow: dict[str, Any], *, mode: str, prompt: str, image_names: list[str],
    audio_names: list[str], video_names: list[str] | None = None,
    duration: float, aspect: str, resolution: str,
    steps: int = 8, lora_strength: float = 1.0,
    video_quality: str | None = None,
    style_lora: dict | None = None,
    seed: int | None = None,
    h3: dict | None = None,
) -> dict[str, Any]:
    """Inject one independent 4–15 s H3 job without relay or concatenation."""
    allowed = {"text_to_video", "first_frame", "last_frame", "first_last", "multi_reference"}
    if mode not in allowed:
        raise ValueError("基础视频模式无效")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 64):
        raise ValueError("seed 必须是 0..2**64-1 的整数或 null")
    result = apply_video_quality(workflow, video_quality)
    safe_duration = h3_generation_duration(duration)
    for node in result.values():
        inputs = node.get("inputs", {})
        node_type = node.get("class_type")
        if node_type == "ResolutionSelector":
            inputs["aspect_ratio"] = ASPECT_RATIOS.get(aspect, ASPECT_RATIOS["16:9"])
            inputs["megapixels"] = RESOLUTIONS.get(resolution, RESOLUTIONS["480p"])
        elif node_type == "PrimitiveFloat":
            inputs["value"] = safe_duration
        elif node_type in {"CR Text", "PrimitiveStringMultiline"}:
            if "text" in inputs:
                inputs["text"] = prompt
            if "value" in inputs:
                inputs["value"] = prompt
        elif node_type == "MiniMaxH3ImageToVideo" and isinstance(inputs.get("prompt"), str):
            # The stock H3 image-to-video workflow stores its prompt directly
            # on the conditioning node instead of using a separate text node.
            inputs["prompt"] = prompt
        elif node_type == "RandomNoise":
            inputs["noise_seed"] = seed if seed is not None else int(time.time_ns() % (2 ** 63 - 1))
        elif node_type == "SaveVideo":
            inputs["filename_prefix"] = f"basic_video_{mode}"
        elif node_type == "BasicScheduler" and "steps" in inputs:
            inputs["steps"] = max(4, min(25, int(steps)))

    # Apply the same 8-step acceleration LoRA used by the main storyboard
    # workflow so basic-video can select step count / strength too. We insert a
    # LoraLoaderModelOnly node after the UNet (and its attention backend) and
    # rewire every model consumer onto its output.
    unet_id = next((str(node_id) for node_id, node in result.items() if node.get("class_type") == "UNETLoader"), None)
    attention_id = next(
        (str(node_id) for node_id, node in result.items()
         if node.get("class_type") in {"PathchSageAttentionKJ", "ModelAttentionBackend"}), unet_id,
    )
    model_source = attention_id or unet_id
    if model_source:
        existing_ids = [int(node_id) for node_id in result if str(node_id).isdigit()]
        lora_id = str((max(existing_ids) + 1) if existing_ids else 200)
        result[lora_id] = {
            "inputs": {
                "lora_name": _pick_lora(_quality_kind(result), video_quality),
                "strength_model": max(0.0, min(2.0, float(lora_strength))),
                "model": [model_source, 0],
            },
            "class_type": "LoraLoaderModelOnly",
            "_meta": {"title": "基础视频加速 LoRA"},
        }
        for node_id, node in result.items():
            if node_id in {lora_id, model_source}:
                continue
            model = node.get("inputs", {}).get("model")
            if isinstance(model, list) and len(model) == 2 and model[0] in {model_source, unet_id}:
                node["inputs"]["model"] = [lora_id, 0]

    if mode == "text_to_video":
        return adapt_h3_graph(result, h3)

    if mode in {"first_frame", "last_frame", "first_last"}:
        required = 2 if mode == "first_last" else 1
        if len(image_names) < required:
            raise ValueError("当前模式缺少所需的首帧或尾帧图片")
        conditioning_id, conditioning = next(
            ((str(node_id), node) for node_id, node in result.items()
             if node.get("class_type") == "MiniMaxH3ImageToVideo"),
            ("", None),
        )
        if conditioning is None:
            raise RuntimeError("基础图生视频工作流缺少 MiniMaxH3ImageToVideo")
        inputs = conditioning["inputs"]
        load_ids = [
            str(node_id) for node_id, node in result.items()
            if node.get("class_type") == "LoadImage"
        ]
        first_loader = load_ids[0] if load_ids else "900"
        result[first_loader] = {
            "inputs": {"image": image_names[0]}, "class_type": "LoadImage",
            "_meta": {"title": "基础视频帧图片"},
        }
        inputs.pop("first_frame", None)
        inputs.pop("last_frame", None)
        if mode in {"first_frame", "first_last"}:
            inputs["first_frame"] = [first_loader, 0]
        if mode == "last_frame":
            inputs["last_frame"] = [first_loader, 0]
        elif mode == "first_last":
            result["901"] = {
                "inputs": {"image": image_names[1]}, "class_type": "LoadImage",
                "_meta": {"title": "基础视频尾帧"},
            }
            inputs["last_frame"] = ["901", 0]
        return adapt_h3_graph(result, h3)

    if not image_names:
        raise ValueError("多参生视频至少需要一张参考图")
    conditioning = next(
        (node for node in result.values() if node.get("class_type") == "MiniMaxH3ReferenceToVideo"),
        None,
    )
    if conditioning is None:
        raise RuntimeError("基础多参工作流缺少 MiniMaxH3ReferenceToVideo")
    inputs = conditioning["inputs"]
    for key in list(inputs):
        if (key.startswith("ref_images.ref_image_")
                or key.startswith("ref_audios.ref_audio_")
                or key.startswith("ref_videos.ref_video_")
                or key.startswith("ref_video_audios.ref_video_audio_")):
            connection = inputs.pop(key)
            if isinstance(connection, list) and connection:
                old_id = str(connection[0])
                if result.get(old_id, {}).get("class_type") in {"LoadImage", "LoadAudio", "VHS_LoadVideo"}:
                    result.pop(old_id, None)
    # 槽位上限对齐 H3 节点：参考图 9、参考音频 3、参考视频 3
    for index, name in enumerate(image_names[:9]):
        node_id = str(900 + index)
        result[node_id] = {
            "inputs": {"image": name}, "class_type": "LoadImage",
            "_meta": {"title": f"基础视频参考图 {index + 1}"},
        }
        inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]
    for index, name in enumerate(audio_names[:3]):
        node_id = str(930 + index)
        result[node_id] = {
            "inputs": {"audio": name}, "class_type": "LoadAudio",
            "_meta": {"title": f"基础视频参考音频 {index + 1}"},
        }
        inputs[f"ref_audios.ref_audio_{index}"] = [node_id, 0]
    for index, name in enumerate((video_names or [])[:3]):
        node_id = str(950 + index)
        result[node_id] = {
            "inputs": {
                "video": name, "force_rate": 24, "custom_width": 0, "custom_height": 0,
                "frame_load_cap": 360, "skip_first_frames": 0, "select_every_nth": 1,
            },
            "class_type": "VHS_LoadVideo",
            "_meta": {"title": f"基础视频参考 {index + 1}"},
        }
        inputs[f"ref_videos.ref_video_{index}"] = [node_id, 0]
        inputs[f"ref_video_audios.ref_video_audio_{index}"] = [node_id, 2]
    return adapt_h3_graph(result, h3)


def _run(command: list[str], timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    # 同 audio._run：ffmpeg/ffprobe 会原样输出文件元数据，可能是非本机默认编码的字节；
    # 硬解会让读取线程崩掉、stderr 变 None。固定 UTF-8 解 + 替换不可解码字节，避免同类崩溃。
    return subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False, creationflags=_NO_WINDOW,
    )


def video_fps(path: Path) -> float:
    settings = settings_store.load()
    result = _run([
        str(settings["ffprobe_path"]), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate", "-of", "default=nw=1:nk=1", str(path),
    ], timeout=30)
    value = result.stdout.strip()
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            return float(numerator) / max(float(denominator), 1.0)
        return float(value)
    except ValueError:
        return 24.0


def video_size(path: Path) -> tuple[int, int] | None:
    """Return the coded frame size of a clip's first video stream, if readable."""
    settings = settings_store.load()
    result = _run([
        str(settings["ffprobe_path"]), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
    ], timeout=30)
    line = next((text for text in result.stdout.splitlines() if text.strip()), "")
    try:
        width, height = line.strip().split("x")[:2]
        return int(width), int(height)
    except (ValueError, IndexError):
        return None


def _release_metadata() -> list[str]:
    """成片容器元数据：写入发行编号与生成时间，用于追溯泄漏来源。

    只改容器的元数据标签，不动画面与音频，也不需要重新编码，所以对成片
    内容零影响；客户删掉随包发行标识后读不到编号，后端启动期就会拦下。
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    return ["-metadata", f"comment=shuziren release={release_id() or 'unmarked'} at={stamp}"]


def _concat_failure(video_paths: list[Path], stderr: str, prefix: str) -> RuntimeError:
    """Describe why concatenation failed.

    Clips regenerated at a different resolution are the common cause and the
    raw ffmpeg dump is unreadable for the operator, so that case is named
    directly. Any other failure keeps its own message plus the ffmpeg output so
    a corrupt clip or a missing audio track stays diagnosable.
    """
    sizes = [video_size(path) for path in video_paths]
    if len(sizes) > 1 and all(sizes) and len(set(sizes)) > 1:
        return RuntimeError("最终视频拼合失败，原因：分镜分辨率不统一。")
    return RuntimeError(f"{prefix}{stderr[-500:]}")


def workflow_failure_message(label: str, status: dict[str, Any]) -> str:
    """把 ComfyUI 的原始 status.messages 翻成人话（用户看到的报错不该是一坨 JSON）。

    - execution_interrupted：执行被 /interrupt 打断（点了停止、队列被清空、别的模块调了中断、
      或者引擎被重启）。这不是"参数不对"，重试即可。
    - execution_error：某个节点真的报错了，把节点类型和异常信息带出来。
    - 其它：保留原始信息尾部，方便排查。
    """
    messages = status.get("messages") or []
    for item in messages:
        if isinstance(item, list) and len(item) > 1 and item[0] == "execution_interrupted":
            detail = item[1] if isinstance(item[1], dict) else {}
            node = str(detail.get("node_type") or "") + (
                f"（节点 {detail.get('node_id')}）" if detail.get("node_id") else "")
            return (f"{label}这次被中断了：执行到 {node or '中途'} 时收到中断指令。"
                    "常见原因是点了停止 / 队列被清空 / 别的任务或引擎重启打断了它；"
                    "模型已自动卸载，直接重试即可。")
    for item in messages:
        if isinstance(item, list) and len(item) > 1 and item[0] == "execution_error":
            detail = item[1] if isinstance(item[1], dict) else {}
            node = str(detail.get("node_type") or "")
            reason = str(detail.get("exception_message") or "")[:300]
            if any(token in reason.lower() for token in ("out of memory", "allocation", "not enough memory", "paging file", "页面文件", "内存不足")):
                stage = "两阶段采样（含一采、潜空间提升和二采）" if node == "SelfLiftH3Sampler" else ("一采" if node == "SamplerCustomAdvanced" else node or "模型加载")
                return (f"{label}在{stage}时显存或内存不足。请降低最终分辨率、缩短片段，"
                        "或关闭二采后重试；关闭其他占用显卡的程序，检查系统虚拟内存。" + f"详情：{reason}")
            return f"{label}执行出错：{node} {reason}".strip()
    return f"ComfyUI 工作流失败：{str(messages)[-400:]}"


def cancel_comfy_prompt(comfy_url: str, prompt_id: str) -> None:
    """Cancel one prompt whether it is running or still waiting in ComfyUI."""
    base = str(comfy_url or "").rstrip("/")
    prompt_id = str(prompt_id or "")
    if not base or not prompt_id:
        return
    try:
        requests.post(f"{base}/queue", json={"delete": [prompt_id]}, timeout=5)
    except requests.RequestException:
        pass
    try:
        requests.post(f"{base}/interrupt", json={"prompt_id": prompt_id}, timeout=5)
    except requests.RequestException:
        pass


def _trim_frame_count(fps: float, duration: float, start: float | None) -> int:
    """这一段要保留多少帧。

    2026-09-28：传入 start 时按**整条时间轴**取整 —— 本段覆盖 [start, start+duration)，
    帧数 = round((start+duration)*fps) - round(start*fps)。这样每段只在自己那半帧里浮动，
    **累积误差不随段数增长**。

    以前是每段各自 round(duration*fps)：音乐 MV 每段 6.612s（=158.688 帧）会**每段都进位**
    到 159 帧，每段多 0.013s；38 段累积成 0.27s —— 成片比歌曲长 0.27 秒，画面一路越来越
    滞后于歌曲，用户看到的就是"越到后期口型越对不上"（分段单独看却是对的，因为每段自带
    的那一小段音频和自己是同步的）。
    """
    if fps <= 0:
        return max(1, round(duration * 24))
    if start and start > 0:
        return max(1, round((start + duration) * fps) - round(start * fps))
    return max(1, round(duration * fps))


def trim_video_for_concat(source: Path, duration: float, destination: Path,
                          *, start: float | None = None) -> Path:
    """Precisely trim an H3 AV clip to the given duration (video only; the final
    e-commerce concat muxes the original narration as its own track).

    ``start`` = 这一段在整条时间轴（歌曲 / 旁白）上的起点；给了它就会按全局帧号取整，
    避免逐段四舍五入把误差累积到片尾（见 _trim_frame_count）。
    """
    settings = settings_store.load()
    fps = video_fps(source)
    frames = _trim_frame_count(fps, duration, start)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run([
        str(settings["ffmpeg_path"]), "-y", "-i", str(source),
        "-vf", f"select='lt(n,{frames})',setpts=PTS-STARTPTS",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-r", f"{fps:.6f}", "-an", str(destination),
    ], timeout=900)
    if result.returncode != 0 or not destination.exists():
        raise RuntimeError(f"视频精确裁帧失败：{result.stderr[-350:]}")
    return destination


def trim_video_with_audio_for_concat(source: Path, duration: float, destination: Path,
                                     *, start: float | None = None) -> Path:
    """Precisely trim an H3 AV clip while retaining its generated ambience.

    ``start`` 的含义同 trim_video_for_concat：按整条时间轴取整，别把误差累积到片尾。
    """
    settings = settings_store.load()
    fps = video_fps(source)
    frames = _trim_frame_count(fps, duration, start)
    destination.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        f"[0:v]select='lt(n,{frames})',setpts=PTS-STARTPTS[v];"
        f"[0:a]atrim=start=0:end={duration:.3f},asetpts=PTS-STARTPTS[a]"
    )
    result = _run([
        str(settings["ffmpeg_path"]), "-y", "-i", str(source),
        "-filter_complex", filters, "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-r", f"{fps:.6f}", "-c:a", "aac", "-b:a", "192k", str(destination),
    ], timeout=900)
    if result.returncode != 0 or not destination.exists():
        raise RuntimeError(f"保留环境声的精确裁帧失败：{result.stderr[-350:]}")
    return destination


def concat_segments(video_paths: list[Path], audio_paths: list[Path], destination: Path) -> Path:
    if not video_paths or len(video_paths) != len(audio_paths):
        raise ValueError("镜头视频与音频数量不一致")
    settings = settings_store.load()
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video, audio in zip(video_paths, audio_paths):
        command.extend(["-i", str(video), "-i", str(audio)])
    streams = "".join(f"[{index * 2}:v][{index * 2 + 1}:a]" for index in range(len(video_paths)))
    command.extend([
        "-filter_complex", f"{streams}concat=n={len(video_paths)}:v=1:a=1[outv][outa]",
        "-map", "[outv]", "-map", "[outa]", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-shortest", *_release_metadata(), str(destination),
    ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "最终视频拼接失败：")
    return destination


def concat_voiceover_segments(video_paths: list[Path], narration: Path, destination: Path) -> Path:
    """拼接无音轨的镜头片段，再铺上整条原始配音。

    互动数字人原来是把配音按镜头切片、逐段拼（见 concat_segments）：每段视频按整帧
    裁切，比它的音频切片长最多一帧，而 concat 滤镜为了保持音画同步会把较短的那条
    用静音补到和视频一样长。于是每段音频尾巴都被补了一小段静音；只要那一段的配音
    末尾正好落在字中间，听起来就是"话被硬切断"的一下（用户反馈过段1→段2有跳断）。

    电商和音乐MV早就改成直接铺整条配音，理由一样。这里沿用同样的做法：视频只做
    拼接（a=0），音轨用未切过的整条配音，接缝处不存在静音填补，波形从头到尾连续。
    代价是每段按整帧裁切，段边界与配音最多差不到一帧，听感上无感。
    """
    if not video_paths or not narration.is_file():
        raise ValueError("互动数字人镜头或配音不存在")
    settings = settings_store.load()
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = len(video_paths)
    video_concat = "".join(f"[{index}:v]" for index in range(count))
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video in video_paths:
        command.extend(["-i", str(video)])
    command.extend(["-i", str(narration)])
    command.extend([
        "-filter_complex",
        f"{video_concat}concat=n={count}:v=1:a=0[vcat];"
        f"[{count}:a]aresample=async=1:first_pts=0[narr]",
        "-map", "[vcat]", "-map", "[narr]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", *_release_metadata(), str(destination),
    ])
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "互动数字人配音合成失败：")
    return destination


def concat_narrative_segments(video_paths: list[Path], narration: Path, destination: Path) -> Path:
    """Concatenate H3 clips and mix low-level diegetic sound under narration."""
    if not video_paths or not narration.is_file():
        raise ValueError("漫剧镜头或旁白音频不存在")
    settings = settings_store.load()
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video in video_paths:
        command.extend(["-i", str(video)])
    command.extend(["-i", str(narration)])
    count = len(video_paths)
    streams = "".join(f"[{index}:v][{index}:a]" for index in range(count))
    filters = (
        f"{streams}concat=n={count}:v=1:a=1[vcat][acat];"
        "[acat]volume=0.24[amb];"
        f"[{count}:a]aresample=async=1:first_pts=0[narr];"
        "[amb][narr]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]"
    )
    command.extend([
        "-filter_complex", filters, "-map", "[vcat]", "-map", "[mix]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", *_release_metadata(), str(destination),
    ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "漫剧旁白与环境声混合失败：")
    return destination


def concat_ecom_segments(video_paths: list[Path], narration: Path, destination: Path, *, stabilize_color: bool = False) -> Path:
    """Concatenate e-commerce relay clips and mux the ORIGINAL narration as the track.

    The relay clips are re-encoded (filter) and the single original narration is
    muxed as the continuous voice-over. Using the clips' own audio at different
    sample rates/codecs is what produced garbled mechanical audio from segment 2
    onward; the original narration is one consistent track, so it stays clean and
    matches the lock_source mouth.
    """
    if not video_paths or not narration.is_file():
        raise ValueError("电商接力镜头或配音不存在")
    destination.parent.mkdir(parents=True, exist_ok=True)
    settings = settings_store.load()
    if stabilize_color and len(video_paths) > 1:
        from .relay_color import stabilize_relay
        video_paths = stabilize_relay(video_paths, destination.parent / "color_stabilized", str(settings["ffmpeg_path"]))
    count = len(video_paths)
    video_concat = "".join(f"[{index}:v]" for index in range(count))
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video in video_paths:
        command.extend(["-i", str(video)])
    command.extend(["-i", str(narration)])
    command.extend([
        "-filter_complex",
        f"{video_concat}concat=n={count}:v=1:a=0[vcat];"
        f"[{count}:a]aresample=async=1:first_pts=0[narr]",
        "-map", "[vcat]", "-map", "[narr]",
        # CRF 16：这条链是"接力 + 稳色 + 拼接"多次编码，最后一道松了会把前面省下的细节
        # 一起丢掉（长篇那条链的最后一道就是 16，观感明显更实）。
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", *_release_metadata(), str(destination),
    ])
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "电商配音合成失败：")
    return destination


def concat_music_mv_segments(video_paths: list[Path], song: Path, destination: Path) -> Path:
    """Concatenate music-MV clips and mux the ORIGINAL song as the whole track.
    Cutting the song into per-shot slices and splicing those slices made every
    clip start mid-waveform with no fade, which is audible as a click/pop at the
    start of a shot. Muxing the untouched song keeps the final audio
    sample-continuous from beginning to end; ``apad`` + ``-shortest`` keeps the
    video length exactly as rendered instead of letting the song trim the tail.
    """
    if not video_paths or not song.is_file():
        raise ValueError("音乐MV镜头或歌曲音频不存在")
    settings = settings_store.load()
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = len(video_paths)
    video_concat = "".join(f"[{index}:v]" for index in range(count))
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video in video_paths:
        command.extend(["-i", str(video)])
    command.extend(["-i", str(song)])
    command.extend([
        "-filter_complex",
        f"{video_concat}concat=n={count}:v=1:a=0[vcat];"
        f"[{count}:a]aresample=async=1:first_pts=0,apad[song]",
        "-map", "[vcat]", "-map", "[song]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", *_release_metadata(), str(destination),
    ])
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "音乐MV成片合成失败：")
    return destination


def concat_native_av_segments(video_paths: list[Path], destination: Path) -> Path:
    """Concatenate relay clips while retaining each clip's native tactile SFX."""
    if not video_paths:
        raise ValueError("没有可拼接的接龙片段")
    settings = settings_store.load()
    command = [str(settings["ffmpeg_path"]), "-y"]
    for video in video_paths:
        command.extend(["-i", str(video)])
    streams = "".join(f"[{index}:v][{index}:a]" for index in range(len(video_paths)))
    command.extend([
        "-filter_complex", f"{streams}concat=n={len(video_paths)}:v=1:a=1[outv][outa]",
        "-map", "[outv]", "-map", "[outa]", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        *_release_metadata(),
        str(destination),
    ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run(command, timeout=3600)
    if result.returncode != 0 or not destination.exists():
        raise _concat_failure(video_paths, result.stderr, "接龙视频拼接失败：")
    return destination


class ComfyClient:
    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None
        self._start_lock = threading.RLock()
        self._health_lock = threading.Lock()
        self._health_cache: tuple[float, bool, str] | None = None

    def settings(self) -> dict[str, Any]:
        return settings_store.load()

    def health(self) -> tuple[bool, str]:
        """ComfyUI 是否在线（带缓存 + 单飞）。

        为什么不能每次都真去问：这个探针最慢要 10 秒 × 2 次重试，而界面上有好几处
        每隔几秒就轮询一次 /api/health。ComfyUI 卡一下（比如一键发布在跑、机器很忙时），
        这些请求就会把后端的线程池全部占住 —— 表现就是"ComfyUI 断连、其他页面也进不去、
        过一会儿自己好了"。所以：同一时刻只放一个请求去探，2 秒内直接复用上一次结果。
        """
        now = time.time()
        if self._health_cache and now - self._health_cache[0] < 2.0:
            return self._health_cache[1], self._health_cache[2]
        if not self._health_lock.acquire(blocking=False):
            # 已经有一个在探了：直接回上一次的结果，绝不排队等着占线程。
            if self._health_cache:
                return self._health_cache[1], self._health_cache[2]
            return True, "正在检测 ComfyUI…"
        try:
            result = self._probe_health()
            self._health_cache = (time.time(), result[0], result[1])
            return result
        finally:
            self._health_lock.release()

    def _probe_health(self) -> tuple[bool, str]:
        settings = self.settings()
        url = f'{settings["comfy_url"].rstrip("/")}/system_stats'
        last_error = ""
        # 满血版主模型 + qwen int8 + 768p lora 较重，镜头切换加载/释放模型时 ComfyUI
        # 可能短暂无法在 3 秒内响应 /system_stats。放宽超时并重试一次，避免误报"未连接"；
        # 若是端口拒绝（服务真挂了）则不重试、立即返回，保证能快速发现真掉线。
        for _attempt in range(2):
            try:
                response = requests.get(url, timeout=10)
                return response.ok, "已连接" if response.ok else f"HTTP {response.status_code}"
            except requests.exceptions.ConnectionError as exc:
                return False, str(exc)
            except requests.RequestException as exc:
                last_error = str(exc)
                time.sleep(0.5)
        return False, last_error

    def reconnect(self) -> tuple[bool, str]:
        """Recheck ComfyUI and restart the bundled server when it is down."""
        # 这里每一步都要看**实时**状态，所以直接探、不吃缓存（缓存只服务界面轮询）。
        connected, message = self._probe_health()
        if connected:
            return True, "已刷新连接，ComfyUI 正常"
        main_file = COMFY_ROOT / "main.py"
        if not main_file.is_file():
            return False, f"软件缺少 ComfyUI：{main_file}"
        with self._start_lock:
            connected, _ = self._probe_health()
            if not connected and (self._process is None or self._process.poll() is not None):
                # 隐藏窗口，并把日志写到 launch.py 会镜像的那个文件里：
                # 否则后台没有控制台时这里会弹一个黑框（还是长期占着的），而日志又丢了。
                log_path = COMFY_ROOT / "user" / "comfyui.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_file = log_path.open("ab")
                try:
                    self._process = subprocess.Popen(
                        [sys.executable, str(main_file), "--windows-standalone-build", "--disable-auto-launch"],
                        cwd=str(COMFY_ROOT),
                        stdout=log_file, stderr=subprocess.STDOUT, creationflags=_NO_WINDOW,
                    )
                finally:
                    log_file.close()
        for _ in range(20):
            time.sleep(1)
            connected, message = self._probe_health()
            if connected:
                self._health_cache = (time.time(), True, "已连接")
                return True, "已重新启动并连接 ComfyUI"
            if self._process is not None and self._process.poll() is not None:
                return False, f"ComfyUI 启动失败，退出码 {self._process.returncode}"
        self._health_cache = (time.time(), False, message)
        return False, f"ComfyUI 正在启动，请稍后再次刷新：{message}"

    def _copy_input(self, source: Path, prefix: str) -> str:
        input_dir = Path(self.settings()["comfy_input_dir"])
        input_dir.mkdir(parents=True, exist_ok=True)
        suffix = source.suffix.lower() or ".bin"
        # 图片一律先过常驻尺寸保护：长边 > 2048 或 > 2.4MP 才缩，只缩不放。
        # 覆盖所有把图交给 H3 的路径（多参参考图、首帧/尾帧/首尾帧、电商素材等）。
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            from .ref_images import prepare_reference_image
            name = f"shuziren_{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.png"
            prepare_reference_image(source, input_dir / name)
            return name
        name = f"shuziren_{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}{suffix}"
        shutil.copy2(source, input_dir / name)
        return name

    def _find_output(self, history: dict[str, Any]) -> Path | None:
        settings = self.settings()
        output_root = Path(settings["comfy_output_dir"])
        outputs = history.get("outputs", {}) if isinstance(history, dict) else {}
        candidates: list[dict[str, Any]] = []
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for key in ("videos", "gifs", "images", "audio"):
                value = node_output.get(key)
                if isinstance(value, list):
                    candidates.extend(item for item in value if isinstance(item, dict))
        for item in reversed(candidates):
            filename = item.get("filename")
            if not filename:
                continue
            path = output_root / str(item.get("subfolder") or "") / filename
            if path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"} and path.exists():
                return path
        return None

    def _feihou_remake_workflow(
        self,
        *,
        image_name: str,
        video_name: str,
        prompt: str,
        markdown: str,
        duration: float,
        generation_frames: int,
        width: int,
        height: int,
        aspect: str,
        seed: int,
        filename_prefix: str,
        auto_queue: bool,
        save_segments: bool,
        start: str = "顺序生成",
        shot_numbers: str = "1",
        dynamic_enhance: bool = False,
        scene_replace: bool = False,
        first_steps: int | None = None,
        second_steps: int | None = None,
        second_image_name: str = "",
        global_stream: bool = False,
    ) -> dict[str, Any]:
        try:
            template = read_resource_text(FEIHOU_REMAKE_WORKFLOW_PATH)
        except Exception:
            if not FEIHOU_REMAKE_WORKFLOW_PATH.is_file():
                raise
            template = FEIHOU_REMAKE_WORKFLOW_PATH.read_text(encoding="utf-8")
        graph = json.loads(template)
        graph["227"]["inputs"].update({
            "remix_model": str(MODEL).replace("\\", "/"),
            "text_encoder": TEXT_ENCODER,
            "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
            "second_sampling_model": "无",
        })
        graph["396"]["inputs"]["lora_1"] = {
            # Scene editing is native H3 reference conditioning, not a person swap.
            "on": not scene_replace,
            "lora": "H3\\viggle_remake_swap_comfyui_rank128.safetensors",
            "strength": 1,
            "bypass": True,
        }
        if dynamic_enhance:
            graph["396"]["inputs"]["lora_2"] = {
                "on": True,
                "lora": FEIHOU_REMIX_ENHANCER_LORA,
                "strength": 1,
                "bypass": False,
            }
        if scene_replace:
            scene_first = max(1, min(15, int(first_steps or 6)))
            scene_second = 6 if int(second_steps or 4) == 6 else 4
            graph["402"]["inputs"]["value"] = scene_first + scene_second
            graph["403"]["inputs"]["value"] = scene_first
            graph["404"]["inputs"]["value"] = scene_second
        else:
            graph["402"]["inputs"]["value"] = 14 if dynamic_enhance else 10
            graph["403"]["inputs"]["value"] = 8 if dynamic_enhance else 5
            graph["404"]["inputs"]["value"] = 6 if dynamic_enhance else 5
        graph["344"]["inputs"]["seed"] = int(seed) % 1125899906842624
        first_scale = 1.5
        base_width = max(32, round((int(width) / first_scale) / 32) * 32)
        base_height = max(32, round((int(height) / first_scale) / 32) * 32)
        graph["351"]["inputs"].update({
            "mode": "reference",
            "prompt": prompt,
            "resolution": "custom",
            "aspect_ratio": aspect,
            "width": base_width,
            "height": base_height,
            "audio_duration_auto": "off",
            "seconds": float(duration),
            "fps": 24,
            "ref_image_size": "match",
            "force_offload": False,
            "production_shot": ["535", 0],
            "media_1": image_name,
            "media_type_1": "image",
            "media_trim_1": "",
            "media_2": second_image_name,
            "media_type_2": "image" if second_image_name else "",
            "media_trim_2": "",
            "media_10": video_name,
            "media_type_10": "video",
            "media_trim_10": "00:00:000-00:00:000",
            "second_sampling_output_connected": True,
        })
        graph["535"]["inputs"].update({
            "prompt_text": markdown,
            "md_path": "",
            "start": str(start),
            "shot_numbers": str(shot_numbers),
        })
        graph["537"]["inputs"].update({
            "reference_soundtrack": "送入模型",
            "segmentation": "自动",
            "segment_frames": (
                f"{int(generation_frames)} 帧 · {int(generation_frames) / 24:.2f} 秒"
            ),
            "overlap_frames": "22",
        })
        graph["539"]["inputs"].update({
            "audio_output": "自动",
            "auto_queue": bool(auto_queue),
            # A difference mask can leave visible blocks around the subject and source text.
            "color_match": False,
            "save_segments": bool(save_segments),
            "color_match_strength": 1,
        })
        graph["540"]["inputs"]["filename_prefix"] = filename_prefix
        graph["571"]["inputs"]["latent_upscaler"] = "h3_upscaler_lms_v0.1.safetensors"
        graph["571"]["inputs"]["upscale_by"] = first_scale
        if global_stream:
            next_id = max(int(key) for key in graph if key.isdigit()) + 1
            refine = graph["571"]["inputs"]
            ffn_id, attention_id = str(next_id), str(next_id + 1)
            graph[ffn_id] = {"class_type": "MiniMaxChunkFeedForward", "inputs": {
                "model": refine["model"], "chunks": 8, "seq_threshold": 4096,
            }}
            graph[attention_id] = {"class_type": "MiniMaxLowVRAMAttention", "inputs": {
                "model": [ffn_id, 0], "head_chunks": 4,
            }}
            refine["model"] = [attention_id, 0]
        graph["571"]["inputs"]["default_trigger_words"] = bool(dynamic_enhance)
        graph["658"]["inputs"].update({
            "mode": "关闭" if scene_replace else "人物替换",
            "face_blur_on": not scene_replace,
            "face_blur": "自动",
            "face_detector": "bbox\\face_yolov8m.pt",
            "face_recognizer": "buffalo_l/w600k_r50.onnx",
            "h3_context": ["351", 2],
            "shot_prompts": ["535", 0],
        })
        return graph

    def _unload_models(self) -> None:
        """Best-effort: ask ComfyUI to free all loaded models (force unload).

        取消/报错时 ComfyUI 只是中断执行，工作流末尾的 VRAMCleanup/RAMCleanup
        不会运行，模型会一直缓存在 Python 进程内存里。这里主动调用 /free
        (unload_models=true) 触发 model_management.unload_all_models() 把它释放，
        避免"切换模型/停止后内存越堆越高"。任何异常都吞掉，保证不掩盖停止逻辑。
        """
        try:
            requests.post(
                f'{self.settings()["comfy_url"].rstrip("/")}/free',
                json={"unload_models": True, "free_memory": False}, timeout=10,
            )
        except requests.RequestException:
            pass

    def _get_history(self, prompt_id: str, settings: dict[str, Any]) -> requests.Response | None:
        """Fetch ComfyUI /history robustly.

        Generation 结束、ComfyUI 触发 VRAMCleanup/RAMCleanup 卸载重模型+附加 LoRA 时，
        /history 可能短暂超过 15s 才响应（只读超时）。提高超时并重试几次，直到读到结果；
        只有真实连接拒绝（引擎挂了）才立即抛出。多次忙碌都读不到则返回 None，交由外层继续轮询。
        """
        url = f'{settings["comfy_url"].rstrip("/")}/history/{prompt_id}'
        for _attempt in range(3):
            try:
                return requests.get(url, timeout=30)
            except requests.exceptions.ConnectionError:
                raise
            except requests.RequestException:
                time.sleep(1)
        return None

    def _submit_video_workflow(
        self, workflow: dict[str, Any], label: str,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        owner: tuple[str, str] | None = None,
        on_sampling_progress: Callable[[str, float], None] | None = None,
    ) -> tuple[Path, str]:
        settings = self.settings()
        workflow = apply_model_unload_policy(
            workflow, bool(settings.get("unload_model_after_shot", False))
        )
        if progress:
            progress(f"正在提交 {label} 工作流")
        payload: dict[str, Any] = {"prompt": workflow}
        if on_sampling_progress is not None:
            payload["client_id"] = render_progress.client_id
        response = requests.post(
            f'{settings["comfy_url"].rstrip("/")}/api/prompt',
            json=payload, timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"ComfyUI 提交失败 ({response.status_code})：{response.text[:300]}")
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError("ComfyUI 未返回 prompt_id")
        render_progress.register(str(prompt_id), workflow, owner)
        if progress:
            progress(f"已进入 ComfyUI 队列 · {prompt_id[:8]}")
        deadline = time.time() + int(settings.get("comfy_timeout", 7200))
        last_report = None
        while time.time() < deadline:
            if stop_requested and stop_requested():
                try:
                    cancel_comfy_prompt(settings["comfy_url"], prompt_id)
                finally:
                    self._unload_models()
                    raise RuntimeError("用户已停止生成")
            if on_sampling_progress is not None:
                state = render_progress.prompt_snapshot(str(prompt_id))
                if state and state["phase"] not in {"queued", "finished"}:
                    report = (state["message"], state["sampling_fraction"])
                    if report != last_report:
                        on_sampling_progress(*report)
                        last_report = report
            history_response = self._get_history(prompt_id, settings)
            if history_response is None:
                time.sleep(2)
                continue
            if history_response.ok:
                entry = history_response.json().get(prompt_id)
                if entry:
                    output = self._find_output(entry)
                    if output:
                        return output, prompt_id
                    status = entry.get("status", {})
                    if status.get("status_str") == "error" or status.get("completed") is False:
                        # 失败/被中断时的工作流末尾清理节点不会执行，模型会一直留在内存里。
                        # 不主动放掉的话，队列里下一个任务就是在"内存已占满"的状态下开工 ——
                        # 用户实测就是"上一条失败后，下面排队的项目开始跑，内存直接占满、非常卡"。
                        self._unload_models()
                        raise RuntimeError(workflow_failure_message(label, status))
            time.sleep(2)
        self._unload_models()
        raise TimeoutError(f"等待{label}生成超时")

    def generate_basic_video(
        self, *, mode: str, prompt: str, images: list[Path], reference_audios: list[Path],
        reference_videos: list[Path] | None = None,
        duration: float, aspect: str, resolution: str, steps: int = 8, lora_strength: float = 1.0,
        video_quality: str | None = None,
        style_lora: dict | None = None,
        seed: int | None = None,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        h3: dict | None = None,
    ) -> tuple[Path, str]:
        workflow_path = (
            BASIC_T2V_WORKFLOW_PATH if mode == "text_to_video" else
            BASIC_REF2V_WORKFLOW_PATH if mode == "multi_reference" else
            BASIC_I2V_WORKFLOW_PATH
        )
        workflow = json.loads(read_resource_text(workflow_path))
        image_names = [
            self._copy_input(path, f"basic_image_{index + 1}")
            for index, path in enumerate(images[:4])
        ]
        audio_names = [
            self._copy_input(path, f"basic_audio_{index + 1}")
            for index, path in enumerate(reference_audios[:4])
        ]
        video_names = [
            self._copy_input(path, f"basic_video_{index + 1}")
            for index, path in enumerate((reference_videos or [])[:3])
        ]
        workflow = inject_basic_video_workflow(
            workflow, mode=mode, prompt=prompt, image_names=image_names,
            audio_names=audio_names, video_names=video_names,
            duration=duration, aspect=aspect, resolution=resolution,
            steps=steps, lora_strength=lora_strength, video_quality=video_quality,
            style_lora=style_lora, h3=h3,
            seed=seed,
        )
        release_local_models_before_video()
        return self._submit_video_workflow(workflow, "基础视频", progress, stop_requested)

    def generate_replicate_video(
        self,
        *,
        index: int,
        prompt: str,
        reference_image: Path,
        reference_video: Path,
        reference_video_size: tuple[int, int],
        duration: float,
        aspect: str,
        resolution: str,
        seed: int,
        context_dir: str = "",
        chain: bool = False,
        drive_video_audio: bool = False,
        scene_swap: bool = False,
        steps: int = 8,
        lora_strength: float = 1.0,
        video_quality: str | None = None,
        h3: dict | None = None,
        owner_job_id: str = "",
        owner_project_id: str = "",
        dynamic_enhance: bool = False,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
    ) -> tuple[Path, str]:
        """Replicate from source media, with optional character Motion Context."""
        from .config import ECOM_CHAIN_CONTINUE_WORKFLOW_PATH, ECOM_CHAIN_SEGMENT1_WORKFLOW_PATH

        is_first = scene_swap or not chain or index == 1
        workflow_path = ECOM_CHAIN_SEGMENT1_WORKFLOW_PATH if is_first else ECOM_CHAIN_CONTINUE_WORKFLOW_PATH
        workflow = json.loads(read_resource_text(workflow_path))
        if scene_swap:
            workflow = {key: node for key, node in workflow.items()
                        if node["class_type"] != "MiniMaxH3MotionContextSaveLatent"}
        image_name = self._copy_input(reference_image, f"replicate_image_{index:03d}")
        video_name = self._copy_input(reference_video, f"replicate_source_{index:03d}")
        workflow = inject_chain_workflow(
            workflow,
            is_first=is_first,
            prompt=prompt,
            reference_images=[image_name],
            audio_name=None,
            duration=duration,
            aspect=aspect,
            resolution=resolution,
            seed=seed,
            load_clip_index=max(1, index - 1),
            save_clip_index=index,
            save_prefix=f"shuziren_replicate_{index:03d}",
            context_dir=context_dir,
            # Scene windows keep the same low-noise detail schedule as segment one.
            chain=chain or scene_swap,
            steps=steps,
            lora_strength=lora_strength,
            reference_video=video_name,
            reference_video_width=reference_video_size[0],
            reference_video_height=reference_video_size[1],
            drive_video_audio=drive_video_audio,
            source_as_reference=not scene_swap,
            exact_duration=True,
            video_quality=video_quality,
            h3=h3,
        )
        release_local_models_before_video()
        return self._submit_video_workflow(
            workflow, f"视频复刻段 {index}", progress, stop_requested,
            owner=(
                owner_job_id,
                owner_project_id,
            ) if owner_job_id and owner_project_id else None,
        )

    def generate_feihou_remake_video(
        self,
        *,
        index: int,
        prompt: str,
        markdown: str,
        reference_image: Path,
        reference_video: Path,
        duration: float,
        generation_frames: int,
        width: int,
        height: int,
        aspect: str,
        seed: int,
        owner_job_id: str = "",
        owner_project_id: str = "",
        dynamic_enhance: bool = False,
        scene_replace: bool = False,
        first_steps: int | None = None,
        second_steps: int | None = None,
        second_reference_image: Path | None = None,
        global_stream: bool = False,
        continuation: tuple[Path, int, int] | None = None,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        on_sampling_progress: Callable[[str, float], None] | None = None,
    ) -> tuple[Path, str]:
        """Submit the versioned FeiHou Remake API graph.

        The graph template is fixed and checked into resources. Runtime only
        injects the generated six-section prompt, media filenames and settings;
        it never imports or converts the user-facing ComfyUI workflow.
        """
        image_name = self._copy_input(reference_image, f"feihou_character_{index:03d}")
        second_image_name = (
            self._copy_input(second_reference_image, f"feihou_character2_{index:03d}")
            if second_reference_image is not None else ""
        )
        video_name = self._copy_input(reference_video, f"feihou_source_{index:03d}")
        graph = self._feihou_remake_workflow(
            image_name=image_name,
            video_name=video_name,
            prompt=prompt,
            markdown=markdown,
            duration=duration,
            generation_frames=generation_frames,
            width=width,
            height=height,
            aspect=aspect,
            seed=seed,
            filename_prefix=f"shuziren_feihou_remake_{index:03d}",
            auto_queue=False,
            save_segments=False,
            dynamic_enhance=dynamic_enhance,
            scene_replace=scene_replace,
            first_steps=first_steps,
            second_steps=second_steps,
            second_image_name=second_image_name,
            global_stream=global_stream,
        )
        if continuation is not None:
            previous_video, start_frame, frame_count = continuation
            node_id = str(max(int(key) for key in graph if key.isdigit()) + 1)
            graph[node_id] = {
                "class_type": "VHS_LoadVideo",
                "inputs": {
                    "video": self._copy_input(previous_video, f"feihou_tail_{index:03d}"),
                    "force_rate": 24, "custom_width": 0, "custom_height": 0,
                    "skip_first_frames": start_frame, "frame_load_cap": frame_count,
                    "select_every_nth": 1, "format": "None",
                },
            }
            graph["537"]["inputs"]["continuation_frames"] = [node_id, 0]
        release_local_models_before_video()
        return self._submit_video_workflow(
            graph, f"视频复刻 Remake 段 {index}", progress, stop_requested,
            owner=(
                owner_job_id,
                owner_project_id,
            ) if owner_job_id and owner_project_id else None,
            on_sampling_progress=on_sampling_progress,
        )

    def generate_feihou_remake_queue(
        self,
        *,
        project_id: str,
        prompt: str,
        markdown: str,
        reference_image: Path,
        reference_video: Path,
        duration: float,
        generation_frames: int,
        width: int,
        height: int,
        aspect: str,
        seed: int,
        total_blocks: int,
        dynamic_enhance: bool = False,
        scene_replace: bool = False,
        progress: Callable[[str, float], None] | None = None,
        on_segment: Callable[[int, Path], None] | None = None,
        on_queue_state: Callable[[dict[str, Any]], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        owner: tuple[str, str] | None = None,
    ) -> tuple[Path | None, str, dict[str, Any]]:
        """Run an ordered FeiHou block film with native auto-queue and resume."""
        settings = self.settings()
        comfy_base = str(settings["comfy_url"]).rstrip("/")
        fingerprint = hashlib.sha256(
            str(markdown or "").replace("\r\n", "\n").encode("utf-8")
        ).hexdigest()
        queue_root = Path(settings["comfy_input_dir"]) / "feihou_h3_motion"
        state_path = queue_root / f"{fingerprint[:16]}.state.json"
        output_root = Path(settings["comfy_output_dir"])
        queue_prefix = f"shuziren_feihou_queue_{project_id}_{fingerprint[:8]}"

        state: dict[str, Any] = {}
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            state = {}
        resume_block = int(state.get("block") or 0) if not bool(state.get("done")) else 0
        shot_numbers = str(resume_block or 1)

        image_name = self._copy_input(reference_image, f"feihou_queue_{project_id}_character")
        video_name = self._copy_input(reference_video, f"feihou_queue_{project_id}_source")
        workflow = apply_model_unload_policy(
            self._feihou_remake_workflow(
                image_name=image_name,
                video_name=video_name,
                prompt=prompt,
                markdown=markdown,
                duration=duration,
                generation_frames=generation_frames,
                width=width,
                height=height,
                aspect=aspect,
                seed=seed,
                filename_prefix=queue_prefix,
                auto_queue=True,
                save_segments=False,
                start="顺序生成",
                shot_numbers=shot_numbers,
                dynamic_enhance=dynamic_enhance,
                scene_replace=scene_replace,
            ),
            bool(settings.get("unload_model_after_shot", False)),
        )
        release_local_models_before_video()
        if progress:
            progress(
                f"正在提交内部排队任务 · 从第 {resume_block or 1}/{total_blocks} 块开始"
                if resume_block else "正在提交内部排队任务",
                0.0,
            )
        response = requests.post(
            f"{comfy_base}/api/prompt",
            json={"prompt": workflow},
            timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"ComfyUI 提交失败 ({response.status_code})：{response.text[:300]}")
        prompt_id = str(response.json().get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError("ComfyUI 未返回 prompt_id")
        render_progress.register(prompt_id, workflow, owner)

        seen_prompt_ids = {prompt_id}
        delivered_segments: dict[int, Path] = {}
        state_snapshot: dict[str, Any] = {}
        last_progress_message = ""
        last_progress_bucket = -1
        last_change = time.time()
        idle_since = 0.0
        queue_seen = True
        deadline = time.time() + int(settings.get("comfy_timeout", 7200))

        def queue_items() -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
            try:
                payload = requests.get(f"{comfy_base}/queue", timeout=5).json()
            except (requests.RequestException, ValueError, TypeError):
                return [], []
            running: list[tuple[str, dict]] = []
            pending: list[tuple[str, dict]] = []
            for target, key in ((running, "queue_running"), (pending, "queue_pending")):
                for item in payload.get(key, []) if isinstance(payload, dict) else []:
                    if not isinstance(item, (list, tuple)) or len(item) < 3:
                        continue
                    candidate_id = str(item[1] or "")
                    candidate = item[2]
                    if not candidate_id or not isinstance(candidate, dict):
                        continue
                    raw = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
                    if queue_prefix in raw or fingerprint in raw:
                        target.append((candidate_id, candidate))
            return running, pending

        def matching_prompt_ids() -> tuple[list[str], list[str]]:
            running, pending = queue_items()
            return [item[0] for item in running], [item[0] for item in pending]

        while time.time() < deadline:
            if stop_requested and stop_requested():
                running_ids, pending_ids = matching_prompt_ids()
                for queued_id in [*pending_ids, *running_ids, prompt_id]:
                    cancel_comfy_prompt(comfy_base, queued_id)
                self._unload_models()
                raise RuntimeError("用户已停止生成")

            running, pending = queue_items()
            if running or pending:
                queue_seen = True
                idle_since = 0.0
            for child_id, child_graph in [*running, *pending]:
                if child_id not in seen_prompt_ids:
                    seen_prompt_ids.add(child_id)
                    render_progress.register(child_id, child_graph, owner)

            state_changed = False
            try:
                fresh_state = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(fresh_state, dict) and fresh_state:
                    if fresh_state != state_snapshot:
                        state_changed = True
                    state = fresh_state
                    state_snapshot = dict(fresh_state)
            except (OSError, ValueError, TypeError):
                pass
            if state_changed:
                last_change = time.time()
                if on_queue_state:
                    on_queue_state(dict(state_snapshot))

            series = str(state.get("series") or "")
            manifest_path = queue_root / f"{series}.json" if series else None
            manifest: dict[str, Any] = {}
            if manifest_path and manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    manifest = {}
            shots = manifest.get("shots") if isinstance(manifest.get("shots"), dict) else {}
            changed_manifest = False
            for index in range(1, int(total_blocks) + 1):
                shot = shots.get(str(index))
                if not isinstance(shot, dict):
                    continue
                value = str(shot.get("video") or "")
                path = Path(value) if value else None
                if path and path.is_file() and delivered_segments.get(index) != path:
                    delivered_segments[index] = path
                    changed_manifest = True
                    if on_segment:
                        on_segment(index, path)
            if changed_manifest:
                last_change = time.time()

            completed = 0
            while delivered_segments.get(completed + 1):
                completed += 1
            state_completed = max(0, int(state.get("block") or 1) - 1)
            completed = max(completed, min(int(total_blocks), state_completed))
            active_id = ""
            active = None
            for candidate_id in [*(item[0] for item in running), *seen_prompt_ids]:
                candidate = render_progress.prompt_snapshot(candidate_id)
                if candidate and candidate.get("phase") != "finished":
                    if active is None or float(candidate.get("updated_at") or 0) >= float(active.get("updated_at") or 0):
                        active_id, active = candidate_id, candidate
            if active is None:
                current = render_progress.snapshot().get("active")
                if isinstance(current, dict) and str(current.get("prompt_id") or "") in seen_prompt_ids:
                    active_id, active = str(current.get("prompt_id") or ""), current
            fraction = 0.0
            if active and active.get("phase") == "sampling" and int(active.get("total") or 0) > 0:
                fraction = min(1.0, max(0.0, int(active.get("step") or 0) / int(active["total"])))
            overall = min(99.0, ((completed + fraction) / max(1, int(total_blocks))) * 100.0)
            current_block = max(1, min(int(total_blocks), int(state.get("block") or completed + 1)))
            if completed >= int(total_blocks):
                message = "内部排队完成，正在收束成片"
            elif active and active.get("message"):
                message = f"内部排队 · 第 {current_block}/{int(total_blocks)} 块 · {active['message']}"
            elif pending:
                message = f"内部排队 · 第 {current_block}/{int(total_blocks)} 块 · 等待执行"
            else:
                message = f"内部排队 · 第 {current_block}/{int(total_blocks)} 块 · 准备下一段"
            bucket = int(overall // 2)
            if progress and (message != last_progress_message or bucket != last_progress_bucket):
                progress(message, round(overall, 1))
                last_progress_message = message
                last_progress_bucket = bucket

            if len(delivered_segments) >= int(total_blocks):
                last_path = delivered_segments.get(int(total_blocks))
                if int(total_blocks) == 1:
                    final_path = last_path
                elif last_path:
                    final_path = last_path.with_name(f"{last_path.stem}_完整{last_path.suffix}")
                else:
                    final_path = None
                if final_path and final_path.is_file():
                    if progress:
                        progress("内部排队完成，成片已拼接", 100.0)
                    return final_path, prompt_id, {
                        "fingerprint": fingerprint,
                        "state_path": str(state_path),
                        "series": series,
                        "manifest_path": str(manifest_path or ""),
                        "segments": {str(index): str(path) for index, path in sorted(delivered_segments.items())},
                        "resume_block": resume_block,
                        "prompt_ids": sorted(seen_prompt_ids),
                    }

            if not running and not pending:
                if idle_since <= 0:
                    idle_since = time.time()
                elif queue_seen and time.time() - max(idle_since, last_change) > 45:
                    self._unload_models()
                    current_block = max(1, min(int(total_blocks), int(state.get("block") or completed + 1)))
                    raise RuntimeError(
                        f"内部排队在第 {current_block}/{int(total_blocks)} 块停止；"
                        "已完成的分段和续跑状态已保留，重新开始可从这里继续"
                    )
            else:
                idle_since = 0.0
            time.sleep(1)

        self._unload_models()
        raise TimeoutError("等待视频复刻内部排队任务超时")

    def generate_chain_segment(
        self,
        *,
        index: int,
        prompt_mode: str = "multi_reference",
        prompt: str,
        reference_images: list[Path],
        audio: Path | None,
        extra_audios: list[Path] | None = None,
        reference_audio: Path | None = None,
        reference_video: Path | None = None,
        reference_video_size: tuple[int, int] = (0, 0),
        motion_context_video: Path | None = None,
        drive_video_audio: bool = False,
        audio_mode: str | None = None,
        source_as_reference: bool = True,
        duration: float,
        aspect: str,
        resolution: str,
        seed: int,
        context_dir: str = "h3_context/ecom",
        chain: bool = True,
        steps: int = 8,
        lora_strength: float = 1.0,
        video_quality: str | None = None,
        style_lora: dict | None = None,
        save_prefix: str | None = None,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        h3: dict | None = None,
    ) -> tuple[Path, str]:
        """Generate one segment of a reference-image H3 video.

        ``chain=True`` builds a seamless one-take relay; ``chain=False`` produces
        an independent clip per segment so the customer can see real framing and
        camera cuts (product showcase style).
        """
        is_first = not chain or index == 1 or (
            reference_video is not None and motion_context_video is None
        )
        job_label = f"{'画布' if context_dir.startswith('h3_context/canvas/') else '电商'}接龙段 {index}"
        workflow_path = (
            ECOM_CHAIN_SEGMENT1_WORKFLOW_PATH if is_first else ECOM_CHAIN_CONTINUE_WORKFLOW_PATH
        )
        workflow = json.loads(read_resource_text(workflow_path))
        image_names = [
            self._copy_input(path, f"ecom_ref_{index:03d}_{position + 1}")
            for position, path in enumerate(reference_images)
        ]
        audio_name = self._copy_input(audio, f"ecom_audio_{index:03d}") if audio is not None else None
        extra_audio_names = [
            self._copy_input(path, f"ecom_extra_audio_{index:03d}_{position + 1}")
            for position, path in enumerate((extra_audios or [])[:2])
        ]
        reference_audio_name = (
            self._copy_input(reference_audio, f"ecom_ref_audio_{index:03d}")
            if reference_audio is not None else None
        )
        reference_video_name = (
            self._copy_input(reference_video, f"ecom_seed_video_{index:03d}")
            if reference_video is not None else None
        )
        motion_context_name = (
            self._copy_input(motion_context_video, f"canvas_motion_context_{index:03d}")
            if motion_context_video is not None else None
        )
        save_prefix = save_prefix or f"shuziren_ecom_segment_{index:03d}"
        workflow = inject_chain_workflow(
            workflow,
            is_first=is_first,
            prompt_mode=prompt_mode,
            prompt=prompt,
            reference_images=image_names,
            audio_name=audio_name,
            extra_audio_names=extra_audio_names,
            duration=duration,
            aspect=aspect,
            resolution=resolution,
            seed=seed,
            load_clip_index=index - 1,
            save_clip_index=index,
            save_prefix=save_prefix,
            context_dir=context_dir,
            chain=chain,
            steps=steps,
            lora_strength=lora_strength,
            reference_audio=reference_audio_name,
            reference_video=reference_video_name,
            reference_video_width=reference_video_size[0],
            reference_video_height=reference_video_size[1],
            motion_context_video=motion_context_name,
            drive_video_audio=drive_video_audio,
            audio_mode=audio_mode,
            source_as_reference=source_as_reference,
            video_quality=video_quality,
            style_lora=style_lora, h3=h3,
        )
        if chain:
            # Save the native first pass from the first segment onward.
            _, sampler_node = _find_node_by_class_type(workflow, ("SelfLiftH3Sampler",))
            if sampler_node:
                sampler_node["inputs"]["relay_native_low"] = True
        if progress:
            progress(f"正在提交{job_label}")
        # 接力路线（主播 + 自媒体口播）加上"低 sigma 精修步"：
        # 长片武戏与无限数字人这两条链用的都是这套（BasicScheduler(beta)
        # + ExtendIntermediateSigmas(+1 @0.75→0.70) + H3SigmaRefiner(+1 @0.7→0)），
        # 作用就是在低噪点区加密采样、消解运动边缘的颗粒与闪烁。
        # 我们原来只有长篇的"动作模式"用了它，电商这条链没有 —— 无缝接力最容易累积的
        # 就是这种颗粒/细节漂移，所以这里补上。
        plain_workflow = None
        if chain:
            from .longstory import _apply_h3_sigma_refiner
            plain_workflow = json.loads(json.dumps(workflow))
            if not _apply_h3_sigma_refiner(workflow, int(steps)):
                plain_workflow = None
        release_local_models_before_video()
        try:
            return self._submit_video_workflow(
                workflow, job_label, progress, stop_requested
            )
        except Exception as exc:
            # 这个 ComfyUI 没有精修节点时，退回原采样重试一次，别让生成直接失败。
            if plain_workflow is None or not any(
                name in str(exc) for name in ("H3SigmaRefiner", "ExtendIntermediateSigmas")
            ):
                raise
            print("[ecom] ComfyUI 缺少精修节点，已退回原采样重试", flush=True)
            return self._submit_video_workflow(
                plain_workflow, job_label, progress, stop_requested
            )

    def clear_chain_context(self, prefix: str = "h3_context/ecom", start_index: int = 1) -> int:
        """Delete relay latents at/after start_index while preserving the parent clip."""
        output_root = Path(self.settings()["comfy_output_dir"])
        target = output_root / prefix
        removed = 0
        if target.is_dir():
            for child in target.glob("*_*.safetensors"):
                match = re.search(r"_(\d{5})\.safetensors$", child.name)
                if match and int(match.group(1)) < max(1, int(start_index)):
                    continue
                try:
                    child.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    def chain_context_exists(self, prefix: str, clip_index: int) -> bool:
        output_root = Path(self.settings()["comfy_output_dir"])
        target = output_root / prefix / f"clip_{int(clip_index):05d}.safetensors"
        return target.is_file()

    def generate(
        self,
        prompt: str,
        images: list[Path],
        audio: Path,
        duration: float,
        aspect: str,
        resolution: str,
        steps: int,
        lora_strength: float,
        progress: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        narrative_mode: bool = False,
        video_quality: str | None = None,
        style_lora: dict | None = None,
        silent_visual: bool = False,
        seed: int | None = None,
        h3: dict | None = None,
    ) -> tuple[Path, str]:
        if not images:
            raise ValueError("至少需要一张已确认分镜图")
        settings = self.settings()
        workflow = json.loads(read_resource_text(WORKFLOW_PATH))
        image_names = [self._copy_input(path, f"image{index + 1}") for index, path in enumerate(images[:3])]
        audio_name = self._copy_input(audio, "audio")
        workflow = inject_workflow(
            workflow, prompt, image_names, audio_name, duration, aspect, resolution,
            steps, lora_strength,
            narrative_mode, video_quality, style_lora, silent_visual, seed, h3,
        )
        workflow = apply_model_unload_policy(
            workflow, bool(settings.get("unload_model_after_shot", False))
        )
        release_local_models_before_video()
        if progress:
            progress("正在提交 MiniMax H3 工作流")
        response = requests.post(
            f'{settings["comfy_url"].rstrip("/")}/api/prompt',
            json={"prompt": workflow}, timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"ComfyUI 提交失败 ({response.status_code})：{response.text[:300]}")
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError("ComfyUI 未返回 prompt_id")
        render_progress.register(str(prompt_id), workflow)
        if progress:
            progress(f"已进入 ComfyUI 队列 · {prompt_id[:8]}")
        deadline = time.time() + int(settings.get("comfy_timeout", 7200))
        while time.time() < deadline:
            if stop_requested and stop_requested():
                try:
                    cancel_comfy_prompt(settings["comfy_url"], prompt_id)
                finally:
                    self._unload_models()
                    raise RuntimeError("用户已停止生成")
            history_response = self._get_history(prompt_id, settings)
            if history_response is None:
                time.sleep(2)
                continue
            if history_response.ok:
                entry = history_response.json().get(prompt_id)
                if entry:
                    output = self._find_output(entry)
                    if output:
                        return output, prompt_id
                    status = entry.get("status", {})
                    if status.get("status_str") == "error" or status.get("completed") is False:
                        # 同 _submit_video_workflow：失败/被中断后必须把模型放掉，
                        # 否则排队中的下一个任务会在内存已占满的状态下开工。
                        self._unload_models()
                        raise RuntimeError(workflow_failure_message("MiniMax H3 视频", status))
            time.sleep(2)
        self._unload_models()
        raise TimeoutError("等待 ComfyUI 视频生成超时")

    def prepare_shot_audio(self, project_dir: Path, audio_source: Path, shot: dict[str, Any]) -> Path:
        destination = project_dir / "shots" / f'shot_{shot["index"]:03d}' / "audio.wav"
        return cut_audio(audio_source, float(shot["start"]), float(shot["duration"]), destination)

    def prepare_h3_audio(self, exact_audio: Path, final_duration: float) -> Path:
        generation_duration = h3_generation_duration(final_duration)
        if generation_duration <= float(final_duration) + 0.001:
            return exact_audio
        destination = exact_audio.with_name("audio_h3.wav")
        return pad_audio(exact_audio, generation_duration, destination)


comfy_client = ComfyClient()
