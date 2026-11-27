"""Unified H3 settings and graph adaptation. No media, queue or project state."""
from __future__ import annotations

import math
import os
from copy import deepcopy
from typing import Any

MODEL = "minimax/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
ACCEL = "H3/minimax_h3_dmad_full_dareties_v4_step600_comfy_fro.safetensors"
DRAMA = "H3/MysticXXX_MMH3-V1.safetensors"
UPSCALER = "h3_upscaler_lms_v0.1.safetensors"
ACTION = {
    "combat": ("H3/H3_Combat_V2.safetensors", .65),
    "repair": ("H3/Motion_Repair_V2.safetensors", .35),
    "flow": ("H3/H3_Fight_Flow_V1.safetensors", .35),
    "speed": ("H3/motion_speed_slider_mmh3_v1.1.safetensors", 3.),
}
MODEL, ACCEL, DRAMA = (os.path.normpath(name) for name in (MODEL, ACCEL, DRAMA))
ACTION = {key: (os.path.normpath(filename), strength) for key, (filename, strength) in ACTION.items()}
AUTO_SCALE = 1 / 1.6
MIN_FIRST_MP = .4
RESOLUTION_PRESETS = (.2, .3, .4, .5, .6, .7, .8, .9, .98, 1.2, 1.5, 1.8, 2.)
DEFAULTS = {
    "two_pass": True, "first_steps": 6, "second_steps": 4,
    "global_stream": False,
    "final_mp": .9, "first_mp": None,
    "drama": True, "drama_strength": .35, "action": False,
    "action_loras": {key: {"enabled": True, "strength": strength}
                     for key, (_, strength) in ACTION.items()},
}


def project_h3(container: dict) -> dict:
    """Old projects retain their output size when adopting the unified engine."""
    if isinstance(container.get("h3"), dict):
        return normalize_h3(container["h3"])
    legacy = {"360p": .2, "480p": .4, "540p": .7, "720p": .9, "900p": 1.5, "1080p": 2.}
    mp = legacy.get(str(container.get("resolution")), .9)
    if container.get("mode") in {"drama", "action"}:
        mp = round(mp * (1.25 if container["mode"] == "drama" else 1.5), 6)
    return normalize_h3({"final_mp": mp})


def normalize_h3(value: dict | None) -> dict:
    if value is not None and not isinstance(value, dict):
        raise ValueError("H3 参数必须是对象")
    value = value or {}
    if set(value) - set(DEFAULTS):
        raise ValueError("H3 含未知参数")
    result = deepcopy(DEFAULTS)
    for key in ("two_pass", "global_stream", "drama", "action"):
        if key in value:
            if not isinstance(value[key], bool):
                raise ValueError(f"{key} 必须是开关")
            result[key] = value[key]
    for key in ("first_steps", "second_steps"):
        if key in value:
            if isinstance(value[key], bool) or value[key] not in (4, 6):
                raise ValueError("一采与二采步数只支持 4 或 6")
            result[key] = int(value[key])
    def number(raw, low, high, label):
        if (isinstance(raw, bool) or not isinstance(raw, (int, float))
                or not math.isfinite(raw) or not low <= raw <= high):
            raise ValueError(f"{label} 需要在 {low}–{high} 之间")
        return float(raw)
    for key in ("final_mp", "first_mp", "drama_strength"):
        if key in value:
            result[key] = (None if key == "first_mp" and value[key] is None else
                           number(value[key], 0 if key == "drama_strength" else .2,
                                  3 if key == "final_mp" else 2, key))
    if result["final_mp"] <= MIN_FIRST_MP:
        result["two_pass"] = False
    if result["two_pass"] and result["first_mp"] is not None:
        result["first_mp"] = max(MIN_FIRST_MP, result["first_mp"])
        if result["first_mp"] >= result["final_mp"]:
            raise ValueError("开启二采时，一采分辨率必须低于最终分辨率")
        scale = math.sqrt(result["first_mp"] / result["final_mp"])
        if scale < .25:
            raise ValueError("一采尺寸不能低于最终尺寸的四分之一")
    action = value.get("action_loras", {})
    if not isinstance(action, dict) or set(action) - set(ACTION):
        raise ValueError("武戏 LoRA 设置无效")
    for key, entry in action.items():
        if not isinstance(entry, dict) or set(entry) - {"enabled", "strength"}:
            raise ValueError("武戏 LoRA 设置无效")
        if "enabled" in entry:
            if not isinstance(entry["enabled"], bool):
                raise ValueError("LoRA 开关必须为布尔值")
            result["action_loras"][key]["enabled"] = entry["enabled"]
        if "strength" in entry:
            result["action_loras"][key]["strength"] = number(
                entry["strength"], -5 if key == "speed" else 0,
                10 if key == "speed" else 2, "武戏 LoRA 强度")
    return result


def dimensions(mp: float, aspect: str) -> tuple[int, int]:
    a, b = (float(n) for n in aspect.split(" ")[0].split(":"))
    factor = math.sqrt(mp * 1024 * 1024 / (a * b))
    return max(32, round(a * factor / 32) * 32), max(32, round(b * factor / 32) * 32)


def first_pass_mp(config: dict) -> float:
    if not config["two_pass"]:
        return config["final_mp"]
    if config["first_mp"] is not None:
        return config["first_mp"]
    target = math.sqrt(config["final_mp"]) * AUTO_SCALE
    return min((mp for mp in RESOLUTION_PRESETS if MIN_FIRST_MP <= mp < config["final_mp"]),
               key=lambda mp: abs(math.sqrt(mp) - target))


def sampling_sizes(settings: dict | None, aspect: str) -> dict:
    config = normalize_h3(settings)
    final = dimensions(config["final_mp"], aspect)
    first_mp = first_pass_mp(config)
    first = dimensions(first_mp, aspect)
    return {"final": final, "first": first, "first_mp": first_mp,
            "scale": math.sqrt(first_mp / config["final_mp"])}


def adapt_h3_graph(
    workflow: dict[str, Any],
    settings: dict | None,
    *,
    relay: bool = False,
) -> dict[str, Any]:
    """Keep existing AV conditioning, relay saves/trims and outputs; replace sampling."""
    config = normalize_h3(settings)
    graph = deepcopy(workflow)
    unet = next((nid for nid, n in graph.items() if n.get("class_type") == "UNETLoader"), None)
    video_vae = next((nid for nid, n in graph.items() if n.get("class_type") == "VAELoader"
                      and "video" in str(n.get("inputs", {}).get("vae_name", ""))), None)
    if unet is None or video_vae is None:
        raise ValueError("H3 工作流缺少主模型或视频 VAE")
    graph[unet]["inputs"]["unet_name"] = MODEL
    graph[video_vae]["inputs"]["vae_name"] = VIDEO_VAE
    # Legacy Power-LoRA nodes also pass CLIP through a second socket.
    for nid, node in list(graph.items()):
        inputs = node.get("inputs", {})
        if node.get("class_type") == "CLIPLoader":
            inputs["clip_name"] = TEXT_ENCODER
        if node.get("class_type") == "ResolutionSelector":
            inputs.update(megapixels=config["final_mp"], multiple=32)
        if node.get("class_type") == "Power Lora Loader (rgthree)":
            for consumer in graph.values():
                for key, source in list(consumer.get("inputs", {}).items()):
                    if source == [nid, 1]:
                        consumer["inputs"][key] = inputs["clip"]
    next_id = max((int(n) for n in graph if str(n).isdigit()), default=1000) + 1
    def add(kind, **inputs):
        nonlocal next_id
        nid = str(next_id)
        next_id += 1
        graph[nid] = {"class_type": kind, "inputs": inputs}
        return [nid, 0]
    model = add("LoraLoaderModelOnly", model=[unet, 0], lora_name=ACCEL, strength_model=.8)
    if config["drama"]:
        model = add("LoraLoaderModelOnly", model=model, lora_name=DRAMA,
                    strength_model=config["drama_strength"])
    if config["action"]:
        for key, (filename, _) in ACTION.items():
            entry = config["action_loras"][key]
            if entry["enabled"]:
                model = add("LoraLoaderModelOnly", model=model, lora_name=filename,
                            strength_model=entry["strength"])
    model = add("ModelAttentionBackend", model=model, attention="comfy kitchen attention")
    model = add("BlockSparseAttention", model=model, **{"selection": "sol-attn", "selection.tau": 1.3,
                "start_percent": .2, "end_percent": 1., "dense_blocks": "", "min_tokens": 12288,
                "extra_tokens": 256, "sink_conditioning": "exact_kv_and_rows", "verbose": False})
    model = add("MiniMaxH3SigmaShift", model=model, shift_video=12., shift_audio=3.)
    model = add("MiniMaxChunkFeedForward", model=model, chunks=2, seq_threshold=4096)
    hires_model = None
    if config["two_pass"] and config["global_stream"]:
        hires_model = add("MiniMaxChunkFeedForward", model=model, chunks=8, seq_threshold=4096)
        hires_model = add("MiniMaxLowVRAMAttention", model=hires_model, head_chunks=4)
    steps = config["first_steps"] + (config["second_steps"] if config["two_pass"] else 0)
    sigmas = add("BasicScheduler", model=model, scheduler="beta", steps=steps, denoise=1.)
    sampler = add("KSamplerSelect", sampler_name="euler")
    found = False
    for nid, node in list(graph.items()):
        if node.get("class_type") != "SamplerCustomAdvanced":
            continue
        found = True
        old = node["inputs"]
        guider = graph[str(old["guider"][0])]
        conditioning = guider["inputs"].get("conditioning", guider["inputs"].get("positive"))
        if not isinstance(conditioning, list):
            raise ValueError("H3 工作流缺少采样条件")
        if config["two_pass"]:
            resolution = next(n["inputs"] for n in graph.values() if n.get("class_type") == "ResolutionSelector")
            sizes = sampling_sizes(config, resolution["aspect_ratio"])
            seed = graph[str(old["noise"][0])]["inputs"]["noise_seed"]
            negative = guider["inputs"].get("negative") or add("ConditioningZeroOut", conditioning=conditioning)
            inputs = dict(model=model, positive=conditioning, negative=negative,
                          vae=[video_vae, 0], latent_image=old["latent_image"], sampler=sampler,
                          sigmas=sigmas, seed=seed, cfg=guider["inputs"].get("cfg", 1.),
                          transition_step=config["first_steps"],
                          lowres_scale=sizes["scale"], lowres_width=sizes["first"][0],
                          lowres_height=sizes["first"][1],
                          rho=0., w_min=.5, w_max=1., upscaler_model=UPSCALER,
                          highres_tiling=False, upscaler_unload=True)
            if hires_model is not None:
                inputs["model_hires"] = hires_model
            if relay:
                inputs["relay_context"] = True
            graph[nid] = {"class_type": "SelfLiftH3Sampler", "inputs": inputs,
                          "_meta": {"title": f"H3 一采{config['first_steps']}步 → 二采{config['second_steps']}步"}}
            for other in graph.values():
                for key, source in list(other.get("inputs", {}).items()):
                    if source == [nid, 1]:
                        other["inputs"][key] = [nid, 0]
        else:
            guider["inputs"]["model"] = model
            old.update(sampler=sampler, sigmas=sigmas)
    if not found:
        raise ValueError("H3 工作流缺少可替换的采样器")
    # Unreachable old model patches must not load legacy weights or stale samplers.
    roots = [nid for nid, n in graph.items() if n.get("class_type", "").startswith("Save")
             or n.get("class_type") in {"VHS_VideoCombine", "MiniMaxH3MotionContextSaveLatent", "VRAMCleanup", "RAMCleanup"}]
    keep = set()
    def visit(nid):
        if nid in keep:
            return
        if nid not in graph:
            raise ValueError(f"H3 工作流引用缺失节点 {nid}")
        keep.add(nid)
        for value in graph[nid].get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int):
                visit(str(value[0]))
    for nid in roots:
        visit(nid)
    if not keep:
        raise ValueError("H3 工作流没有输出节点")
    return {nid: n for nid, n in graph.items() if nid in keep}
