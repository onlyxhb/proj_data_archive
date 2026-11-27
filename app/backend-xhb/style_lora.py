"""Registered H3 style LoRA; header-only validation, never loads GPU tensors.

Request: {"enabled": True, "id": "cinematic_v04", "strength": 0.2}.
None / {} / enabled=False is off. Cinematic V0.4 requires full quality;
drama/action use registered weights validated against the selected H3 model.
The API layer may expose style_lora_catalog() and style_lora_status().
"""
from __future__ import annotations

import json
import math
import struct
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import COMFY_ROOT
from .h3_pipeline import MODEL, DRAMA, ACTION

STYLE_LORA_ID = "cinematic_v04"
STYLE_LORA_NAME = "H3\\H3电影质感V0.4 .safetensors"
STYLE_PRESETS = {"drama": [(DRAMA, .35)], "action": list(ACTION.values())}
PRESET_NAMES = {"drama": "文戏质感", "action": "武戏打斗"}
PRESET_GROUPS = {"drama": [200], "action": [208, 208, 208, 4]}
FULL_MODELS = {
    kind: f"minimax/minimax_h3_{kind}_int8_convrot.safetensors"
    for kind in ("fl2va", "ref2va")
}
ACCEL_NAMES = {
    "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors",
    "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors",
}


def is_acceleration_lora(name: Any) -> bool:
    return isinstance(name, str) and name.replace("\\", "/").rsplit("/", 1)[-1] in ACCEL_NAMES


def normalize_style_lora(style_lora: dict | None, video_quality: str | None) -> dict | None:
    if style_lora is None:
        return None
    if not isinstance(style_lora, dict):
        raise ValueError("style_lora 必须是对象或 null")
    preset = style_lora.get("id", STYLE_LORA_ID)
    if not isinstance(preset, str) or preset not in {STYLE_LORA_ID, *STYLE_PRESETS}:
        raise ValueError("未注册的 style_lora.id")
    fields = {"enabled", "id", "strengths" if preset in STYLE_PRESETS else "strength"}
    if set(style_lora) - fields:
        raise ValueError("style_lora 含未知参数")
    enabled = style_lora.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("style_lora.enabled 必须是布尔值")
    if preset in STYLE_PRESETS:
        strengths = style_lora.get("strengths", [v for _, v in STYLE_PRESETS[preset]])
        if not isinstance(strengths, list) or len(strengths) != len(STYLE_PRESETS[preset]):
            raise ValueError("风格 LoRA 强度数量不匹配")
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or not 0 <= v <= 2 for v in strengths):
            raise ValueError("风格 LoRA 强度需在 0–2 之间")
        if not enabled:
            return None
        if video_quality not in {"full", "balanced", "pruned"}:
            raise ValueError("视频质量无效")
        return {"enabled": True, "id": preset, "strengths": [float(v) for v in strengths]}
    strength = style_lora.get("strength", 0.2)
    if (isinstance(strength, bool) or not isinstance(strength, (int, float))
            or not 0 <= strength <= 1 or not math.isfinite(strength)):
        raise ValueError("style_lora.strength 必须是 0..1 的有限数值")
    if not enabled:
        return None
    if str(video_quality or "").strip().lower() != "full":
        raise ValueError("电影感 LoRA 仅兼容 video_quality=full；剪枝/均衡 AdaLN 维度不兼容")
    return {"enabled": True, "id": STYLE_LORA_ID, "strength": float(strength)}


def _header(path: Path) -> dict:
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError("safetensors 文件头不完整")
        length = struct.unpack("<Q", length_bytes)[0]
        if not 2 <= length <= min(32 * 1024 * 1024, path.stat().st_size - 8):
            raise ValueError("safetensors 文件头长度无效")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError("safetensors 文件头无效")
    data_size = path.stat().st_size - 8 - length
    for key, tensor in header.items():
        if key == "__metadata__":
            continue
        offsets = tensor["data_offsets"]
        if not 0 <= offsets[0] <= offsets[1] <= data_size:
            raise ValueError("safetensors 权重数据不完整")
    return header


def check_style_lora_compatibility(lora_path: Path, model_path: Path) -> dict:
    """Compare every A/B pair against the actual model's logical weight shape."""
    try:
        lora, model = _header(lora_path), _header(model_path)
        pairs = [key[:-len(".lora_A.weight")] for key in lora if key.endswith(".lora_A.weight")]
        mismatches = []
        for key in pairs:
            a = lora[key + ".lora_A.weight"]["shape"]
            b = lora.get(key + ".lora_B.weight", {}).get("shape", [])
            target = key.removeprefix("diffusion_model.") + ".weight"
            actual = model.get(target, {}).get("shape", [])
            if len(a) != 2 or len(b) != 2 or a[0] != b[1] or actual != [b[0], a[1]]:
                mismatches.append({"weight": target, "model_shape": actual, "lora_A": a, "lora_B": b})
        complete = len(pairs) == 258 and len([k for k in lora if k != "__metadata__"]) == 516
        return {"compatible": complete and not mismatches, "groups": len(pairs),
                "mismatch_count": len(mismatches), "mismatches": mismatches,
                "reason": "" if complete and not mismatches else "电影感 LoRA 权重组数或模型维度不匹配"}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return {"compatible": False, "groups": 0, "mismatch_count": 0, "mismatches": [],
                "reason": f"无法验证电影感 LoRA：{exc}"}


def style_lora_status(video_quality: str | None = None, *, comfy_root: Path | None = None) -> dict:
    root = Path(comfy_root) if comfy_root is not None else COMFY_ROOT
    lora = root / "models/loras" / STYLE_LORA_NAME.replace("\\", "/")
    models = {}
    for kind, name in FULL_MODELS.items():
        model = root / "models/diffusion_models" / name
        models[kind] = {"model": name, "exists": model.is_file(),
                        **check_style_lora_compatibility(lora, model)}
    compatible = all(item["compatible"] for item in models.values())
    quality_ok = str(video_quality or "").strip().lower() == "full"
    return {"id": STYLE_LORA_ID, "name": "电影感 V0.4", "file": STYLE_LORA_NAME,
            "default_enabled": False, "default_strength": 0.2, "min_strength": 0.0,
            "max_strength": 1.0, "supported_video_qualities": ["full"],
            "exists": lora.is_file(), "compatible": compatible, "models": models,
            "available": compatible and quality_ok,
            "reason": ("仅支持 video_quality=full" if not quality_ok else
                       "" if compatible else "LoRA 或满血模型缺失/不兼容")}


def style_lora_catalog(video_quality: str | None = None, *, comfy_root: Path | None = None) -> list[dict]:
    return [style_preset_status(preset, video_quality, comfy_root=comfy_root) for preset in STYLE_PRESETS]


def check_preset_compatibility(lora_path: Path, model_path: Path, groups: int) -> dict:
    """Structural compatibility, not an assertion about generated quality."""
    try:
        lora, model = _header(lora_path), _header(model_path)
        pairs = [k[:-len(".lora_A.weight")] for k in lora if k.endswith(".lora_A.weight")]
        mismatches = []
        for key in pairs:
            a = lora[key + ".lora_A.weight"]["shape"]
            b = lora.get(key + ".lora_B.weight", {}).get("shape", [])
            target = key.removeprefix("diffusion_model.") + ".weight"
            if len(a) != 2 or len(b) != 2 or a[0] != b[1] or model.get(target, {}).get("shape") != [b[0], a[1]]:
                mismatches.append(target)
        complete = len(pairs) == groups and sum(k.endswith(".lora_B.weight") for k in lora) == groups
        ok = complete and not mismatches
        return {"compatible": ok, "groups": len(pairs), "mismatch_count": len(mismatches),
                "reason": "" if ok else "风格 LoRA 权重与所选 H3 模型维度不匹配"}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return {"compatible": False, "reason": f"无法验证风格 LoRA：{exc}"}


def style_preset_status(preset: str, video_quality: str | None = None, *, comfy_root: Path | None = None) -> dict:
    root = Path(comfy_root) if comfy_root is not None else COMFY_ROOT
    files = [{"file": f, "strength": v, "exists": (root / "models/loras" / f.replace("\\", "/")).is_file()}
             for f, v in STYLE_PRESETS[preset]]
    reports = [check_preset_compatibility(root / "models/loras" / spec["file"].replace("\\", "/"),
                                         root / "models/diffusion_models" / MODEL, groups)
               for spec, groups in zip(files, PRESET_GROUPS[preset])]
    compatible = all(item["compatible"] for item in reports)
    return {"id": preset, "name": PRESET_NAMES[preset], "files": files,
            "default_enabled": preset == "drama", "supported_video_qualities": ["fusion"],
            "compatible": compatible, "available": compatible,
            "reason": "" if compatible else "LoRA 文件或融合模型缺失/不兼容"}


def _assert_acyclic(workflow: dict) -> None:
    active, done = set(), set()

    def visit(node_id):
        if node_id in active:
            raise ValueError("电影感 LoRA 工作流存在环")
        if node_id in done:
            return
        active.add(node_id)
        for value in workflow[node_id].get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in workflow:
                visit(value[0])
        active.remove(node_id)
        done.add(node_id)

    for node_id in workflow:
        visit(node_id)


def inject_style_lora(workflow: dict, style_lora: dict | None = None,
                      video_quality: str | None = None, *, comfy_root: Path | None = None) -> dict:
    config = normalize_style_lora(style_lora, video_quality)
    if config is None:
        return workflow
    root = Path(comfy_root) if comfy_root is not None else COMFY_ROOT
    result = deepcopy(workflow)
    _assert_acyclic(result)
    unets = {nid: node for nid, node in result.items() if node.get("class_type") == "UNETLoader"}
    if len(unets) != 1:
        raise ValueError("风格 LoRA 需要单一 H3 模型")
    unet_id, unet = next(iter(unets.items()))
    model_name = str(unet["inputs"].get("unet_name", "")).replace("\\", "/")
    preset = config["id"]
    if preset == STYLE_LORA_ID:
        if model_name not in FULL_MODELS.values():
            raise ValueError("电影感 LoRA 工作流不是已注册的满血 H3 模型")
        specs = [(STYLE_LORA_NAME, config["strength"])]
        reports = [check_style_lora_compatibility(root / "models/loras" / STYLE_LORA_NAME.replace("\\", "/"),
                                                 root / "models/diffusion_models" / model_name)]
    else:
        allowed = set(FULL_MODELS.values()) | {m.replace("_int8_", "_pruned_int8_") for m in FULL_MODELS.values()}
        if model_name not in allowed:
            raise ValueError("风格 LoRA 工作流不是已注册的 H3 模型")
        specs = [(f, v) for (f, _), v in zip(STYLE_PRESETS[preset], config["strengths"])]
        reports = [check_preset_compatibility(root / "models/loras" / f.replace("\\", "/"),
                                              root / "models/diffusion_models" / model_name, groups)
                   for (f, _), groups in zip(specs, PRESET_GROUPS[preset])]
    for report in reports:
        if not report["compatible"]:
            raise ValueError(report["reason"])
    accelerators = []
    for nid, node in result.items():
        inputs = node.get("inputs", {})
        if (node.get("class_type") in {"LoraLoaderModelOnly", "LoraLoader"}
                and is_acceleration_lora(inputs.get("lora_name"))):
            accelerators.append(nid)
        elif node.get("class_type") == "Power Lora Loader (rgthree)" and any(
            key.startswith("lora_") and isinstance(slot, dict) and slot.get("on", True)
            and is_acceleration_lora(slot.get("lora")) for key, slot in inputs.items()
        ):
            accelerators.append(nid)
    if len(accelerators) != 1:
        raise ValueError("电影感 LoRA 需要唯一的加速 LoRA 链")
    source = accelerators[0]
    # Trace the model spine. Rewire bypass consumers, never the spine itself.
    spine = set()

    def trace(current):
        if current in spine:
            return
        spine.add(current)
        if current == unet_id:
            return
        node = result[current]
        # The bundled chain has a low-VRAM switch with two model branches.
        # Both must stay upstream, including the inactive lazy branch.
        keys = ("on_true", "on_false") if node.get("class_type") == "easy ifElse" else (
            ("anything",) if node.get("class_type") == "ReservedVRAMSetter" else ("model",))
        for key in keys:
            link = node.get("inputs", {}).get(key)
            if not isinstance(link, list) or len(link) != 2 or link[1] != 0 or link[0] not in result:
                raise ValueError("电影感 LoRA 无法追踪加速模型链")
            trace(link[0])

    trace(source)
    style_ids = (["style_lora_cinematic_v04"] if preset == STYLE_LORA_ID else
                 [f"style_lora_{preset}_{i}" for i in range(len(specs))])
    if any(style_id in result for style_id in style_ids):
        raise ValueError("风格 LoRA 已注入，不能重复注入")
    for nid, node in result.items():
        if nid in spine:
            continue
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and value[1] == 0 and value[0] in spine:
                node["inputs"][key] = [style_ids[-1], 0]
    for style_id, (file, strength) in zip(style_ids, specs):
        result[style_id] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": [source, 0], "lora_name": file, "strength_model": strength},
            "_meta": {"title": "电影感 V0.4（独立强度）" if preset == STYLE_LORA_ID else PRESET_NAMES[preset]}}
        source = style_id
    _assert_acyclic(result)
    return result
