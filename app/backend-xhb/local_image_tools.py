"""Local image captioning and upscaling used by the infinite canvas.

Both tools run on the existing H3 ComfyUI engine so the app does not keep a
second large language model loaded in the MOSS process. Florence-2 is MIT
licensed, and the image upscale path reuses the bundled SeedVR2 3B model.
"""
from __future__ import annotations

import io
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image, ImageOps

from .comfy import comfy_client
from .config import COMFY_ROOT


CAPTION_DIR = COMFY_ROOT / "models" / "LLM" / "Florence-2-base-ft"
CAPTION_WEIGHT = CAPTION_DIR / "model.safetensors"
SEEDVR2_DIT = COMFY_ROOT / "models" / "SEEDVR2" / "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
SEEDVR2_VAE = COMFY_ROOT / "models" / "SEEDVR2" / "ema_vae_fp16.safetensors"


def caption_ready() -> bool:
    required = (
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "model.safetensors",
    )
    return all((CAPTION_DIR / name).is_file() and (CAPTION_DIR / name).stat().st_size > 0 for name in required)


def upscale_ready() -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in (SEEDVR2_DIT, SEEDVR2_VAE))


def _copy_input(source: Path) -> str:
    settings = comfy_client.settings()
    input_dir = Path(settings["comfy_input_dir"])
    input_dir.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower() or ".png"
    name = f"shuziren_canvas_local_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}{suffix}"
    shutil.copy2(source, input_dir / name)
    return name


def _free_models() -> None:
    try:
        requests.post(
            f'{comfy_client.settings()["comfy_url"].rstrip("/")}/free',
            json={"unload_models": True, "free_memory": False},
            timeout=10,
        )
    except requests.RequestException:
        pass


def _history_error(entry: dict[str, Any]) -> str:
    status = entry.get("status") or {}
    messages = status.get("messages") or []
    return str(messages or status.get("status_str") or "本地图片任务执行失败")[:800]


def _submit(
    workflow: dict[str, Any],
    *,
    label: str,
    output_kind: str,
    cancel_check: Callable[[], bool] | None = None,
    timeout: int = 1800,
) -> tuple[Any, str]:
    settings = comfy_client.settings()
    base = str(settings["comfy_url"]).rstrip("/")
    response = requests.post(
        base + "/api/prompt",
        json={"prompt": workflow, "client_id": "canvas-local-" + uuid.uuid4().hex},
        timeout=30,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"{label}提交失败（{response.status_code}）：{response.text[:500]}")
    prompt_id = str((response.json() or {}).get("prompt_id") or "")
    if not prompt_id:
        raise RuntimeError(f"{label}没有返回任务编号")
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                try:
                    requests.post(
                        base + "/interrupt",
                        json={"prompt_id": prompt_id},
                        timeout=5,
                    )
                finally:
                    _free_models()
                raise RuntimeError("任务已取消")
            try:
                history = requests.get(base + f"/history/{prompt_id}", timeout=30)
                history.raise_for_status()
                entry = (history.json() or {}).get(prompt_id)
            except (requests.RequestException, ValueError):
                time.sleep(2)
                continue
            if not isinstance(entry, dict):
                time.sleep(2)
                continue
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                _free_models()
                raise RuntimeError(f"{label}失败：{_history_error(entry)}")
            outputs = entry.get("outputs") or {}
            for node_output in outputs.values():
                if not isinstance(node_output, dict):
                    continue
                if output_kind == "text":
                    value = node_output.get("text")
                    if isinstance(value, list) and value:
                        value = value[0]
                    if isinstance(value, str) and value.strip():
                        return value.strip(), prompt_id
                else:
                    images = node_output.get("images")
                    if not images:
                        continue
                    info = images[0]
                    if not isinstance(info, dict):
                        continue
                    raw = requests.get(
                        base + "/view",
                        params={
                            "filename": info.get("filename", ""),
                            "subfolder": info.get("subfolder", ""),
                            "type": info.get("type", "output"),
                        },
                        timeout=120,
                    )
                    raw.raise_for_status()
                    with Image.open(io.BytesIO(raw.content)) as source:
                        image = ImageOps.exif_transpose(source)
                        out = io.BytesIO()
                        image.save(out, "PNG")
                    return out.getvalue(), prompt_id
            time.sleep(2)
        raise RuntimeError(f"{label}等待超时")
    finally:
        _free_models()


def caption_image(source: Path, guidance: str = "", cancel_check: Callable[[], bool] | None = None) -> str:
    if not caption_ready():
        raise RuntimeError("本地反推模型不完整，请重新解压完整软件包")
    name = _copy_input(source)
    workflow = {
        "load": {"class_type": "LoadImage", "inputs": {"image": name}},
        "florence_model": {
            "class_type": "DownloadAndLoadFlorence2Model",
            "inputs": {
                "model": "microsoft/Florence-2-base-ft",
                "precision": "fp16",
                "convert_to_safetensors": False,
            },
        },
        "florence_run": {
            "class_type": "Florence2Run",
            "inputs": {
                "image": ["load", 0],
                "florence2_model": ["florence_model", 0],
                "text_input": "",
                "task": "more_detailed_caption",
                "fill_mask": True,
                "keep_model_loaded": False,
                "max_new_tokens": 768,
                "num_beams": 3,
                "do_sample": False,
                "seed": 1,
            },
        },
        "show": {"class_type": "ShowText|pysssss", "inputs": {"text": ["florence_run", 2]}},
    }
    caption, _ = _submit(workflow, label="本地反推", output_kind="text", cancel_check=cancel_check)
    caption = str(caption).strip()
    extra = guidance.strip()
    if extra:
        caption = f"{caption}\n\n用户补充要求：{extra}"
    return caption


def upscale_image(
    source: Path,
    *,
    cancel_check: Callable[[], bool] | None = None,
    seed: int = 42,
) -> bytes:
    if not upscale_ready():
        raise RuntimeError("本地超分模型不完整，请重新解压完整软件包")
    with Image.open(source) as image:
        width, height = ImageOps.exif_transpose(image).size
    target_short = min(2048, max(1080, min(width, height) * 2))
    name = _copy_input(source)
    workflow = {
        "load": {"class_type": "LoadImage", "inputs": {"image": name}},
        "dit": {
            "class_type": "SeedVR2LoadDiTModel",
            "inputs": {
                "model": SEEDVR2_DIT.name,
                "device": "cuda:0",
                "blocks_to_swap": 16,
                "swap_io_components": True,
                "offload_device": "cpu",
                "cache_model": False,
                "attention_mode": "sdpa",
            },
        },
        "vae": {
            "class_type": "SeedVR2LoadVAEModel",
            "inputs": {
                "model": SEEDVR2_VAE.name,
                "device": "cuda:0",
                "encode_tiled": True,
                "encode_tile_size": 768,
                "encode_tile_overlap": 128,
                "decode_tiled": True,
                "decode_tile_size": 768,
                "decode_tile_overlap": 128,
                "tile_debug": "false",
                "offload_device": "cpu",
                "cache_model": False,
            },
        },
        "upscale": {
            "class_type": "SeedVR2VideoUpscaler",
            "inputs": {
                "image": ["load", 0],
                "dit": ["dit", 0],
                "vae": ["vae", 0],
                "seed": int(seed) % (2**32),
                "resolution": target_short,
                "max_resolution": 4096,
                "batch_size": 1,
                "uniform_batch_size": False,
                "color_correction": "lab",
                "temporal_overlap": 0,
                "prepend_frames": 0,
                "input_noise_scale": 0.0,
                "latent_noise_scale": 0.0,
                "offload_device": "cpu",
                "enable_debug": False,
            },
        },
        "save": {
            "class_type": "SaveImage",
            "inputs": {"images": ["upscale", 0], "filename_prefix": "canvas_local_upscale"},
        },
    }
    data, _ = _submit(workflow, label="本地超分", output_kind="image", cancel_check=cancel_check)
    return data
