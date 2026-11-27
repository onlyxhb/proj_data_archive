"""Isolated local MOSS-Image adapter.

MOSS runs in its own ComfyUI 0.43 process so the existing H3 ComfyUI 0.41
runtime and its custom nodes are never upgraded or patched in place.
"""
from __future__ import annotations

import atexit
import io
import json
import math
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image, ImageOps

from .config import COMFY_BUNDLE_ROOT, COMFY_ROOT, DATA_DIR, settings_store
from .runtime_limits import video_gate


RUNTIME = COMFY_BUNDLE_ROOT / "ComfyUI-MOSS"
MODELS = COMFY_ROOT / "models"
PYTHON = COMFY_BUNDLE_ROOT / "python_embeded" / "python.exe"
DEPTH_CKPTS = COMFY_ROOT / "custom_nodes" / "comfyui_controlnet_aux" / "ckpts"
URL = "http://127.0.0.1:8193"
LOG_PATH = DATA_DIR / "moss_runtime.log"

MODEL_FILES = (
    MODELS / "diffusion_models" / "moss_image_base_int8_convrot.safetensors",
    MODELS / "diffusion_models" / "moss_image_sft_int8_convrot.safetensors",
    MODELS / "text_encoders" / "qwen3.5_9b_int8_convrot.safetensors",
    MODELS / "vae" / "flux2-vae.safetensors",
)

LORAS = {
    "moss_dream": ("梦境风格", str(Path("moss") / "feverdream-epoch-07.safetensors"), 0.52),
    "moss_film": ("胶片风格", str(Path("moss") / "TJFilmMoss_V1.safetensors"), 0.70),
}

MERGE_DEFAULTS = {
    "merge_info": "",
    "m_video_embedder": 0.20,
    "m_text_proj": 0.20,
    "m_text_block0": 0.16,
    "m_text_block1": 0.16,
    "m_time": 0.24,
    "m_shared": 0.20,
    "m_final_norm": 0.20,
    "m_final_linear": 0.35,
    "m_head": 0.20,
    **{
        f"m_L{i:02d}": (
            0.15 if i < 8 else
            0.20 if i < 14 else
            0.30 if i < 22 else
            0.45 if i < 30 else
            0.60 if i < 36 else
            0.72
        )
        for i in range(42)
    },
}

_LOCK = threading.RLock()
_process: subprocess.Popen[bytes] | None = None
_log_handle: Any = None


def files_ready() -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in MODEL_FILES)


def running() -> bool:
    try:
        return requests.get(f"{URL}/system_stats", timeout=2).ok
    except requests.RequestException:
        return False


def has_active_jobs() -> bool:
    """Whether MOSS has a running or pending prompt; unknown state is busy."""
    if not running():
        return False
    try:
        response = requests.get(f"{URL}/queue", timeout=3)
        response.raise_for_status()
        data = response.json()
        return bool(data.get("queue_running") or data.get("queue_pending"))
    except (requests.RequestException, ValueError):
        return True


def free_models(timeout: float = 20.0) -> bool:
    """Unload MOSS weights from VRAM without stopping the ComfyUI process."""
    if not running():
        return False
    try:
        response = requests.post(
            f"{URL}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=max(1.0, float(timeout)),
        )
        return response.ok
    except requests.RequestException:
        return False


def _tail_log(limit: int = 1800) -> str:
    try:
        return LOG_PATH.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return ""


def ensure_runtime() -> None:
    global _process, _log_handle
    if running():
        return
    if not files_ready():
        raise RuntimeError("本地 MOSS 模型文件不完整，请重新解压完整软件包")
    if not (RUNTIME / "moss_main.py").is_file():
        raise RuntimeError("本地 MOSS 运行环境缺失，请重新解压完整软件包")
    with _LOCK:
        if running():
            return
        if _process is not None and _process.poll() is None:
            pass
        else:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            if _log_handle is not None:
                try:
                    _log_handle.close()
                except OSError:
                    pass
            _log_handle = LOG_PATH.open("a", encoding="utf-8", buffering=1)
            _log_handle.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] starting MOSS runtime\n"
            )
            env = os.environ.copy()
            env["AUX_ANNOTATOR_CKPTS_PATH"] = str(DEPTH_CKPTS)
            env["AUX_USE_SYMLINKS"] = "False"
            _process = subprocess.Popen(
                [
                    str(PYTHON),
                    str(RUNTIME / "moss_main.py"),
                    "--listen", "127.0.0.1",
                    "--port", "8193",
                    "--disable-auto-launch",
                    "--offline",
                    "--disable-manager-ui",
                    "--preview-method", "none",
                    "--base-directory", str(RUNTIME),
                    "--models-directory", str(MODELS),
                ],
                cwd=str(RUNTIME),
                env=env,
                stdout=_log_handle,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            if running():
                return
            if _process is not None and _process.poll() is not None:
                raise RuntimeError(
                    "本地 MOSS 引擎启动失败。日志末尾：\n" + _tail_log()
                )
            time.sleep(1.5)
        raise RuntimeError("本地 MOSS 引擎启动超时。日志末尾：\n" + _tail_log())


def stop_runtime() -> None:
    global _process, _log_handle
    with _LOCK:
        process = _process
        _process = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
        if _log_handle is not None:
            try:
                _log_handle.close()
            except OSError:
                pass
            _log_handle = None


atexit.register(stop_runtime)


def dimensions(aspect: str, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    try:
        aw, ah = (int(value) for value in aspect.split(":", 1))
    except (TypeError, ValueError):
        aw, ah = 1, 1
    if aw <= 0 or ah <= 0:
        aw, ah = 1, 1
    area = max(0.25, min(4.0, float(megapixels))) * 1024 * 1024
    width = round(math.sqrt(area * aw / ah) / multiple) * multiple
    height = round(math.sqrt(area * ah / aw) / multiple) * multiple
    return max(multiple, width), max(multiple, height)


def _workflow(
    prompt: str,
    *,
    negative: str,
    aspect: str,
    resolution: str,
    steps: int,
    seed: int,
    loras: dict[str, float],
) -> dict[str, Any]:
    mp = {"1": 1.0, "1MP": 1.0, "1k": 1.0, "2": 2.0, "2MP": 2.0,
          "2k": 2.0, "4": 4.0, "4MP": 4.0, "4k": 4.0}.get(str(resolution), 1.0)
    width, height = dimensions(aspect, mp)
    graph: dict[str, Any] = {}

    def add(key: str, kind: str, **inputs: Any) -> list[Any]:
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    base = add(
        "moss_base", "UNETLoader",
        unet_name="moss_image_base_int8_convrot.safetensors",
        weight_dtype="default",
    )
    sft = add(
        "moss_sft", "UNETLoader",
        unet_name="moss_image_sft_int8_convrot.safetensors",
        weight_dtype="default",
    )
    model = add(
        "moss_merge", "MOSSMergePreset",
        base_model=base, sft_model=sft, preset="Balanced", strength=1.0,
        **MERGE_DEFAULTS,
    )
    for key, item in LORAS.items():
        strength = float(loras.get(key, 0) or 0)
        if strength > 0:
            model = add(
                key, "LoraLoaderModelOnly",
                model=model, lora_name=item[1], strength_model=min(2.0, strength),
            )
    clip = add(
        "moss_clip", "CLIPLoader",
        clip_name="qwen3.5_9b_int8_convrot.safetensors",
        type="moss_image", device="default",
    )
    vae = add("vae", "VAELoader", vae_name="flux2-vae.safetensors")
    positive = add("positive", "CLIPTextEncode", clip=clip, text=prompt)
    negative_cond = add("negative", "CLIPTextEncode", clip=clip, text=negative)
    latent = add(
        "latent", "EmptyFlux2LatentImage",
        width=width, height=height, batch_size=1,
    )
    sampled = add(
        "moss_sample", "KSampler",
        model=model, seed=seed, steps=steps, cfg=3.0,
        sampler_name="er_sde", scheduler="simple",
        positive=positive, negative=negative_cond,
        latent_image=latent, denoise=1.0,
    )
    image = add("moss_decode", "VAEDecode", samples=sampled, vae=vae)
    add("save", "SaveImage", images=image, filename_prefix="moss_canvas")
    return graph


def _post(path: str, payload: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    response = requests.post(URL + path, json=payload, timeout=timeout)
    if not response.ok:
        raise RuntimeError(f"本地 MOSS 请求失败（{response.status_code}）：{response.text[:500]}")
    try:
        value = response.json()
    except ValueError as exc:
        raise RuntimeError("本地 MOSS 返回格式无效") from exc
    if not isinstance(value, dict):
        raise RuntimeError("本地 MOSS 返回格式无效")
    return value


def cancel_prompt(prompt_id: str) -> None:
    """Cancel a local MOSS prompt in either the pending or running state."""
    prompt_id = str(prompt_id or "")
    if not prompt_id:
        return
    try:
        requests.post(f"{URL}/queue", json={"delete": [prompt_id]}, timeout=10)
    except requests.RequestException:
        pass
    try:
        requests.post(f"{URL}/interrupt", json={"prompt_id": prompt_id}, timeout=10)
    except requests.RequestException:
        pass


def generate(
    prompt: str,
    *,
    aspect: str = "1:1",
    resolution: str = "1MP",
    steps: int = 35,
    seed: int | None = None,
    loras: dict[str, float] | None = None,
    negative: str = "",
    cancel_check: Callable[[], bool] | None = None,
    on_task: Callable[[str], None] | None = None,
) -> bytes:
    ensure_runtime()
    checked_steps = max(10, min(80, int(steps or 35)))
    workflow = _workflow(
        prompt,
        negative=str(negative or ""),
        aspect=aspect,
        resolution=resolution,
        steps=checked_steps,
        seed=int(seed if seed is not None and seed >= 0 else uuid.uuid4().int % (2**31)),
        loras=loras or {},
    )
    with video_gate.slot():
        if bool(settings_store.load().get("moss_exclusive_mode", False)):
            from .local_model_lifecycle import release_idle_models_for_moss

            release_idle_models_for_moss()
        if cancel_check is not None and cancel_check():
            raise RuntimeError("任务已取消")
        submitted = _post("/prompt", {"prompt": workflow, "client_id": uuid.uuid4().hex}, 120)
        prompt_id = str(submitted.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError(f"本地 MOSS 没有返回任务编号：{submitted}")
        if on_task is not None:
            on_task(prompt_id)
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                cancel_prompt(prompt_id)
                raise RuntimeError("任务已取消")
            try:
                response = requests.get(f"{URL}/history/{prompt_id}", timeout=30)
                response.raise_for_status()
                history = response.json()
            except (requests.RequestException, ValueError):
                time.sleep(2)
                continue
            record = history.get(prompt_id) if isinstance(history, dict) else None
            if not isinstance(record, dict):
                time.sleep(2)
                continue
            status = record.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError("本地 MOSS 生成失败：" + json.dumps(
                    status.get("messages") or status, ensure_ascii=False
                )[:700])
            outputs = record.get("outputs") or {}
            image_info = None
            for node_output in outputs.values():
                images = node_output.get("images") if isinstance(node_output, dict) else None
                if images:
                    image_info = images[0]
                    break
            if not image_info:
                time.sleep(2)
                continue
            view = requests.get(
                f"{URL}/view",
                params={
                    "filename": image_info.get("filename", ""),
                    "subfolder": image_info.get("subfolder", ""),
                    "type": image_info.get("type", "output"),
                },
                timeout=120,
            )
            view.raise_for_status()
            if cancel_check is not None and cancel_check():
                cancel_prompt(prompt_id)
                raise RuntimeError("任务已取消")
            with Image.open(io.BytesIO(view.content)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                out = io.BytesIO()
                image.save(out, "PNG")
            return out.getvalue()
    raise RuntimeError("本地 MOSS 生成超时（30 分钟）")
