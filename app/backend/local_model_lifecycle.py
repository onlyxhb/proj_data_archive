"""Coordinated cleanup for local model processes that share the GPU."""
from __future__ import annotations

import threading
from typing import Any

import requests


_RELEASE_LOCK = threading.RLock()


def _active_kinds() -> set[str] | None:
    try:
        from .jobs import job_manager

        return {
            str(job.get("kind") or "")
            for job in job_manager.active()
            if job.get("status") in {"queued", "running"}
        }
    except Exception:  # noqa: BLE001 - cleanup must not break scheduling
        return None


def _comfy_has_h3_work() -> bool:
    try:
        from .comfy import comfy_client

        url = str(comfy_client.settings().get("comfy_url") or "").rstrip("/")
        if not url:
            return False
        response = requests.get(f"{url}/queue", timeout=3)
        if not response.ok:
            return True
        data = response.json() if response.content else {}
        return bool(data.get("queue_running") or data.get("queue_pending"))
    except Exception:  # noqa: BLE001 - if state is unknown, keep the model
        return True


def _unload_h3_if_idle() -> dict[str, Any]:
    try:
        from .jobs import job_manager

        h3_kinds = set(job_manager.VIDEO_KINDS) - {"tts_video", "upscale_video"}
        active = _active_kinds()
        if active is None:
            return {"unloaded": False, "reason": "job_state_unknown"}
        if active & h3_kinds:
            return {"unloaded": False, "reason": "h3_queued_or_running"}
        if _comfy_has_h3_work():
            return {"unloaded": False, "reason": "comfy_queue_busy"}
        from .comfy import comfy_client

        comfy_client._unload_models()
        return {"unloaded": True, "reason": ""}
    except Exception as exc:  # noqa: BLE001 - cleanup must not block generation
        return {"unloaded": False, "reason": f"{type(exc).__name__}: {exc}"}


def release_idle_models_for_moss() -> dict[str, Any]:
    """Release idle H3 and TTS before a local MOSS request starts."""
    result: dict[str, Any] = {
        "tts_workers_released": 0,
        "h3": {"unloaded": False, "reason": ""},
        "errors": [],
    }
    with _RELEASE_LOCK:
        try:
            from .tts_service import manager as tts_manager

            result["tts_workers_released"] = int(
                tts_manager.retire_idle_workers(wait=True, timeout=5.0)
            )
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"tts: {type(exc).__name__}: {exc}")
        result["h3"] = _unload_h3_if_idle()
    return result


def release_idle_models_for_audio() -> dict[str, Any]:
    """Release idle H3 and MOSS before a local TTS worker is loaded."""
    result: dict[str, Any] = {
        "moss_freed": False,
        "moss_skipped": False,
        "h3": {"unloaded": False, "reason": ""},
        "errors": [],
    }
    with _RELEASE_LOCK:
        try:
            active = _active_kinds()
            from . import moss_local

            if active is None or "moss_image" in active or moss_local.has_active_jobs():
                result["moss_skipped"] = True
            else:
                result["moss_freed"] = bool(moss_local.free_models())
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"moss: {type(exc).__name__}: {exc}")
        result["h3"] = _unload_h3_if_idle()
    return result


def release_local_models_before_video() -> dict[str, Any]:
    """Synchronously release idle local image/audio models before video load.

    Callers must already hold the shared ``video_gate``. Busy TTS work is never
    interrupted by this function; only workers that are idle between jobs are
    retired. Local MOSS runs in its own ComfyUI process, so unloading its models
    does not stop the process itself.
    """
    result: dict[str, Any] = {
        "tts_workers_released": 0,
        "moss_freed": False,
        "errors": [],
    }
    with _RELEASE_LOCK:
        try:
            from .tts_service import manager as tts_manager

            result["tts_workers_released"] = int(
                tts_manager.retire_idle_workers(wait=True, timeout=5.0)
            )
        except Exception as exc:  # noqa: BLE001 - cleanup must not block video
            result["errors"].append(f"tts: {type(exc).__name__}: {exc}")

        try:
            from . import moss_local

            result["moss_freed"] = bool(moss_local.free_models())
        except Exception as exc:  # noqa: BLE001 - cleanup must not block video
            result["errors"].append(f"moss: {type(exc).__name__}: {exc}")

    return result
