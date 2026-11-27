from __future__ import annotations

from typing import Any


LLM_BASE_URLS = {
    "ai": "https://llm.runninghub.ai/v1",
    "cn": "https://llm.runninghub.cn/v1",
}

IMAGE_BASE_URLS = {
    "ai": "https://www.runninghub.ai",
    "cn": "https://www.runninghub.cn",
}


def active_region(settings: dict[str, Any]) -> str:
    region = str(settings.get("rh_region") or "ai").lower()
    return region if region in {"ai", "cn"} else "ai"


def active_key(settings: dict[str, Any], region: str | None = None) -> str:
    selected = region or active_region(settings)
    enterprise = str(settings.get(f"rh_{selected}_enterprise_api_key") or "").strip()
    consumer = str(settings.get(f"rh_{selected}_consumer_api_key") or "").strip()
    return enterprise or consumer


def llm_base_url(settings: dict[str, Any]) -> str:
    return LLM_BASE_URLS[active_region(settings)]


def image_region(settings: dict[str, Any]) -> str:
    region = str(settings.get("rh_image_region") or "ai").lower()
    return region if region in {"ai", "cn"} else "ai"


def image_base_url(settings: dict[str, Any]) -> str:
    return IMAGE_BASE_URLS[image_region(settings)]


def llm_model(settings: dict[str, Any], vision: bool = False) -> str:
    region = active_region(settings)
    kind = "vision" if vision else "text"
    fallback = "openai/gpt-5.6-luna" if vision else "glm-5.2"
    return str(settings.get(f"rh_{region}_{kind}_model") or fallback).strip()
