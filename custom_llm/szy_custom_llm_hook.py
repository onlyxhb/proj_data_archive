"""Runtime hook: redirect the app's RunningHub text-LLM calls to a user-configured
OpenAI-compatible endpoint. Reads app/custom_llm.json on every call (edit + no restart
to change values). Set "enabled": false to turn off without deleting this hook.

Installed via szy_custom_llm.pth (site-packages). No protected app file is modified.
"""
import json, os
from pathlib import Path

try:
    import requests as _requests
except Exception:
    _requests = None

# Resolve the app root robustly (this file lives in <app>/comfyui/python_embeded/Lib/site-packages)
_HERE = Path(__file__).resolve()
_CANDIDATES = [
    os.environ.get("SZY_CUSTOM_LLM_CONFIG"),
    str(_HERE.parents[4] / "custom_llm.json"),   # <app>/custom_llm.json
    str(_HERE.parents[4] / "data" / "custom_llm.json"),
]

_LLM_HOST_PREFIX = ("https://llm.runninghub.ai", "https://llm.runninghub.cn")


def _cfg():
    for c in _CANDIDATES:
        if c:
            try:
                p = Path(c)
                if p.exists():
                    return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def _pick_model(body, cfg):
    # If any message carries an image_url part, this is a vision call.
    for m in (body or {}).get("messages", []):
        content = m.get("content")
        if isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    return cfg.get("vision_model") or cfg.get("text_model")
    return cfg.get("text_model") or cfg.get("vision_model")


_orig_post = None


def _install():
    global _orig_post
    if _requests is None or _orig_post is not None:
        return
    _orig_post = _requests.post

    def post(url, *a, **kw):
        cfg = _cfg()
        try:
            if cfg.get("enabled") and any(str(url).startswith(h) for h in _LLM_HOST_PREFIX):
                base = (cfg.get("base_url") or "").rstrip("/")
                key = cfg.get("api_key") or ""
                if base and key:
                    headers = dict(kw.get("headers") or {})
                    headers["Authorization"] = "Bearer " + key
                    kw["headers"] = headers
                    body = kw.get("json")
                    if isinstance(body, dict):
                        body = dict(body)
                        model = _pick_model(body, cfg)
                        if model:
                            body["model"] = model
                        kw["json"] = body
                    url = base + "/chat/completions"
        except Exception:
            pass  # fail-open: use the original request unchanged
        return _orig_post(url, *a, **kw)

    _requests.post = post


_install()
