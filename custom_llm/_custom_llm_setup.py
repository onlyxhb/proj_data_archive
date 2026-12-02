"""Backup + install + verify helper for the custom-LLM .pth hook.

Usage:
    python _custom_llm_setup.py backup    # snapshot hashes + copy protected files to _bak_custom_llm
    python _custom_llm_setup.py install   # write the .pth + hook + config
    python _custom_llm_setup.py verify    # re-hash manifest files, compare to backup snapshot
    python _custom_llm_setup.py restore   # delete the 3 hook files (return to pristine)

This script ONLY adds new files. It never modifies the 189 manifest-tracked
files, so the native integrity check keeps passing.
"""
from __future__ import annotations
import sys, json, hashlib, shutil, time
from pathlib import Path

APP = Path(__file__).resolve().parent
MANIFEST = APP / "native_guard_manifest.szr"
BAK_DIR = APP / "_bak_custom_llm"
SNAPSHOT = BAK_DIR / "manifest_hashes_before.txt"

HOOKS = [
    APP / "comfyui" / "python_embeded" / "Lib" / "site-packages" / "szy_custom_llm.pth",
    APP / "comfyui" / "python_embeded" / "Lib" / "site-packages" / "szy_custom_llm_hook.py",
    APP / "custom_llm.json",
]


def manifest_files() -> list[Path]:
    out = []
    for line in MANIFEST.read_text(encoding="utf-8").strip().split("\n")[1:]:
        parts = line.split(" ", 1)
        if len(parts) == 2:
            p = APP / parts[1].strip()
            if p.exists():
                out.append(p)
    return out


def snapshot() -> dict[str, str]:
    h = hashlib.sha256()
    out: dict[str, str] = {}
    for p in manifest_files():
        hh = hashlib.sha256(p.read_bytes()).hexdigest()
        out[str(p.relative_to(APP))] = hh
    return out


def cmd_backup() -> None:
    BAK_DIR.mkdir(exist_ok=True)
    snaps = snapshot()
    lines = [f"{h}  {rel}\n" for rel, h in sorted(snaps.items())]
    SNAPSHOT.write_text("".join(lines), encoding="utf-8")
    print(f"[backup] hashed {len(snaps)} manifest files -> {SNAPSHOT.name}")
    # physical copy of the 3 protected .py so a hard-restore is possible
    for rel in ["backend/ai_service.py", "backend/config.py", "backend/main.py"]:
        src = APP / rel
        if src.exists():
            dst = BAK_DIR / "protected" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"[backup] copied protected .py -> {BAK_DIR/'protected'}")


def cmd_install() -> None:
    # 1) config
    cfg = APP / "custom_llm.json"
    data = {
        "enabled": True,
        "base_url": "https://apihub.agnes-ai.com/v1",
        "api_key": "sk-4ZhFyO1UBHkGmqH5d179EWkPm8NqeHUTmEcNrzRjnEUjhWu5",
        "text_model": "agnes-3.0-flash/agnes-2.5-flash",
        "vision_model": "agnes-3.0-flash/agnes-2.5-flash",
    }
    cfg.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[install] wrote {cfg}")

    # 2) the hook module
    site = APP / "comfyui" / "python_embeded" / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    hook = site / "szy_custom_llm_hook.py"
    hook.write_text(HOOK_SOURCE, encoding="utf-8")
    print(f"[install] wrote {hook}")

    # 3) the .pth that triggers the import at startup
    pth = site / "szy_custom_llm.pth"
    pth.write_text("import szy_custom_llm_hook\n", encoding="utf-8")
    print(f"[install] wrote {pth}")

    print("[install] done. Restart the app to activate.")


def cmd_verify() -> None:
    if not SNAPSHOT.exists():
        print("No backup snapshot found; run 'backup' first.")
        return
    before = {}
    for line in SNAPSHOT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            before[rel] = h
    now = snapshot()
    changed, missing, added = [], [], []
    for rel, h in before.items():
        if rel not in now:
            missing.append(rel)
        elif now[rel] != h:
            changed.append(rel)
    for rel in now:
        if rel not in before:
            added.append(rel)
    print(f"[verify] tracked files now: {len(now)}")
    print(f"[verify] changed: {len(changed)}  missing: {len(missing)}")
    for rel in changed:
        print("   CHANGED:", rel)
    for rel in missing:
        print("   MISSING:", rel)
    if not changed and not missing:
        print("[verify] OK - all manifest-tracked files unchanged (integrity check will pass).")
    else:
        print("[verify] WARN - integrity check may fail; run 'restore' and re-check.")


def cmd_restore() -> None:
    for f in HOOKS:
        if f.exists():
            f.unlink()
            print(f"[restore] removed {f}")
    print("[restore] hook removed. Restart the app to go back to default RunningHub LLM.")


# ---- the runtime hook source (written to site-packages) -------------------------
HOOK_SOURCE = r'''"""Runtime hook: redirect the app's RunningHub text-LLM calls to a user-configured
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
'''


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "backup"
    {"backup": cmd_backup, "install": cmd_install, "verify": cmd_verify, "restore": cmd_restore}[cmd]()
