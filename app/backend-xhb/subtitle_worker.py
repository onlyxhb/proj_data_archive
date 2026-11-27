"""AI 上字幕：转写子进程（跑完即退，显存 100% 归还）。

只在独立进程里跑 whisper，避免模型常驻抢视频模块的显存。
用法: python subtitle_worker.py --src <video/audio> --out <json> [--lang zh] [--model x.pt]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _bundled_ffmpeg() -> str | None:
    root = Path(__file__).resolve().parents[1]
    candidate = root / "comfyui" / "ffmpeg-8.0.1-full_build" / "bin" / "ffmpeg.exe"
    return str(candidate) if candidate.is_file() else None


def _find_model(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    root = Path(__file__).resolve().parents[1]
    candidates += [
        root / "models" / "whisper" / "small.pt",
        root / "resources" / "models" / "whisper" / "small.pt",
        Path(os.environ.get("TEMP", "")) / "whisper_models" / "small.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit("找不到 whisper small 模型（small.pt）")


def main() -> int:
    parser = argparse.ArgumentParser(description="AI 上字幕转写 worker")
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--model", default=None)
    # 给 whisper 的"开头提示"：中文时用它把输出钉在简体上（whisper 默认常吐繁体字），
    # 没填文案、直接用识别文字做字幕时这一步很重要。
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out)
    ffmpeg = _bundled_ffmpeg()
    if ffmpeg:
        # whisper 解码音频时会自己调 ffmpeg，先把包内的挂到 PATH 最前面。
        os.environ["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + os.environ.get("PATH", "")

    payload: dict[str, object] = {"ok": False, "src": str(src), "lang": args.lang}
    try:
        started = time.time()
        import torch
        import whisper

        model_path = _find_model(args.model)
        payload["model"] = str(model_path)
        load_started = time.time()
        model = whisper.load_model(str(model_path), device="cuda")
        payload["load_s"] = round(time.time() - load_started, 3)

        asr_started = time.time()
        result = model.transcribe(str(src), language=args.lang, word_timestamps=True, verbose=False,
                                  initial_prompt=(args.prompt or None))
        payload["asr_s"] = round(time.time() - asr_started, 3)

        segments = []
        for seg in result.get("segments") or []:
            words = [{"start": float(w.get("start") or 0.0), "end": float(w.get("end") or 0.0),
                      "word": str(w.get("word") or "")}
                     for w in (seg.get("words") or [])]
            segments.append({"start": float(seg.get("start") or 0.0),
                             "end": float(seg.get("end") or 0.0),
                             "text": str(seg.get("text") or "").strip(), "words": words})
        payload.update({
            "ok": True,
            "text": str(result.get("text") or "").strip(),
            "segments": segments,
            "peak_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1),
            "total_s": round(time.time() - started, 3),
        })
    except Exception as exc:  # noqa: BLE001 - 失败必须写回文件，主程序才知道原因
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()[-1500:]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: payload.get(k) for k in ("ok", "load_s", "asr_s", "total_s", "peak_mb", "error")},
                     ensure_ascii=False), flush=True)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
