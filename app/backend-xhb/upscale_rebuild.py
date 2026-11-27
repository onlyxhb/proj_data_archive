"""超清重塑模块（VOSR2 生成式重建 + DLSS 神经渲染）。

和既有模块的关系（沿用配音 / 字幕 / 发布三条铁律）：
1. 本文件是新增文件；除 main.py 里两行注册外，不改任何旧模块代码；
2. 整个批次共用一次 runtime_limits.video_gate，本地视频生成与它互斥，不抢显存；
3. 接口全部挂在 /api/upscale/* 下，天然落在 main.py 免费白名单之外（未激活即锁）。

处理链路（resources/workflows/vosr2_dlss_upscale.json，节点号与工作流一致）：
    150 VHS_LoadVideo    载入视频（注入视频名 / skip_first_frames / frame_load_cap）
    184 ImageScaleBy     0.5 预缩放
    178 VOSR2Upscale     生成式重建，upscale = 倍率，tile / vae_tile = 分块
    151 DLSSNR_Video     DLSS 神经渲染放大 2 倍（带光流时域稳定）
    152 VHS_VideoCombine 合并出片：<prefix>_00001.mp4 与 <prefix>_00001-audio.mp4
最终倍数 = 0.5 x 倍率 x 2 = 倍率，也就是输出恰好是原片的 N 倍分辨率。

为什么长视频必须分段：
- VOSR2 进门那一下会把整段帧搬到显存做缩放，分块（tile）只管单帧，管不了帧数；
- DLSS 那一级一次性分配 帧数 x 最终宽 x 最终高 x 4 字节的输出缓冲；
- 所以显存和内存都随帧数线性增长，长片只能按段跑、跑完再拼。

分段的三条约定（避免接缝和音频问题）：
1. 段长按帧数存（秒数只做显示），因为 60fps 源的帧数是 24fps 的 2.5 倍；
2. 段间多算 OVERLAP_FRAMES 帧、拼接时丢掉重叠部分（DLSS 每段首帧时域归零，
   不重叠会在接缝处看到一帧的降噪/锐度跳变）；
3. 音频只在最后贴一次：各段用无音轨版拼接，再把原始完整音轨 -c:a copy 贴回去，
   避免每段各贴一次造成时间戳漂移（长片会累积到口型对不上）。

估算与安全网（对应"不误杀、也不白跑"）：
- 静态估算 = 固定开销 + 帧数 x 每帧开销，系数来自实测标定（见 _DEFAULT_FACTORS），
  跑完真实任务后会把实测值写回 data/upscale/calibration.json 继续修正；
- 估算只做建议，用户可强制不分段（绝不硬拦）；
- 运行时每 3 秒采样一次显存/内存（ComfyUI /system_stats + psutil），跌破安全线立即
  中断，并按实测反推段长建议 —— 所以即使估算偏了，也不会白跑几个小时。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import psutil
import requests
from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import DATA_DIR, FFMPEG, FFPROBE, RESOURCES_DIR, atomic_json_write, read_resource_text
from .licensing import license_manager
from .runtime_limits import video_gate
from .local_model_lifecycle import release_local_models_before_video


router = APIRouter(prefix="/api/upscale", tags=["upscale"])

UPSCALE_DIR = DATA_DIR / "upscale"
UPLOAD_DIR = UPSCALE_DIR / "uploads"
OUT_DIR = UPSCALE_DIR / "out"
VIDEOS_PATH = UPSCALE_DIR / "videos.json"
JOBS_PATH = UPSCALE_DIR / "jobs.json"
CALIB_PATH = UPSCALE_DIR / "calibration.json"
WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "vosr2_dlss_upscale.json"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# 分段参数
OVERLAP_FRAMES = 24            # 段间重叠（约 1 秒 @24fps），拼接时丢掉
MIN_SEGMENT_FRAMES = 48        # 约 2 秒：再短就只是反复重启工作流，没有意义
MAX_SEGMENT_SECONDS = 60       # 上限：收益递减，而且单段越久用户越晚看到第一个结果

# 静态估算的默认系数（每帧字节数按 3 通道 float32 = 12 字节 / 像素记）
# 实测基准：RTX 5080 16GB，864x480 源 / 2 倍 / 分块 512 / 942 帧
#   -> 显存峰值约 6.3GB，进程内存峰值约 18.2GB
_DEFAULT_FACTORS = {
    "fixed_vram_bytes": 3.0 * (1 << 30),   # 模型权重（DiT 2.66GB + DINO/VAE 轮换）
    "fixed_ram_bytes": 5.0 * (1 << 30),    # ComfyUI 基线 + 编解码缓冲
    "vram_per_frame": 1.0,                 # x (目标像素 x 12 + 输入像素 x 6)
    # 内存这一路实测偏乐观：用户按估算"可以不分段"跑了 608x1056 的 2 倍 838 帧，
    # 实际把 48GB 可用内存吃到 1.2GB 以下被安全网掐断。原因是一次性 VAE/编码的峰值
    # 比"每帧张量 × 帧数"估的高。这里直接给 1.35 倍安全系数，宁可贵一点也别让用户白跑。
    "ram_per_frame": 1.35,                 # x (最终像素 x 12 + 目标像素 x 12)
    "margin": 0.15,                        # 预估留 15% 余量（有运行时监控兜底，不必留 30%）
    "seconds_per_frame": 0.5,              # 进度估算用；跑完一段后用实测值覆盖
}

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_VIDEOS: dict[str, dict[str, Any]] = {}
_CALIB: dict[str, float] = {}
_QUEUE: list[str] = []
_WORKER: threading.Thread | None = None
_PROGRESS_LIVE: dict[str, Any] = {"prompt_id": "", "value": 0, "max": 0, "best": 0.0}
_WS_THREAD: threading.Thread | None = None


# ---------------------------------------------------------------- 基础设施

def _ensure_dirs() -> None:
    for path in (UPSCALE_DIR, UPLOAD_DIR, OUT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _load_state() -> None:
    _ensure_dirs()
    for path, target in ((VIDEOS_PATH, _VIDEOS), (JOBS_PATH, _JOBS), (CALIB_PATH, _CALIB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            target.update(data if isinstance(data, dict) else {})
        except (OSError, ValueError):
            continue
    # 上次进程被杀时残留的"运行中"任务不该继续显示成运行中
    for job in _JOBS.values():
        if job.get("status") in {"queued", "running"}:
            job["status"] = "failed"
            job["phase"] = "上次运行被中断"
            job["error"] = job.get("error") or "软件上次关闭时该任务还没跑完"
    # 老版本的标定记的是"整机占用"（vram_total - vram_free / ram_total - available），
    # 会把桌面、浏览器、ComfyUI 上一次生成缓存的模型全算成这条任务的每帧开销，
    # 系数被顶到上限（实测标定文件里 vram / ram 都正好是 3.0）。这种样本不能用，
    # 直接丢掉重标；新版本按"本任务增量"记，并且每个分块各记一份。
    if _CALIB and "tiles" not in _CALIB:
        for key in ("vram_per_frame", "ram_per_frame", "seconds_per_frame"):
            _CALIB.pop(key, None)
        _CALIB["samples"] = 0
        _CALIB["tiles"] = {}
        try:
            _save_calib()
        except Exception:  # noqa: BLE001 - 标定文件写不动不影响启动
            pass


def _save_videos() -> None:
    atomic_json_write(VIDEOS_PATH, _VIDEOS)


# 每条素材自己的设置（倍率 / 分块 / 分段方式 / 每段秒数）。
# 以前这四项是"整个页面一套"，切到另一条素材再切回来就被覆盖了；现在存进 videos.json，
# 切走再切回、关掉软件再打开都还是这条素材上次用的值。
VIDEO_SETTING_DEFAULTS: dict[str, Any] = {"upscale": 2, "tile": 512, "mode": "auto", "segment_seconds": 0}


def _normalize_video_settings(payload: Any, *, strict: bool = False) -> dict[str, Any]:
    """收敛成合法设置。strict=True 用于接口入参（非法就报错）；False 用于读老记录（非法就回默认值）。"""
    def rejected(message: str) -> dict[str, Any]:
        if strict:
            raise HTTPException(status_code=400, detail=message)
        return dict(VIDEO_SETTING_DEFAULTS)

    source = payload if isinstance(payload, dict) else {}
    try:
        upscale = int(source.get("upscale", VIDEO_SETTING_DEFAULTS["upscale"]))
        tile = int(source.get("tile", VIDEO_SETTING_DEFAULTS["tile"]))
        seconds = int(source.get("segment_seconds", VIDEO_SETTING_DEFAULTS["segment_seconds"]))
    except (TypeError, ValueError):
        return rejected("设置里的数值无法识别")
    if upscale not in (2, 4):
        return rejected("倍率只支持 2 倍或 4 倍")
    if tile not in (512, 256, 128):
        return rejected("分块只支持 512 / 256 / 128")
    mode = str(source.get("mode") or "auto")
    if mode not in {"auto", "single", "segmented"}:
        return rejected("分段方式无效")
    return {"upscale": upscale, "tile": tile, "mode": mode,
            "segment_seconds": max(0, min(120, seconds))}


def _video_public(record: dict[str, Any]) -> dict[str, Any]:
    """上传记录 + 这条素材自己的设置。老记录没有 settings 字段时补默认值。"""
    item = dict(record)
    item["settings"] = _normalize_video_settings(item.get("settings"))
    return item


def _save_jobs() -> None:
    atomic_json_write(JOBS_PATH, _JOBS)


def _save_calib() -> None:
    atomic_json_write(CALIB_PATH, _CALIB)


def _settings() -> dict[str, Any]:
    from .comfy import comfy_client  # 局部导入：避免模块级循环依赖

    return comfy_client.settings()


def _rate_float(value: Any) -> float:
    """Parse ffprobe's `30000/1001` style rates; invalid/zero becomes 0."""
    numerator, _, denominator = str(value or "0/1").partition("/")
    try:
        result = float(numerator) / float(denominator or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0
    return result if math.isfinite(result) and result > 0 else 0.0


def _effective_fps(r_frame_rate: Any, avg_frame_rate: Any,
                   frames: int, duration: float) -> float:
    """Keep the source timeline when containers disagree about frame rate.

    VFR files can report a 60fps nominal rate while 721 frames actually span
    30 seconds (~24fps). Frames / real duration is the value VideoCombine must
    write, otherwise the same frames play back in 12 seconds.
    """
    observed = frames / duration if frames > 0 and duration > 0 else 0.0
    return (observed
            or _rate_float(avg_frame_rate)
            or _rate_float(r_frame_rate)
            or 24.0)


def _comfy_url() -> str:
    return str(_settings().get("comfy_url") or "http://127.0.0.1:8188").rstrip("/")


def _ffprobe_json(video: Path) -> dict[str, Any]:
    """读时长 / 帧率 / 宽高 / 总帧数 / 有没有音轨，全部走包内 ffprobe。"""
    result = subprocess.run(
        [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
         "-show_entries", "format=duration", "-of", "json", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe 读取失败：{(result.stderr or '')[:200]}")
    payload = json.loads(result.stdout or "{}")
    stream = (payload.get("streams") or [{}])[0]
    duration = float(stream.get("duration") or (payload.get("format") or {}).get("duration") or 0)
    frames = int(stream.get("nb_frames") or 0)
    fallback_fps = (_rate_float(stream.get("avg_frame_rate"))
                    or _rate_float(stream.get("r_frame_rate")))
    if frames <= 0 and duration > 0 and fallback_fps > 0:
        frames = int(round(duration * fallback_fps))
    fps = _effective_fps(
        stream.get("r_frame_rate"), stream.get("avg_frame_rate"), frames, duration
    )
    try:
        audio = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_type", "-of", "json", str(video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60, creationflags=_NO_WINDOW,
        )
        has_audio = bool(json.loads(audio.stdout or "{}").get("streams"))
    except (ValueError, OSError, subprocess.SubprocessError):
        has_audio = False
    return {
        "duration": round(duration, 3),
        "fps": round(fps, 4),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "frames": frames,
        "has_audio": has_audio,
    }


def _system_resources() -> dict[str, Any]:
    """显存问 ComfyUI /system_stats（它已经在管这块卡），内存走 psutil。"""
    info: dict[str, Any] = {"gpu_name": "", "vram_total": 0, "vram_free": 0,
                            "ram_total": 0, "ram_available": 0,
                            "swap_total": 0, "swap_used": 0}
    try:
        response = requests.get(f"{_comfy_url()}/system_stats", timeout=5)
        if response.ok:
            data = response.json()
            devices = data.get("devices") or []
            if devices:
                device = devices[0]
                info["gpu_name"] = str(device.get("name") or "")
                info["vram_total"] = int(device.get("vram_total") or 0)
                info["vram_free"] = int(device.get("vram_free") or 0)
            system = data.get("system") or {}
            info["ram_total"] = int(system.get("ram_total") or 0)
            info["ram_available"] = int(system.get("ram_free") or 0)
    except (requests.RequestException, ValueError):
        pass
    memory = psutil.virtual_memory()
    if not info["ram_total"]:
        info["ram_total"] = int(memory.total)
    info["ram_available"] = int(memory.available)
    # 虚拟内存（页面文件）只做展示 + 说明：判定**一律按物理内存**算。
    # 原因：真把张量压到页面文件里会触发疯狂换页，比直接失败更糟
    # （整机卡死、跑几小时也出不来），所以哪怕用户把页面文件设得很大，
    # 也不放宽判定；监控线程同样只盯物理可用内存。
    try:
        swap = psutil.swap_memory()
        info["swap_total"] = int(swap.total)
        info["swap_used"] = int(swap.used)
    except (psutil.Error, OSError):
        pass
    return info


def _workflow() -> dict[str, Any]:
    return json.loads(read_resource_text(WORKFLOW_PATH))


# ---------------------------------------------------------------- 估算

def _shape(w: int, h: int, upscale: int) -> dict[str, int]:
    """链路里三个关键尺寸。

    VOSR2 的输入是 0.5 预缩放后的画面，输出是 0.5 x 倍率 倍原片；
    DLSS 再放大 2 倍，所以最终成片恰好是原片的 倍率 倍。
    """
    scale = max(1, int(upscale))
    vosr2_in_w, vosr2_in_h = max(1, w // 2), max(1, h // 2)
    vosr2_out_w = max(1, math.floor(w * scale / 2))
    vosr2_out_h = max(1, math.floor(h * scale / 2))
    return {
        "vosr2_in_px": vosr2_in_w * vosr2_in_h,
        "vosr2_out_px": vosr2_out_w * vosr2_out_h,
        "final_px": w * scale * h * scale,
        "vosr2_out_w": vosr2_out_w, "vosr2_out_h": vosr2_out_h,
        "final_w": w * scale, "final_h": h * scale,
    }


def _calibration_entry(tile: int | None) -> dict[str, Any]:
    """取某个分块的实测系数（没测过就是空）。"""
    if tile is None:
        return {}
    tiles = _CALIB.get("tiles")
    if not isinstance(tiles, dict):
        return {}
    entry = tiles.get(str(int(tile)))
    return entry if isinstance(entry, dict) else {}


def _factors(tile: int | None = None) -> dict[str, float]:
    merged = dict(_DEFAULT_FACTORS)
    # 只认 _DEFAULT_FACTORS 里已有的键：标定文件里还有 tiles / samples / observations
    # 这些非系数项，不能混进公式
    for key in merged:
        value = _CALIB.get(key)
        if isinstance(value, (int, float)) and value > 0:
            merged[key] = float(value)
    entry = _calibration_entry(tile)
    for key in ("vram_per_frame", "ram_per_frame", "seconds_per_frame"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and value > 0:
            merged[key] = float(value)
    return merged


def _estimate_for(frames: int, fps: float, w: int, h: int, upscale: int,
                  resources: dict[str, Any] | None = None, tile: int | None = None) -> dict[str, Any]:
    """估算显存/内存需求与建议段长。返回的是建议，调用方不能据此硬拦。"""
    factors = _factors(tile)
    shape = _shape(w, h, upscale)
    per_frame_vram = (shape["vosr2_out_px"] * 12 + shape["vosr2_in_px"] * 6) * float(factors["vram_per_frame"])
    per_frame_ram = (shape["final_px"] * 12 + shape["vosr2_out_px"] * 12) * float(factors["ram_per_frame"])
    vram_need = float(factors["fixed_vram_bytes"]) + frames * per_frame_vram
    ram_need = float(factors["fixed_ram_bytes"]) + frames * per_frame_ram

    resources = resources or _system_resources()
    vram_free = float(resources.get("vram_free") or 0)
    ram_free = float(resources.get("ram_available") or 0)
    margin = float(factors["margin"])

    # "当前可用显存"会被**正在跑的另一个任务**吃掉：截图上就出现过可用只剩 3.7GB、
    # 于是推荐段长被压到 2 秒的情况（其实那条任务一会儿就跑完了）。
    # 所以有"空载占用"记录时，按 **总显存 - 空载占用** 估算（排队任务真正开跑时，
    # 前一个任务已经结束，这就是那时能用的显存）；没记录就退回用当前可用值。
    idle_used = float(_CALIB.get("idle_vram_used") or 0)
    total_vram = float(resources.get("vram_total") or 0)
    effective_free = vram_free
    busy_estimate = False
    if idle_used > 0 and total_vram > idle_used:
        idle_based_free = total_vram - idle_used
        if idle_based_free > vram_free:
            effective_free = idle_based_free
            busy_estimate = True

    usable_vram = max(0.0, effective_free - float(factors["fixed_vram_bytes"]))
    usable_ram = max(0.0, ram_free * (1 - margin) - float(factors["fixed_ram_bytes"]) * 0.5)
    frames_by_vram = int(usable_vram / per_frame_vram) if per_frame_vram > 0 else 0
    frames_by_ram = int(usable_ram / per_frame_ram) if per_frame_ram > 0 else 0
    limits = [value for value in (frames_by_vram, frames_by_ram) if value > 0]
    max_frames = min(limits) if limits else 0

    fps = fps or 24.0
    if max_frames <= 0:
        suggested_frames = MIN_SEGMENT_FRAMES
        reason = "没有读到显卡信息，建议先用一条短视频试跑"
    elif frames <= max_frames:
        suggested_frames = frames
        reason = "按当前配置可以不分段一次跑完"
    else:
        suggested_frames = max(MIN_SEGMENT_FRAMES, int(max_frames * 0.85))
        reason = "整段会超出显存或内存，建议分段"
    suggested_frames = min(suggested_frames, max(MIN_SEGMENT_FRAMES, int(MAX_SEGMENT_SECONDS * fps)))
    recommend = int(tile) not in NO_RECOMMEND_TILES if tile is not None else True
    return {
        "frames": frames,
        "fps": round(fps, 4),
        "shape": shape,
        "vram_need": int(vram_need),
        "ram_need": int(ram_need),
        "vram_free": int(vram_free),
        "vram_free_effective": int(effective_free),
        "busy_estimate": busy_estimate,
        "ram_available": int(ram_free),
        "max_frames": max_frames,
        "can_run_single": bool(max_frames and frames <= max_frames),
        "suggested_segment_frames": suggested_frames,
        "suggested_segment_seconds": round(suggested_frames / fps, 1) if fps else 0.0,
        "suggested_segments": max(1, math.ceil(frames / suggested_frames)) if suggested_frames else 1,
        "reason": reason,
        "tile": int(tile) if tile is not None else 0,
        "calibrated": bool(_calibration_entry(tile)),
        # 128 分块速度过慢：数值照算（生成还得能用），但界面不给用户看推荐值
        "recommend": recommend,
        "factors": {key: round(float(value), 4) for key, value in factors.items()},
    }


# ---------------------------------------------------------------- ComfyUI 交互

def _copy_input(source: Path, prefix: str) -> str:
    input_dir = Path(_settings().get("comfy_input_dir") or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "input"))
    input_dir.mkdir(parents=True, exist_ok=True)
    name = f"upscale_{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}{source.suffix.lower() or '.mp4'}"
    shutil.copy2(source, input_dir / name)
    return name


def _output_dir() -> Path:
    return Path(_settings().get("comfy_output_dir") or (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "output"))


def _submit(workflow: dict[str, Any]) -> str:
    release_local_models_before_video()
    response = requests.post(f"{_comfy_url()}/api/prompt", json={"prompt": workflow}, timeout=60)
    if response.status_code >= 400:
        raise RuntimeError(f"ComfyUI 提交失败（{response.status_code}）：{response.text[:300]}")
    prompt_id = (response.json() or {}).get("prompt_id")
    if not prompt_id:
        raise RuntimeError("ComfyUI 没有返回 prompt_id")
    from .render_progress import render_progress
    render_progress.register(str(prompt_id), workflow, ("upscale_video:upscale", "upscale"))
    return str(prompt_id)


def _interrupt(prompt_id: str | None = None) -> None:
    """中断**自己这一条**提示词；不传 prompt_id 就只释放模型，绝不做全局中断。

    ComfyUI 的 /interrupt 不带 prompt_id 时是全局中断：超清重塑跑完/取消时如果这样调，
    会把当时正在渲染的别的模块任务（基础视频 / 数字人 / 长篇剧情）一起打断 —— 实测日志里
    那一串 "Global interrupt (no prompt_id specified)" 就是这么来的。
    """
    try:
        if prompt_id:
            requests.post(f"{_comfy_url()}/interrupt", json={"prompt_id": prompt_id}, timeout=5)
    except requests.RequestException:
        pass
    try:
        requests.post(f"{_comfy_url()}/free",
                      json={"unload_models": True, "free_memory": True}, timeout=10)
    except requests.RequestException:
        pass


def _port() -> int:
    try:
        return int(_comfy_url().rsplit(":", 1)[1].split("/")[0])
    except (IndexError, ValueError):
        return 8188


def _start_progress_watcher() -> None:
    """订阅 ComfyUI 的 websocket，拿正在执行节点的真实进度。

    VOSR2 报的是分块进度（max = 整段所有分块），DLSS 报的是逐帧进度，
    两者都直接用 value / max，所以单段内部进度条也会持续走。
    """
    global _WS_THREAD
    if _WS_THREAD and _WS_THREAD.is_alive():
        return

    def run() -> None:
        from websockets.sync.client import connect

        while True:
            try:
                url = f"ws://127.0.0.1:{_port()}/ws?clientId=upscale-progress"
                with connect(url, open_timeout=10, close_timeout=5) as socket:
                    while True:
                        message = json.loads(socket.recv())
                        if message.get("type") != "progress":
                            continue
                        data = message.get("data") or {}
                        _PROGRESS_LIVE.update({
                            "prompt_id": str(data.get("prompt_id") or ""),
                            "value": int(data.get("value") or 0),
                            "max": int(data.get("max") or 0),
                        })
            except Exception:  # noqa: BLE001 - 重连循环，任何异常都只代表这次断了
                time.sleep(5)

    _WS_THREAD = threading.Thread(target=run, name="upscale-progress", daemon=True)
    _WS_THREAD.start()


class _Monitor:
    """运行时安全网：每 3 秒采样一次显存/内存，跌破安全线就让整批提前失败。

    同时记录峰值，跑完后把每帧实际开销写回标定文件，下次估算更准。
    """

    def __init__(self, frames: int, on_abort: Callable[[str], None]) -> None:
        self.frames = max(1, frames)
        self.on_abort = on_abort
        # 这两个是"本任务自己涨的那部分"，不是整机占用：primed 之后才开始按增量统计。
        self.peak_vram_used = 0
        self.peak_ram_used = 0
        self.peak_process_ram = 0
        self.baseline_vram_used = 0
        self.baseline_ram_used = 0
        self.primed = False
        # 每段各自的峰值：实测标定要用"长段 - 短段"的差去算每帧开销，固定开销正好抵消
        self._peak_lock = threading.Lock()
        self.segment_peak_vram = 0
        self.segment_peak_ram = 0
        self.abort_reason = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="upscale-monitor", daemon=True)

    def prime(self) -> None:
        """干活之前先量一次基线。之后只统计"这个任务自己涨了多少"。

        以前直接记 `vram_total - vram_free`（整张卡在用），桌面、浏览器、
        ComfyUI 上一次生成还缓存的模型全被算成本任务的每帧开销，标定系数直接顶到上限。
        """
        resources = _system_resources()
        if resources["vram_total"]:
            self.baseline_vram_used = max(0, resources["vram_total"] - resources["vram_free"])
        self.baseline_ram_used = max(0, resources["ram_total"] - resources["ram_available"])
        self.primed = True
        self.begin_segment()

    def begin_segment(self) -> None:
        with self._peak_lock:
            self.segment_peak_vram = 0
            self.segment_peak_ram = 0

    def segment_peaks(self) -> tuple[int, int]:
        with self._peak_lock:
            return self.segment_peak_vram, self.segment_peak_ram

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        process = psutil.Process(os.getpid())
        while not self._stop.wait(3):
            resources = _system_resources()
            if resources["vram_total"]:
                used = resources["vram_total"] - resources["vram_free"]
                delta = max(0, used - self.baseline_vram_used) if self.primed else used
                self.peak_vram_used = max(self.peak_vram_used, delta)
                with self._peak_lock:
                    self.segment_peak_vram = max(self.segment_peak_vram, delta)
                if 0 < resources["vram_free"] < 400 * (1 << 20):
                    self._abort("显存不足：可用显存已低于 400MB，已提前中断，避免整批白跑"
                                "（关掉其它占显存的程序，或把倍率降到 2 倍 / 分块调小 / 每段秒数设小一些再试）")
            ram_available = resources["ram_available"]
            if ram_available:
                ram_used = resources["ram_total"] - ram_available
                delta = max(0, ram_used - self.baseline_ram_used) if self.primed else ram_used
                self.peak_ram_used = max(self.peak_ram_used, delta)
                with self._peak_lock:
                    self.segment_peak_ram = max(self.segment_peak_ram, delta)
                # 中断线定在 2.5GB 而不是 1.2GB：实测留 1.2GB 时整机已经在疯狂换页，
                # 用户反馈"提示中断后电脑卡到鼠标都动不了、只能强制关机"。
                # 提前掐掉能保住系统响应（多留的内存是给 Windows 和桌面的）。
                if ram_available < 2500 * (1 << 20):
                    self._abort("内存不足：可用内存已低于 2.5GB，已提前中断，避免整批白跑、也避免整机卡死"
                                "（先关掉其它占内存的程序：浏览器、剪辑软件、其它 AI 工具；"
                                "或把倍率降到 2 倍 / 每段秒数设小一些再试。4 倍本身就很吃内存）")
            try:
                self.peak_process_ram = max(self.peak_process_ram, process.memory_info().rss)
            except (psutil.Error, OSError):
                pass

    def _abort(self, reason: str) -> None:
        if self.abort_reason:
            return
        self.abort_reason = reason
        try:
            self.on_abort(reason)
        except Exception:  # noqa: BLE001 - 中断回调失败不能拖垮监控线程
            pass


def _wait_for_output(prompt_id: str, prefix: str, job: dict[str, Any],
                     monitor: _Monitor) -> Path:
    """等这一段出片；优先取带音轨版。失败要立刻抛，不能干等。"""
    del prefix
    output_dir = _output_dir()
    deadline = time.time() + int(_settings().get("comfy_timeout") or 7200)
    while time.time() < deadline:
        with _LOCK:
            if job.get("_cancel"):
                _interrupt(prompt_id)
                raise RuntimeError(job.get("error") or "已取消")
        if monitor.abort_reason:
            _interrupt(prompt_id)
            raise RuntimeError(monitor.abort_reason)
        try:
            response = requests.get(f"{_comfy_url()}/history/{prompt_id}", timeout=30)
            entry = (response.json() or {}).get(prompt_id) if response.ok else None
        except (requests.RequestException, ValueError):
            entry = None
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error" or status.get("completed") is False:
                raise RuntimeError(f"ComfyUI 工作流失败：{str(status.get('messages') or '')[-500:]}")
            videos: list[Path] = []
            for node_output in (entry.get("outputs") or {}).values():
                if not isinstance(node_output, dict):
                    continue
                for key in ("gifs", "videos"):
                    for item in node_output.get(key) or []:
                        if not isinstance(item, dict) or not item.get("filename"):
                            continue
                        candidate = output_dir / str(item.get("subfolder") or "") / str(item["filename"])
                        if candidate.suffix.lower() in VIDEO_EXTENSIONS and candidate.exists():
                            videos.append(candidate)
            if videos:
                with_audio = [path for path in videos if path.stem.endswith("-audio")]
                chosen = (with_audio or videos)[-1]
                if chosen.stat().st_size > 0:
                    return chosen
        time.sleep(2)
    raise TimeoutError("等待超清重塑出片超时")


def _run_ffmpeg(args: list[str], timeout: int = 3600) -> None:
    result = subprocess.run([str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error", *args],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout, creationflags=_NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 失败：{(result.stderr or '')[-400:]}")


def _concat_parts(parts: list[Path], out_path: Path, source: Path, has_audio: bool) -> None:
    """拼接各段（无音轨版），最后贴一次原始音轨。"""
    list_file = UPSCALE_DIR / f"concat_{uuid.uuid4().hex[:8]}.txt"
    list_file.write_text("\n".join(f"file '{part.as_posix()}'" for part in parts) + "\n",
                         encoding="utf-8")
    joined = out_path.with_name(out_path.stem + "_joined.mp4")
    try:
        _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(joined)])
        if has_audio:
            # 音轨以画面长度为准：不用 -shortest（音轨略短时会连画面一起截掉，
            # 实测 6s 的片子会变成 5.875s），改成 apad 补齐 + -t 卡到画面长度。
            video_seconds = float(_ffprobe_json(joined)["duration"] or 0)
            _run_ffmpeg([
                "-i", str(joined), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", "apad",
                "-t", f"{video_seconds:.3f}", str(out_path),
            ])
        else:
            shutil.move(str(joined), str(out_path))
    finally:
        list_file.unlink(missing_ok=True)
        joined.unlink(missing_ok=True)


# ---------------------------------------------------------------- 任务执行

def _progress_from_live() -> float:
    live_max = int(_PROGRESS_LIVE.get("max") or 0)
    best = float(_PROGRESS_LIVE.get("best") or 0.0)
    if not live_max:
        return best
    fraction = max(0.0, min(1.0, int(_PROGRESS_LIVE.get("value") or 0) / live_max))
    best = max(best, fraction)
    _PROGRESS_LIVE["best"] = best
    return best


def _set(job: dict[str, Any], **fields: Any) -> None:
    with _LOCK:
        job.update(fields)


def _plan_segments(frames: int, segment_frames: int) -> list[tuple[int, int]]:
    """把整段切成 (起始帧, 载入帧数) 列表；相邻两段重叠 OVERLAP_FRAMES 帧。

    段长按**均分**来切，而不是"前几段顶满、尾巴剩多少算多少"：
    36 秒的片子、上限 35 秒 → 切成 18 + 18，而不是 35 + 1。
    原因有两个：① 每段都要重新提交一次工作流，有固定开销；
    ② 段与段之间那 12 帧重叠是给 DLSS 做时域热身的、拼接时要裁掉，
    尾巴太短时"为了 1 秒新内容跑一整套流程"很浪费，而且短尾段的接缝风险更高。

    重叠部分是给 DLSS 的时域历史做热身，拼接时按 outpoint 丢掉它的尾巴（见 _concat_parts_multi），
    所以成片长度仍等于原片帧数，音频不会漂移。
    """
    if segment_frames <= 0 or frames <= segment_frames:
        return [(0, frames)]
    # 步长必须是"段长 - 重叠"：夹到 MIN_SEGMENT_FRAMES 会让重叠消失，
    # 而拼接那边仍按重叠裁尾，成片就会少帧（实测过：6s 的片子出成 5s）。
    # 段数从"按上限能切几段"起步；均分之后每段会变短一点，若仍超上限就再加一段。
    count = max(1, int(math.ceil(frames / segment_frames)))
    per = segment_frames
    while count < frames:
        candidate = max(OVERLAP_FRAMES + 1,
                        int(math.ceil((frames + (count - 1) * OVERLAP_FRAMES) / count)))
        per = min(segment_frames, candidate)
        if candidate <= segment_frames:
            break
        count += 1
    step = max(1, per - OVERLAP_FRAMES)
    plan: list[tuple[int, int]] = []
    start = 0
    while start < frames:
        take = min(per, frames - start)
        plan.append((start, take))
        if start + take >= frames:
            break
        start += step
    return plan


def _keep_frames(plan: list[tuple[int, int]]) -> list[int]:
    """每段拼接时保留多少帧：**只裁掉与上一段重叠的头部**，让各段首尾正好接上。

    以前的写法是"按与下一段的重叠裁当前段"，而且最后一段完全不裁。后果很实在：
      · 第 1 段被裁掉了开头 → 成片少掉最前面 OVERLAP_FRAMES 帧，音画从一开始就错位；
      · 最后一段没裁 → 和上一段重了同样多帧，接缝处画面会**往回跳**一个重叠长度。
    两端一少一多，中间音画最多错开一个重叠长度（24 帧 = 1 秒），听起来就是"口型对不上"。
    实测（用户成片 838 帧 / 3 段 / 重叠 24）：接缝那一帧的帧间差 38.99，全片平均才 6.24。
    """
    keep: list[int] = []
    for index, (start, count) in enumerate(plan):
        head = 0
        if index > 0:
            previous_start, previous_count = plan[index - 1]
            # 上一段保留到 previous_start + previous_count，本段开头到那儿都是重复的
            head = max(0, min(count - 1, previous_start + previous_count - start))
        keep.append(max(1, count - head))
    return keep


def _run_job(job_id: str) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.time()
        job.pop("_cancel", None)
    source = Path(job.get("_source") or _VIDEOS[job["video_id"]]["path"])
    fps = float(job.get("fps") or 24.0)
    frames = int(job["frames"])
    upscale = int(job["upscale"])
    tile = int(job["tile"])
    has_audio = bool(job.get("has_audio"))
    monitor = _Monitor(frames, lambda reason: _cancel_job(job_id, reason))
    started = time.time()
    benchmark = bool(job.get("benchmark"))
    segment_peaks: list[tuple[int, int, int]] = []     # (分块, 显存增量, 内存增量)
    segment_lengths: list[int] = []
    hold = None
    try:
        # 占住"全局视频名额"：超清重塑不在主 job_manager 里跑，不占位的话，
        # 别的模块提交的视频任务会被放行成"运行中"再卡在显存门外（用户看到的现象），
        # 而且那个共享队列里也看不到超清的任务。这里放一个占位任务，效果和长篇剧情一致。
        try:
            from .jobs import job_manager  # 局部导入，避免模块级循环依赖
            hold = job_manager.hold_video_slot(
                "upscale", str(job.get("name") or "超清重塑"),
                kind="upscale_video", message="超清重塑生成中（占用显卡）· 要停止请回到超清重塑页面")
        except Exception:  # noqa: BLE001 - 占位失败不能拖垮任务
            hold = None
        _start_progress_watcher()
        with video_gate.slot():
            if benchmark:
                # 先测用户当前选中的那个分块，再测另一个 —— 这样点完实测，
                # 进度条上第一个出现的分块就是他刚在用的那个，不会像"我明明选了 256 怎么在测 512"。
                order = list(job.get("_benchmark_order") or BENCHMARK_TILES)
                bench_rows = _benchmark_plan(order, frames)
                plan = [(start, count) for _, start, count in bench_rows]
                segment_tiles = [value for value, _, _ in bench_rows]
                keep_plan = [count for _, count in plan]     # 实测段不需要裁重叠
            else:
                plan = _plan_segments(frames, int(job.get("segment_frames") or 0))
                segment_tiles = [tile] * len(plan)
                keep_plan = _keep_frames(plan)
            progress_total = sum(count for _, count in plan) if plan else frames
            job["mode"] = "single" if len(plan) == 1 else "segmented"
            job["segments"] = [
                {"index": index + 1, "start": start, "frames": count, "status": "pending"}
                for index, (start, count) in enumerate(plan)
            ]
            _set(job, phase="正在实测本机（先量基线）" if benchmark else f"准备处理 {len(plan)} 段", progress=1.0)
            _save_jobs()
            monitor.prime()          # 先把基线量下来，后面只统计本任务涨的那部分
            monitor.start()

            comfy_name = _copy_input(source, f"src_{job_id[:6]}")
            job["comfy_input"] = comfy_name
            parts: list[Path] = []
            done_frames = 0
            for index, (start, count) in enumerate(plan):
                monitor.begin_segment()   # 每段单独记峰值（实测要按段差分）
                with _LOCK:
                    if job.get("_cancel"):
                        raise RuntimeError(job.get("error") or "已取消")
                workflow = _workflow()
                prefix = f"upscale_{job_id[:8]}_{index + 1:03d}"
                workflow["150"]["inputs"].update({
                    "video": comfy_name,
                    "skip_first_frames": int(start),
                    "frame_load_cap": int(count),
                    "force_rate": 0,
                    "select_every_nth": 1,
                })
                workflow["178"]["inputs"].update({
                    "upscale": upscale,
                    "tile_size": segment_tiles[index] if index < len(segment_tiles) else tile,
                    "vae_tile_size": segment_tiles[index] if index < len(segment_tiles) else tile,
                })
                workflow["152"]["inputs"].update({
                    "filename_prefix": prefix, "frame_rate": float(fps),
                })
                workflow["151"]["inputs"]["images_fps"] = float(fps)
                # 段首那几帧是给 DLSS 时域历史热身用的，在 ComfyUI 里裁掉再编码 ——
                # 这样每段长度精确，拼接就是纯无损 concat，不会出现"流拷贝裁尾每刀多丢一帧"
                # （实测过：缝合处丢帧会让长片逐渐音画偏移）。
                keep = keep_plan[index]
                if keep < count:
                    workflow["185"] = {
                        "inputs": {"image": ["151", 0], "batch_index": int(count - keep),
                                   "length": int(keep)},
                        "class_type": "ImageFromBatch",
                        "_meta": {"title": "裁掉段首重叠帧"},
                    }
                    workflow["152"]["inputs"]["images"] = ["185", 0]
                job["segments"][index]["status"] = "running"
                _set(job, phase=(f"实测第 {index + 1}/{len(plan)} 段（分块 {segment_tiles[index]} · {count} 帧）" if benchmark
                                 else f"第 {index + 1}/{len(plan)} 段：正在生成"))
                prompt_id = _submit(workflow)
                with _LOCK:
                    _PROGRESS_LIVE.update({"prompt_id": prompt_id, "value": 0, "max": 0, "best": 0.0})
                watcher = threading.Event()

                def tick(seg_start=start, seg_count=count) -> None:
                    while not watcher.wait(2):
                        inner = _progress_from_live()
                        done = ((done_frames + inner * seg_count) / max(1, progress_total)) if benchmark \
                            else ((seg_start + inner * seg_count) / max(1, frames))
                        _set(job, progress=round(1.0 + 96.0 * min(1.0, done), 1))

                ticker = threading.Thread(target=tick, daemon=True)
                ticker.start()
                try:
                    produced = _wait_for_output(prompt_id, prefix, job, monitor)
                finally:
                    watcher.set()
                job["segments"][index]["status"] = "done"
                done_frames += count
                parts.append(produced)
                segment_peaks.append((segment_tiles[index] if index < len(segment_tiles) else tile,
                                      *monitor.segment_peaks()))
                segment_lengths.append(int(count))
                _set(job, progress=round(1.0 + 96.0 * min(1.0, done_frames / max(1, progress_total)), 1))
                _save_jobs()

            monitor.stop()
            # 续接段（第 2 段起）的第 0 帧偶尔是"另一版画面"，看着就是接口处闪一下。
            # 和长篇剧情用同一个修正：只在确实偏移（全帧亮度差 > 1.5）的段动手，
            # 把那一帧换成紧随的第 1 帧（帧数/时间轴/音频都不变）。
            for part in list(parts)[1:]:
                try:
                    from .longstory import fix_first_frame_offset
                    fix_first_frame_offset(Path(part))
                except Exception:  # noqa: BLE001 - 修正失败不能影响出片
                    pass
            if benchmark:
                # 实测：算出这个分块的每帧系数，然后把临时产物丢掉（不留成片）
                for part in parts:
                    Path(part).unlink(missing_ok=True)
                # 按分块分组：每个分块用自己那两段（或一段）的峰值差算系数
                per_tile: dict[int, tuple[list[int], list[tuple[int, int]]]] = {}
                for (value, vram, ram), length in zip(segment_peaks, segment_lengths):
                    rows = per_tile.setdefault(int(value), ([], []))
                    rows[0].append(int(length))
                    rows[1].append((int(vram), int(ram)))
                measured_tiles: list[dict[str, Any]] = []
                for value, (lengths, peaks) in sorted(per_tile.items()):
                    entry = _write_benchmark_factors(
                        int(job["width"]), int(job["height"]), upscale, value,
                        lengths, peaks,
                        seconds_per_frame=(time.time() - started) / max(1, sum(segment_lengths)),
                    )
                    if entry:
                        measured_tiles.append({"tile": value, **entry})
                job["elapsed"] = round(time.time() - started, 1)
                job["peak_vram_used"] = int(monitor.peak_vram_used)
                job["peak_ram_used"] = int(monitor.peak_ram_used)
                # 记下"空载时显卡被占了多少"：以后估算按 总显存 - 这个值 算，
                # 就不会被"另一个任务正在跑"这种瞬时占用带偏（见 _estimate_for）
                if monitor.baseline_vram_used > 0:
                    _CALIB["idle_vram_used"] = int(monitor.baseline_vram_used)
                    _save_calib()
                job["measured"] = {
                    "tile": tile, "upscale": upscale,
                    "baseline_vram_used": int(monitor.baseline_vram_used),
                    "baseline_ram_used": int(monitor.baseline_ram_used),
                    "tiles": measured_tiles,
                    "peaks": [{"tile": int(value), "frames": int(length), "vram": int(vram), "ram": int(ram)}
                              for (value, vram, ram), length in zip(segment_peaks, segment_lengths)],
                }
                job["output_name"] = ""
                job["output_path"] = ""
                _set(job, status="done", progress=100.0, phase="实测完成", finished_at=time.time())
                _interrupt()
                return
            _set(job, phase="正在拼接与合音", progress=97.0)
            out_name = f"{Path(job['name']).stem}_{upscale}x_{job_id[:6]}.mp4"
            out_path = OUT_DIR / out_name
            if len(parts) == 1 and parts[0].stem.endswith("-audio"):
                # 单段且带音轨：直接就是成品（音轨来自本段，和原片同源）
                shutil.copy2(parts[0], out_path)
            else:
                _concat_parts(parts, out_path, source, has_audio)
            actual = _ffprobe_json(out_path)
            # Compare with the source duration. Re-deriving it from the same
            # frame-rate field hid VFR files that were silently sped up.
            expected = float(job.get("duration") or (frames / (fps or 24.0)))
            drift = abs(float(actual["duration"]) - expected)
            job["output_path"] = str(out_path)
            job["output_name"] = out_name
            job["output_duration"] = actual["duration"]
            job["elapsed"] = round(time.time() - started, 1)
            job["peak_vram_used"] = int(monitor.peak_vram_used)
            job["peak_ram_used"] = int(monitor.peak_ram_used)
            if drift > 0.08:  # 两帧以内算正常（容器时长精度），超过就提示用户核对音画
                job["hint"] = (f"成片时长 {actual['duration']}s 与预计 {expected:.2f}s 相差 {drift:.2f}s，"
                               "请核对音画是否对齐；偏差较大时把段长调大一些重跑")
            _record_observation(frames, upscale, tile, monitor)
            _set(job, status="done", progress=100.0, phase="已完成", finished_at=time.time())
    except Exception as exc:  # noqa: BLE001 - 任务线程必须把错误落到任务状态上
        monitor.stop()
        message = str(exc)
        hint = ""
        if any(key in message.lower() for key in ("显存", "内存", "out of memory", "memoryerror")):
            hint = _suggest_after_failure(frames, fps, job, monitor)
        cancelled = ("取消" in message) or ("不足" in message)
        _set(job, status="cancelled" if cancelled else "failed",
             phase="已中断" if cancelled else "失败",
             error=message[:500], hint=hint, elapsed=round(time.time() - started, 1),
             finished_at=time.time())
        _interrupt()
    finally:
        if hold is not None:
            try:
                hold.release()
            except Exception:  # noqa: BLE001
                pass
        _save_jobs()
        with _LOCK:
            if job_id in _QUEUE:
                _QUEUE.remove(job_id)


def _clamp_factor(value: float) -> float:
    """乘数夹在 0.3~3.0，避免异常值把估算带跑偏。"""
    return max(0.3, min(3.0, value))


def _record_observation(frames: int, upscale: int, tile: int, monitor: _Monitor) -> None:
    """真实任务跑完记一笔"预算 vs 实测"，只作参考与展示，**不改估算系数**。

    为什么不让真实任务自动改系数：一次真实任务的峰值里混着"模型权重加载"
    （第一次跑才有）和"激活峰值"，没法从一次采样里把两者分开，硬标就会漂。
    真正能定系数的是「实测本机」那两条不同长度的短跑（见 _write_benchmark_factors）。
    """
    try:
        if frames <= 0:
            return
        rows = _CALIB.get("observations")
        if not isinstance(rows, list):
            rows = []
            _CALIB["observations"] = rows
        rows.append({"at": time.time(), "frames": int(frames), "upscale": int(upscale),
                     "tile": int(tile), "vram_peak": int(monitor.peak_vram_used),
                     "ram_peak": int(monitor.peak_ram_used)})
        del rows[:-5]                      # 只留最近 5 条，别让标定文件无限长
        _save_calib()
    except Exception:  # noqa: BLE001 - 记录失败不影响出片
        pass


# 内置测试片段：用包里的 ffmpeg 现生成一段 4 秒的合成画面（不随包带二进制素材，
# 也不用用户上传任何东西）。尺寸刻意小一点 —— 系数是按每帧像素折算的，
# 小尺寸也能标定，但跑得快得多（分块越小越慢，见 BENCHMARK_* 下面的说明）。
BENCHMARK_DIR = UPSCALE_DIR / "bench"
BENCHMARK_CLIP = BENCHMARK_DIR / "bench_640x360_24fps_audio.mp4"
BENCHMARK_WIDTH = 640
BENCHMARK_HEIGHT = 360
BENCHMARK_FPS = 24
BENCHMARK_SECONDS = 4
BENCHMARK_SHORT_FRAMES = 16      # 第一段：约 0.7 秒
BENCHMARK_LONG_FRAMES = 48       # 第二段：约 2 秒
# 实测只覆盖这两个分块：128 慢到离谱（约 15 倍），界面上也不给 128 做分段推荐
BENCHMARK_TILES = (512, 256)
# 这些分块不做分段推荐（功能还能用，只是不给建议值）
NO_RECOMMEND_TILES = (128,)


def _ensure_benchmark_clip() -> Path:
    """没有就生成一段内置测试片段，返回路径。生成失败会抛异常，由调用方转成 500/400。"""
    if BENCHMARK_CLIP.is_file() and BENCHMARK_CLIP.stat().st_size > 0:
        return BENCHMARK_CLIP
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [str(FFMPEG), "-y", "-v", "error",
         "-f", "lavfi", "-i", f"testsrc2=size={BENCHMARK_WIDTH}x{BENCHMARK_HEIGHT}:rate={BENCHMARK_FPS}",
         # 工作流里读视频那个节点会去抽音轨，没音轨会直接报 "VHS failed to extract audio"，
         # 所以测试片段必须带一条静音音轨（不然实测第一次就失败）。
         "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
         "-t", str(BENCHMARK_SECONDS), "-shortest", "-pix_fmt", "yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-c:a", "aac", "-b:a", "128k",
         str(BENCHMARK_CLIP)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_NO_WINDOW, timeout=120,
    )
    if result.returncode != 0 or not BENCHMARK_CLIP.is_file():
        raise RuntimeError(f"生成内置测试片段失败：{(result.stderr or '')[-300:]}")
    return BENCHMARK_CLIP


def _benchmark_plan(order: list[int], total_frames: int) -> list[tuple[int, int, int]]:
    """实测编排：(分块, 起始帧, 帧数)。按 order 的顺序测（调用方把用户当前选的那个排在最前）。

    两段长度不同：长段峰值减短段峰值再除以帧数差，"模型权重加载"这类固定开销
    正好抵消，剩下的才是真正随帧数增长的部分。
    不测 128：实测里 512 约 0.5 秒/帧、256 约 1.6 秒/帧、128 约 7.7 秒/帧，
    128 慢到离谱、也几乎没人用，测它纯属浪费用户时间（界面也不给 128 做分段推荐）。
    """
    total = max(1, int(total_frames))
    short = max(1, min(BENCHMARK_SHORT_FRAMES, total))
    long = max(short + 1, min(BENCHMARK_LONG_FRAMES, total))
    rows: list[tuple[int, int, int]] = []
    for value in (order or list(BENCHMARK_TILES)):
        rows.append((int(value), 0, short))
        if long > short:
            rows.append((int(value), 0, long))
    return rows


def _write_benchmark_factors(width: int, height: int, upscale: int, tile: int,
                             lengths: list[int], peaks: list[tuple[int, int]],
                             seconds_per_frame: float = 0.0) -> dict[str, Any]:
    """把「实测本机」的结果折成这个分块的每帧系数写进标定档。"""
    if not lengths or not width or not height:
        return {}
    shape = _shape(width, height, upscale)
    theory_vram = shape["vosr2_out_px"] * 12 + shape["vosr2_in_px"] * 6
    theory_ram = shape["final_px"] * 12 + shape["vosr2_out_px"] * 12
    if len(lengths) >= 2 and lengths[-1] > lengths[0]:
        span = lengths[-1] - lengths[0]
        vram_bytes = (peaks[-1][0] - peaks[0][0]) / span
        ram_bytes = (peaks[-1][1] - peaks[0][1]) / span
    else:
        # 只能跑一段（素材太短）：退回"峰值 - 固定开销"，比整机口径准，但仍偏保守
        vram_bytes = (peaks[0][0] - float(_DEFAULT_FACTORS["fixed_vram_bytes"])) / lengths[0]
        ram_bytes = (peaks[0][1] - float(_DEFAULT_FACTORS["fixed_ram_bytes"])) / lengths[0]
    # 斜率必须为正才采信：显存/内存会被别的程序影响，长段反而比短段低就是噪声，
    # 这种时候保留原系数（默认 1.0）比写一个乱值强 —— 之前就是被噪声顶到下限 0.3，
    # 那会让估算变得过于乐观，反而更容易中途爆。
    entry: dict[str, Any] = {
        "frames": [int(value) for value in lengths],
        "samples": int(_calibration_entry(tile).get("samples") or 0) + 1,
        "measured_at": time.time(),
        "peaks": [{"frames": int(length), "vram": int(peak[0]), "ram": int(peak[1])}
                  for length, peak in zip(lengths, peaks)],
    }
    if vram_bytes > 0 and theory_vram:
        entry["vram_per_frame"] = round(_clamp_factor(vram_bytes / theory_vram), 3)
        entry["vram_bytes_per_frame"] = int(vram_bytes)
    # 内存这一路**不写系数**：系统的可用内存一直在被别人动（浏览器、其它软件、系统缓存），
    # 实测里出现过"长段峰值反而比短段低"（负斜率）。硬写一个噪声值会把估算带偏
    # （上一版就被顶到下限 0.3，变成过于乐观），内存继续用默认系数。
    # 峰值本身记在 peaks 里，界面上照样能看到实测数字。
    if seconds_per_frame > 0:
        entry["seconds_per_frame"] = round(seconds_per_frame, 4)
    _CALIB.setdefault("tiles", {})[str(int(tile))] = entry
    # 顶层那份是所有分块的公用兜底（换个没测过的分块时用），取最近一次的实测值
    entry_seconds = float(entry.get("seconds_per_frame") or 0)
    if "vram_per_frame" in entry:
        _CALIB["vram_per_frame"] = entry["vram_per_frame"]
    if entry_seconds > 0:
        _CALIB["seconds_per_frame"] = entry_seconds
    _CALIB["samples"] = int(_CALIB.get("samples", 0)) + 1
    _save_calib()
    return entry


def _suggest_after_failure(frames: int, fps: float, job: dict[str, Any],
                           monitor: _Monitor) -> str:
    """失败后按实测反推段长建议（比静态估算准，因为它用的是真跑出来的数）。"""
    try:
        peak = monitor.peak_ram_used or monitor.peak_process_ram
        if not peak:
            return "建议改成分段模式重跑，段长用界面推荐值即可"
        done = sum(segment["frames"] for segment in job.get("segments", [])
                   if segment.get("status") == "done")
        # 一段都没跑完就被中断：这时"峰值 ÷ 1 帧"会算出一个天文数字
        # （用户界面上出现过"每帧约 41386MB"就是这么来的），完全没有参考价值。
        if done <= 0:
            return ("这次一段都没跑完就被中断了：先把倍率降到 2 倍，或把每段秒数设小一些再试；"
                    "开始前先关掉其它占内存的程序（浏览器、剪辑软件、其它 AI 工具）")
        baseline = float(_factors()["fixed_ram_bytes"])
        per_frame = max(1.0, (peak - baseline) / done)
        available = max(0.0, psutil.virtual_memory().available * 0.85 - baseline * 0.5)
        safe_frames = int(available / per_frame) if per_frame else MIN_SEGMENT_FRAMES
        safe_frames = max(MIN_SEGMENT_FRAMES,
                          min(safe_frames, max(MIN_SEGMENT_FRAMES, int(MAX_SEGMENT_SECONDS * (fps or 24)))))
        segments = max(1, math.ceil(frames / safe_frames))
        return (f"已实测：这台机器每帧约 {per_frame / (1 << 20):.1f}MB，"
                f"建议 {safe_frames} 帧/段（约 {safe_frames / (fps or 24):.0f} 秒，共 {segments} 段）")
    except Exception:  # noqa: BLE001 - 建议只是文案，不能反过来让任务失败
        return "建议改成分段模式重跑"


def _cancel_job(job_id: str, reason: str = "") -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        job["_cancel"] = True
        if reason:
            job["error"] = reason


def _ensure_worker() -> None:
    global _WORKER
    with _LOCK:
        if _WORKER and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(target=_worker_loop, name="upscale-worker", daemon=True)
        _WORKER.start()


def _worker_loop() -> None:
    while True:
        with _LOCK:
            job_id = _QUEUE[0] if _QUEUE else ""
        if not job_id:
            time.sleep(1)
            continue
        with _LOCK:
            exists = job_id in _JOBS
        if not exists:
            with _LOCK:
                _QUEUE.remove(job_id)
            continue
        _run_job(job_id)


_load_state()


# ---------------------------------------------------------------- 接口

def _public(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if not key.startswith("_")}


@router.get("/status")
def upscale_status() -> dict[str, Any]:
    resources = _system_resources()
    comfy_online = False
    nodes_ready = False
    try:
        response = requests.get(f"{_comfy_url()}/object_info/VOSR2Upscale", timeout=6)
        comfy_online = response.status_code < 500
        nodes_ready = response.ok
    except requests.RequestException:
        comfy_online = False
    bin_dir = (RESOURCES_DIR.parent / "comfyui" / "ComfyUI" / "custom_nodes"
               / "ComfyUI-DLSS5-NR" / "bin")
    missing = [] if nodes_ready else ["ComfyUI 还没加载超清重塑节点，请重启软件后重试"]
    if not ((bin_dir / "nvngx_dlssnr.dll").exists() or (bin_dir / "video2dlssnr.exe").exists()):
        missing.append("缺少 DLSS 神经渲染运行库（需 RTX 40 系以上 + 最新 NVIDIA 驱动）")
    active = [job for job in _JOBS.values() if job.get("status") in {"queued", "running"}]
    return {
        "comfy_online": comfy_online,
        "nodes_ready": nodes_ready,
        "ready": bool(comfy_online and nodes_ready and not missing),
        "missing": missing,
        "resources": resources,
        "active_jobs": len(active),
        "factors": {key: round(float(value), 4) for key, value in _factors().items()},
        "calibration_samples": int(_CALIB.get("samples", 0)),
        # 每个分块各自的实测次数：界面上标"已实测 / 未实测"，没测过的分块用的是公用兜底系数
        "calibration_tiles": {
            str(value): int(_calibration_entry(value).get("samples") or 0)
            for value in (512, 256, 128)
        },
    }


@router.get("/videos")
def list_videos() -> list[dict[str, Any]]:
    ordered = sorted(_VIDEOS.values(), key=lambda item: item.get("created_at", 0), reverse=True)
    return [_video_public(item) for item in ordered]


@router.patch("/videos/{video_id}/settings")
def save_video_settings(video_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """记住这条素材上一次用的设置：切走再切回、退出页面、重启软件都还在。"""
    settings = _normalize_video_settings(payload, strict=True)
    with _LOCK:
        record = _VIDEOS.get(video_id)
        if not record:
            raise HTTPException(status_code=404, detail="视频不存在")
        record["settings"] = settings
        _save_videos()
        return _video_public(record)


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    _ensure_dirs()
    name = Path(file.filename or "video.mp4").name
    suffix = Path(name).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="请上传 mp4 / mov / webm / mkv 视频")
    video_id = uuid.uuid4().hex[:12]
    target = UPLOAD_DIR / f"{video_id}{suffix}"
    with target.open("wb") as handle:
        while chunk := await file.read(1 << 20):
            handle.write(chunk)
    try:
        info = _ffprobe_json(target)
    except Exception as exc:  # noqa: BLE001 - 上传阶段要把失败原因交给用户
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"无法读取这个视频：{exc}") from exc
    record = {"id": video_id, "name": name, "path": str(target), "created_at": time.time(),
              "settings": dict(VIDEO_SETTING_DEFAULTS), **info}
    with _LOCK:
        _VIDEOS[video_id] = record
        _save_videos()
    return _video_public(record)


@router.delete("/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, Any]:
    with _LOCK:
        record = _VIDEOS.pop(video_id, None)
        _save_videos()
    if not record:
        raise HTTPException(status_code=404, detail="视频不存在")
    if not any(job.get("video_id") == video_id and job.get("status") in {"queued", "running"}
               for job in _JOBS.values()):
        Path(record["path"]).unlink(missing_ok=True)
    return {"ok": True}


@router.get("/videos/{video_id}/file")
def video_file(video_id: str) -> FileResponse:
    """给界面预览用：直接播上传的源视频。"""
    record = _VIDEOS.get(video_id)
    if not record:
        raise HTTPException(status_code=404, detail="视频不存在")
    path = Path(record["path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="源视频已被删除")
    return FileResponse(path, media_type="video/mp4", filename=record.get("name") or path.name)


@router.post("/estimate")
def estimate(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    video = _VIDEOS.get(str(payload.get("video_id") or ""))
    if not video:
        raise HTTPException(status_code=404, detail="请先上传视频")
    upscale = int(payload.get("upscale") or 2)
    tile = int(payload.get("tile") or 512)
    result = _estimate_for(int(video["frames"]), float(video["fps"]), int(video["width"]),
                           int(video["height"]), upscale, tile=tile)
    result["video"] = _video_public(video)
    result["tile"] = tile
    return result


@router.get("/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with _LOCK:
        jobs = [dict(job) for job in _JOBS.values()]
    jobs.sort(key=lambda item: item.get("created_at", 0), reverse=True)
    return [_public(job) for job in jobs]


def _consume_upscale_quota() -> None:
    """Free upscale jobs consume two-per-day quota; benchmark jobs never call this."""
    try:
        if license_manager.status().get("valid"):
            return
    except Exception:  # noqa: BLE001 - status failure falls through to server-verified consumption
        pass
    try:
        license_manager.consume_free_quota("upscale")
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=429,
                            detail=f"免费额度需要联网校验，请检查网络后重试：{exc}") from None


@router.post("/jobs")
def create_job(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    benchmark = bool(payload.get("benchmark"))
    tile = int(payload.get("tile") or 512)
    if tile not in (512, 256, 128):
        raise HTTPException(status_code=400, detail="分块只支持 512 / 256 / 128")
    upscale = int(payload.get("upscale") or 2)
    if benchmark:
        # 实测跑内置测试片段：不依赖用户素材，第一次进模块就能测。
        # 固定按 2 倍测 —— 系数是按每帧像素折算的，2 倍测出来的系数对 4 倍同样适用，
        # 而按 4 倍测会让测试时间翻好几倍。
        upscale = 2
        try:
            clip = _ensure_benchmark_clip()
            info = _ffprobe_json(clip)
        except Exception as exc:  # noqa: BLE001 - 生成失败要告诉用户原因
            raise HTTPException(status_code=500, detail=f"准备内置测试片段失败：{exc}") from exc
        video = {"id": "", "name": "内置测试片段（4 秒）", "path": str(clip), "created_at": time.time(), **info}
        # 实测固定覆盖 512 与 256（128 不测），顺序上先测用户当前选中的那个
        order = ([tile] if tile in BENCHMARK_TILES else []) + [v for v in BENCHMARK_TILES if v != tile]
    else:
        video = _VIDEOS.get(str(payload.get("video_id") or ""))
        if not video:
            raise HTTPException(status_code=404, detail="请先上传视频")
        if upscale not in (2, 4):
            raise HTTPException(status_code=400, detail="倍率只支持 2 倍或 4 倍")
    mode = str(payload.get("mode") or "auto")
    segment_frames = int(payload.get("segment_frames") or 0)
    if benchmark:
        # 实测本机：固定跑两段短片段（长度由 _benchmark_plan 决定），不吃用户的分段设置
        mode = "segmented"
        segment_frames = BENCHMARK_LONG_FRAMES
    elif mode == "single":
        segment_frames = 0
    elif segment_frames <= 0:
        segment_frames = int(_estimate_for(int(video["frames"]), float(video["fps"]),
                                           int(video["width"]), int(video["height"]),
                                           upscale, tile=tile)["suggested_segment_frames"])
    if not benchmark:
        _consume_upscale_quota()
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "video_id": video["id"], "name": video["name"],
        "status": "queued", "phase": "排队中", "progress": 0.0,
        "upscale": upscale, "tile": tile, "mode": mode, "segment_frames": segment_frames,
        "benchmark": benchmark,
        "fps": video["fps"], "frames": video["frames"], "width": video["width"],
        "height": video["height"], "has_audio": video["has_audio"],
        "duration": video["duration"], "created_at": time.time(), "error": "", "hint": "",
        "output_name": "", "elapsed": 0, "segments": [],
        # 实测任务用内置测试片段，不走 _VIDEOS（下划线开头，不对前端暴露）
        "_source": str(video["path"]) if benchmark else "",
        "_benchmark_order": order if benchmark else [],
    }
    with _LOCK:
        _JOBS[job_id] = job
        _QUEUE.append(job_id)
        _save_jobs()
    _ensure_worker()
    return _public(job)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return _public(job)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    _cancel_job(job_id, "已取消")
    with _LOCK:
        if job.get("status") == "queued" and job_id in _QUEUE:
            _QUEUE.remove(job_id)
            job["status"] = "cancelled"
            job["phase"] = "已取消"
        _save_jobs()
    return _public(job)


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.pop(job_id, None)
        if job_id in _QUEUE:
            _QUEUE.remove(job_id)
        _save_jobs()
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    output = job.get("output_path")
    if output:
        Path(output).unlink(missing_ok=True)
    return {"ok": True}


@router.get("/jobs/{job_id}/file")
def job_file(job_id: str) -> FileResponse:
    job = _JOBS.get(job_id)
    if not job or not job.get("output_path"):
        raise HTTPException(status_code=404, detail="还没有成品")
    path = Path(job["output_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="成品文件已被删除")
    return FileResponse(path, media_type="video/mp4", filename=job.get("output_name") or path.name)


@router.get("/jobs/{job_id}/source")
def job_source(job_id: str) -> FileResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    video = _VIDEOS.get(job["video_id"]) or ({"path": job["_source"], "name": job["name"]} if job.get("_source") else None)
    if not video:
        raise HTTPException(status_code=404, detail="源视频已删除")
    return FileResponse(video["path"], media_type="video/mp4", filename=video["name"])


# ---------------------------------------------------------------- 自检

def _selfcheck() -> None:
    """最小自检：尺寸换算与分段规划（改坏这两处会立刻发现）。"""
    vfr_fps = _effective_fps("60/1", "43260/1801", 721, 30.016667)
    assert abs(vfr_fps - (721 / 30.016667)) < 0.001, vfr_fps
    assert _rate_float("30000/1001") > 29.97, "ffprobe 帧率解析失败"
    assert _effective_fps("60/1", "43260/1801", 0, 30.0) > 24.0
    assert _effective_fps("30000/1001", "30000/1001", 1800, 60.0) == 30.0
    shape = _shape(864, 480, 2)
    assert shape["vosr2_out_w"] == 864 and shape["final_w"] == 1728, shape
    shape4 = _shape(864, 480, 4)
    assert shape4["vosr2_out_w"] == 1728 and shape4["final_w"] == 3456, shape4
    plan = _plan_segments(1000, 400)
    assert plan[0][0] == 0, plan
    assert plan[-1][0] + plan[-1][1] == 1000, plan
    assert all(count <= 400 for _, count in plan), plan          # 不超用户设的上限
    assert max(c for _, c in plan) - min(c for _, c in plan) <= OVERLAP_FRAMES + 1, plan  # 各段接近（均分）
    assert _plan_segments(300, 0) == [(0, 300)]
    # 保留区间必须严丝合缝地铺满 [0, frames)：既不重叠也不空档，
    # 否则接缝处会往回跳一帧、音画还会整体错位（用户踩过这个坑）
    def _covered(p: list[tuple[int, int]], k: list[int]) -> list[tuple[int, int]]:
        return [(start + count - keep, start + count) for (start, count), keep in zip(p, k)]
    for _plan, _total in ((plan, 1000), (_plan_segments(838, 312), 838), (_plan_segments(144, 48), 144)):
        _kept = _keep_frames(_plan)
        assert sum(_kept) == _total, (_plan, _kept)
        _pieces = _covered(_plan, _kept)
        assert _pieces[0][0] == 0 and _pieces[-1][1] == _total, _pieces
        for _left, _right in zip(_pieces, _pieces[1:]):
            assert _left[1] == _right[0], (_pieces, _left, _right)
    # 段长只比重叠大一点时，重叠不能被下限夹没（曾经让 6s 的片子出成 5s）
    small = _plan_segments(144, 48)
    assert all(count <= 48 for _, count in small), small          # 均分后每段都不超上限
    assert max(c for _, c in small) - min(c for _, c in small) <= OVERLAP_FRAMES + 1, small
    kept = _keep_frames(small)
    assert sum(kept) == 144, kept
    assert kept[0] == small[0][1], kept              # 第一段不裁头
    assert kept[-1] == small[-1][1] - OVERLAP_FRAMES, kept   # 最后一段要裁掉与上一段重叠的头
    assert sum(_keep_frames(_plan_segments(1000, 400))) == 1000
    # 用户问过的例子：36 秒（864 帧）上限 35 秒（840 帧）→ 均分成 18 + 18，而不是 35 + 1
    even = _plan_segments(864, 840)
    assert len(even) == 2, even
    assert abs(even[0][1] - even[1][1]) <= OVERLAP_FRAMES + 1, even
    assert sum(_keep_frames(even)) == 864, even
    per_frame_a = shape["vosr2_out_px"] * 12 + shape["vosr2_in_px"] * 6
    per_frame_b = shape4["vosr2_out_px"] * 12 + shape4["vosr2_in_px"] * 6
    assert per_frame_b > per_frame_a, (per_frame_a, per_frame_b)


if __name__ == "__main__":
    _selfcheck()
    print("upscale_rebuild selfcheck ok")
