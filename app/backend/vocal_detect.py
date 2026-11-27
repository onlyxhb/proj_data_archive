r"""音乐 MV 的"哪里真的有人声"检测（Demucs 人声分离）。

之前用的是谱平坦度启发式（audio.detect_instrumental_spans），在真实歌曲上
几乎测不出东西 —— 实测 4 首歌全部返回空区间，于是前奏镜头被当成跟唱镜头，
H3 拿到音频后从第 0 帧就开始对口型，用户看到的就是"前奏开头张嘴一秒"。

现在改成先把人声轨分离出来，再看人声轨的能量包络：

* ``onset``       第一个"稳定出现人声"的时间点，用来把前奏切成独立镜头；
* ``vocal_spans`` 人声活跃区间；镜头几乎不落在这些区间里就标成闭口（silent_visual）。

模型用包内自带的 ``comfyui/ComfyUI/models/audio_separation/hdemucs_high_trained.pt``
（和 ComfyUI 的音频分离节点同一份权重）。实测 RTX 5080 上 37 秒歌曲约 2-3 秒；
CUDA 不可用或显存不足时自动退回 CPU。结果按音频的 (大小, 修改时间) 缓存进项目
目录，重拆镜头不会重复计算。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


CACHE_FILENAME = "vocal_analysis.json"

# 相对 98 分位数的能量阈值：进入用 ENTER、退出用 EXIT（滞回，避免人声尾音抖动）
ENTER = 0.15
EXIT = 0.08
MIN_SEGMENT = 0.25      # 短于这个长度的人声段当噪声丢掉
MERGE_GAP = 0.35        # 间隔小于这个的两段人声合并成一段
PAD = 0.15              # 人声段两端各外扩一点，宁可多给音频也别切掉起音

# 单镜判定：人声时长低于 max(0.4 秒, 本镜时长 * 该比例) 就把这一镜当纯音乐。
# 阈值刻意压得很低，只有"整段几乎没人声"的间奏/尾奏才会命中，
# 有唱的镜头哪怕人声稀疏也仍然交给 H3 对口型。
VOCAL_SHOT_RATIO = 0.15

# 分离用的分块长度/重叠，与 ComfyUI 的 audio-separation 节点保持一致
CHUNK_SECONDS = 10.0
CHUNK_OVERLAP = 0.1

_MODEL: Any = None


def model_file() -> Path:
    """包内自带的 Hybrid Demucs 权重。"""
    return (
        Path(__file__).resolve().parents[1]
        / "comfyui" / "ComfyUI" / "models" / "audio_separation" / "hdemucs_high_trained.pt"
    )


def _load_model() -> Any:
    """加载 Hybrid Demucs（包内权重优先，缺失时才回退 torchaudio 官方下载）。"""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

    bundle = HDEMUCS_HIGH_MUSDB_PLUS
    path = model_file()
    if path.is_file():
        # SourceSeparationBundle 没有自定义路径入口；包内这份权重就是官方的等价副本。
        model = bundle._model_factory_func()
        model.load_state_dict(torch.load(str(path), map_location="cpu"))
    else:
        model = bundle.get_model()
    model.eval()
    _MODEL = model
    return model


def _apply_model(model: Any, mix: Any, sample_rate: int, device: Any) -> Any:
    """分块跑模型并做淡入淡出拼接（同 ComfyUI audio-separation 节点的实现）。"""
    import torch
    from torchaudio.transforms import Fade

    batch, channels, length = mix.shape
    chunk_len = int(sample_rate * CHUNK_SECONDS * (1 + CHUNK_OVERLAP))
    overlap_frames = CHUNK_OVERLAP * sample_rate
    start, end = 0, chunk_len
    fade = Fade(fade_in_len=0, fade_out_len=int(overlap_frames), fade_shape="linear")
    final = torch.zeros(batch, len(model.sources), channels, length, device=device)
    while start < length - overlap_frames:
        with torch.no_grad():
            out = fade(model.forward(mix[:, :, start:end]))
        final[:, :, :, start:end] += out
        if start == 0:
            fade.fade_in_len = int(overlap_frames)
            start += int(chunk_len - overlap_frames)
        else:
            start += chunk_len
        end += chunk_len
        if end >= length:
            fade.fade_out_len = 0
    return final


def _vocals_on_device(path: Path, device_name: str) -> tuple[Any, int]:
    """在指定设备上跑一遍分离，返回 (人声波形 numpy, 采样率)。"""
    import librosa
    import numpy as np
    import torch
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

    bundle = HDEMUCS_HIGH_MUSDB_PLUS
    device = torch.device(device_name)
    model = _load_model().to(device)
    samples, _ = librosa.load(str(path), sr=bundle.sample_rate, mono=False)
    waveform = torch.from_numpy(np.atleast_2d(samples)).float()
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    reference = waveform.mean(0)
    waveform = (waveform - reference.mean()) / (reference.std() + 1e-8)
    with torch.no_grad():
        sources = _apply_model(model, waveform[None].to(device), bundle.sample_rate, device)
    sources = sources * reference.std() + reference.mean()
    vocals = sources[0, model.sources.index("vocals")].cpu().numpy()
    if device_name != "cpu":
        model.cpu()
        torch.cuda.empty_cache()
    return vocals, bundle.sample_rate


def _envelope(vocals: Any, sample_rate: int) -> tuple[Any, float]:
    """人声轨的相对能量包络（0-1）与帧长（秒）。"""
    import numpy as np

    mono = vocals.mean(0) if getattr(vocals, "ndim", 1) > 1 else vocals
    step = max(1, int(sample_rate * 0.05))
    frames = int(math.floor(len(mono) / step))
    if frames <= 0:
        return np.zeros(1), 0.05
    energy = np.sqrt((mono[: frames * step].reshape(frames, step) ** 2).mean(axis=1))
    window = max(1, int(round(0.25 / 0.05)))
    smooth = np.convolve(energy, np.ones(window) / window, mode="same")
    peak = float(np.percentile(smooth, 98))
    if peak <= 1e-9:
        peak = float(smooth.max()) or 1e-9
    return smooth / peak, 0.05


def _segments(rel: Any, step: float, duration: float) -> list[tuple[float, float]]:
    """把能量曲线切成人声段落（滞回 + 合并 + 两端外扩）。"""
    raw: list[tuple[float, float]] = []
    start: float | None = None
    for index, value in enumerate(rel):
        now = index * step
        if start is None:
            if value >= ENTER:
                start = now
        elif value <= EXIT:
            if now - start >= MIN_SEGMENT:
                raw.append((start, now))
            start = None
    if start is not None and duration - start >= MIN_SEGMENT:
        raw.append((start, duration))
    merged: list[tuple[float, float]] = []
    for begin, finish in raw:
        if merged and begin - merged[-1][1] <= MERGE_GAP:
            merged[-1] = (merged[-1][0], finish)
        else:
            merged.append((begin, finish))
    return [
        (max(0.0, round(begin - PAD, 3)), round(min(duration, finish + PAD), 3))
        for begin, finish in merged
    ]


def _complement(spans: list[tuple[float, float]], duration: float) -> list[list[float]]:
    gaps: list[list[float]] = []
    cursor = 0.0
    for begin, finish in spans:
        if begin - cursor > 0.05:
            gaps.append([round(cursor, 3), round(begin, 3)])
        cursor = max(cursor, finish)
    if duration - cursor > 0.05:
        gaps.append([round(cursor, 3), round(duration, 3)])
    return gaps


def _result(spans: list[tuple[float, float]], duration: float, source: str) -> dict[str, Any]:
    onset = spans[0][0] if spans else None
    return {
        "source": source,
        "duration": round(duration, 3),
        "onset": onset,
        "vocal_spans": [[round(begin, 3), round(finish, 3)] for begin, finish in spans],
        "instrumental_spans": _complement(spans, duration),
    }


def _heuristic(path: Path, duration: float, source: str) -> dict[str, Any]:
    """分离不可用时的兜底：沿用旧的平坦度启发式（只当纯音乐区间用）。"""
    try:
        from .audio import detect_instrumental_spans

        instrumental = detect_instrumental_spans(path, duration)
    except Exception:
        instrumental = []
    gaps = _complement(instrumental, duration)
    spans = [(begin, finish) for begin, finish in gaps]
    return _result(spans, duration, source)


def _key(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"size": 0, "mtime": 0.0}
    return {"size": stat.st_size, "mtime": round(stat.st_mtime, 3)}


def _cache_read(path: Path, cache_dir: Path | None, duration: float) -> dict[str, Any] | None:
    if cache_dir is None:
        return None
    cache = Path(cache_dir) / CACHE_FILENAME
    if not cache.is_file():
        return None
    try:
        payload = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("audio") != _key(path):
        return None
    if abs(float(payload.get("duration") or 0.0) - float(duration)) > 0.05:
        return None
    if not payload.get("source", "").startswith(("demucs", "heuristic")):
        return None
    if not payload.get("result"):
        return None
    return payload["result"]


def _cache_write(path: Path, cache_dir: Path | None, duration: float, result: dict[str, Any]) -> None:
    if cache_dir is None:
        return
    try:
        target = Path(cache_dir) / CACHE_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"audio": _key(path), "duration": round(duration, 3), "result": result}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def analyze(path: Path, duration: float, cache_dir: Path | None = None) -> dict[str, Any]:
    """分析一首歌的"哪里有人声"，带磁盘缓存（按音频大小+修改时间失效）。"""
    path = Path(path)
    cached = _cache_read(path, cache_dir, duration)
    if cached is not None:
        return cached
    try:
        import torch  # noqa: F401
    except Exception:
        result = _heuristic(path, duration, "heuristic-no-torch")
        _cache_write(path, cache_dir, duration, result)
        return result
    attempts = ["cuda", "cpu"] if _cuda_ready() else ["cpu"]
    for device_name in attempts:
        try:
            vocals, sample_rate = _vocals_on_device(path, device_name)
            rel, step = _envelope(vocals, sample_rate)
            result = _result(_segments(rel, step, float(duration)), float(duration), f"demucs-{device_name}")
            _cache_write(path, cache_dir, duration, result)
            return result
        except Exception:
            continue
    result = _heuristic(path, duration, "heuristic-demucs-failed")
    _cache_write(path, cache_dir, duration, result)
    return result


def _cuda_ready() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def vocal_seconds(analysis: dict[str, Any], start: float, end: float) -> float:
    """一个镜头区间内的人声时长（秒）。"""
    total = 0.0
    for begin, finish in analysis.get("vocal_spans") or []:
        overlap = min(float(end), float(finish)) - max(float(start), float(begin))
        if overlap > 0:
            total += overlap
    return round(total, 3)


def onset_seconds(analysis: dict[str, Any] | None) -> float | None:
    value = (analysis or {}).get("onset")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return round(number, 3) if number > 0.05 else None


def is_instrumental_shot(analysis: dict[str, Any] | None, start: float, end: float) -> bool:
    """本镜是否几乎没有人声（前奏/间奏/尾奏）。

    人声分离整体失败（一个区间都没测出来）时返回 False，保持改动前的行为：
    宁可让镜头照常跟唱，也不把有唱的镜头误判成闭口。
    """
    if not analysis or not analysis.get("vocal_spans"):
        return False
    length = max(1e-6, float(end) - float(start))
    threshold = max(0.4, VOCAL_SHOT_RATIO * length)
    return vocal_seconds(analysis, start, end) < threshold
