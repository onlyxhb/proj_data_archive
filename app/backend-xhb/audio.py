from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Iterable

from .config import settings_store
from .text import screen_text_fallback
from .h3_timing import (
    H3_CHAIN_CONTEXT_SECONDS,
    h3_chain_generation_seconds,
    h3_chain_timing_candidates,
    h3_chain_visible_duration,
)


# Windows 上起子进程（ffmpeg / ffprobe）不隐藏窗口就会闪黑框 —— 统一带上这个标志。
# 只有"后台进程自己没有控制台"时才会真的弹窗（例如用无窗口方式拉起 launch.py），
# 但带上它就与启动方式无关了：跟 subtitle_service / relay_color 是同一套处理。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(command: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    # ffmpeg 会把文件元数据（例如 Suno 歌曲内嵌的歌词）原样打到 stderr，其字节可能不是本机
    # 默认编码（中文 Windows 是 GBK）。用 text=True 硬解会让读取线程抛 UnicodeDecodeError，
    # 拿回来的 stderr 直接变成 None，后面的正则/切片就会 TypeError 打断拆镜。
    # 固定按 UTF-8 解、不可解码的字节用占位符替换，保证 stderr 永远是字符串。
    return subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False, creationflags=_NO_WINDOW,
    )


def audio_duration(path: Path) -> float:
    settings = settings_store.load()
    result = _run([
        str(settings["ffprobe_path"]), "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    ], timeout=30)
    if result.returncode == 0:
        try:
            return round(float(json.loads(result.stdout)["format"]["duration"]), 3)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as handle:
            return round(handle.getnframes() / float(handle.getframerate()), 3)
    raise RuntimeError(f"无法读取音频时长：{(result.stderr or '')[-240:]}")


def detect_silence_midpoints(path: Path, duration: float) -> list[float]:
    """Return useful pause midpoints using ffmpeg silencedetect."""
    return detect_silences(path, duration)[0]


def detect_silences(path: Path, duration: float) -> tuple[list[float], list[tuple[float, float]]]:
    """Return (pause midpoints, silence spans) using one ffmpeg silencedetect pass.

    Spans are needed so the narration text can be projected over the actual
    ``speaking`` time (skipping silences) instead of the full wall-clock
    duration — otherwise text "runs ahead" of the audio right after every pause.
    """
    settings = settings_store.load()
    result = _run([
        str(settings["ffmpeg_path"]), "-hide_banner", "-i", str(path),
        "-af", "silencedetect=noise=-36dB:d=0.22", "-f", "null", "-",
    ], timeout=max(60, math.ceil(duration * 2)))
    stderr = result.stderr or ""
    starts = [float(value) for value in re.findall(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(value) for value in re.findall(r"silence_end:\s*([0-9.]+)", stderr)]
    points: list[float] = []
    spans: list[tuple[float, float]] = []
    for index, start in enumerate(starts):
        end = ends[index] if index < len(ends) else duration
        middle = (start + end) / 2
        if 0.5 < middle < duration - 0.5:
            points.append(round(middle, 3))
        if end - start >= 0.15 and start < duration:
            spans.append((round(max(0.0, start), 3), round(min(duration, end), 3)))
    return points, spans


def detect_instrumental_spans(
    path: Path, duration: float, window: float = 1.0, threshold: float = 0.35,
) -> list[tuple[float, float]]:
    """Rough librosa heuristic: mark windows that are clearly instrumental.

    用 300–4000Hz 人声段的谱平坦度做代理——偏噪音/打击乐/氛围的段(平坦度高)更可能是纯伴奏；
    有调性的吉他/钢琴前奏(平坦度低)不会误标，留给用户手动开关。librosa 不可用时返回空(默认当有人声)。
    """
    try:
        import librosa
        import numpy as np
    except Exception:
        return []
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True, duration=duration)
        if y.size == 0:
            return []
        hop = int(sr * 0.5)  # 0.5s hops
        S = librosa.stft(y, n_fft=1024, hop_length=hop)
        flat = librosa.feature.spectral_flatness(S=np.abs(S))
        flat = np.asarray(flat).reshape(-1)
        times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    except Exception:
        return []
    spans: list[tuple[float, float]] = []
    start = 0.0
    while start < duration:
        end = min(start + window, duration)
        mask = (times >= start) & (times < end)
        if mask.any():
            f = float(flat[mask].mean())
            if f > threshold:
                spans.append((float(start), float(end)))
        start = end
    return spans


def split_sentences(script: str) -> list[str]:
    compact = re.sub(r"\s+", " ", script or "").strip()
    if not compact:
        return []
    parts = [part.strip() for part in re.split(r"(?<=[。！？!?；;])\s*|\n+", compact) if part.strip()]
    return parts or [compact]


def _weighted_targets(sentences: list[str], duration: float) -> list[float]:
    weights = [max(1, len(re.sub(r"\s", "", sentence))) for sentence in sentences]
    total = float(sum(weights))
    cursor = 0.0
    targets: list[float] = []
    for weight in weights[:-1]:
        cursor += duration * weight / total
        targets.append(cursor)
    return targets


def _split_atoms(text: str) -> list[str]:
    """Split narration into unbreakable word units that carry their own punctuation.

    Each atom is one clause ending at a punctuation mark (kept in the atom) or a
    trailing unpunctuated phrase. Assigning whole atoms to segments means a relay
    boundary can never cut inside a word, so phrases like "刚打开瓶盖" stay intact.
    """
    if not text:
        return []
    atoms: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in "。！？!?；;，,、：:":
            atoms.append("".join(buf))
            buf = []
    if buf:
        atoms.append("".join(buf))
    return atoms


# 单镜时长：比 MIN 还短就并进邻居（避免出现 2.7s 这种碎片镜头）；
# 只在"均衡模式"（互动数字人）里启用，超过 SPLIT_ABOVE 的按最接近均分的停顿劈开。
MIN_SHOT_SECONDS = 4.5
SPLIT_ABOVE_SECONDS = 10.0
H3_MAX_SEGMENT_SECONDS = 15.0


def _merge_short_segments(boundaries: list[float],
                          min_seconds: float = MIN_SHOT_SECONDS) -> list[float]:
    """把过短的镜头并进邻居（合并后不能超过 H3 的 15 秒上限）。"""
    points = list(boundaries)
    while len(points) > 2:
        shortest, index = min((points[i + 1] - points[i], i) for i in range(len(points) - 1))
        if shortest >= min_seconds:
            break
        merged: list[tuple[float, int]] = []
        if index > 0 and points[index] - points[index - 1] <= H3_MAX_SEGMENT_SECONDS:
            merged.append((points[index] - points[index - 1], index))          # 并进左边
        if index + 2 < len(points) and points[index + 2] - points[index + 1] <= H3_MAX_SEGMENT_SECONDS:
            merged.append((points[index + 2] - points[index + 1], index + 1))  # 并进右边
        if not merged:
            break
        points.pop(min(merged)[1])          # 并进"更短的一侧"，两边更均衡
    return points


def _split_long_segments(boundaries: list[float], pauses: list[float], duration: float,
                         split_above: float = SPLIT_ABOVE_SECONDS,
                         min_seconds: float = MIN_SHOT_SECONDS) -> list[float]:
    """把超过 split_above 的镜头按"最接近均分"的停顿劈开（没有合适停顿才退化成均分）。"""
    points = [boundaries[0]]
    for end in boundaries[1:]:
        start = points[-1]
        span = end - start
        if span > split_above:
            pieces = int(math.ceil(span / split_above))
            for piece in range(1, pieces):
                ideal = start + span * piece / pieces
                candidates = [pause for pause in pauses
                              if start + min_seconds <= pause <= end - min_seconds]
                best = min(candidates, key=lambda value: abs(value - ideal)) if candidates else ideal
                best = max(start + min_seconds, min(best, end - min_seconds))
                if best - points[-1] >= min_seconds:
                    points.append(round(best, 3))
        points.append(end)
    return points


def _choose_boundaries(targets: Iterable[float], pauses: list[float], duration: float,
                       balance: bool = False) -> list[float]:
    boundaries = [0.0]
    for target in targets:
        candidates = [pause for pause in pauses if boundaries[-1] + 2.2 <= pause <= min(duration - 2.2, target + 2.5)]
        preferred = min(candidates, key=lambda value: abs(value - target)) if candidates else target
        preferred = max(boundaries[-1] + 2.2, min(preferred, duration - 2.2))
        if preferred - boundaries[-1] > 15:
            while preferred - boundaries[-1] > 15:
                boundaries.append(round(boundaries[-1] + 12.0, 3))
        if preferred - boundaries[-1] >= 2.2:
            boundaries.append(round(preferred, 3))
    boundaries.append(round(duration, 3))
    # Split any segment above H3's 15-second limit.
    normalized = [boundaries[0]]
    for end in boundaries[1:]:
        while end - normalized[-1] > 15:
            normalized.append(round(normalized[-1] + 12.0, 3))
        normalized.append(end)
    if balance:
        normalized = _merge_short_segments(normalized)
        normalized = _split_long_segments(normalized, pauses, duration)
        capped = [normalized[0]]
        for end in normalized[1:]:
            while end - capped[-1] > H3_MAX_SEGMENT_SECONDS:
                capped.append(round(capped[-1] + 12.0, 3))
            capped.append(end)
        normalized = capped
    # Merge a tiny final segment into its predecessor.
    if len(normalized) > 2 and normalized[-1] - normalized[-2] < 3:
        normalized.pop(-2)
    return normalized


def plan_local(
    script: str,
    duration: float,
    pauses: list[float] | None = None,
    target_seconds: float | None = None,
    silences: list[tuple[float, float]] | None = None,
    balance: bool = False,
) -> list[dict]:
    sentences = split_sentences(script)
    if not sentences:
        sentences = ["人物面对镜头自然口播"]
    if target_seconds and target_seconds > 0:
        # 按目标时长等分：先算目标镜头数，再把整段均分，保证每镜都在 target_seconds 附近，
        # 避免"非整倍数时长"最后留下一个过短的尾巴（如 45s 剩 3s）。
        count = max(1, round(duration / target_seconds))
        boundaries = [round(duration * index / count, 3) for index in range(count + 1)]
    else:
        targets = _weighted_targets(sentences, duration)
        boundaries = _choose_boundaries(targets, pauses or [], duration, balance=balance)
    shot_count = len(boundaries) - 1
    # Distribute the narration by TIME, not by sentence count, so each shot's
    # displayed text matches the audio it actually plays. Whole word/clause atoms
    # are assigned to the shot whose time window contains the atom's START, so a
    # boundary can never cut mid-word (avoids "刚打 / 开瓶盖" broken narration)
    # and a clause that begins in a shot stays with that shot.
    atoms: list[str] = []
    for sentence in sentences:
        atoms.extend(_split_atoms(sentence))
    atom_weights = [max(1, len(re.sub(r"\s", "", atom))) for atom in atoms]
    atom_total = float(sum(atom_weights))
    # 把旁白文字投影到“说话时间”而非整段时长：文字只在有语音的区间里前进，
    # 停顿处文字不前进，避免字幕/分镜内容跑到音频前面（例如还没说到“每天刷两次”就出现该图标）。
    silence_spans: list[tuple[float, float]] = []
    if silences:
        for raw_start, raw_end in sorted(silences):
            s = max(0.0, min(float(raw_start), duration))
            e = max(s, min(float(raw_end), duration))
            if e - s >= 0.15 and (not silence_spans or s >= silence_spans[-1][1] - 1e-6):
                silence_spans.append((s, e))
    speaking_total = max(1e-6, duration - sum(e - s for s, e in silence_spans))

    # 画面文字跟着旁白语种走：中文文案这句和以前逐字一样，其它语言写明该语言。
    screen_text_line = screen_text_fallback(script)

    def speak_to_real(t: float) -> float:
        consumed = 0.0
        cursor = 0.0
        for s, e in silence_spans:
            gap = s - cursor
            if t <= consumed + gap:
                return cursor + (t - consumed)
            consumed += gap
            cursor = e
        return min(duration, cursor + (t - consumed))

    atom_cursor = 0.0
    atom_starts: list[float] = []
    atom_ends: list[float] = []
    for weight in atom_weights:
        atom_starts.append(speak_to_real(atom_cursor))
        atom_cursor += speaking_total * weight / atom_total
        atom_ends.append(speak_to_real(atom_cursor))
    buckets = [""] * shot_count
    for index in range(shot_count):
        start, end = boundaries[index], boundaries[index + 1]
        # 归属看"这句什么时候说完"而不是"什么时候开头"：字数投影会有 1~2 秒漂移，
        # 只看开头的话，跨过切点的那半句会被算进上一镜，画面上就成了"文案比语音早一句"。
        is_last = index == shot_count - 1
        parts = [
            atom
            for atom, end_t in zip(atoms, atom_ends)
            if end_t > start - 1e-6 and (end_t <= end + 1e-6 if is_last else end_t < end - 1e-3)
        ]
        buckets[index] = "".join(parts).strip()
    for index, bucket in enumerate(buckets):
        if not bucket:
            buckets[index] = sentences[min(index, len(sentences) - 1)]
    shots: list[dict] = []
    for index in range(shot_count):
        start, end = boundaries[index], boundaries[index + 1]
        text = buckets[index]
        shots.append({
            "index": index + 1,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "title": re.sub(r"[。！？!?；;]", "", text)[:18] or f"镜头 {index + 1}",
            "narration": text,
            "static_prompt": (
                f"人物构图：人物处于中景至接近四分之三身，动作自然，视线与当前讲解内容一致。\n"
                f"唯一主视觉：围绕“{text}”建立一个明确的核心视觉主体。\n"
                "副层级：仅保留一至三组明显更小的辅助信息，围绕主视觉组织。\n"
                f"{screen_text_line}"
            ),
            # Video motion belongs to the production stage, after the static
            # storyboard has been reviewed and approved.
            "video_prompt": "",
            "optimized_prompt": "",
            "image": None,
            "video": None,
            "status": "pending",
            "error": "",
            "attempts": 0,
        })
    return shots


def plan_ecommerce(
    script: str,
    duration: float,
    pauses: list[float] | None = None,
    *,
    short_segments: bool = False,
) -> list[dict]:
    """Plan an integer-H3 relay whose visible boundaries match saved latents.

    The bundled graph quantizes H3 output to a 17-frame grid. Continuations also
    discard a 22-frame hidden Motion-Context head. Every non-final segment is
    assigned one of the graph's exact native visible durations. Only the final
    segment may be shorter because no later latent continues from its tail.

    ``short_segments=True`` (product-only route) prefers shorter, more frequent
    cuts so the ad keeps a lively rhythm; ``False`` (presenter route) prefers
    long ~10-13 s segments to reduce the number of visible relay seams.
    """
    sentences = split_sentences(script)
    if not sentences:
        sentences = ["主播面向镜头自然讲解产品"]
    duration = max(0.001, round(float(duration), 3))
    # Only consider real pause midpoints that are at least PAD_EDGE seconds away
    # from the start and end of the track, so a segment never begins or ends on
    # a too-short gap. Tightening this from 3.5 to 2.2 makes the splitter snap to
    # the nearest sentence pause instead of cutting mid-word, which is what keeps
    # the relay lip-sync from drifting in the middle of a segment.
    PAD_EDGE = 2.2
    pauses = sorted(
        float(value) for value in (pauses or [])
        if PAD_EDGE < float(value) < duration - PAD_EDGE
    )

    timings: list[dict] = []
    cursor = 0.0
    if short_segments:
        # 产品路线：按总时长直接决定镜头数，尽量把镜头1/2/3/4的文案完整展现出来。
        # 4-7s → 1段；8-11s → 2段；12-15s → 3段；>=16s → 保底 4 段。
        # 时间更长时按 ~11s/段增长，保证每段落在 4-15s 的 H3 范围；多出的镜头由 2/3/4 循环接续。
        if duration < 8.0:
            target_segments = 1
        elif duration < 12.0:
            target_segments = 2
        elif duration < 16.0:
            target_segments = 3
        else:
            # 16 秒以上：保底 4 段（每个产品镜头都能完整展现）；更长则增长段数以覆盖时长。
            target_segments = max(4, math.ceil(duration / 11.0))
        while True:
            remaining_now = duration - cursor
            # 切够 target_segments-1 段即可（最后一段交给收尾逻辑自动补足），
            # 这样 8/12/16 秒等"每段恰好 4 秒"的边界也能稳定切成目标段数。
            if len(timings) >= target_segments - 1:
                break
            if remaining_now < 4.0:
                break
            is_first = not timings
            candidates: list[tuple[float, float, int, float, float]] = []
            for h3_seconds in range(4, 16):
                visible = h3_chain_visible_duration(h3_seconds, is_first=is_first)
                if not (4.0 <= visible <= 11.0):
                    continue
                end = round(cursor + visible, 3)
                remainder = duration - end
                # 给最后一段留出至少 4 秒；用 3.9 容差兼容 4 秒边界的取整误差。
                if remainder < 3.9:
                    continue
                # 尽量让每段接近"总时长/目标段数"，使各段均匀，节奏自然。
                target = duration / target_segments
                nearest_pause = min((abs(value - end) for value in pauses), default=99.0)
                candidates.append((nearest_pause, abs(visible - target), h3_seconds, visible, end))
            if not candidates:
                break
            _, _, h3_seconds, visible, end = min(candidates, key=lambda item: (item[0], item[1]))
            timings.append({
                "start": round(cursor, 3),
                "end": end,
                "duration": round(end - cursor, 3),
                "h3_duration": int(h3_seconds),
                "h3_native_duration": round(visible, 6),
                "h3_context_overlap": 0.0 if is_first else round(H3_CHAIN_CONTEXT_SECONDS, 6),
                "h3_tail_trim": False,
            })
            cursor = end
    else:
        # 主播路线：每段尽量 10-13 秒，减少无缝接龙处的切镜/闪烁。
        while True:
            is_first = not timings
            remaining = duration - cursor
            if remaining <= 10.0 + 1e-9:
                break
            candidates: list[tuple[float, float, int, float, float]] = []
            for h3_seconds in range(4, 16):
                visible = h3_chain_visible_duration(h3_seconds, is_first=is_first)
                if not (10.0 <= visible <= 13.0):
                    continue
                end = round(cursor + visible, 3)
                remainder = duration - end
                if remainder < 4.0:
                    continue
                nearest_pause = min((abs(value - end) for value in pauses), default=99.0)
                candidates.append((nearest_pause, -visible, h3_seconds, visible, end))
            if not candidates:
                break
            _, _, h3_seconds, visible, end = min(candidates, key=lambda item: (item[0], item[1]))
            timings.append({
                "start": round(cursor, 3),
                "end": end,
                "duration": round(end - cursor, 3),
                "h3_duration": int(h3_seconds),
                "h3_native_duration": round(visible, 6),
                "h3_context_overlap": 0.0 if is_first else round(H3_CHAIN_CONTEXT_SECONDS, 6),
                "h3_tail_trim": False,
            })
            cursor = end

    is_first = not timings
    remaining = round(duration - cursor, 3)
    h3_seconds = h3_chain_generation_seconds(remaining, is_first=is_first)
    native = h3_chain_visible_duration(h3_seconds, is_first=is_first)
    timings.append({
        "start": round(cursor, 3),
        "end": duration,
        "duration": remaining,
        "h3_duration": int(h3_seconds),
        "h3_native_duration": round(native, 6),
        "h3_context_overlap": 0.0 if is_first else round(H3_CHAIN_CONTEXT_SECONDS, 6),
        "h3_tail_trim": native > remaining + 0.001,
    })

    bucket_count = len(timings)
    buckets = [""] * bucket_count
    # Build an atomic timeline (whole clauses, never split mid-word), give each atom
    # a start time, then let each relay segment own every atom whose START falls
    # inside its [start, end] window. Using the start (not the midpoint) keeps the
    # segment's text aligned with the speech that actually begins inside it, so a
    # clause whose opening words are spoken in this segment stays with this segment
    # instead of drifting to the next one.
    atoms: list[str] = []
    for sentence in sentences:
        atoms.extend(_split_atoms(sentence))
    atom_weights = [max(1, len(re.sub(r"\s", "", atom))) for atom in atoms]
    atom_total = float(sum(atom_weights))
    atom_cursor = 0.0
    atom_starts: list[float] = []
    for weight in atom_weights:
        atom_starts.append(atom_cursor)
        atom_end = atom_cursor + duration * weight / atom_total
        atom_cursor = atom_end
    for index, timing in enumerate(timings):
        seg_start = float(timing["start"])
        seg_end = float(timing["end"])
        parts = [
            atom
            for atom, start_t in zip(atoms, atom_starts)
            if seg_start - 1e-6 <= start_t < seg_end + 1e-6
        ]
        buckets[index] = "".join(parts).strip()
    for index, bucket in enumerate(buckets):
        if not bucket:
            buckets[index] = sentences[min(index, len(sentences) - 1)]

    shots: list[dict] = []
    for index, timing in enumerate(timings):
        text = buckets[index]
        shots.append({**timing,
            "index": index + 1,
            "narration": text,
            "video_prompt": "",
        })
    return shots


def cut_audio(source: Path, start: float, duration: float, destination: Path) -> Path:
    settings = settings_store.load()
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run([
        str(settings["ffmpeg_path"]), "-y", "-i", str(source),
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-acodec", "pcm_s16le", str(destination),
    ], timeout=180)
    if result.returncode != 0 or not destination.exists():
        raise RuntimeError(f"音频切片失败：{(result.stderr or '')[-300:]}")
    return destination


def pad_audio(source: Path, duration: float, destination: Path) -> Path:
    """Pad a short narration segment with silence for H3's 4-second minimum."""
    settings = settings_store.load()
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run([
        str(settings["ffmpeg_path"]), "-y", "-i", str(source),
        "-af", "apad", "-t", f"{duration:.3f}",
        "-acodec", "pcm_s16le", str(destination),
    ], timeout=180)
    if result.returncode != 0 or not destination.exists():
        raise RuntimeError(f"H3 音频补静音失败：{(result.stderr or '')[-300:]}")
    return destination
