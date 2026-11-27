from __future__ import annotations

import math


H3_FPS = 24
H3_FRAME_STRIDE = 17
H3_FRAME_OFFSET = 5
H3_CHAIN_CONTEXT_FRAMES = 22
H3_CHAIN_CONTEXT_SECONDS = H3_CHAIN_CONTEXT_FRAMES / H3_FPS


def h3_frame_ceiling(frames: int | float) -> int:
    """Smallest H3-valid frame count (5 + 17N) covering the requested frames."""
    requested = max(H3_FRAME_OFFSET, math.ceil(float(frames)))
    return requested + (H3_FRAME_OFFSET - requested % H3_FRAME_STRIDE) % H3_FRAME_STRIDE


def h3_quantized_frames(generation_seconds: int | float) -> int:
    """Return the frame count produced by the bundled H3 length expression."""
    seconds = max(4, min(15, int(round(float(generation_seconds)))))
    requested = max(H3_FRAME_OFFSET, round(seconds * H3_FPS))
    padding = (H3_FRAME_OFFSET - (requested % H3_FRAME_STRIDE)) % H3_FRAME_STRIDE
    return requested + padding


def h3_chain_visible_frames(generation_seconds: int | float, *, is_first: bool) -> int:
    frames = h3_quantized_frames(generation_seconds)
    return frames if is_first else frames - H3_CHAIN_CONTEXT_FRAMES


def h3_chain_visible_duration(generation_seconds: int | float, *, is_first: bool) -> float:
    return h3_chain_visible_frames(generation_seconds, is_first=is_first) / H3_FPS


def h3_chain_sampler_duration(generation_seconds: int | float) -> float:
    """Duration of the full sampled latent, including a continuation's hidden head."""
    return h3_quantized_frames(generation_seconds) / H3_FPS


def h3_chain_generation_seconds(target_visible_duration: float, *, is_first: bool) -> int:
    """Smallest integer H3 setting whose delivered frames cover the target."""
    target = max(0.0, float(target_visible_duration))
    for seconds in range(4, 16):
        if h3_chain_visible_duration(seconds, is_first=is_first) + 1e-9 >= target:
            return seconds
    return 15


def h3_chain_timing_candidates(*, is_first: bool) -> list[tuple[int, float]]:
    """Integer H3 settings that yield a practical 4-10 second visible segment."""
    result: list[tuple[int, float]] = []
    for seconds in range(4, 16):
        visible = h3_chain_visible_duration(seconds, is_first=is_first)
        if 4.0 <= visible <= 10.0:
            result.append((seconds, visible))
    return result
