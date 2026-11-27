"""参考图尺寸保护（常驻，无开关）。

规则：只缩不放。长边 > 2048 或总像素 > 2.4MP 的图，等比缩到不超过
（长边 <= 2048、总像素 <= 2.4MP）；没超的原样直通，不放大、不裁切。

为什么要做：H3 的参考图会作为 token 参与每一步采样，超大图（4K 手机图、
设定图）会明显拖慢生成；而生成分辨率本来只有 0.4-0.6MP，喂进去的原图
尺寸远超实际需要。对出图本身没有任何影响——只作用于"当参考图进 H3 之前"。

阈值口径与社区通行做法一致（长边 2048 约等于 2.4MP），并且对 1:1 方图
额外用总像素兜住，避免"长边 2048 的方图其实是 4.2MP"这种情况。
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image


MAX_EDGE = 2048
MAX_PIXELS = int(2.4 * 1_000_000)
ALIGN = 32


def needs_shrink(width: int, height: int, *, max_edge: int = MAX_EDGE,
                 max_pixels: int = MAX_PIXELS) -> bool:
    return max(width, height) > max_edge or width * height > max_pixels


def target_size(width: int, height: int, *, max_edge: int = MAX_EDGE,
                max_pixels: int = MAX_PIXELS, align: int = ALIGN) -> tuple[int, int]:
    """等比缩到限额内，并把两边对齐到 align 的整数倍（只缩不放）。"""
    scale = 1.0
    if max(width, height) > max_edge:
        scale = min(scale, max_edge / max(width, height))
    if width * height * scale * scale > max_pixels:
        scale = min(scale, (max_pixels / (width * height)) ** 0.5)
    if scale >= 1.0:
        return width, height
    new_w = max(align, int(width * scale) // align * align)
    new_h = max(align, int(height * scale) // align * align)
    return min(new_w, width), min(new_h, height)


def prepare_reference_image(source: Path, dest: Path) -> dict:
    """按上限预处理一张参考图并写入 dest（PNG/RGB）。

    返回 {'original': (w, h), 'final': (w, h), 'compressed': bool, 'scale': float}，
    供界面显示"原图 X -> 已压到 Y"。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = image.convert("RGB")
        original = image.size
        if not needs_shrink(*original):
            image.save(dest)
            return {"original": original, "final": original, "compressed": False, "scale": 1.0}
        size = target_size(*original)
        image.resize(size, Image.LANCZOS).save(dest)
    return {
        "original": original,
        "final": size,
        "compressed": True,
        "scale": round(size[0] / original[0], 4),
    }


def passthrough(source: Path, dest: Path) -> dict:
    """不做任何缩放（保留入口，便于以后需要时切换）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    with Image.open(dest) as image:
        size = image.size
    return {"original": size, "final": size, "compressed": False, "scale": 1.0}


def _selfcheck() -> None:
    assert needs_shrink(4096, 4096) and needs_shrink(4096, 2304)
    assert not needs_shrink(2048, 1152)
    assert not needs_shrink(1024, 1024)
    assert target_size(1024, 1024) == (1024, 1024)
    big = target_size(4096, 4096)
    assert max(big) <= MAX_EDGE and big[0] * big[1] <= MAX_PIXELS + MAX_EDGE * ALIGN, big
    square = target_size(2048, 2048)
    assert square[0] * square[1] <= MAX_PIXELS + MAX_EDGE * ALIGN, square
    for width, height in ((4000, 3000), (1200, 5000), (777, 1234), (3000, 2999)):
        tw, th = target_size(width, height)
        assert tw <= width and th <= height, (width, height, tw, th)
    print("ref_images selfcheck ok")


if __name__ == "__main__":
    _selfcheck()
