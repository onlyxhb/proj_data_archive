#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rebuild_xhb.py —— 在【目标目录】（解压出来的数智导演根目录）里重建 xhb 前后端沙箱。

由同目录的「重建xhb环境.bat」调用；也可手动执行：
    <目标>\\app\\comfyui\\python_embeded\\python.exe rebuild_xhb.py --target <目标目录>

本脚本所在目录（"工具大本营"）提供种子文件：
    app\frontend-xhb\dist\api-mock.js      全功能 mock + 后端在线自动让位
    app\frontend-xhb\dist\placeholder\*    占位媒体（image.png/video.mp4/audio.wav）

重建步骤（幂等，可反复执行；绝不动 目标\app\backend、目标\app\frontend 原始目录）：
    [1] 目标\app\backend   -> 目标\app\backend-xhb   （排除 __pycache__）
    [2] 目标\app\frontend  -> 目标\app\frontend-xhb  （排除 node_modules/__pycache__，保留 dist）
    [3] 种子覆盖：api-mock.js、placeholder\  -> 目标\app\frontend-xhb\dist\
    [4] 向 目标\app\frontend-xhb\dist\index.html 注入 <script src="/api-mock.js">（幂等）

完成后：双击「一键启动前后端.bat」即可；两个 ComfyUI 自行启动。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

TOOLKIT = Path(__file__).resolve().parent  # 桌面"工具大本营"


def fail(msg: str) -> None:
    print(f"[错误] {msg}")
    raise SystemExit(1)


def refresh_copy(src: Path, dst: Path, ignore: list[str]) -> int:
    """删除重建（容忍 Windows 文件占用：残留目录用 dirs_exist_ok 覆盖）。"""
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore), dirs_exist_ok=True)
    return sum(1 for p in dst.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description="在目标目录重建 xhb 前后端沙箱")
    ap.add_argument("--target", required=True, help="数智导演解压根目录（含 app\\）")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    app = target / "app"
    for req in (app / "backend", app / "frontend"):
        if not req.is_dir():
            fail(f"找不到 {req}；--target 应指向数智导演解压根目录（内含 app\\）。")

    seeds = TOOLKIT / "app" / "frontend-xhb" / "dist"
    for s in (seeds / "api-mock.js", seeds / "placeholder"):
        if not s.exists():
            fail(f"工具目录缺少种子 {s}（本脚本应与 app\\frontend-xhb\\dist\\ 同在大本营目录）。")

    print("=" * 60)
    print(f" 重建 xhb 沙箱 -> {target}")
    print("=" * 60)

    print("[1/4] 后端副本  app\\backend  -> app\\backend-xhb ...")
    n = refresh_copy(app / "backend", app / "backend-xhb", ["__pycache__"])
    print(f"      完成（{n} 个文件）")

    print("[2/4] 前端副本  app\\frontend -> app\\frontend-xhb ...")
    n = refresh_copy(app / "frontend", app / "frontend-xhb", ["node_modules", "__pycache__"])
    print(f"      完成（{n} 个文件，跳过 node_modules）")

    print("[3/4] 种子覆盖 -> 前端-xhb\\dist ...")
    dist = app / "frontend-xhb" / "dist"
    shutil.copyfile(seeds / "api-mock.js", dist / "api-mock.js")
    print("  api-mock.js OK")
    ph_dst = dist / "placeholder"
    if ph_dst.exists():
        shutil.rmtree(ph_dst, ignore_errors=True)
    shutil.copytree(seeds / "placeholder", ph_dst, dirs_exist_ok=True)
    print("  placeholder/ OK（image.png video.mp4 audio.wav）")

    print("[4/4] 注入 index.html ...")
    idx = dist / "index.html"
    html = idx.read_text(encoding="utf-8")
    if "/api-mock.js" in html:
        print("  index.html 已含引用，跳过")
    else:
        anchor = html.find('<script type="module"')
        if anchor == -1:
            anchor = html.find("</head>")
        if anchor == -1:
            fail("index.html 结构异常（找不到 module 脚本或 </head>）")
        insert = ('    <!-- xhb 静态预览：接口 mock / 后端在线自动让位（详见 api-mock.js） -->\n'
                  '    <script src="/api-mock.js"></script>\n')
        idx.write_text(html[:anchor] + insert + html[anchor:], encoding="utf-8")
        print("  index.html 注入 OK")

    print("-" * 60)
    print("重建完成！下一步：")
    print("  1. 双击「一键启动前后端.bat」（改好开头 TARGET 路径）")
    print("  2. 两个 ComfyUI 自行启动（H3 8188 / MOSS 8193）")
    print("  3. 浏览器 http://127.0.0.1:5173/  （后端在线=真实接口+dev授权桩；")
    print("     后端离线=自动全功能 mock；?nomock 强制真实接口）")


if __name__ == "__main__":
    main()
