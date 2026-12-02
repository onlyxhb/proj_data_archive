#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rebuild_xhb.py —— 在【目标目录】（解压出来的数智导演根目录）里重建 xhb 前后端沙箱。

由同目录的「重建xhb环境.bat」调用；也可手动执行：
    <目标>\\app\\comfyui\\python_embeded\\python.exe rebuild_xhb.py --target <目标目录>

本脚本所在目录（"工具大本营"）提供种子文件：
    api-mock.js / placeholder\\*                  前端 mock + 占位媒体
    custom_llm\\*                                  Agnes 自定义文本 LLM 钩子（5 个文件）
    run_backend_xhb.py / serve_frontend.mjs        前后端启动器（拷到目标根目录）
    start-comfyui-h3-8188.bat                      你的 H3 ComfyUI 启动器（拷到目标根，BUNDLE 改自定位）

重建步骤（幂等，可反复执行；绝不动 目标\\app\\backend、目标\\app\\frontend 原始目录）：
    [1] 目标\\app\\backend   -> 目标\\app\\backend-xhb   （排除 __pycache__）
    [2] 目标\\app\\frontend  -> 目标\\app\\frontend-xhb  （排除 node_modules/__pycache__，保留 dist）
    [3] 种子覆盖：api-mock.js、placeholder\\  -> 目标\\app\\frontend-xhb\\dist\\
    [4] 向 目标\\app\\frontend-xhb\\dist\\index.html 注入 <script src="/api-mock.js">（幂等）
    [5] 安装 Agnes 自定义 LLM 钩子（重解压后恢复"文本大模型走自配接口"）：
          目标\\app\\custom_llm.json（配置，含 key）
          目标\\app\\comfyui\\python_embeded\\Lib\\site-packages\\szy_custom_llm.pth + szy_custom_llm_hook.py
          目标\\app\\_custom_llm_setup.py（管理工具 backup/install/verify/restore）+ CUSTOM_LLM_README.md
        以上均不在 189 受检文件清单内，完整性校验照常通过。
    [6] 在【目标根目录】生成启动套件（.bat 为 GBK+CRLF，全部 %~dp0 自定位、无硬编码路径）：
          一键启动前后端.bat（单窗口：后端+前端，日志都在本窗口）
          一键启动前后端-comfyui.bat（单窗口：后端+前端+H3 ComfyUI 8188 隐藏运行，关窗全停）
          run_all.py / run_all_comfy.py / szr_watchdog.py（隐藏看门狗）
          一键启动前端.bat / 停止前后端.bat / 关闭ComfyUI.bat / serve_frontend.mjs / run_backend_xhb.py
          start-comfyui-h3-8188.bat（BUNDLE 改写成 %~dp0app\\comfyui，单独起 H3 用）
        并清理旧版多窗口残留（启动前端服务.bat）

完成后：双击【目标目录】里的「一键启动前后端.bat」；两个 ComfyUI 自行启动。
"""
from __future__ import annotations

import argparse
import re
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


def write_gbk(path: Path, text: str) -> None:
    path.write_text(text, encoding="gbk", newline="\r\n")


# ---------------------------------------------------------------- 生成物模板
# 生成的 bat 位于【目标根目录】，全部用 %~dp0 自定位（无硬编码 TARGET），
# 必须以 GBK(cp936) + CRLF 写出，中文才不会乱码。

BAT_MAIN = '''@echo off
rem ============================================================
rem  一键启动前后端·单窗口版（由「重建xhb环境.bat」生成于目标目录根，勿手动改）
rem    日志全部输出在本窗口；关窗或 Ctrl+C = 前后端一起停
rem    后端 8765（dev 授权桩=全功能；零出站，仅放行本地+Agnes LLM）
rem    前端 5173（/api 代理 8765；后端离线自动切全功能 mock）
rem  两个 ComfyUI 自行启动（本目录 start-comfyui-h3-8188.bat 起 8188；MOSS 8193 自起）
rem ============================================================
cd /d "%~dp0"

if not exist "%~dp0run_all.py" (
  echo [错误] 缺少 run_all.py。请先到桌面工具大本营双击「重建xhb环境.bat」。
  pause & exit /b 1
)
if not exist "%~dp0app\\comfyui\\python_embeded\\python.exe" (
  echo [错误] 找不到包内 Python：%~dp0app\\comfyui\\python_embeded\\python.exe
  pause & exit /b 1
)

"%~dp0app\\comfyui\\python_embeded\\python.exe" "%~dp0run_all.py"
pause
'''

BAT_FE_ONLY = '''@echo off
setlocal
cd /d "%~dp0"
title 数智导演 前端静态服务 5173（关窗即停）
node serve_frontend.mjs
pause
'''

RUN_ALL = '''# -*- coding: utf-8 -*-
"""run_all.py — 单窗口管理前后端（+ 可选 H3 ComfyUI），由「重建xhb环境.bat」生成于目标根目录

调用方式：
  一键启动前后端.bat          -> python run_all.py        （后端+前端）
  一键启动前后端-comfyui.bat  -> python run_all_comfy.py  （后端+前端+H3 ComfyUI 8188，全在一个窗口）

行为：
  - 子进程继承本窗口控制台，所有日志都打在【这一个窗口】里
  - H3 ComfyUI（启用时）以隐藏进程运行（无窗口、无任务栏图标），日志进 ComfyUI\\\\user\\\\comfyui.log
  - 启动前单实例保护（.szy_run.lock 原子锁 + pid 文件）：上一套还活着则拒绝再启（防双实例互杀/端口冲突）；陈旧锁/关窗残留自动清
  - 8765/8188 已被外部进程占用时直接复用（不重复启动）
  - 起一个隐藏看门狗 szr_watchdog.py：本窗口被直接关掉时，由它杀掉全部子进程
停止方式：本窗口按 Ctrl+C（全停）；或直接关窗（看门狗自动清）；或双击「停止前后端.bat」立即清
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent   # 目标根目录
APP = ROOT / "app"
PY = APP / "comfyui" / "python_embeded" / "python.exe"
DIST = APP / "frontend-xhb" / "dist"
COMFY_DIR = APP / "comfyui" / "ComfyUI"
PID_FILE = ROOT / ".szy_run_pids"
PORTS_FILE = ROOT / ".szy_run_ports"
LOCK = ROOT / ".szy_run.lock"
WATCHDOG = ROOT / "szr_watchdog.py"

PAGE_URL = "http://127.0.0.1:5173/"
API_PORT = 8765
H3_PORT = 8188
MOSS_PORT = 8193
COMFYUI_PORTS = [H3_PORT, MOSS_PORT]
CREATE_NO_WINDOW = 0x08000000


def log(msg: str) -> None:
    print(f"[run-all] {msg}", flush=True)


def port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def kill_port_listeners(ports: list) -> None:
    """杀掉 127.0.0.1/0.0.0.0/[::] 上监听指定端口的进程（netstat+taskkill；含外部自启实例）。
    注意：netstat 输出按【二进制】读再以 errors=replace 解码（中文系统 locale 差异会崩 text=True）。"""
    for port in ports:
        pids = set()
        try:
            r = subprocess.run(["netstat", "-ano"], capture_output=True, timeout=15)
            out = (r.stdout or b"").decode("utf-8", errors="replace")
            for line in out.splitlines():
                if "LISTENING" not in line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                local = parts[1]
                if local.endswith(f":{port}") and local.split(":")[0] in ("127.0.0.1", "0.0.0.0", "[::]", "::1"):
                    pids.add(parts[4])
        except Exception:
            pids = set()
        for pid in pids:
            try:
                subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
                log(f"  已停止占用 {port} 的进程 {pid}")
            except Exception:
                pass


def pid_alive(pid: str) -> bool:
    """Windows PID 存活检查（tasklist 精确匹配；无法判定时保守按"活着"处理）。"""
    try:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                           capture_output=True, text=True, timeout=15)
        for line in r.stdout.splitlines():
            if pid in line.split():
                return True
        return False
    except Exception:
        return True


def acquire_lock() -> None:
    """原子单实例锁（O_EXCL 先抢到者胜）：
    - 锁在且持有进程活着 → 拒绝启动，提示先停旧套
    - 锁在但持有进程已死（陈旧）→ 清掉接管"""
    while True:
        try:
            fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return
        except FileExistsError:
            holder = LOCK.read_text(encoding="utf-8", errors="replace").strip()
            if holder and pid_alive(holder):
                log(f"已有实例在运行（锁持有者 PID {holder}）——本工具不允许两套服务并行。")
                log("如需重启：先关掉那个黑窗口（或在其中按 Ctrl+C），或双击「停止前后端.bat」，再重新运行本 bat。")
                raise SystemExit(0)
            try:
                LOCK.unlink()   # 陈旧锁：接管
            except OSError:
                time.sleep(0.2)
            continue
        except OSError:
            time.sleep(0.2)


def startup_guard() -> None:
    """单实例保护（防两套互相残杀/端口冲突）：
    - pid 文件里还有【活着的】进程 → 拒绝启动第二套，提示先停旧套
    - 全死了（关窗后看门狗已清、只剩陈旧记录）→ 安全清理后放行"""
    if not PID_FILE.exists():
        return
    pids = [p for p in PID_FILE.read_text(encoding="utf-8", errors="replace").split() if p]
    alive = [p for p in pids if pid_alive(p)]
    if alive:
        log(f"检测到已有实例在运行（PIDs: {', '.join(alive)}）——本工具不允许两套服务并行。")
        log("如需重启：先关掉那个黑窗口（或在其中按 Ctrl+C），或双击「停止前后端.bat」，再重新运行本 bat。")
        raise SystemExit(0)
    for pid in pids:
        try:
            r = subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
            if r.returncode == 0:
                log(f"已清理上次残留进程 {pid}")
        except Exception:
            pass
    PID_FILE.unlink(missing_ok=True)


def write_pids(children: list) -> None:
    PID_FILE.write_text("\\n".join(str(c.pid) for c in children) + "\\n", encoding="utf-8")


def stop_all(children: list, kill_comfyui_ports: bool = False) -> None:
    allc = [c for c in children if c is not None]
    for c in allc:
        if c.poll() is None:
            c.terminate()
    deadline = time.time() + 6
    for c in allc:
        while c.poll() is None and time.time() < deadline:
            time.sleep(0.2)
    for c in allc:
        if c.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(c.pid), "/T", "/F"],
                               capture_output=True)
                log(f"  已强杀残留进程 {c.pid}")
            except Exception:
                pass
    if kill_comfyui_ports:
        log("停止 ComfyUI（8188/8193 监听者，含外部自启实例）...")
        kill_port_listeners(COMFYUI_PORTS)
    PID_FILE.unlink(missing_ok=True)
    PORTS_FILE.unlink(missing_ok=True)
    LOCK.unlink(missing_ok=True)


def spawn_comfyui() -> "subprocess.Popen":
    """隐藏启动 H3 ComfyUI 8188（无窗口无任务栏；命令/环境与你原 start-comfyui-h3-8188.bat 一致）。"""
    log_path = COMFY_DIR / "user" / "comfyui.log"
    log(f"启动 ComfyUI H3（127.0.0.1:{H3_PORT}，隐藏运行，日志 {log_path}）...")
    env = dict(os.environ)
    ffmpeg_dirs = sorted((APP / "comfyui").glob("ffmpeg-*"))
    if ffmpeg_dirs:
        env["PATH"] = str(ffmpeg_dirs[0] / "bin") + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    if not env.get("USERNAME"):
        env["USERNAME"] = "user"
    if not env.get("USERPROFILE"):
        env["USERPROFILE"] = str(Path.home())
    tmp = env.get("TEMP") or str(Path.home() / "AppData" / "Local" / "Temp")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tmp) / "shuziren_cache" / "torchinductor"))
    env.setdefault("TRITON_CACHE_DIR", str(Path(tmp) / "shuziren_cache" / "triton"))
    (COMFY_DIR / "user").mkdir(parents=True, exist_ok=True)
    logf = open(COMFY_DIR / "user" / "comfyui.log", "ab")
    c = subprocess.Popen(
        [str(PY), str(COMFY_DIR / "main.py"), "--windows-standalone-build", "--disable-auto-launch"],
        cwd=str(COMFY_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW)
    logf.close()
    return c


def wait_comfyui(c, ticks: int = 150) -> None:
    """等 8188 就绪（约 ticks*2 秒；进程提前死则立即报告）。"""
    log("等待 8188 就绪（最多 5 分钟；首次加载较慢，进度看 comfyui.log）...")
    for i in range(ticks):
        if port_open("127.0.0.1", H3_PORT, 1.0):
            log("ComfyUI H3 已就绪")
            return
        if c.poll() is not None:
            log(f"ComfyUI 进程异常退出(code={c.returncode})，详见 {COMFY_DIR / 'user' / 'comfyui.log'}")
            return
        if i % 15 == 0:
            log(f"  ... 仍在等 8188（{(i + 1) * 2} 秒）")
        time.sleep(2)
    log("8188 5 分钟未就绪，请查看 comfyui.log（可能显存/模型问题，不影响前后端使用）")


def start_watchdog() -> None:
    """起隐藏看门狗：本进程（窗口）一死，它就按 .szy_run_pids 杀掉所有子进程，然后自退出。"""
    if not WATCHDOG.exists():
        log("警告: 缺 szr_watchdog.py，跳过看门狗（关窗残留将靠下次启动清理）")
        return
    w = subprocess.Popen(
        [str(PY), str(WATCHDOG), str(ROOT), str(os.getpid())],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW | 0x00000200 | 0x00000008)  # NO_WINDOW|NEW_GROUP|DETACHED
    log(f"看门狗已就位（PID {w.pid}，隐藏：本窗口被直接关掉时，由它清掉全部子进程）")


# ---------------------------------------------------------------- 主流程
def main(with_comfyui: bool = False) -> int:
    if not PY.exists():
        log(f"[错误] 找不到 {PY}。请先到桌面工具大本营跑「重建xhb环境.bat」。")
        return 1
    if not (DIST / "index.html").exists():
        log(f"[错误] 找不到前端产物 {DIST}。请先跑「重建xhb环境.bat」。")
        return 1
    if not shutil.which("node"):
        log("[错误] 未找到 Node.js（前端静态服务需要）。请安装 Node.js 后重试。")
        return 1
    if with_comfyui and not (COMFY_DIR / "main.py").exists():
        log(f"[错误] 找不到 H3 ComfyUI：{COMFY_DIR / 'main.py'}。")
        return 1

    acquire_lock()
    startup_guard()

    # ---- 各服务的启动函数（可独立重启）----
    def spawn_backend():
        log(f"启动后端 backend-xhb（127.0.0.1:{API_PORT}）...")
        env = dict(os.environ, SZY_APP_ROOT=str(APP))
        return subprocess.Popen([str(PY), str(ROOT / "run_backend_xhb.py")], cwd=str(ROOT), env=env)

    def spawn_frontend():
        log("启动前端静态服务（127.0.0.1:5173）...")
        env = dict(os.environ, SZY_DIST=str(DIST), NO_BROWSER="1")
        return subprocess.Popen(["node", str(ROOT / "serve_frontend.mjs")], cwd=str(ROOT), env=env)

    # ---- 服务表：每项可独立重启，某个崩溃不再连坐其它 ----
    services = []
    if port_open("127.0.0.1", API_PORT):
        log("8765 已有后端在运行 → 直接复用（本窗口不管理它）")
    else:
        services.append(dict(label="后端(8765)", spawn=spawn_backend,
                             proc=spawn_backend(), retries=0, max_retry=3))
    if port_open("127.0.0.1", 5173, 1.0):
        log("5173 已有前端在运行 → 直接复用（本窗口不管理它）")
    else:
        services.append(dict(label="前端(5173)", spawn=spawn_frontend,
                             proc=spawn_frontend(), retries=0, max_retry=3))
    if with_comfyui:
        if port_open("127.0.0.1", H3_PORT, 1.0):
            log("8188 已有 ComfyUI(H3) 在运行 → 直接复用（本窗口不管理它）")
        else:
            services.append(dict(label="ComfyUI(8188)", spawn=spawn_comfyui,
                                 proc=spawn_comfyui(), retries=0, max_retry=2))

    write_pids([s["proc"] for s in services])
    if with_comfyui:
        # 停止时（关窗/Ctrl+C/停止前后端.bat）连 ComfyUI 8188/8193 的监听者一起关（含外部自启实例）
        PORTS_FILE.write_text("\\n".join(str(p) for p in COMFYUI_PORTS) + "\\n", encoding="utf-8")
    else:
        PORTS_FILE.unlink(missing_ok=True)
    start_watchdog()

    # ---- 等待就绪 ----
    for s in services:
        if s["label"].startswith("后端"):
            log("等待后端就绪（最多 60 秒）...")
            ready = False
            for _ in range(60):
                if port_open("127.0.0.1", API_PORT, 1.0):
                    ready = True
                    break
                time.sleep(1)
            log("后端已就绪" if ready else "后端 60 秒内未就绪，请查看上方日志")
    for s in services:
        if s["label"].startswith("ComfyUI"):
            wait_comfyui(s["proc"])

    time.sleep(1)
    webbrowser.open(PAGE_URL)
    log(f"页面: {PAGE_URL}（已打开浏览器；若页面显示演示数据=打开时后端未就绪，刷新即可）")
    log("停止方式: 本窗口按 Ctrl+C（全停）；或直接关掉本窗口——隐藏看门狗会清掉全部子进程"
        + (" + ComfyUI 8188/8193（含外部自启的）" if with_comfyui else ""))
    log("          也可双击「停止前后端.bat」立即停")
    log("自愈: 任一服务崩溃只自动重启它自己（后端/前端最多 3 次、ComfyUI 最多 2 次），不会连坐其它服务")

    # ---- 监控循环：某服务死 → 只重启它，绝不全组连坐 ----
    def respawn(svc: dict) -> None:
        if svc["proc"] is None:
            return
        if svc["retries"] >= svc["max_retry"]:
            log(f"!!! {svc['label']} 已连续崩溃 {svc['retries']} 次，不再自动重启；其它服务继续运行。")
            log(f"     想用 {svc['label']}：手动起对应服务，或重双击「一键启动前后端-comfyui.bat」（会自动复用其它已起端口）")
            svc["proc"] = None
            return
        svc["retries"] += 1
        log(f"!!! {svc['label']} 已停止(code={svc['proc'].returncode}) —— 自动重启（{svc['retries']}/{svc['max_retry']}），其它服务不受影响")
        time.sleep(3)
        svc["proc"] = svc["spawn"]()
        write_pids([x["proc"] for x in services if x["proc"] is not None])
        if svc["label"].startswith("ComfyUI"):
            wait_comfyui(svc["proc"], ticks=60)

    try:
        while True:
            time.sleep(1)
            for s in services:
                if s["proc"] is not None and s["proc"].poll() is not None:
                    respawn(s)
    except KeyboardInterrupt:
        log("收到 Ctrl+C，停止全部 ...")
    finally:
        stop_all([s["proc"] for s in services if s["proc"] is not None],
                 kill_comfyui_ports=with_comfyui)
    log("已停止，8765/5173" + ("/8188/8193" if with_comfyui else "") + " 已释放")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

WATCHDOG = '''# -*- coding: utf-8 -*-
"""szr_watchdog.py — 隐藏看门狗（由「重建xhb环境.bat」生成于目标根目录）

调用方式（run_all.py 自动发起，勿手动跑）:
    python szr_watchdog.py <目标根目录> <主进程PID>

职责：主进程（run_all 窗口）活着就一直等；主进程一死（用户直接关窗）→
  ① 按 .szy_run_pids 记录 taskkill /T /F 掉全部子进程（后端/前端/ComfyUI）
  ② 按 .szy_run_ports 记录杀掉 8188/8193 的监听者（含外部自启的 ComfyUI）
然后自退出。本进程无窗口无任务栏图标，清理完即消失，不留残留。
"""
import ctypes
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
MAIN_PID = int(sys.argv[2])
PID_FILE = ROOT / ".szy_run_pids"
PORTS_FILE = ROOT / ".szy_run_ports"
LOCK = ROOT / ".szy_run.lock"

PROCESS_QUERY_LIMITED_INFORMATION = 0x00000800
STILL_ACTIVE = 258


def kill_port_listeners(ports: list) -> None:
    """按二进制读 netstat 输出（text=True 在中文 locale 下会崩），再杀监听者。"""
    for port in ports:
        pids = set()
        try:
            r = subprocess.run(["netstat", "-ano"], capture_output=True, timeout=15)
            out = (r.stdout or b"").decode("utf-8", errors="replace")
            for line in out.splitlines():
                if "LISTENING" not in line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                local = parts[1]
                if local.endswith(f":{port}") and local.split(":")[0] in ("127.0.0.1", "0.0.0.0", "[::]", "::1"):
                    pids.add(parts[4])
        except Exception:
            pids = set()
        for pid in pids:
            try:
                subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
            except Exception:
                pass


def main() -> int:
    import ctypes.wintypes as wt
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.WaitForSingleObject.restype = wt.DWORD
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, MAIN_PID)
    if h:
        while k32.WaitForSingleObject(h, 3000) == STILL_ACTIVE:
            continue  # 主进程还活着
        k32.CloseHandle(h)
    # 主进程已死（正常 Ctrl+C 停的话 pid/ports 文件已被删；直接关窗才需要这里兜底）
    if PID_FILE.exists():
        pids = [p for p in PID_FILE.read_text(encoding="utf-8", errors="replace").split() if p]
        for pid in pids:
            try:
                subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)
            except Exception:
                pass
    try:
        if PORTS_FILE.exists():
            ports = [p for p in PORTS_FILE.read_text(encoding="utf-8", errors="replace").split() if p]
            kill_port_listeners(ports)
    except Exception:
        pass
    PID_FILE.unlink(missing_ok=True)
    PORTS_FILE.unlink(missing_ok=True)
    LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

RUN_ALL_COMFY = '''# -*- coding: utf-8 -*-
"""run_all_comfy.py — 单窗口"前后端 + H3 ComfyUI"全启动（由「重建xhb环境.bat」生成）

一键启动前后端-comfyui.bat 调用本脚本：
一个黑窗口里起 后端 8765 + 前端 5173 + H3 ComfyUI 8188（ComfyUI 隐藏运行，
日志进 ComfyUI\\\\user\\\\comfyui.log）。关掉本窗口 = 三者全停（隐藏看门狗清理）。
MOSS 8193 不在本脚本范围，需要时自起。
"""
import sys
from pathlib import Path

# 嵌入式 Python 的 ._pth 机制下 sys.path 不含脚本目录，显式补上以导入同目录 run_all
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import main

sys.exit(main(with_comfyui=True))
'''

BAT_COMFY = '''@echo off
rem ============================================================
rem  一键启动前后端 + ComfyUI(H3) · 单窗口全启动（由「重建xhb环境.bat」生成，勿手动改）
rem    一个窗口起：后端 8765 + 前端 5173 + H3 ComfyUI 8188（ComfyUI 隐藏，日志 comfyui.log）
rem    关掉本窗口（或 Ctrl+C）= 前后端 + ComfyUI 全停（含 8188/8193 上外部自启的 ComfyUI）
rem    ComfyUI 崩溃（多为显存不足）会自动重启最多 2 次，前后端不受影响
rem    MOSS 8193 不在本脚本内，需要时自起
rem ============================================================
cd /d "%~dp0"

if not exist "%~dp0run_all_comfy.py" (
  echo [错误] 缺少 run_all_comfy.py。请先到桌面工具大本营双击「重建xhb环境.bat」。
  pause & exit /b 1
)
if not exist "%~dp0szr_watchdog.py" (
  echo [错误] 缺少 szr_watchdog.py。请先到桌面工具大本营双击「重建xhb环境.bat」。
  pause & exit /b 1
)
if not exist "%~dp0app\\comfyui\\ComfyUI\\main.py" (
  echo [错误] 找不到 H3 ComfyUI：%~dp0app\\comfyui\\ComfyUI
  pause & exit /b 1
)

"%~dp0app\\comfyui\\python_embeded\\python.exe" "%~dp0run_all_comfy.py"
pause
'''

BAT_STOP = '''@echo off
rem 停止 xhb 前后端（+ComfyUI）：
rem   ① 先杀 run_all 主进程（锁文件 pid，防它把子进程自动拉活）
rem   ② 杀 .szy_run_pids 里的子进程（后端/前端/受管 ComfyUI）
rem   ③ 杀 .szy_run_ports 里的端口监听者（8188/8193，含外部自启的 ComfyUI）
cd /d "%~dp0"
setlocal

if exist "%~dp0.szy_run.lock" (
  set /p MAINPID=<"%~dp0.szy_run.lock"
  if defined MAINPID (
    taskkill /F /PID %MAINPID% >nul 2>&1
    echo 已停主进程 %MAINPID%（run_all）
  )
)

if exist "%~dp0.szy_run_pids" (
  for /f %%i in ("%~dp0.szy_run_pids") do (
    taskkill /PID %%i /T /F >nul 2>&1
  )
  echo 已停子进程（.szy_run_pids）
) else (
  echo 无 .szy_run_pids（服务可能没在运行或已正常停止）
)

if exist "%~dp0.szy_run_ports" (
  for /f %%p in ("%~dp0.szy_run_ports") do (
    for /f "tokens=5" %%a in ('netstat -ano ^| findstr "LISTENING" ^| findstr /R ":%%p "') do (
      taskkill /F /T /PID %%a >nul 2>&1
      echo 已停端口 %%p 的 ComfyUI（PID %%a）
    )
  )
)

del /q "%~dp0.szy_run_pids" "%~dp0.szy_run_ports" "%~dp0.szy_run.lock" 2>nul
echo 完成：前后端已停止（8765/5173 释放），ComfyUI（8188/8193）已关
pause
'''

BAT_KILL_COMFYUI = '''@echo off
rem ============================================================
rem  关闭ComfyUI.bat — 只停 ComfyUI（H3 8188 / MOSS 8193），前后端 8765/5173 不动
rem  （由「重建xhb环境.bat」生成于目标根目录，勿手动改）
rem ============================================================
setlocal
echo 正在关闭 ComfyUI（8188/8193）...
for %%p in (8188 8193) do (
  for /f "tokens=5" %%a in ('netstat -ano ^| findstr "LISTENING" ^| findstr /R ":%%p "') do (
    taskkill /F /T /PID %%a >nul 2>&1
    echo   已停端口 %%p 监听者（PID %%a）
  )
)
rem 兜底：杀掉尚未绑端口的 ComfyUI 引擎进程（还在加载中的）
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'ComfyUI\\\\main.py' } | ForEach-Object { taskkill /F /T /PID $_.ProcessId 2>$null | Out-Null }"
echo 完成：ComfyUI 已停；前后端（8765/5173）未受影响
pause
'''


def copy_comfyui_bat(target: Path) -> None:
    """把大本营里的 start-comfyui-h3-8188.bat 拷到目标根，并把硬编码 BUNDLE 改自定位。"""
    src = TOOLKIT / "start-comfyui-h3-8188.bat"
    if not src.exists():
        print("  （大本营缺 start-comfyui-h3-8188.bat，跳过 ComfyUI 启动器拷贝）")
        return
    text = src.read_text(encoding="ascii", errors="replace")
    lines = [ln.replace('set "BUNDLE=E:\\ShuZhidaoyan\\app\\comfyui"',
                        'set "BUNDLE=%~dp0app\\comfyui"')
             for ln in text.splitlines()]
    # 兜底：若该行已变体，直接替换任意 BUNDLE= 硬编码行
    lines = [ln if not re.match(r'\s*set "BUNDLE=', ln)
             else 'set "BUNDLE=%~dp0app\\comfyui"' for ln in lines]
    write_gbk(target / "start-comfyui-h3-8188.bat", "\r\n".join(lines) + "\r\n")
    print("  start-comfyui-h3-8188.bat OK（BUNDLE 已改自定位 %~dp0app\\comfyui）")


# ---------------------------------------------------------------- 主流程

def main() -> None:
    ap = argparse.ArgumentParser(description="在目标目录重建 xhb 前后端沙箱 + Agnes LLM 钩子 + 启动套件")
    ap.add_argument("--target", required=True, help="数智导演解压根目录（含 app\\）")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    app = target / "app"
    for req in (app / "backend", app / "frontend"):
        if not req.is_dir():
            fail(f"找不到 {req}；--target 应指向数智导演解压根目录（内含 app\\）。")

    for s in (TOOLKIT / "api-mock.js", TOOLKIT / "placeholder"):
        if not s.exists():
            fail(f"工具目录缺少种子 {s}（应与本脚本同在大本营目录）。")
    llm_seed = TOOLKIT / "custom_llm"
    for s in ("custom_llm.json", "szy_custom_llm.pth", "szy_custom_llm_hook.py",
              "_custom_llm_setup.py", "CUSTOM_LLM_README.md"):
        if not (llm_seed / s).exists():
            fail(f"工具目录缺少 LLM 种子 {llm_seed / s}。")
    for s in ("run_backend_xhb.py", "serve_frontend.mjs"):
        if not (TOOLKIT / s).exists():
            fail(f"工具目录缺少 {s}（应与本脚本同目录）。")

    print("=" * 60)
    print(f" 重建 xhb 沙箱 -> {target}")
    print("=" * 60)

    print("[1/6] 后端副本  app\\backend  -> app\\backend-xhb ...")
    n = refresh_copy(app / "backend", app / "backend-xhb", ["__pycache__"])
    print(f"      完成（{n} 个文件）")

    print("[2/6] 前端副本  app\\frontend -> app\\frontend-xhb ...")
    n = refresh_copy(app / "frontend", app / "frontend-xhb", ["node_modules", "__pycache__"])
    print(f"      完成（{n} 个文件，跳过 node_modules）")

    print("[3/6] 种子覆盖 -> 前端-xhb\\dist ...")
    dist = app / "frontend-xhb" / "dist"
    shutil.copyfile(TOOLKIT / "api-mock.js", dist / "api-mock.js")
    print("  api-mock.js OK")
    ph_dst = dist / "placeholder"
    if ph_dst.exists():
        shutil.rmtree(ph_dst, ignore_errors=True)
    shutil.copytree(TOOLKIT / "placeholder", ph_dst, dirs_exist_ok=True)
    print("  placeholder/ OK（image.png video.mp4 audio.wav）")

    print("[4/6] 注入 index.html ...")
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

    print("[5/6] Agnes 自定义 LLM 钩子 -> 目标 ...")
    sp = app / "comfyui" / "python_embeded" / "Lib" / "site-packages"
    if not sp.is_dir():
        fail(f"找不到内置 site-packages：{sp}（目标目录不完整？）")
    shutil.copyfile(llm_seed / "custom_llm.json", app / "custom_llm.json")
    print("  app\\custom_llm.json OK（Agnes base_url/api_key/模型名）")
    shutil.copyfile(llm_seed / "szy_custom_llm.pth", sp / "szy_custom_llm.pth")
    shutil.copyfile(llm_seed / "szy_custom_llm_hook.py", sp / "szy_custom_llm_hook.py")
    print("  site-packages\\szy_custom_llm.pth + szy_custom_llm_hook.py OK（启动即生效）")
    shutil.copyfile(llm_seed / "_custom_llm_setup.py", app / "_custom_llm_setup.py")
    shutil.copyfile(llm_seed / "CUSTOM_LLM_README.md", app / "CUSTOM_LLM_README.md")
    print("  app\\_custom_llm_setup.py + CUSTOM_LLM_README.md OK（管理工具/手册）")

    print("[6/6] 生成启动套件 -> 目标根目录 ...")
    for name in ("run_backend_xhb.py", "serve_frontend.mjs"):
        shutil.copyfile(TOOLKIT / name, target / name)
        print(f"  {name} OK")
    (target / "run_all.py").write_text(RUN_ALL, encoding="utf-8", newline="\r\n")
    print("  run_all.py OK（单窗口管理前后端）")
    (target / "run_all_comfy.py").write_text(RUN_ALL_COMFY, encoding="utf-8", newline="\r\n")
    print("  run_all_comfy.py OK（单窗口 前后端+H3 ComfyUI）")
    (target / "szr_watchdog.py").write_text(WATCHDOG, encoding="utf-8", newline="\r\n")
    print("  szr_watchdog.py OK（隐藏看门狗：关窗全清）")
    write_gbk(target / "一键启动前后端.bat", BAT_MAIN)
    write_gbk(target / "一键启动前后端-comfyui.bat", BAT_COMFY)
    write_gbk(target / "一键启动前端.bat", BAT_FE_ONLY)
    write_gbk(target / "停止前后端.bat", BAT_STOP)
    write_gbk(target / "关闭ComfyUI.bat", BAT_KILL_COMFYUI)
    print("  5 个 bat OK（GBK，自定位）")
    copy_comfyui_bat(target)
    old = target / "启动前端服务.bat"
    if old.exists():
        old.unlink()
        print("  已清理旧版 启动前端服务.bat（单窗口版不再需要）")

    print("-" * 60)
    print("重建完成！下一步：")
    print("  1. 双击【目标目录】里的「一键启动前后端.bat」（单窗口：日志在本窗，关窗即全停）")
    print("  2. 两个 ComfyUI 自行启动（目标目录里也有 start-comfyui-h3-8188.bat；MOSS 8193 自起）")
    print("  3. 浏览器 http://127.0.0.1:5173/  （后端在线=真实数据+dev授权桩+Agnes LLM；")
    print("     后端离线=自动全功能 mock；?nomock 强制真实接口）")


if __name__ == "__main__":
    main()
