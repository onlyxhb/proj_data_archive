@echo off
rem ============================================================
rem  重建 xhb 环境（解压原始包后跑一次；可反复执行）
rem  目标目录 = 数智导演 最终解压的根目录（内含 app\）
rem  本目录   = 工具大本营（种子：api-mock.js / placeholder\ /
rem             custom_llm\ / 启动器脚本 / ComfyUI 启动器）
rem
rem  重建产物全部落在【目标目录】里（绝不动原始 app\backend、app\frontend）：
rem    app\backend-xhb、app\frontend-xhb（副本 + mock 注入）
rem    app\custom_llm.json + site-packages Agnes 钩子（文本大模型走自配接口）
rem    一键启动前后端.bat、一键启动前后端-comfyui.bat（单窗口三合一）、
    run_all.py、run_all_comfy.py、szr_watchdog.py、停止前后端.bat、
rem    一键启动前端.bat、run_backend_xhb.py、serve_frontend.mjs、
rem    start-comfyui-h3-8188.bat（BUNDLE 自定位）
rem ============================================================
set "TARGET=E:\ShuZhidaoyan"
cd /d "%~dp0"

if not exist "%TARGET%\app\backend" (
  echo [错误] 找不到 "%TARGET%\app\backend"。
  echo  请把本脚本开头的 TARGET 改成数智导演解压的根目录后重试。
  pause & exit /b 1
)
if not exist "%TARGET%\app\comfyui\python_embeded\python.exe" (
  echo [错误] 找不到包内 Python：%TARGET%\app\comfyui\python_embeded\python.exe
  pause & exit /b 1
)
if not exist "%~dp0rebuild_xhb.py" (
  echo [错误] 缺少 rebuild_xhb.py（必须与本 bat 同目录）。
  pause & exit /b 1
)

echo [重建] 目标目录：%TARGET%
"%TARGET%\app\comfyui\python_embeded\python.exe" "%~dp0rebuild_xhb.py" --target "%TARGET%"
if errorlevel 1 ( pause & exit /b 1 )
echo.
echo 重建完成！下一步：
echo   1. 双击【目标目录】里的「一键启动前后端.bat」（只起前后端）
echo      或「一键启动前后端-comfyui.bat」（前后端+H3 ComfyUI 三合一，关窗全停）
echo   2. 两个 ComfyUI 自行启动（目标目录里也有 start-comfyui-h3-8188.bat；MOSS 8193 自起）
pause
