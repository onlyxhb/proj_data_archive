@echo off
rem ============================================================
rem  重建 xhb 环境（解压原始包后跑一次；可反复执行）
rem  目标目录 = 数智导演 最终解压的根目录（内含 app\）
rem  本目录   = 工具大本营（种子文件 + 全部启动脚本，勿删）
rem ============================================================
set "TARGET=E:\ShuZhidaoyan"
cd /d "%~dp0"

if not exist "%TARGET%ppackend" (
  echo [错误] 找不到 "%TARGET%ppackend"。
  echo  请把本脚本开头的 TARGET 改成数智导演解压的根目录后重试。
  pause & exit /b 1
)
if not exist "%TARGET%pp\comfyui\python_embeded\python.exe" (
  echo [错误] 找不到包内 Python：%TARGET%pp\comfyui\python_embeded\python.exe
  pause & exit /b 1
)
if not exist "%~dp0rebuild_xhb.py" (
  echo [错误] 缺少 rebuild_xhb.py（必须与本 bat 同目录）。
  pause & exit /b 1
)

echo [重建] 目标目录：%TARGET%
"%TARGET%pp\comfyui\python_embeded\python.exe" "%~dp0rebuild_xhb.py" --target "%TARGET%"
if errorlevel 1 ( pause & exit /b 1 )
echo.
echo 重建完成！下一步：
echo   1. 双击本目录「一键启动前后端.bat」
echo   2. ComfyUI 自行启动（本目录 start-comfyui-h3-8188.bat 起 8188；MOSS 8193 自起）
pause
