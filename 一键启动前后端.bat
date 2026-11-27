@echo off
rem ============================================================
rem  一键启动前后端：
rem    后端 backend-xhb 8765（dev 授权桩=全功能；零出站，仅放行本地+你的 Agnes LLM）
rem    前端 frontend-xhb  5173（/api 代理 8765；后端离线自动切全功能 mock）
rem  两个 ComfyUI 请自行启动（本目录 start-comfyui-h3-8188.bat 等）
rem ============================================================
set "TARGET=E:\ShuZhidaoyan"
cd /d "%~dp0"

rem 目标路径通过环境变量传给子进程（帮助脚本/服务据此定位文件）
set "SZY_APP_ROOT=%TARGET%pp"
set "SZY_DIST=%TARGET%pprontend-xhb\dist"

if not exist "%~dp0run_backend_xhb.py" (
  echo [错误] 缺少 run_backend_xhb.py（应与本 bat 同目录）。
  pause & exit /b 1
)
if not exist "%~dp0serve_frontend.mjs" (
  echo [错误] 缺少 serve_frontend.mjs（应与本 bat 同目录）。
  pause & exit /b 1
)
if not exist "%SZY_DIST%\index.html" (
  echo [错误] 找不到前端产物 %SZY_DIST%
  echo  请先双击本目录「重建xhb环境.bat」。
  pause & exit /b 1
)
where node >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 Node.js（前端静态服务需要），请安装 Node.js 后重试。
  pause & exit /b 1
)

REM 8765 已有后端在跑则直接复用
powershell -NoProfile -Command "try{$c=New-Object Net.Sockets.TcpClient;$c.Connect('127.0.0.1',8765);$c.Close();exit 1}catch{exit 0}"
if errorlevel 1 (
  echo [1/2] 8765 已有后端在运行，直接复用。
  goto start_fe
)

echo [1/2] 启动 backend-xhb（8765）...
start "szr-backend-xhb" "%TARGET%pp\comfyui\python_embeded\python.exe" "%~dp0run_backend_xhb.py"

:start_fe
echo [2/2] 启动前端静态服务（5173）...
start "szr-frontend-5173" "%~dp0启动前端服务.bat"

echo 等待后端就绪（最多 60 秒）...
powershell -NoProfile -Command "$ok=$false;for($i=0;$i -lt 60 -and -not $ok;$i++){try{$r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:8765/api/health';if($r.StatusCode -eq 200){$ok=$true}}catch{Start-Sleep -Seconds 1}};if($ok){Write-Host '后端已就绪'}else{Write-Host '后端 60 秒内未就绪，请查看 szr-backend-xhb 窗口日志'}"

start "" "http://127.0.0.1:5173/"
echo.
echo ==================== 完成 ====================
echo  前端页面 : http://127.0.0.1:5173/ （已自动打开浏览器）
echo  后端 API : http://127.0.0.1:8765
echo  停止方式 : 关掉 szr-backend-xhb / szr-frontend-5173 两个窗口
echo  提醒     : 两个 ComfyUI 请自行启动（H3 视频 8188 / MOSS 生图 8193）
echo  说明     : 后端在线=前端走真实接口（dev 授权桩全功能；出站仅放行本地+你的 LLM）
echo             后端离线=前端自动切全功能 mock；?nomock 强制真实接口
echo ============================================
pause
