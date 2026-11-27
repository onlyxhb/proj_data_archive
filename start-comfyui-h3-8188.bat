@echo off
setlocal EnableExtensions
rem ============================================================
rem  ShuZhiDaoYan [8188] H3 ComfyUI standalone launcher.
rem  Command / env / log mirror the true source exactly:
rem    E:\ShuZhidaoyan\app\launch.py  start_comfyui()
rem    cmd: python_embeded\python.exe ComfyUI\main.py
rem           --windows-standalone-build --disable-auto-launch
rem    cwd: E:\ShuZhidaoyan\app\comfyui\ComfyUI
rem    log: ComfyUI\user\comfyui.log
rem  Behavior: port already listening = skip; else start minimized
rem        and wait up to ~5 min for the port.
rem  NOTE: engine runs in a minimized console window (taskbar);
rem        closing that window stops the engine (true source uses
rem        CREATE_NO_WINDOW; the closest batch-native form is /min).
rem ============================================================
set "BUNDLE=E:\ShuZhidaoyan\app\comfyui"
set "PY=%BUNDLE%\python_embeded\python.exe"
set "H3DIR=%BUNDLE%\ComfyUI"
set "H3LOG=%H3DIR%\user\comfyui.log"

rem ---- env identical to launch.py configure_runtime_environment + ensure_user_environment ----
set "PATH=%BUNDLE%\ffmpeg-8.0.1-full_build\bin;%PATH%"
if not defined PYTHONIOENCODING set "PYTHONIOENCODING=utf-8"
if not defined USERNAME if not defined USER if not defined LNAME set "USERNAME=user"
if not defined USERPROFILE set "USERPROFILE=%HOMEDRIVE%%HOMEPATH%"
if not defined TORCHINDUCTOR_CACHE_DIR set "TORCHINDUCTOR_CACHE_DIR=%TEMP%\shuziren_cache\torchinductor"
if not defined TRITON_CACHE_DIR set "TRITON_CACHE_DIR=%TEMP%\shuziren_cache\triton"

echo ============================================================
netstat -ano | findstr ":8188 " | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL%==0 (
  echo [8188 H3 ] port already in use, skip launch
  goto :probe
)
echo [8188 H3 ] starting ComfyUI, log: %H3LOG%
if not exist "%H3DIR%\user" mkdir "%H3DIR%\user"
start "SZDY-ComfyUI-H3-8188" /min cmd /c ""%PY%" "%H3DIR%\main.py" --windows-standalone-build --disable-auto-launch >> "%H3LOG%" 2>&1"

set /a N=0
:wait
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr ":8188 " | findstr "LISTENING" >nul 2>&1 && goto :ready
set /a N+=1
if %N% GTR 100 goto :timeout
goto :wait
:timeout
echo [8188 H3 ] wait timed out, check log: %H3LOG%
goto :probe
:ready
echo [8188 H3 ] ready at http://127.0.0.1:8188
:probe
echo Verify: curl http://127.0.0.1:8188/system_stats
pause
