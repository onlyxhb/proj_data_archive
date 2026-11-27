@echo off
setlocal EnableExtensions
rem ============================================================
rem  ShuZhidaoyan [8193] MOSS image ComfyUI standalone launcher.
rem  Command / env / log mirror the true source exactly:
rem    E:\ShuZhidaoyan\app\backend\moss_local.py  ensure_runtime()
rem    cmd: python_embeded\python.exe ComfyUI-MOSS\moss_main.py
rem           --listen 127.0.0.1 --port 8193 --disable-auto-launch
rem           --offline --disable-manager-ui --preview-method none
rem           --base-directory ComfyUI-MOSS
rem           --models-directory ComfyUI\models
rem    cwd: E:\ShuZhidaoyan\app\comfyui\ComfyUI-MOSS
rem    env: AUX_ANNOTATOR_CKPTS_PATH=ComfyUI\custom_nodes\comfyui_controlnet_aux\ckpts
rem         AUX_USE_SYMLINKS=False
rem    log: E:\ShuZhidaoyan\app\data\moss_runtime.log
rem  Behavior: port already listening = skip; else start minimized
rem        and wait up to ~5 min for the port.
rem  NOTE: engine runs in a minimized console window (taskbar);
rem        closing that window stops the engine (true source uses
rem        CREATE_NO_WINDOW; the closest batch-native form is /min).
rem ============================================================
set "BUNDLE=E:\ShuZhidaoyan\app\comfyui"
set "PY=%BUNDLE%\python_embeded\python.exe"
set "H3DIR=%BUNDLE%\ComfyUI"
set "MOSSDIR=%BUNDLE%\ComfyUI-MOSS"
set "MOSSLOG=E:\ShuZhidaoyan\app\data\moss_runtime.log"

rem ---- base env identical to launch.py configure_runtime_environment + ensure_user_environment ----
rem (true source: MOSS is spawned by the app whose env was already set up by launch.py)
set "PATH=%BUNDLE%\ffmpeg-8.0.1-full_build\bin;%PATH%"
if not defined PYTHONIOENCODING set "PYTHONIOENCODING=utf-8"
if not defined USERNAME if not defined USER if not defined LNAME set "USERNAME=user"
if not defined USERPROFILE set "USERPROFILE=%HOMEDRIVE%%HOMEPATH%"
if not defined TORCHINDUCTOR_CACHE_DIR set "TORCHINDUCTOR_CACHE_DIR=%TEMP%\shuziren_cache\torchinductor"
if not defined TRITON_CACHE_DIR set "TRITON_CACHE_DIR=%TEMP%\shuziren_cache\triton"

rem ---- MOSS-only env (moss_local.py ensure_runtime: depth annotator ckpts + no symlinks) ----
set "AUX_ANNOTATOR_CKPTS_PATH=%H3DIR%\custom_nodes\comfyui_controlnet_aux\ckpts"
set "AUX_USE_SYMLINKS=False"

echo ============================================================
netstat -ano | findstr ":8193 " | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL%==0 (
  echo [8193 MOSS] port already in use, skip launch
  goto :probe
)
echo [8193 MOSS] starting ComfyUI-MOSS, log: %MOSSLOG%
if not exist "E:\ShuZhidaoyan\app\data" mkdir "E:\ShuZhidaoyan\app\data"
start "SZDY-ComfyUI-MOSS-8193" /min cmd /c ""%PY%" "%MOSSDIR%\moss_main.py" --listen 127.0.0.1 --port 8193 --disable-auto-launch --offline --disable-manager-ui --preview-method none --base-directory "%MOSSDIR%" --models-directory "%H3DIR%\models" >> "%MOSSLOG%" 2>&1"

set /a M=0
:wait
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr ":8193 " | findstr "LISTENING" >nul 2>&1 && goto :ready
set /a M+=1
if %M% GTR 100 goto :timeout
goto :wait
:timeout
echo [8193 MOSS] wait timed out, check log: %MOSSLOG%
goto :probe
:ready
echo [8193 MOSS] ready at http://127.0.0.1:8193
:probe
echo Verify: curl http://127.0.0.1:8193/system_stats
pause
