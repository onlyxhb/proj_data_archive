@echo off
setlocal EnableExtensions
rem ============================================================
rem  ShuZhiDaoYan dual ComfyUI one-click launcher.
rem  Params / env / log paths mirror the true sources exactly:
rem    [8188] H3 image/video ComfyUI   <- E:\ShuZhidaoyan\app\launch.py start_comfyui
rem    [8193] MOSS image ComfyUI       <- E:\ShuZhidaoyan\app\backend\moss_local.py ensure_runtime
rem  Behavior: port already listening = skip; else start minimized and wait for ready.
rem  NOTE: engines run in a minimized console window (visible in taskbar);
rem        closing that window stops that engine (true source uses CREATE_NO_WINDOW).
rem  Logs (same files the true source writes):
rem    H3    E:\ShuZhidaoyan\app\comfyui\ComfyUI\user\comfyui.log
rem    MOSS  E:\ShuZhidaoyan\app\data\moss_runtime.log
rem ============================================================
set "BUNDLE=E:\ShuZhidaoyan\app\comfyui"
set "PY=%BUNDLE%\python_embeded\python.exe"
set "H3DIR=%BUNDLE%\ComfyUI"
set "MOSSDIR=%BUNDLE%\ComfyUI-MOSS"
set "H3LOG=%H3DIR%\user\comfyui.log"
set "MOSSLOG=E:\ShuZhidaoyan\app\data\moss_runtime.log"

rem ---- env identical to launch.py configure_runtime_environment + ensure_user_environment ----
set "PATH=%BUNDLE%\ffmpeg-8.0.1-full_build\bin;%PATH%"
if not defined PYTHONIOENCODING set "PYTHONIOENCODING=utf-8"
if not defined USERNAME if not defined USER if not defined LNAME set "USERNAME=user"
if not defined USERPROFILE set "USERPROFILE=%HOMEDRIVE%%HOMEPATH%"
if not defined TORCHINDUCTOR_CACHE_DIR set "TORCHINDUCTOR_CACHE_DIR=%TEMP%\shuziren_cache\torchinductor"
if not defined TRITON_CACHE_DIR set "TRITON_CACHE_DIR=%TEMP%\shuziren_cache\triton"

rem ---- MOSS-only env (moss_local.py ensure_runtime: depth annotator ckpts + no symlinks) ----
set "AUX_ANNOTATOR_CKPTS_PATH=%H3DIR%\custom_nodes\comfyui_controlnet_aux\ckpts"
set "AUX_USE_SYMLINKS=False"

rem ---- port probe ----
set "H3_UP=0"
set "MOSS_UP=0"
netstat -ano | findstr ":8188 " | findstr "LISTENING" >nul 2>&1 && set "H3_UP=1"
netstat -ano | findstr ":8193 " | findstr "LISTENING" >nul 2>&1 && set "MOSS_UP=1"

echo ============================================================

rem ---- 8188 H3 ----
if "%H3_UP%"=="1" goto :h3_skip
echo [8188 H3 ] starting ComfyUI, log: %H3LOG%
if not exist "%H3DIR%\user" mkdir "%H3DIR%\user"
start "SZDY-ComfyUI-H3-8188" /min cmd /c ""%PY%" "%H3DIR%\main.py" --windows-standalone-build --disable-auto-launch >> "%H3LOG%" 2>&1"
goto :h3_next
:h3_skip
echo [8188 H3 ] port already in use, skip launch
:h3_next

rem ---- 8193 MOSS ----
if "%MOSS_UP%"=="1" goto :moss_skip
echo [8193 MOSS] starting ComfyUI-MOSS, log: %MOSSLOG%
if not exist "E:\ShuZhidaoyan\app\data" mkdir "E:\ShuZhidaoyan\app\data"
start "SZDY-ComfyUI-MOSS-8193" /min cmd /c ""%PY%" "%MOSSDIR%\moss_main.py" --listen 127.0.0.1 --port 8193 --disable-auto-launch --offline --disable-manager-ui --preview-method none --base-directory "%MOSSDIR%" --models-directory "%H3DIR%\models" >> "%MOSSLOG%" 2>&1"
goto :moss_next
:moss_skip
echo [8193 MOSS] port already in use, skip launch
:moss_next

rem ---- wait ready: 8188 (up to ~5 min; ready = port LISTENING) ----
set /a N=0
:wait_h3
if "%H3_UP%"=="1" goto :h3_done
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr ":8188 " | findstr "LISTENING" >nul 2>&1 && set "H3_UP=1"
if "%H3_UP%"=="1" goto :h3_done
set /a N+=1
if %N% GTR 100 goto :h3_timeout
goto :wait_h3
:h3_timeout
echo [8188 H3 ] wait timed out, check log: %H3LOG%
goto :h3_done
:h3_done
if "%H3_UP%"=="1" echo [8188 H3 ] ready at http://127.0.0.1:8188

rem ---- wait ready: 8193 (up to ~5 min; ready = port LISTENING) ----
set /a M=0
:wait_moss
if "%MOSS_UP%"=="1" goto :moss_done
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr ":8193 " | findstr "LISTENING" >nul 2>&1 && set "MOSS_UP=1"
if "%MOSS_UP%"=="1" goto :moss_done
set /a M+=1
if %M% GTR 100 goto :moss_timeout
goto :wait_moss
:moss_timeout
echo [8193 MOSS] wait timed out, check log: %MOSSLOG%
goto :moss_done
:moss_done
if "%MOSS_UP%"=="1" echo [8193 MOSS] ready at http://127.0.0.1:8193

echo ============================================================
echo Done. Verify connectivity with:
echo   curl http://127.0.0.1:8188/system_stats
echo   curl http://127.0.0.1:5679/api/v1/canvas/local-engine/status
pause
