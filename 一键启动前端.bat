@echo off
setlocal
set "TARGET=E:\ShuZhidaoyan"
cd /d "%~dp0"
set "SZY_APP_ROOT=%TARGET%pp"
set "SZY_DIST=%TARGET%pprontend-xhb\dist"
title 数智导演 前端静态服务 5173（关窗即停）
node serve_frontend.mjs
pause
