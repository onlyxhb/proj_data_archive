@echo off
setlocal
cd /d "%~dp0"
title 数智导演 前端静态服务 5173（frontend-xhb/dist，/api 代理 8765；关窗即停）
node serve_frontend.mjs
pause
