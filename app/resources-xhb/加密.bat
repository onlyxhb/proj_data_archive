@echo off
chcp 65001 >nul
echo ================================================
echo  resources-xhb -> resources 加密工具
echo ================================================
echo.

cd /d "%~dp0"
python encrypt_resources.py

echo.
pause
