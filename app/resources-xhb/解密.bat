@echo off
chcp 65001 >nul
echo ================================================
echo  resources -> resources-xhb 解密工具
echo ================================================
echo.

cd /d "%~dp0"
python decrypt_resources.py

echo.
pause
