@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   智能门禁打卡系统 - Web 管理后台
echo   默认管理员: admin / admin123
echo   访问地址: http://localhost:5000
echo ============================================

REM 优先用 anaconda 的 python（有 Flask），否则用系统 python
set PYTHON=C:\Users\hp\anaconda3\python.exe
if not exist "%PYTHON%" set PYTHON=python

"%PYTHON%" admin\app.py
pause
