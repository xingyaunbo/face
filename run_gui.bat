@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   智能门禁打卡系统 - 门禁终端
echo ============================================

set PYTHON=C:\Users\hp\anaconda3\python.exe
if not exist "%PYTHON%" set PYTHON=python

"%PYTHON%" scripts\run_gui.py
pause
