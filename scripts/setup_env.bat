@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM ============================================================
REM RK3576 Face Recognition - Windows Setup
REM ============================================================

set "SKIP_GUI=false"
set "USE_GPU=false"
set "PY_MINOR=10"

:parse_args
if "%~1"=="" goto done_parsing
if /i "%~1"=="--skip-gui" set "SKIP_GUI=true"
if /i "%~1"=="--gpu" set "USE_GPU=true"
if /i "%~1"=="--python" (
    set "PY_MINOR=%~2"
    shift
)
shift
goto parse_args
:done_parsing

echo.
echo ================================================================
echo   RK3576 Face Recognition - Windows Environment Setup
echo   Python 3.%PY_MINOR% / ONNX Runtime / PyQt5
echo ================================================================
echo.

REM ============================================================
REM Step 1: Find Python
REM ============================================================
echo [Step 1/5] Looking for Python ...

set "PYTHON_EXE="
for %%v in (3.%PY_MINOR% 3.11 3.12 3.9 3.10) do (
    if "!PYTHON_EXE!"=="" (
        where python%%v >nul 2>nul
        if !errorlevel! equ 0 (
            for /f "delims=" %%p in ('where python%%v 2^>nul') do set "PYTHON_EXE=%%p"
        )
    )
)

if "!PYTHON_EXE!"=="" (
    where python >nul 2>nul
    if !errorlevel! equ 0 (
        for /f "delims=" %%p in ('where python 2^>nul') do set "PYTHON_EXE=%%p"
    )
)

if "!PYTHON_EXE!"=="" (
    echo [ERROR] Python not found!
    echo.
    echo Please install Python 3.9~3.12 first:
    echo   1. Go to https://www.python.org/downloads/
    echo   2. Download Python 3.10.x installer
    echo   3. CHECK "Add Python to PATH" during installation
    echo   4. Re-run this script
    echo.
    pause
    exit /b 1
)

echo Found Python at: !PYTHON_EXE!
"!PYTHON_EXE!" --version
echo.

REM ============================================================
REM Step 2: Create virtual environment
REM ============================================================
echo [Step 2/5] Setting up virtual environment ...

"!PYTHON_EXE!" -m pip install --upgrade pip setuptools wheel --quiet

set "VENV_DIR=venv"
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo Virtual environment already exists: %VENV_DIR%
    set /p REBUILD="Rebuild virtual environment? [y/N]: "
    if /i "!REBUILD!"=="y" (
        rmdir /s /q "%VENV_DIR%"
        goto create_venv
    )
    echo Using existing virtual environment
    goto venv_done
)

:create_venv
"!PYTHON_EXE!" -m venv "%VENV_DIR%"
echo Virtual environment created: %VENV_DIR%

:venv_done
call "%VENV_DIR%\Scripts\activate.bat"
echo Activated: %VIRTUAL_ENV%
echo.

REM ============================================================
REM Step 3: Install Python packages
REM ============================================================
echo [Step 3/5] Installing Python packages ...

echo Installing numpy ...
pip install numpy==1.24.4 --quiet
if errorlevel 1 (
    echo [WARN] numpy install failed, trying without version pin
    pip install numpy --quiet
)

echo Installing opencv-python ...
pip install opencv-python>=4.5.0 --quiet
if errorlevel 1 (
    echo [WARN] opencv-python version constraint failed, trying latest
    pip install opencv-python --quiet
)

echo Installing onnxruntime ...
if "%USE_GPU%"=="true" (
    pip install onnxruntime-gpu>=1.15.0 --quiet
    if errorlevel 1 pip install onnxruntime-gpu --quiet
    echo   (CUDA GPU version)
) else (
    pip install onnxruntime>=1.15.0 --quiet
    if errorlevel 1 pip install onnxruntime --quiet
    echo   (CPU version)
)

if "%SKIP_GUI%"=="false" (
    echo Installing PyQt5 ...
    pip install PyQt5>=5.15.0 --quiet
    if errorlevel 1 pip install PyQt5 --quiet
    echo Installing Pillow ...
    pip install Pillow>=9.0.0 --quiet
    if errorlevel 1 pip install Pillow --quiet
) else (
    echo Skipping GUI (--skip-gui)
)

echo.
echo All packages installed.
echo.

REM ============================================================
REM Step 4: Font info
REM ============================================================
echo [Step 4/5] Font check ...
echo If Chinese characters appear as boxes in the GUI,
echo install "Noto Sans CJK SC" font from:
echo   https://github.com/googlefonts/noto-cjk/releases
echo.

REM ============================================================
REM Step 5: Verify
REM ============================================================
echo [Step 5/5] Verifying installation ...
echo.

REM --- Python version ---
python -c "import platform; print('  Python:    ', platform.python_version())"

REM --- NumPy ---
python -c "import numpy; print('  NumPy:     ', numpy.__version__)" 2>nul
if errorlevel 1 echo   NumPy:      NOT INSTALLED

REM --- OpenCV ---
python -c "import cv2; print('  OpenCV:    ', cv2.__version__)" 2>nul
if errorlevel 1 echo   OpenCV:     NOT INSTALLED

REM --- ONNX Runtime ---
python -c "import onnxruntime as ort; print('  ONNX RT:   ', ort.__version__)" 2>nul
if errorlevel 1 echo   ONNX RT:    NOT INSTALLED

REM --- PyQt5 ---
if "%SKIP_GUI%"=="false" (
    python -c "from PyQt5.QtCore import PYQT_VERSION_STR; print('  PyQt5:     ', PYQT_VERSION_STR)" 2>nul
    if errorlevel 1 echo   PyQt5:      NOT INSTALLED
)

REM --- Pillow ---
python -c "from PIL import __version__; print('  Pillow:    ', __version__)" 2>nul
if errorlevel 1 echo   Pillow:     NOT INSTALLED

echo.
echo ================================================================
echo   Setup Complete!
echo.
echo   Next steps:
echo     1. Optional - verify:  python scripts\check_env.py
echo     2. Start GUI:          python scripts\run_gui.py
echo ================================================================
echo.

pause
endlocal
