@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\ready.txt" goto :run

set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python is not installed.
    echo Get Python 3.12 from https://www.python.org/downloads/windows/
    echo In the installer, tick "Add python.exe to PATH". Then open this file again.
    goto :fail
)
echo First start: setting up. This downloads a few hundred MB and takes a few minutes.
%PY% -m venv .venv || goto :fail
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
where nvidia-smi >nul 2>&1 || goto :ready
echo.
echo An NVIDIA graphics card was found. It can read the screen about 5 times faster,
echo but needs about 2.5 GB more. Without an answer it is skipped after 60 seconds.
choice /c YN /t 60 /d N /m "Install graphics card support"
if errorlevel 2 goto :ready
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check torch==2.16.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple || echo That did not work - continuing without it.
:ready
echo ok> ".venv\ready.txt"
:run
if "%~1"=="setup" exit /b 0
".venv\Scripts\python.exe" main.py || goto :fail
exit /b 0
:fail
echo.
echo Something went wrong - see the message above.
pause
exit /b 1
