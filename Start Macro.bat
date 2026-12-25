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
echo First start: setting up. This downloads about 150 MB and takes a minute or two.
%PY% -m venv .venv || goto :fail
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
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
