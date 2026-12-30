@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing project environment. Run setup.bat or setup.bat cuda.
    exit /b 1
)
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m pip check || exit /b 1
".venv\Scripts\python.exe" -m visionlab doctor || exit /b 1
".venv\Scripts\python.exe" -m pytest -q --live || exit /b 1
if /I "%~1"=="--experiments" (
    ".venv\Scripts\python.exe" -m visionlab evaluate all || exit /b 1
)
exit /b %errorlevel%
