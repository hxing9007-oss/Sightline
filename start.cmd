@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing project environment. Run setup.bat or setup.bat cuda.
    exit /b 1
)
set "PYTHONUTF8=1"
if /I "%~1"=="--no-browser" (
    ".venv\Scripts\python.exe" -m visionlab serve
) else (
    ".venv\Scripts\python.exe" -m visionlab serve --open
)
exit /b %errorlevel%
