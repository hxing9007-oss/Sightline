@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing project environment. Run setup.bat or setup.bat cuda.
    exit /b 1
)
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m visionlab stop
exit /b %errorlevel%
