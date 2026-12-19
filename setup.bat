@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto fail
if /I "%~1"=="cuda" (
  "%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 torchvision==0.24.1+cu128 || goto fail
)
"%PY%" -m pip install -c requirements-win.lock -r requirements-dev.txt || goto fail
"%PY%" -m visionlab prepare --dataset || goto fail
"%PY%" -m visionlab export || goto fail
"%PY%" -m visionlab doctor || goto fail
echo Setup complete. Run start.bat to open the workbench.
exit /b 0
:fail
echo Setup failed. See the error above.
pause
exit /b 1
