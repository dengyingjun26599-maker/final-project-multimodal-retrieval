@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto ready
if exist "..\..\work\env\Scripts\python.exe" (
  set "PY=..\..\work\env\Scripts\python.exe"
  goto ready
)
python -m venv .venv || goto fail
:ready
"%PY%" -c "import fastapi,uvicorn,numpy,PIL,matplotlib,multipart" 2>nul
if errorlevel 1 "%PY%" -m pip install -r requirements.txt
if not exist openclip.npz (
  echo Copy the complete P4 openclip.npz into this folder.
  goto fail
)
if not exist gallery-custom.npz (
  "%PY%" -B gallery.py custom/gallery.json || goto fail
)
if not exist gallery.npz (
  "%PY%" -B gallery.py || goto fail
)
echo Open http://127.0.0.1:8000 after startup. Press Ctrl+C to stop.
"%PY%" -B -m uvicorn app:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
