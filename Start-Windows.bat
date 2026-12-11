@echo off
setlocal
echo Starting Hard Hat Check...
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv .venv
  ) else (
    py -3.12 -m venv .venv
    if errorlevel 1 py -3.11 -m venv .venv
  )
  if errorlevel 1 goto :failed
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\helmet-v2-installed" (
  "%PY%" -c "import torch, torchvision" >nul 2>nul
  if errorlevel 1 (
    echo Installing the CPU model runtime. This may take a few minutes.
    "%PY%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto :failed
  )
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto :failed
  echo ready> ".venv\helmet-v2-installed"
)
echo Open http://127.0.0.1:8501 if your browser does not open automatically.
"%PY%" app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Could not start. Make sure Python 3.12 ^(or 3.11^) and internet access are available.
pause
exit /b 1
