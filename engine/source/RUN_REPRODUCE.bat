@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  if not defined IJF_LOCKED_PYTHON (
    python -m venv ".venv"
    if errorlevel 1 exit /b %errorlevel%
  )
)
set "PY_EXE=.venv\Scripts\python.exe"
if defined IJF_LOCKED_PYTHON set "PY_EXE=%IJF_LOCKED_PYTHON%"
if not exist "%PY_EXE%" (
  echo Configured Python executable was not found: "%PY_EXE%"
  exit /b 4
)
"%PY_EXE%" -B verify_environment.py >nul 2>&1
if errorlevel 1 (
  if defined IJF_LOCKED_PYTHON (
    "%PY_EXE%" -B verify_environment.py
    exit /b 4
  )
  "%PY_EXE%" -m pip install -r "requirements-lock.txt"
  if errorlevel 1 exit /b %errorlevel%
)
"%PY_EXE%" -B verify_environment.py
if errorlevel 1 exit /b %errorlevel%
"%PY_EXE%" -B reproduce.py %*
exit /b %errorlevel%
