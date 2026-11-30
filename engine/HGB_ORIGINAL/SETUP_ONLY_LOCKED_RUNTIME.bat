@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set PYTHONUTF8=1
set "X5_HGB_ISOLATED_PY=%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME\Scripts\python.exe"
where py >nul 2>&1
if not errorlevel 1 (
  py -3.13 -B 02_PROGRAM\setup_only_runtime.py --venv "%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME"
  exit /b %errorlevel%
)
python -B 02_PROGRAM\setup_only_runtime.py --venv "%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME"
exit /b %errorlevel%
