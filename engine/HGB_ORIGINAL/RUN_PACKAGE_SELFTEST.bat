@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME\Scripts\python.exe" (
  set "IJF_PYTHON=%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME\Scripts\python.exe"
) else (
  set "IJF_PYTHON=python"
)
"%IJF_PYTHON%" -B 03_QA\workpack_offline_test.py
exit /b %errorlevel%
