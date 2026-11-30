@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME\Scripts\python.exe" (
  set "IJF_PYTHON=%USERPROFILE%\MRSP_EXT\X5_HGB_REFIT_RUNTIME\Scripts\python.exe"
) else (
  set "IJF_PYTHON=python"
)
if not defined X5_REFIT_RAW set "X5_REFIT_RAW=%USERPROFILE%\MRSP_EXT\RAW\C_X5\retailhero-uplift.zip"
if not defined X5_REFIT_MAPPING set "X5_REFIT_MAPPING=%USERPROFILE%\MRSP_EXT\BINDINGS_PREOUTCOME\C_TASK_MAPPING_PREOUTCOME.json"
if not defined X5_REFIT_OUTPUT set "X5_REFIT_OUTPUT=%USERPROFILE%\MRSP_EXT\X5_HGB_ORIGINAL_ONE_SHOT_PRIVATE_20261124"
"%IJF_PYTHON%" -B 02_PROGRAM\run_locked_refit.py --raw-zip "%X5_REFIT_RAW%" --mapping "%X5_REFIT_MAPPING%" --out "%X5_REFIT_OUTPUT%"
exit /b %errorlevel%
