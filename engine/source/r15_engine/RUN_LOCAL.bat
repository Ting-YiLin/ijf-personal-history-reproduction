@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (echo Usage: RUN_LOCAL.bat PRIVATE_BINDINGS.json PRIVATE_OUTPUT_DIR & exit /b 2)
if "%~2"=="" (echo Missing private output directory & exit /b 2)
python -u RUN.py --bindings "%~1" --out "%~2" --workers 2
exit /b %errorlevel%
