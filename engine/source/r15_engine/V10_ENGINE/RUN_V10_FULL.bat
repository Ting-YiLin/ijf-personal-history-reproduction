@echo off
setlocal
cd /d "%~dp0"
python -u TOOLS/run_v10_full.py
exit /b %ERRORLEVEL%
