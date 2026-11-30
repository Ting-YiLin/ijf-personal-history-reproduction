@echo off
setlocal
cd /d "%~dp0"
python run_all_four.py
exit /b %ERRORLEVEL%
