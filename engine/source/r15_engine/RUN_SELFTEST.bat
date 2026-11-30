@echo off
cd /d "%~dp0"
python -u SELFTEST.py
exit /b %errorlevel%
