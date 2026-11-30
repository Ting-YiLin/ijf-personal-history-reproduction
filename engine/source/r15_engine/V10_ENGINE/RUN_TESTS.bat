@echo off
setlocal
cd /d "%~dp0"
if not exist "%CD%\LOCAL_TEST_TEMP" mkdir "%CD%\LOCAL_TEST_TEMP"
set "TEMP=%CD%\LOCAL_TEST_TEMP"
set "TMP=%CD%\LOCAL_TEST_TEMP"
python -m compileall -q .
if errorlevel 1 exit /b 2
python TOOLS\test_v6_adapter_equivalence.py
if errorlevel 1 exit /b 2
python TOOLS\test_v6_negative_gates.py
if errorlevel 1 exit /b 2
set "PYTHONPATH=%CD%\PROGRAMS\X5_H3\PROGRAM"
python PROGRAMS\X5_H3\PROGRAM\self_tests.py
if errorlevel 1 exit /b 2
python TOOLS\test_negative_gates.py --work "%CD%\LOCAL_TEST_TEMP\NEGATIVE_GATES"
if errorlevel 1 exit /b 2
python TOOLS\test_v10_engineering_fixes.py
if errorlevel 1 exit /b 2
python TOOLS\test_h3_v10_paired_ci.py
if errorlevel 1 exit /b 2
exit /b %ERRORLEVEL%
