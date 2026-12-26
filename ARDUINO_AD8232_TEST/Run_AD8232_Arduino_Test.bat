@echo off
setlocal
title AD8232 Arduino Standalone Sensor Tester
cd /d "%~dp0"
call :find_python
if errorlevel 1 (
  echo Python 3 is not installed or not on PATH.
  pause
  exit /b 1
)
echo ============================================================
echo   AD8232 Standalone Sensor Verifier ^(via Arduino Uno/Nano^)
echo   Note: Close Arduino IDE Serial Monitor before continuing!
echo   Using: %PY%
echo ============================================================
%PY% ad8232_pc_viewer.py --plot
if errorlevel 1 (
    echo.
    echo Trying terminal-only mode...
    %PY% ad8232_pc_viewer.py
)
pause
exit /b 0

:find_python
set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 (set "PY=py -3" & exit /b 0)
python --version >nul 2>&1
if not errorlevel 1 (set "PY=python" & exit /b 0)
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe" & exit /b 0)
exit /b 1
