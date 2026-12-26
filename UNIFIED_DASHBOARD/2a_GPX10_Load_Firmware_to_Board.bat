@echo off
setlocal
title 2a - Load the demo firmware into the GPX10 board
call :find_python
if errorlevel 1 (
  echo Python 3 is not installed or not on PATH. Install it from python.org ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
echo Using: %PY%
echo Loads firmware\gpx10_ecg_demo.elf into the board's RAM over J-Link ^(no flash write^) and checks it runs.
echo Close the dashboard first ^(4_Stop_Dashboard.bat^) - the loader needs the board's COM port.
echo.
%PY% "%~dp0tools\portable_load_firmware.py"
echo.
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
