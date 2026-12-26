@echo off
setlocal
title 1 - Install Python packages
call :find_python
if errorlevel 1 (
  echo Python 3 is not installed or not on PATH. Install it from python.org ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
echo Using: %PY%
echo Installing the dashboard's Python packages ^(needs internet once^) ...
%PY% -m pip install --upgrade pip
%PY% -m pip install -r "%~dp0requirements.txt"
echo.
echo Done. Next: 3_Open_Dashboard.bat ^(GPX10: run 2a first; FPGA: 2b once, then start the board server^).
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
