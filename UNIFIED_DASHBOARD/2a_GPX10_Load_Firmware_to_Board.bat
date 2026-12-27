@echo off
setlocal
title 2a - Load GPX10 Firmware (Choose v1 or v4)
call :find_python
if errorlevel 1 (
  echo Python 3 is not installed or not on PATH. Install it from python.org ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
set "MODEL=%~1"
if "%MODEL%"=="" (
  echo Select GPX10 firmware to load into RAM over J-Link ^(no flash write^):
  echo   [1] v1 - Tested MX8 CNN ^(gpx10_ecg_demo.elf, original validated binary^)
  echo   [2] v4 - New Cortex-M4F v4_mlp_dsp40 + db4 125 ms + realistic N,1 noise ^(gpx10_ecg_v4.elf, to test on board^)
  echo.
  choice /c 12 /n /d 1 /t 30 /m "Press 1 or 2 (default 1 in 30s): "
  if errorlevel 2 (set "MODEL=v4") else (set "MODEL=v1")
)
echo.
echo Using: %PY%
echo Model: %MODEL%
echo Close the dashboard first ^(4_Stop_Dashboard.bat^) - the loader needs the board's COM port.
echo.
%PY% "%~dp0tools\portable_load_firmware.py" --model %MODEL%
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
