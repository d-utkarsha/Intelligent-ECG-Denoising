@echo off
setlocal
title 3 - ECG Studio dashboard (keep this window open)
call :find_python
if errorlevel 1 (
  echo Python 3 is not installed or not on PATH. Install it from python.org ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
%PY% -c "import streamlit" >nul 2>&1
if errorlevel 1 (
  echo Streamlit is not installed in %PY%. Run 1_Install_Python_Packages.bat first.
  pause
  exit /b 1
)
set "ECG_PLATFORM=ALL"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
cd /d "%~dp0app\UNIFIED_DASHBOARD"
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo Dashboard is already running - opening it in the browser.
  start "" http://localhost:8501
  timeout /t 3 >nul
  exit /b 0
)
echo Starting the ECG Studio dashboard at http://localhost:8501 ...
echo Using: %PY%
echo The browser opens by itself in a few seconds. CLOSE THIS WINDOW to stop the dashboard.
start "" /b cmd /c "ping -n 6 127.0.0.1 >nul & start "" http://localhost:8501"
%PY% -m streamlit run app.py --server.headless true --server.port 8501
echo.
echo Dashboard stopped. If it closed at once: run 1_Install_Python_Packages.bat first.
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
