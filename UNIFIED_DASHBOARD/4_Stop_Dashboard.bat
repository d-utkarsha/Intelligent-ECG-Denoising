@echo off
setlocal
title 4 - Stop the ECG Studio dashboard
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('stopped dashboard, pid ' + $_.OwningProcess) }"
taskkill /F /IM JLinkGDBServerCL.exe >nul 2>&1
if not errorlevel 1 echo stopped JLinkGDBServerCL
taskkill /F /IM arm-none-eabi-gdb.exe >nul 2>&1
if not errorlevel 1 echo stopped arm-none-eabi-gdb
echo Done. The board keeps running its firmware; its COM port is free now.
pause
