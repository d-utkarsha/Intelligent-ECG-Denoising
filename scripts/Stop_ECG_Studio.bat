@echo off
setlocal
title Stop Intelligent ECG Studio
powershell -NoProfile -Command "foreach ($port in 8501,8502) { Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('stopped port ' + $port + ', pid ' + $_.OwningProcess) } }"
taskkill /F /IM JLinkGDBServerCL.exe >nul 2>&1
if not errorlevel 1 echo stopped JLinkGDBServerCL
taskkill /F /IM arm-none-eabi-gdb.exe >nul 2>&1
if not errorlevel 1 echo stopped arm-none-eabi-gdb
echo Done. Ports 8501/8502 and J-Link tools are free.
pause
