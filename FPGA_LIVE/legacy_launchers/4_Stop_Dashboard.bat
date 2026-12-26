@echo off
title 4 - Stop the FPGA dashboard
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8502 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('stopped dashboard, pid ' + $_.OwningProcess) }"


echo Done.
pause
