@echo off
setlocal
title Load GPX10 Demo Firmware (Choose v1 MX8 or v4 DSP40-MLP)
call "%~dp0..\UNIFIED_DASHBOARD\2a_GPX10_Load_Firmware_to_Board.bat" %~1
