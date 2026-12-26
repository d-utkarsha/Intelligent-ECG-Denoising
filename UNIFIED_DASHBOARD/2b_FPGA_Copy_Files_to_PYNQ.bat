@echo off
title 2 - Copy the board files to the PYNQ-Z2 (first time only)
echo Copies app\FPGA_LIVE and app\filters to the PYNQ-Z2 at 192.168.2.99 (password: xilinx).
echo The laptop's Ethernet must be set to 192.168.2.1 / 255.255.255.0 (see 0_READ_ME_FIRST.html).
cd /d "%~dp0app"
ssh xilinx@192.168.2.99 "mkdir -p /home/xilinx/ecg_live"
scp -r FPGA_LIVE filters xilinx@192.168.2.99:/home/xilinx/ecg_live/
scp FPGA_LIVE\Run_PYNQ_Live_ECG.ipynb xilinx@192.168.2.99:/home/xilinx/jupyter_notebooks/
echo.
echo Done. Start the server on the board (see the guide, step 4), then run 3_Open_Dashboard.bat
pause
