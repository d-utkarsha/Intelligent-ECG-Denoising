#!/bin/bash
# Start PYNQ-Z2 Live ECG Server with full PYNQ venv + XRT environment
set -e
if [ -f /etc/profile.d/pynq_venv.sh ]; then
    source /etc/profile.d/pynq_venv.sh
fi
if [ -f /etc/profile.d/xrt_setup.sh ]; then
    source /etc/profile.d/xrt_setup.sh
fi
cd /home/xilinx/ecg_live/FPGA_LIVE
exec python3 arm_live_server.py --port 5050
