#!/bin/bash
# One-time setup on PYNQ-Z2 so arm_live_server.py starts safely after boot
set -e

SERVICE_FILE="/etc/systemd/system/ecg-live-fpga.service"
cat << 'EOF' | sudo tee "$SERVICE_FILE" > /dev/null
[Unit]
Description=PYNQ-Z2 Live ECG XADC + FPGA + AI Stream Server
After=network-online.target bootpy.service
Wants=network-online.target
StartLimitIntervalSec=120
StartLimitBurst=3

[Service]
Type=simple
User=root
WorkingDirectory=/home/xilinx/ecg_live/FPGA_LIVE
ExecStartPre=/bin/sleep 2
ExecStart=/bin/bash /home/xilinx/ecg_live/FPGA_LIVE/start_board.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

# Disable PYNQ's default boot.py BaseOverlay animation so it cannot waste ~90s
# or overwrite ecg_live_system.bit mid-run. (Re-enable with: sudo systemctl enable bootpy.service)
sudo systemctl disable --now bootpy.service || true
# Stop haveged crash-loop on Linux 6.6 (prevents apport 36% CPU spikes)
sudo systemctl disable --now haveged.service || true

sudo systemctl daemon-reload
sudo systemctl enable ecg-live-fpga.service
sudo systemctl restart ecg-live-fpga.service
echo "Installed & started ecg-live-fpga.service (bootpy disabled for clean fast boot)!"
sudo systemctl status ecg-live-fpga.service --no-pager -l | head -n 20
