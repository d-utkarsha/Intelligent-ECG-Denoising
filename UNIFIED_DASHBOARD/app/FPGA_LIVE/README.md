# FPGA_LIVE — Real-Time Electrode + AD8232 + PYNQ-Z2 ECG Denoising System

A self-contained real-time ECG acquisition, AI noise classification, and FPGA cascaded denoising pipeline built for **PYNQ-Z2 (`xc7z020clg400-1`)** + **AD8232 ECG AFE**.

## End-to-End Flow

```
3-Lead Electrodes (RA, LA, RL)
        │
        ▼
AD8232 Analog Front-End (3.3V powered, ~1100x gain, 1.65V bias)
        │  OUTPUT -> Arduino A0 (E17/D18, XADC VAUX1)
        │  LO- / LO+ -> Arduino AR2 (U13) / AR3 (V13)
        ▼
PYNQ-Z2 FPGA Fabric (PL @ 50 MHz)
  ├── xadc_sampler_128hz.v : 256x oversampled XADC DRP reader @ exact 128 Hz -> Q1.15
  ├── top_ecg_denoise.v    : Continuous cascaded biquads (HPF_BW -> NOTCH_PLI -> HPF_MA)
  └── sample_fifo_sync.v   : 256-sample hardware FIFO storing aligned (x_raw, y_filt, flags)
        │  AXI4-Lite MMIO (0xEC610001)
        ▼
PYNQ-Z2 ARM Cortex-A9 (PS) — arm_live_server.py
  ├── Drains PL FIFO continuously
  ├── Runs Pure-NumPy 1D-CNN AI every 0.5 s on sliding 384-sample (3s) window
  ├── Dynamically enables HPF_BW / NOTCH_PLI / HPF_MA on PL without resetting filter state
  ├── Runs QRS-preserving db6 EMG Wavelet when EMG is detected
  └── Streams JSON packets via HTTP SSE (/stream)
        │  Ethernet (http://192.168.2.99:5050)
        ▼
Laptop Live ECG Lab UI — laptop_live_ui.py + web/index.html
  └── Top/Bottom 128 Hz Oscilloscope, Overlay, Live FFT (0–64 Hz), Lead-Off Alarm,
      AI Probabilities, Heart Rate (BPM), No-Reference Suppression Metrics, Save .npz/.csv
```

## Quick Start

### 1. Test Immediately on Laptop (Live Simulator Mode)
```powershell
python FPGA_LIVE/laptop_live_ui.py --port 8000
```
Open **http://127.0.0.1:8000** in your browser. Use the **Simulator Noise Injector** on the left to toggle `BW`, `PLI 50 Hz`, `EMG`, `MA`, and `Lead-Off` and watch the AI + FPGA filters adapt in real time.

### 2. Full Hardware Setup, Build & Verification
Follow **[SETUP_AND_VERIFY_GUIDE.md](SETUP_AND_VERIFY_GUIDE.md)** step by step.
