# Intelligent Low-Power ECG Denoising (GPX10PRO · PYNQ-Z2 FPGA · Edge AI)

Closed-loop, on-chip AI-gated ECG denoising system targeting ultra-low-power wearable silicon (**Ambient Scientific GPX10PRO / Cranium CRTPRO**, DigAn® compute-in-memory) and benchmarked against **Digilent PYNQ-Z2 (Zynq-7020)**, complete with a unified real-time **Streamlit Studio**, realistic noise simulator, proof recordings, and formal PDF reports.

---

## Architecture Overview

```
3-Lead Skin Electrodes (RA / LA / RL) → AD8232 AFE (3.3 V, 170 µA, ~0.5–40 Hz)
   │
   ▼  (GPX10PRO: 10 kΩ inline + on-board R704/C143  |  PYNQ-Z2: 22 kΩ / 10 kΩ divider ≤1.0 V)
SAR ADC / XADC (128 Hz, Lead-Off LO+/LO- Lock)
   │
   ▼
[AI Noise Classifier — 3 s window (384 samples), multi-label sigmoid]
   ├── BW  (Baseline Wander, <0.5 Hz)
   ├── EMG (Muscle Noise, bursty >20 Hz)
   ├── PLI (Power-Line Interference, 50 Hz)
   └── MA  (Motion Artifact, 0.5–2.3 Hz + steps)
   │
   ▼  (zero-filter bypass when clean · closed-loop Q12 → Q4 notch widening)
[Mutually Exclusive AI-Gated Filter Cascade]
   ├── Clean bypass : DC blocker only (1 MAC/sample, 0 ms delay)
   ├── BW / MA      : 2nd-order Butterworth HPF (0.50 Hz / 0.67 Hz; MA subsumes BW)
   ├── PLI          : 2nd-order 50 Hz IIR notch (Q12 default / Q4 closed-loop wide)
   └── EMG          : QRS-protected streaming wavelet denoiser
                      • Optimized v4: db4 (N=32, H=8, 125 ms delay, ~18 MACs/sample)
                      • GPX10 demo  : db6 (N=96, H=16, 312.5 ms delay, ~36 MACs/sample)
```

---

## Key Results (Strictly Patient-Disjoint Test Set)

MIT-BIH NSRDB + NSTDB split: **Train = 12 patients (5,460 win) | Val = 3 patients (1,470 win) | Test = 3 unseen patients (`19093`, `19140`, `19830` — 1,680 win)**.  
All thresholds and fusion weights were tuned strictly on `Val` and evaluated once on `Test`.

### 1. AI Noise Classifiers (Unseen Patients)
Source: [`benchmarks/paper_ai_comparison.csv`](benchmarks/paper_ai_comparison.csv) & [`GPX10_LIVE/ai/v4_eval_report.json`](GPX10_LIVE/ai/v4_eval_report.json).

| Model | Params | MACs | vs `v1` MACs | Macro-F1 | Macro-AUC | Exact All-4 | BW AUC | EMG AUC | PLI AUC | MA AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v1_cnn_mx8`** *(on-board MX8 demo)* | 22,636 | 1,284,224 | 1.0× | 0.1485 | 0.5785 | 9.8% | 0.529 | 0.579 | 0.642 | 0.565 |
| **`v3_sepcnn`** *(SeparableConv1D)* | 13,816 | 278,720 | 4.6× fewer | 0.7183 | 0.7662 | 16.1% | 0.625 | 0.623 | 0.998 | **0.819** |
| **`v4_mlp_dsp40`** *(40 DSP+db4+Burst)* | **4,836** | **4,736** | **271.2× fewer** | **0.7248** | **0.7902** | **24.2%** | **0.741** | 0.685 | **1.000** | 0.735 |
| **`v4_fuse_dsp40_v3`** *(late fusion)* | 18,652 | 283,456 | 4.5× fewer | **0.7409** | **0.8084** | 23.9% | 0.735 | **0.690** | **1.000** | 0.808 |

* **Default in Dataset Lab:** `v4_mlp_dsp40` (4.7 KB INT8, **271.2× fewer MACs** than `v1`, exported C header at [`GPX10_LIVE/firmware/inc/gpx10_v4_mlp_weights.h`](GPX10_LIVE/firmware/inc/gpx10_v4_mlp_weights.h)).
* **Live hardware switch:** Both **FPGA** and **GPX10** dashboard tabs default safely to **`v1`** (currently compiled into `gpx10_ecg_demo.elf`) with a live toggle to **`v4_mlp_dsp40`** (ARM server on FPGA; side-by-side PC shadow check on GPX10 before flashing).

### 2. Denoising Quality, Compute & Clinical R-Peak Utility (48 Unseen Runs)
3 unseen patients × 8 noise scenarios (`BW`, `EMG`, `PLI`, `MA`, `BW+PLI`, `BW+EMG`, `BW+MA`, `ALL_4`) × 2 SNRs (`6 dB`, `12 dB`). Noisy input baseline: **R-Peak F1 = 0.937**, **HR Error = 1.22 BPM**.  
Source: [`benchmarks/paper_denoising_summary.csv`](benchmarks/paper_denoising_summary.csv).

| Mode | Cascade | Mean MACs/smp | Delay (ms) | SNR Gain (dB) | Spec SNR Gain (dB) | Corr | PRD (%) | R-Peak F1 | HR Err (BPM) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Causal (real-time)** | **`Optimized_v4_db4`** | **23.05** | **125.0** | -3.43 | **+9.23** | 0.747 | 68.8 | **0.925** | **1.80** |
| **Causal (real-time)** | `GPX10_db6` | 38.79 | 312.5 | -3.40 | +9.36 | 0.749 | 68.6 | 0.927 | 1.40 |
| **Causal (real-time)** | `Fixed_AlwaysOn` | 33.00 | 35.0 | -6.17 | +7.26 | 0.575 | 89.7 | 0.882 | 2.83 |
| **Causal (real-time)** | `FPGA_Q214` | 43.96 | 23.0 | -6.86 | -3.23 | 0.298 | 99.4 | 0.701 | 12.65 |
| **Zero-phase (offline)** | **`Optimized_v4_db4`** | **23.05** | 0.0 | **+7.68** | **+10.27** | **0.974** | **20.6** | **0.946** | **1.40** |
| **Zero-phase (offline)** | `GPX10_db6` | 38.79 | 0.0 | +7.69 | +10.27 | 0.974 | 20.6 | 0.935 | 1.63 |
| **Zero-phase (offline)** | `Fixed_AlwaysOn` | 33.00 | 0.0 | +4.54 | +5.02 | 0.965 | 27.0 | 0.944 | 1.18 |
| **Zero-phase (offline)** | `FPGA_Q214` | 43.96 | 0.0 | -1.97 | -1.23 | 0.788 | 58.6 | 0.738 | 8.26 |

* **`Optimized_v4_db4`** cuts filter compute by **40.6%** vs `GPX10_db6`, **47.6%** vs `FPGA_Q214`, and **30.2%** vs `Fixed_AlwaysOn`, and reduces EMG delay **2.5×** (`125 ms` vs `312.5 ms`).

### 3. Hardware Footprint
* **GPX10PRO (Cranium CRTPRO):** 10× MX8 DigAn® AI cores (SRAM analog MACs, `<80 µW` Always-On AI domain per product brief), ARM Cortex-M4F, 256-pt AON FFT, 2 MB L1 + 120 KB L0 cache. Current `gpx10_ecg_demo.elf` runs `v1` on MX8 @ 48 MHz (264 ms, 3/3 self-test pass, ~0.60 mW duty-cycle chip est. + 0.56 mW AD8232). Measure J5/J3 rails for final bench power.
* **PYNQ-Z2 (Zynq-7020, Vivado routed):** 1,422 Slice LUTs (2.67%), 993 FFs (0.93%), 24 DSP48E1 (10.91%), 1.666 W total on-chip (1.518 W PS7, 0.139 W static — *Low confidence*, no SAIF).

---

## Quick Start (Windows)

Double-click from [`scripts/`](scripts/):
1. **`scripts\Open_ECG_Studio.bat`** — launches the unified dashboard at `http://localhost:8501` (`Dataset Lab` · `FPGA (PYNQ-Z2)` · `GPX10 (Cranium CRTPRO)`).
2. **`scripts\Load_GPX10_Firmware.bat`** — loads `UNIFIED_DASHBOARD/firmware/gpx10_ecg_demo.elf` into GPX10PRO RAM over J-Link.
3. **`scripts\Deploy_FPGA_to_PYNQ.bat`** — copies bitstream & ARM server to the PYNQ-Z2 (`192.168.2.99`).
4. **`scripts\Stop_ECG_Studio.bat`** — stops dashboard servers (`8501`/`8502`) and frees J-Link/COM ports.

First-time package install (e.g., `pyserial` for live COM telemetry): run `UNIFIED_DASHBOARD\1_Install_Python_Packages.bat`.

---

## Reports, Circuit Guides & Proof Recordings

* **Flagship Master Report (11 pages, GPX10-focused, includes cropped photos, video frames & live dashboard screenshots):** [`Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf`](Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf)
* **Platform Guides & Engineering Reports:**
  * [`GPX10_LIVE/GPX10_Complete_Setup_and_Circuit_Guide.pdf`](GPX10_LIVE/GPX10_Complete_Setup_and_Circuit_Guide.pdf) · [`GPX10_LIVE/GPX10_Engineering_Report.pdf`](GPX10_LIVE/GPX10_Engineering_Report.pdf)
  * [`FPGA_LIVE/FPGA_Complete_Setup_and_Circuit_Guide.pdf`](FPGA_LIVE/FPGA_Complete_Setup_and_Circuit_Guide.pdf) · [`FPGA_LIVE/FPGA_Engineering_Report.pdf`](FPGA_LIVE/FPGA_Engineering_Report.pdf)
  * [`UNIFIED_DASHBOARD/Dataset_and_Dashboard_Report.pdf`](UNIFIED_DASHBOARD/Dataset_and_Dashboard_Report.pdf)
* **Proof Media & Videos:** Organized in `GPX10_LIVE/proof/`, `FPGA_LIVE/proof/`, `UNIFIED_DASHBOARD/proof/`, and mirrored in root [`Recordings/`](Recordings/).

---

## Reproduce Training, Benchmarks, Screenshots & PDFs

```bash
# Train v4_mlp_dsp40 (4,736 MACs) & evaluate v4_fuse_dsp40_v3
python GPX10_LIVE/ai/train_gpx10_v4.py

# Regenerate C weights header, AI table, and 384-row unseen-patient denoising + R-peak tables
python benchmarks/run_paper_benchmark.py

# Regenerate 300-DPI benchmark/noise/telemetry figures
python benchmarks/generate_proof_figures.py

# Capture live Streamlit dashboard screenshots (via Chrome CDP)
python benchmarks/capture_dashboard_screenshots.py

# Rebuild flagship master report & per-folder PDFs
python benchmarks/build_master_report.py
python benchmarks/build_all_pdfs.py
```

---

## Repository Map

| Path | Description |
|---|---|
| `UNIFIED_DASHBOARD/` | Active Streamlit studio (`Dataset Lab`, `FPGA`, `GPX10`), `realistic_noise.py`, `optimized_cascade.py`, `v4_classifier.py`, firmware `.elf/.bin`, and J-Link loader |
| `GPX10_LIVE/` | `v3`/`v4` trainers & weights, C header (`gpx10_v4_mlp_weights.h`), datasheets, circuit/wiring diagrams, proof media, and GPX10 PDFs |
| `FPGA_LIVE/` | PYNQ-Z2 tests, lab photos/video, proof media, and FPGA PDFs |
| `benchmarks/` | Paper CSVs, JSONs, 300-DPI figures, cropped photos, dashboard screenshots, and generator scripts |
| `Recordings/` | Mirror of all dashboard screenshots, cropped photos, extracted video frames, demo videos, and `.bin` captures |
| `scripts/` | Windows `.bat` convenience launchers |
| `docs/` | Documentation index (`INDEX.md`) and archived earlier PDF reports (`archive_reports/`) |
| `ARDUINO_AD8232_TEST/` | Standalone AD8232 sensor verification sketch & viewer |
| `LICENSE` | MIT License |

*(Raw datasets, SDK installers, signed local docs in `synopsis/`, videos, and build caches are excluded via `.gitignore`.)*
