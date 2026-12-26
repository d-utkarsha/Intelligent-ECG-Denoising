# GPX10_LIVE — Intelligent ECG Denoising on Cranium (`CRTPRO`)

Ultra-low-power, closed-loop ECG noise classification and adaptive filtering architecture targeting **Ambient Scientific GPX10PRO (`Cranium CRTPRO`)**, benchmarked directly against **`FPGA_LIVE` (PYNQ-Z2, `1.666 W`)**.

## Directory Map
- **`ai/`** — Dataset cache builder (`prepare_v3_dataset.py`), patient-disjoint `v3` SeparableConv1D trainer (`train_gpx10_v3.py`), hybrid evaluation (`eval_v3_hybrid.py`), compiler-validated `.h5`, pure-NumPy `.npz` weights, and `v3_eval_report.json`.
- **`firmware/`** — Modular ARM Cortex-M4F + AON firmware (`gpx10_ecg_config.h`, `dsp_biquad_q15.{h,c}`, `closed_loop_ai.{h,c}`, `ecg_hardware_io.{h,c}`, `main.c`) and ready-to-import `eclipse_project/`.
- **`host/`** — `gpx10_live_core.py` (COM7/BLE Win32 telemetry streamer + bit-accurate Q1.15/CNN-v3/FFT/Closed-Loop engine).
- **`benchmarks/`** — `compare_fpga_vs_gpx10.py` & `comparison_results.json`.
- **`tests/`** — `test_gpx10_pipeline.py` automated verification suite.
- **`../UNIFIED_DASHBOARD/`** — Clean Streamlit studio with **`Dataset Lab`**, **`FPGA (PYNQ-Z2)`**, and **`GPX10 (Cranium CRTPRO)`** modes (`streamlit run UNIFIED_DASHBOARD/app.py`).

See [SETUP_AND_VERIFY_GUIDE.md](SETUP_AND_VERIFY_GUIDE.md) for wiring, jumpers, pin locations, and bring-up steps.
