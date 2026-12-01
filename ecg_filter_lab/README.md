# ECG Filter Lab 🫀

Interactive Streamlit application for ECG signal analysis and filtering using pre-designed filters from the Intelligent ECG Denoising project.

## Features

- **Load signals** from project data (NPZ format) or upload CSV/WFDB files
- **Auto-detect noise type** from file metadata (BW, PLI, EMG, MA)
- **Apply pre-designed filters** using saved SOS coefficients from filter pipelines
- **Interactive visualizations** (Plotly): time domain, frequency response, PSD, QRS zoom
- **Quality metrics**: SNR, PRD, Correlation, MSE with interpretation
- **Filter coefficient inspection** and export

## Quick Start

```bash
cd ecg_filter_lab

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
# OR
python run.py
```

## Supported File Formats

| Format | Description |
|--------|-------------|
| **NPZ** (project standard) | Contains `noisy_ecg`, `clean_ecg`, `time`, `sampling_rate`, `noise_class`, `snr_db` |
| **CSV** | Columns: `time`, `ecg` (or `ecg1_mV`) |
| **WFDB** | PhysioNet `.dat` + `.hea` pairs (requires `wfdb` package) |

## Pre-Designed Filters

| Noise Type | Filter | Specifications |
|------------|--------|----------------|
| **BW** (Baseline Wander) | 4th-order Butterworth HPF | fc = 0.5 Hz, fs = 128 Hz, zero-phase |
| **PLI** (Power Line) | 2nd-order IIR Notch | fc = 50 Hz, Q = 35, zero-phase |
| **EMG** (Electromyographic) | db6 Wavelet L6 + Universal Threshold | Non-QRS only, QRS preserved via masking |
| **MA** (Motion Artifact) | 4th-order Butterworth HPF | fc = 1.0 Hz, zero-phase |

## Workflow

1. **Sidebar → Load Signal**: Browse project data or upload file
2. **Sidebar → Select Noise Type**: Auto-detected from metadata, or choose manually
3. **Sidebar → Load Filter & Apply**: Loads pre-designed coefficients, applies filter
4. **Tabs → Analyze Results**:
   - 📈 Time Domain: Clean / Noisy / Filtered overlay
   - 📊 Frequency Response: Filter magnitude/phase + signal PSDs
   - 🔍 Zoom: QRS morphology (2-5s window)
   - 📋 Metrics: SNR, PRD, Correlation, MSE with interpretation
   - 🔧 Filter Coefficients: SOS matrix view + download

## Project Structure

```
ecg_filter_lab/
├── app.py              # Main Streamlit app
├── run.py              # Launch script
├── requirements.txt    # Dependencies
├── README.md           # This file
└── utils/
    ├── __init__.py     # Package exports
    ├── io.py           # File loading (NPZ, CSV, WFDB)
    ├── filters.py      # Filter loading & application
    ├── plotting.py     # Plotly visualizations
    └── metrics.py      # Quality metrics computation
```

## Integration with Filter Pipelines

The app automatically finds pre-designed filter coefficients from your pipeline outputs:

- `filters/hpf/outputs/hpf_sos_coeffs.npz` → BW filter
- `filters/notch/outputs/notch_sos_coeffs.npz` → PLI filter
- `filters/emg/outputs/emg_config.npz` → EMG wavelet config
- `filters/ma/outputs/ma_sos_coeffs.npz` → MA filter

And their `filters_extracted/` counterparts.

## Extending

### Add a New Filter
1. Add filter coefficients to `utils/filters.py` `FILTER_COEFF_PATHS`
2. Implement `apply_<filter>_filter()` function if not SOS-based
3. Add entry to `apply_filter()` dispatcher
4. Add filter info to `get_filter_info()`

### Add New Visualization
1. Add function to `utils/plotting.py`
2. Import in `utils/__init__.py`
3. Add tab in `app.py`

## Requirements

- Python 3.9+
- streamlit ≥ 1.28
- plotly ≥ 5.17
- numpy ≥ 1.24
- scipy ≥ 1.11
- pandas ≥ 2.0
- pywt ≥ 1.4

Optional: `wfdb` for PhysioNet format support.

## License

Part of the Intelligent ECG Denoising project.