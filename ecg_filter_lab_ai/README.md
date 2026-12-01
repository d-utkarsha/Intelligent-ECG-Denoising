# ECG Filter Lab AI

AI-integrated version of the ECG Filter Lab. The original `ecg_filter_lab/` is preserved untouched.

## Overview

This lab adds automatic AI noise classification to the filter lab workflow:

1. **Load signal** from project data or upload
2. **AI classifier** (`ecg_noise_classifier_gpx10.h5`) automatically detects noise type(s): BW, PLI, EMG, MA
3. **AI routes signal** through the appropriate filter cascade:
   - BW → HPF 0.5 Hz (4th-order Butterworth)
   - PLI → Notch 50 Hz (Q=35)
   - EMG → db6 Wavelet L6 + Universal Threshold (Non-QRS)
   - MA → HPF 1.0 Hz (4th-order Butterworth)
4. **Analyze results** across 7 tabs: Time Domain, Frequency Response, QRS Zoom, Overlay, Spectrogram, Metrics, Filter Coefficients

## Folder Structure

```
ecg_filter_lab_ai/
├── app.py              # Main Streamlit app (AI integration)
├── run.py              # Launch script
├── requirements.txt    # Dependencies
├── README.md           # This file
└── utils/
    ├── __init__.py
    ├── io.py           # Signal loading (NPZ/CSV/WFDB)
    ├── filters.py      # Filter loading + AI cascade routing
    ├── plotting.py     # Plotly visualizations (7 tabs)
    └── metrics.py      # SNR/MSE/correlation/PRD
```

## How AI Integration Works

- The classifier model (`AI classification/ecg_noise_classifier_gpx10.h5`) outputs 4 independent sigmoid probabilities (one per noise class).
- Multiple classes can fire simultaneously (multi-label), which is correct for mixed-noise signals.
- The filter chain is ordered: `HPF_BW → NOTCH_PLI → EMG_WAVELET → HPF_MA`.
- When EMG is detected, the separate BW/PLI stages are skipped (the EMG wavelet pre-filter already applies HPF+Notch).
- If no class fires above threshold, the signal passes through unchanged (clean).

## Running

```bash
cd ecg_filter_lab_ai
pip install -r requirements.txt
streamlit run app.py
# OR
python run.py
```

## Reusing Existing Resources

This lab reads (does not modify):
- `AI+Filters/src/ai_classifier.py` — h5 model inference
- `AI+Filters/src/filter_bank.py` — saved filter coefficient loading
- `filters/*/outputs/*.npz` — pre-designed filter coefficients
- `dataset/python/noise_generation 3s/` — test data

## FPGA / GPX10 Note

The biquad SOS filters (HPF_BW, NOTCH_PLI, HPF_MA) map directly to fixed-point
Direct Form II transposed structures in Verilog. The CNN classifier stage would
need HLS/Verilog re-implementation for board deployment. The float64 Python
results here serve as the golden reference.