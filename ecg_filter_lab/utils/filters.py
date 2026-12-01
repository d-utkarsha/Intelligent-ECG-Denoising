#!/usr/bin/env python3
"""
====================================================================
Filter Utilities — Load pre-designed coefficients & apply filters
====================================================================
"""

import numpy as np
from scipy import signal
from pathlib import Path
from typing import Dict, Any, Optional
import pywt

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

def cache_data(func):
    """Decorator that uses st.cache_data if streamlit available, else no-op."""
    if HAS_STREAMLIT:
        return st.cache_data(func)
    return func

def cache_resource(func):
    """Decorator that uses st.cache_resource if streamlit available, else no-op."""
    if HAS_STREAMLIT:
        return st.cache_resource(func)
    return func


# ============================================================
# FILTER COEFFICIENT PATHS
# ============================================================

FILTER_COEFF_PATHS = {
    'BW': [
        "filters/hpf/outputs/hpf_sos_coeffs.npz",
        "filters_extracted/hpf/outputs/hpf_sos_coeffs.npz",
    ],
    'PLI': [
        "filters/notch/outputs/notch_sos_coeffs.npz",
        "filters_extracted/notch/outputs/notch_sos_coeffs.npz",
    ],
    'EMG': [
        "filters/emg/outputs/emg_config.npz",
        "filters_extracted/emg/outputs/emg_config.npz",
    ],
    'MA': [
        "filters/ma/outputs/ma_sos_coeffs.npz",
        "filters_extracted/ma/outputs/ma_sos_coeffs.npz",
    ],
    'MOTION_ARTIFACT': [
        "filters/ma/outputs/ma_sos_coeffs.npz",
        "filters_extracted/ma/outputs/ma_sos_coeffs.npz",
    ],
}


# ============================================================
# LOAD PRE-DESIGNED FILTER COEFFICIENTS
# ============================================================

@cache_resource
def load_filter_coeffs(noise_type: str, project_root: Path) -> Optional[Dict[str, Any]]:
    """
    Load pre-designed filter coefficients for a noise type.
    Returns dict with 'sos' and metadata, or None if not found.
    """
    noise_type = noise_type.upper()

    if noise_type not in FILTER_COEFF_PATHS:
        return None

    for rel_path in FILTER_COEFF_PATHS[noise_type]:
        full_path = project_root / rel_path
        if full_path.exists():
            try:
                data = np.load(full_path, allow_pickle=True)
                result = dict(data)
                # Ensure SOS is float array
                if 'sos' in result:
                    result['sos'] = np.asarray(result['sos'], dtype=float)
                return result
            except Exception as e:
                print(f"Error loading {full_path}: {e}")
                continue

    return None


# ============================================================
# APPLY SOS FILTER (Zero-Phase)
# ============================================================

def apply_sos_filter(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Apply SOS filter with zero-phase filtering (filtfilt).
    """
    x = np.asarray(x, dtype=float)
    return signal.sosfiltfilt(sos, x)


# ============================================================
# EMG WAVELET FILTER (Special - uses wavelet, not SOS)
# ============================================================

def apply_emg_wavelet_filter(
    ecg: np.ndarray,
    fs: float = 128.0,
    wavelet: str = 'db6',
    level: int = 6,
    qrs_window_ms: int = 100
) -> np.ndarray:
    """
    Apply EMG wavelet filter (db6 + universal threshold on non-QRS).
    This replicates the EMG pipeline filter.
    """
    ecg = np.asarray(ecg, dtype=float)

    # 1. Pre-filter: HPF 0.5Hz + Notch 50Hz for cleaner R-peak detection
    sos_hpf = signal.butter(4, 0.5/(fs/2), btype='high', output='sos')
    b, a = signal.iirnotch(50, 35, fs)
    sos_notch = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])
    sos_pre = np.vstack([sos_hpf, sos_notch])

    x = signal.sosfiltfilt(sos_pre, ecg)

    # 2. Detect R-peaks (Pan-Tompkins)
    r_peaks = detect_r_peaks(x, fs)

    # 3. Create QRS mask
    mask = create_qrs_mask(r_peaks, len(x), qrs_window_ms, fs)

    # 4. Zero out QRS regions
    non_qrs = x.copy()
    non_qrs[mask] = 0

    # 5. Wavelet decomposition
    coeffs = pywt.wavedec(non_qrs, wavelet, level=level)
    cA, details = coeffs[0], coeffs[1:]

    # 6. Universal threshold (Donoho-Johnstone)
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2 * np.log(len(d))) for s, d in zip(sigmas, details)]

    # 7. Soft threshold
    thresholded = [pywt.threshold(d, t, mode='soft') for d, t in zip(details, thresholds)]

    # 8. Reconstruct denoised non-QRS
    denoised_non_qrs = pywt.waverec([cA] + thresholded, wavelet)

    # Handle length mismatch
    if len(denoised_non_qrs) > len(x):
        denoised_non_qrs = denoised_non_qrs[:len(x)]
    elif len(denoised_non_qrs) < len(x):
        denoised_non_qrs = np.pad(denoised_non_qrs, (0, len(x) - len(denoised_non_qrs)))

    # 9. Combine: denoised non-QRS + original pre-filtered QRS
    result = denoised_non_qrs.copy()
    result[mask] = x[mask]

    return result


def detect_r_peaks(ecg: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """Pan-Tompkins R-peak detection."""
    sos_bp = signal.butter(2, [5.0/(fs/2), 15.0/(fs/2)], btype='band', output='sos')
    filtered = signal.sosfiltfilt(sos_bp, ecg)
    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    window_len = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(window_len)/window_len, mode='same')
    init_len = int(2 * fs)
    threshold = 0.5 * np.max(integrated[:init_len]) if len(integrated) > init_len else 0.5 * np.max(integrated)
    peaks = []
    refractory = int(0.2 * fs)
    last_peak = -refractory
    for i in range(1, len(integrated)-1):
        if integrated[i] > integrated[i-1] and integrated[i] > integrated[i+1]:
            if integrated[i] > threshold and i - last_peak >= refractory:
                peaks.append(i)
                last_peak = i
    return np.array(peaks)


def create_qrs_mask(r_peaks: np.ndarray, signal_len: int, window_ms: int = 100, fs: float = 128.0) -> np.ndarray:
    """Create QRS mask: ±window_ms around each R-peak."""
    mask = np.zeros(signal_len, dtype=bool)
    half_window = int(window_ms / 1000 * fs)
    for r in r_peaks:
        start = max(0, r - half_window)
        end = min(signal_len, r + half_window)
        mask[start:end] = True
    return mask


# ============================================================
# MA FILTER (Morphology + LMS - from parallel_bank)
# ============================================================

def apply_ma_filter(ecg: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """
    Apply MA filter: Morphological baseline removal + Adaptive LMS.
    Replicates parallel_bank/filters.py combined_ma_filter.
    """
    from scipy.ndimage import grey_erosion, grey_dilation

    ecg = np.asarray(ecg, dtype=float)

    # Stage 1: Morphological baseline removal
    se_len = int(0.2 * fs)
    opened = grey_dilation(grey_erosion(ecg, size=se_len), size=se_len)
    closed = grey_erosion(grey_dilation(ecg, size=se_len), size=se_len)
    baseline = (opened + closed) / 2
    stage1 = ecg - baseline

    # Stage 2: Adaptive LMS for residual
    delay = int(0.1 * fs)
    n = len(stage1)
    ref = np.roll(stage1, delay)
    ref[:delay] = 0

    filter_len = 64
    mu = 0.01
    w = np.zeros(filter_len)
    y = np.zeros(n)
    e = np.zeros(n)

    for i in range(filter_len, n):
        x_vec = ref[i-filter_len:i][::-1]
        y[i] = np.dot(w, x_vec)
        e[i] = stage1[i] - y[i]
        w += 2 * mu * e[i] * x_vec

    return e


# ============================================================
# UNIFIED APPLY FUNCTION
# ============================================================

def apply_filter(noise_type: str, ecg: np.ndarray, fs: float = 128.0, project_root: Path = None) -> np.ndarray:
    """
    Apply the appropriate filter for a noise type.
    Uses pre-designed SOS coefficients where available,
    or replicates the filter algorithm for EMG/MA.
    """
    noise_type = noise_type.upper()

    if noise_type in ['BW', 'PLI']:
        # These use pre-designed SOS filters
        if project_root is None:
            raise ValueError("project_root required for BW/PLI filters")
        coeffs = load_filter_coeffs(noise_type, project_root)
        if coeffs is None:
            raise ValueError(f"Could not load filter coefficients for {noise_type}")
        return apply_sos_filter(coeffs['sos'], ecg)

    elif noise_type == 'EMG':
        # EMG uses wavelet filter (config in NPZ)
        if project_root:
            config = load_filter_coeffs('EMG', project_root)
            if config:
                # Convert numpy scalars to Python types
                def to_scalar(v):
                    if isinstance(v, np.ndarray):
                        return v.item() if v.size == 1 else v
                    return v

                wavelet = str(to_scalar(config.get('wavelet', 'db6')))
                level = int(to_scalar(config.get('level', 6)))
                qrs_window_ms = int(to_scalar(config.get('qrs_window_ms', 100)))
                return apply_emg_wavelet_filter(ecg, fs, wavelet, level, qrs_window_ms)
        # Fallback to defaults
        return apply_emg_wavelet_filter(ecg, fs)

    elif noise_type in ['MA', 'MOTION_ARTIFACT']:
        # MA uses morphology + LMS (or pre-designed HPF @ 1Hz)
        if project_root:
            coeffs = load_filter_coeffs('MA', project_root)
            if coeffs and 'sos' in coeffs:
                return apply_sos_filter(coeffs['sos'], ecg)
        # Fallback to combined MA filter
        return apply_ma_filter(ecg, fs)

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")


# ============================================================
# FILTER INFO FOR DISPLAY
# ============================================================

def get_filter_info(noise_type: str, coeffs: Dict[str, Any]) -> Dict[str, str]:
    """Get human-readable filter information."""
    noise_type = noise_type.upper()

    base_info = {
        'BW': {
            'Filter Type': 'High-Pass Filter (Butterworth)',
            'Order': '4th order',
            'Cutoff Frequency': '0.5 Hz',
            'Design': 'Zero-phase (filtfilt)',
        },
        'PLI': {
            'Filter Type': 'Notch Filter (IIR)',
            'Order': '2nd order',
            'Center Frequency': '50 Hz',
            'Quality Factor': 'Q = 35',
            'Design': 'Zero-phase (filtfilt)',
        },
        'EMG': {
            'Filter Type': 'Wavelet Denoising',
            'Wavelet': coeffs.get('wavelet', 'db6'),
            'Level': str(coeffs.get('level', 6)),
            'Threshold': 'Universal (Donoho-Johnstone)',
            'QRS Preservation': f"±{coeffs.get('qrs_window_ms', 100)}ms",
            'Pre-filter': 'HPF 0.5Hz + Notch 50Hz',
        },
        'MA': {
            'Filter Type': 'High-Pass Filter (Butterworth)',
            'Order': '4th order',
            'Cutoff Frequency': '1.0 Hz',
            'Design': 'Zero-phase (filtfilt)',
            'Note': 'Higher cutoff than BW for MA baseline drift',
        },
        'MOTION_ARTIFACT': {
            'Filter Type': 'High-Pass Filter (Butterworth)',
            'Order': '4th order',
            'Cutoff Frequency': '1.0 Hz',
            'Design': 'Zero-phase (filtfilt)',
        },
    }

    info = base_info.get(noise_type, {}).copy()

    # Add coefficient metadata
    if coeffs:
        if 'fs' in coeffs:
            info['Sampling Rate'] = f"{coeffs['fs']} Hz"
        if 'fc' in coeffs:
            info['Cutoff Frequency'] = f"{coeffs['fc']} Hz"
        if 'order' in coeffs:
            info['Order'] = f"{coeffs['order']}th order"
        if 'q' in coeffs:
            info['Quality Factor'] = f"Q = {coeffs['q']}"

    return info