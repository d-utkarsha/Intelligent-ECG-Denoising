#!/usr/bin/env python3
"""
====================================================================
PARALLEL FILTER BANK — Specialized Filters for Each Noise Type
====================================================================

Architecture:
- BW (Baseline Wander)     → HPF 0.5Hz (4th order Butterworth)
- PLI (Power Line Interf.) → Notch 50Hz (Q=35)
- EMG (Electromyographic)  → db6 Wavelet Level 6 + Universal Threshold (Non-QRS)
- MA (Motion Artifact)     → Adaptive LMS + Morphology

All filters run in PARALLEL on the same input.
Outputs combined by adaptive selector based on noise classification.
"""

import numpy as np
import pywt
from scipy import signal
from pathlib import Path

FS = 128.0

# ============================================================
# 1. BASELINE WANDER FILTER — HPF 0.5Hz
# ============================================================

def hpf_bw_filter(ecg, fs=FS):
    """4th order zero-phase HPF at 0.5Hz for baseline wander removal."""
    sos = signal.butter(4, 0.5/(fs/2), btype='high', output='sos')
    return signal.sosfiltfilt(sos, ecg)


# ============================================================
# 2. PLI FILTER — Notch 50Hz
# ============================================================

def notch_pli_filter(ecg, fs=FS):
    """IIR notch at 50Hz, Q=35 for powerline interference."""
    b, a = signal.iirnotch(50, 35, fs)
    sos = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])
    return signal.sosfiltfilt(sos, ecg)


# ============================================================
# 3. EMG FILTER — db6 Wavelet + Universal Threshold (Non-QRS)
# ============================================================

def detect_r_peaks(ecg, fs=FS):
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


def create_qrs_mask(r_peaks, signal_len, window_ms=100, fs=FS):
    """QRS mask: ±window_ms around each R-peak."""
    mask = np.zeros(signal_len, dtype=bool)
    half_window = int(window_ms / 1000 * fs)
    for r in r_peaks:
        start = max(0, r - half_window)
        end = min(signal_len, r + half_window)
        mask[start:end] = True
    return mask


def wavelet_emg_filter(ecg, fs=FS, wavelet='db6', level=6):
    """
    EMG filter: Wavelet denoising on NON-QRS regions only.
    Preserves QRS morphology from original signal.
    """
    # Pre-filter for cleaner R-peak detection
    x = hpf_bw_filter(ecg, fs)
    x = notch_pli_filter(x, fs)

    # Detect R-peaks and create QRS mask
    r_peaks = detect_r_peaks(x, fs)
    mask = create_qrs_mask(r_peaks, len(x), window_ms=100, fs=fs)

    # Zero out QRS regions
    non_qrs = x.copy()
    non_qrs[mask] = 0

    # Wavelet decomposition
    coeffs = pywt.wavedec(non_qrs, wavelet, level=level)
    cA, details = coeffs[0], coeffs[1:]

    # Universal threshold (Donoho-Johnstone)
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2 * np.log(len(d))) for s, d in zip(sigmas, details)]

    # Soft threshold
    thresholded = [pywt.threshold(d, t, mode='soft') for d, t in zip(details, thresholds)]

    # Reconstruct
    denoised_non_qrs = pywt.waverec([cA] + thresholded, wavelet)
    if len(denoised_non_qrs) > len(x):
        denoised_non_qrs = denoised_non_qrs[:len(x)]
    elif len(denoised_non_qrs) < len(x):
        denoised_non_qrs = np.pad(denoised_non_qrs, (0, len(x) - len(denoised_non_qrs)))

    # Combine: denoised non-QRS + original QRS
    result = denoised_non_qrs.copy()
    result[mask] = x[mask]

    return result


# ============================================================
# 4. MOTION ARTIFACT FILTER — Adaptive LMS + Morphology
# ============================================================

def morphology_ma_filter(ecg, fs=FS):
    """
    Motion artifact filter using mathematical morphology.
    MA is low-frequency, non-stationary baseline distortion.
    """
    # Opening (erosion followed by dilation) to remove positive spikes
    # Closing (dilation followed by erosion) to remove negative spikes
    from scipy.ndimage import grey_erosion, grey_dilation

    # Structuring element: ~200ms window
    se_len = int(0.2 * fs)
    se = np.ones(se_len)

    # Morphological opening (removes positive peaks)
    opened = grey_dilation(grey_erosion(ecg, size=se_len), size=se_len)
    # Morphological closing (removes negative peaks)
    closed = grey_erosion(grey_dilation(ecg, size=se_len), size=se_len)

    # Average of opening and closing
    baseline = (opened + closed) / 2

    # Subtract baseline
    return ecg - baseline


def adaptive_lms_filter(ecg, fs=FS, filter_len=64, mu=0.01):
    """
    Adaptive LMS filter for motion artifact.
    Uses delayed version as reference (decorrelation).
    """
    delay = int(0.1 * fs)  # 100ms delay
    n = len(ecg)

    # Reference: delayed signal (motion artifact correlates at short delays)
    ref = np.roll(ecg, delay)
    ref[:delay] = 0

    # LMS adaptive filter
    w = np.zeros(filter_len)
    y = np.zeros(n)
    e = np.zeros(n)

    for i in range(filter_len, n):
        x_vec = ref[i-filter_len:i][::-1]  # Input vector
        y[i] = np.dot(w, x_vec)
        e[i] = ecg[i] - y[i]
        w += 2 * mu * e[i] * x_vec

    return e  # Error signal = filtered ECG


def combined_ma_filter(ecg, fs=FS):
    """
    Combined MA filter: Morphology + Adaptive LMS cascade.
    Morphology removes gross baseline, LMS removes residual.
    """
    # Stage 1: Morphology baseline removal
    stage1 = morphology_ma_filter(ecg, fs)

    # Stage 2: Adaptive LMS for residual
    stage2 = adaptive_lms_filter(stage1, fs)

    return stage2


# ============================================================
# FILTER REGISTRY
# ============================================================

FILTER_BANK = {
    'BW': {
        'name': 'Baseline Wander',
        'func': hpf_bw_filter,
        'description': '4th order HPF @ 0.5Hz'
    },
    'PLI': {
        'name': 'Power Line Interference',
        'func': notch_pli_filter,
        'description': 'Notch @ 50Hz, Q=35'
    },
    'EMG': {
        'name': 'Electromyographic Noise',
        'func': wavelet_emg_filter,
        'description': 'db6 Wavelet L6 + Universal Threshold (Non-QRS)'
    },
    'MA': {
        'name': 'Motion Artifact',
        'func': combined_ma_filter,
        'description': 'Morphology + Adaptive LMS cascade'
    },
}

NOISE_TYPES = ['BW', 'PLI', 'EMG', 'MA']


def apply_filter_bank(ecg, fs=FS):
    """
    Apply ALL filters in parallel to the same input.
    Returns dict of filtered outputs.
    """
    outputs = {}
    for noise_type in NOISE_TYPES:
        outputs[noise_type] = FILTER_BANK[noise_type]['func'](ecg, fs)
    return outputs


if __name__ == "__main__":
    # Quick test
    t = np.arange(0, 10, 1/FS)
    clean = np.sin(2*np.pi*1.2*t) + 0.5*np.sin(2*np.pi*2.4*t)  # Synthetic ECG-like
    noisy = clean + 0.3*np.random.randn(len(t)) + 0.2*np.sin(2*np.pi*50*t)  # + BW + PLI

    results = apply_filter_bank(noisy)
    for k, v in results.items():
        print(f"{k}: {FILTER_BANK[k]['description']} -> output shape {v.shape}")