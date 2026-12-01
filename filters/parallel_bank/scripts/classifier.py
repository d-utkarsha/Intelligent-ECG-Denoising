#!/usr/bin/env python3
"""
====================================================================
NOISE CLASSIFIER — Detects Noise Types Present in ECG Signal
====================================================================

Classifies which noise types are present:
- BW: Baseline Wander (low freq < 0.5Hz)
- PLI: Power Line Interference (50/60Hz narrowband)
- EMG: Electromyographic (broadband 20-500Hz)
- MA: Motion Artifact (low freq, non-stationary, correlated with movement)

Uses spectral analysis, wavelet energy, and statistical features.
"""

import numpy as np
from scipy import signal
import pywt

FS = 128.0


def compute_psd(ecg, fs=FS):
    """Compute power spectral density."""
    freqs, psd = signal.welch(ecg, fs, nperseg=min(256, len(ecg)))
    return freqs, psd


def detect_bw(ecg, fs=FS):
    """
    Detect Baseline Wander: energy concentrated below 0.5Hz.
    """
    freqs, psd = compute_psd(ecg, fs)
    low_freq_mask = freqs < 0.5
    total_power = np.sum(psd)
    low_power = np.sum(psd[low_freq_mask])
    ratio = low_power / total_power if total_power > 0 else 0
    return ratio > 0.15, ratio  # >15% power below 0.5Hz


def detect_pli(ecg, fs=FS):
    """
    Detect Power Line Interference: sharp peak at 50Hz.
    """
    freqs, psd = compute_psd(ecg, fs)
    # Check 49-51Hz band
    pli_mask = (freqs >= 49) & (freqs <= 51)
    pli_power = np.sum(psd[pli_mask])
    total_power = np.sum(psd)
    ratio = pli_power / total_power if total_power > 0 else 0

    # Also check for narrow peak (high Q factor)
    peak_idx = np.argmax(psd[(freqs >= 48) & (freqs <= 52)])
    peak_freq = freqs[(freqs >= 48) & (freqs <= 52)][peak_idx]

    # Peak prominence
    local_psd = psd[(freqs >= 48) & (freqs <= 52)]
    prominence = local_psd[peak_idx] / (np.median(local_psd) + 1e-10)

    return (ratio > 0.02 and prominence > 5), ratio


def detect_emg(ecg, fs=FS):
    """
    Detect EMG: broadband energy in 20-500Hz range.
    """
    freqs, psd = compute_psd(ecg, fs)
    emg_mask = (freqs >= 20) & (freqs <= min(500, fs/2))
    emg_power = np.sum(psd[emg_mask])
    total_power = np.sum(psd)
    ratio = emg_power / total_power if total_power > 0 else 0

    # Also check wavelet high-frequency detail energy
    coeffs = pywt.wavedec(ecg, 'db6', level=6)
    # High frequency details (levels 1-2 correspond to ~16-64Hz)
    hf_energy = np.sum(coeffs[1]**2) + np.sum(coeffs[2]**2)  # d1, d2
    total_wavelet_energy = sum(np.sum(c**2) for c in coeffs[1:])
    wf_ratio = hf_energy / total_wavelet_energy if total_wavelet_energy > 0 else 0

    return (ratio > 0.1 or wf_ratio > 0.3), max(ratio, wf_ratio)


def detect_ma(ecg, fs=FS):
    """
    Detect Motion Artifact: non-stationary, low-frequency, high amplitude.
    Features: high kurtosis, low frequency drift, correlation with derivative.
    """
    # Statistical features
    kurt = np.mean((ecg - np.mean(ecg))**4) / (np.std(ecg)**4 + 1e-10)

    # Low frequency drift (slope changes)
    diff = np.diff(ecg)
    diff2 = np.diff(diff)
    drift = np.std(diff2) / (np.std(diff) + 1e-10)

    # Wavelet low-frequency energy (levels 4-6: ~0.5-4Hz)
    coeffs = pywt.wavedec(ecg, 'db6', level=6)
    lf_energy = np.sum(coeffs[4]**2) + np.sum(coeffs[5]**2) + np.sum(coeffs[6]**2)
    total_energy = sum(np.sum(c**2) for c in coeffs[1:])
    lf_ratio = lf_energy / total_energy if total_energy > 0 else 0

    # MA typically has: high kurtosis (spiky), moderate drift, high LF energy
    is_ma = (kurt > 4) or (drift > 0.5) or (lf_ratio > 0.4)
    confidence = max(min(kurt/10, 1), min(drift, 1), lf_ratio)

    return is_ma, confidence


def classify_noise(ecg, fs=FS):
    """
    Classify all noise types present in the signal.
    Returns dict with boolean flags and confidence scores.
    """
    results = {}

    is_bw, conf_bw = detect_bw(ecg, fs)
    results['BW'] = {'present': is_bw, 'confidence': conf_bw}

    is_pli, conf_pli = detect_pli(ecg, fs)
    results['PLI'] = {'present': is_pli, 'confidence': conf_pli}

    is_emg, conf_emg = detect_emg(ecg, fs)
    results['EMG'] = {'present': is_emg, 'confidence': conf_emg}

    is_ma, conf_ma = detect_ma(ecg, fs)
    results['MA'] = {'present': is_ma, 'confidence': conf_ma}

    return results


def get_active_filters(classification, threshold=0.3):
    """
    Get list of filters to apply based on classification.
    Only runs filters for detected noise types.
    """
    active = []
    for noise_type, result in classification.items():
        if result['present'] and result['confidence'] > threshold:
            active.append(noise_type)
    # Always include at least BW and PLI as they're common
    if 'BW' not in active:
        active.append('BW')
    if 'PLI' not in active:
        active.append('PLI')
    return active


if __name__ == "__main__":
    # Test with synthetic signals
    t = np.arange(0, 10, 1/FS)
    clean = np.sin(2*np.pi*1.2*t) + 0.5*np.sin(2*np.pi*2.4*t)

    # Test BW
    bw = clean + 0.5*np.sin(2*np.pi*0.1*t)  # 0.1Hz wander
    print("BW test:", classify_noise(bw))

    # Test PLI
    pli = clean + 0.3*np.sin(2*np.pi*50*t)
    print("PLI test:", classify_noise(pli))

    # Test EMG
    emg = clean + 0.2*np.random.randn(len(t))
    print("EMG test:", classify_noise(emg))

    # Test MA
    ma = clean + 0.3*np.sin(2*np.pi*0.3*t) + 0.2*np.random.randn(len(t))*np.abs(np.sin(2*np.pi*0.5*t))
    print("MA test:", classify_noise(ma))

    # Mixed
    mixed = clean + 0.3*np.sin(2*np.pi*0.1*t) + 0.2*np.sin(2*np.pi*50*t) + 0.15*np.random.randn(len(t))
    print("Mixed test:", classify_noise(mixed))
    print("Active filters:", get_active_filters(classify_noise(mixed)))