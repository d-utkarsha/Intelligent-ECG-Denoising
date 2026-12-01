"""
==============================================================================
FILTER BANK MODULE — Reuses Saved Filter Coefficients from filters/
==============================================================================

This module loads pre-designed filter coefficients directly from the existing
filters/*/outputs/ folders (no filter redesign — no duplication) and applies
them to ECG signals.

Supported filters (matched to AI classifier output classes):
  HPF_BW    — 4th-order Butterworth HPF @ 0.5 Hz  (Baseline Wander)
  NOTCH_PLI — 2nd-order IIR Notch @ 50 Hz, Q=35   (Power Line Interference)
  EMG_WAVELET — db6 Wavelet L6 + Universal Threshold on Non-QRS (EMG noise)
               Includes internal pre-filter: HPF(0.5Hz) + Notch(50Hz)
  HPF_MA    — 4th-order Butterworth HPF @ 1.0 Hz  (Motion Artifact)

All coefficients are loaded from the .npz files already saved by the
individual filter pipelines. Nothing in filters/ is modified.

FPGA/Verilog note: SOS biquad filters (HPF_BW, NOTCH_PLI, HPF_MA) map
directly to fixed-point Direct Form II transposed biquad structures in
Verilog. The EMG wavelet stage is more complex and would require
wavelet filter bank + threshold logic in HDL.

Author: Intelligent ECG Denoising project
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

from scipy import signal
import pywt


# ---------------------------------------------------------------------------
# Paths — reference original filter output folders (do not duplicate)
# ---------------------------------------------------------------------------
_PROJECT_ROOT_INT = Path(__file__).resolve().parent.parent.parent  # Intelligent-ECG-Denoising/
# src/ -> AI+Filters/ -> Intelligent-ECG-Denoising/
_FILTERS_DIR = _PROJECT_ROOT_INT / "filters"

HPF_OUTPUTS_DIR    = _FILTERS_DIR / "hpf"     / "outputs"
NOTCH_OUTPUTS_DIR  = _FILTERS_DIR / "notch"   / "outputs"
EMG_OUTPUTS_DIR    = _FILTERS_DIR / "emg"     / "outputs"
MA_OUTPUTS_DIR     = _FILTERS_DIR / "ma"      / "outputs"

HPF_SOS_PATH       = HPF_OUTPUTS_DIR    / "hpf_sos_coeffs.npz"
NOTCH_SOS_PATH     = NOTCH_OUTPUTS_DIR  / "notch_sos_coeffs.npz"
EMG_CONFIG_PATH    = EMG_OUTPUTS_DIR    / "emg_config.npz"
MA_SOS_PATH        = MA_OUTPUTS_DIR     / "ma_sos_coeffs.npz"


# ---------------------------------------------------------------------------
# Filter coefficient loaders
# ---------------------------------------------------------------------------
def load_hpf_coeffs(path: str = str(HPF_SOS_PATH)) -> Dict[str, Any]:
    """Load HPF (Baseline Wander) SOS coefficients."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"HPF coeffs not found: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        'sos': d['sos'],
        'fs': float(d['fs']),
        'fc': float(d['fc']),
        'order': int(d['order']),
        'filter_type': 'HPF_BW',
    }


def load_notch_coeffs(path: str = str(NOTCH_SOS_PATH)) -> Dict[str, Any]:
    """Load Notch (Power Line Interference) SOS coefficients."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Notch coeffs not found: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        'sos': d['sos'],
        'fs': float(d['fs']),
        'fc': float(d['fc']),
        'q': float(d['q']),
        'order': int(d['order']),
        'filter_type': 'NOTCH_PLI',
    }


def load_emg_config(path: str = str(EMG_CONFIG_PATH)) -> Dict[str, Any]:
    """Load EMG wavelet filter configuration."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"EMG config not found: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        'wavelet': str(d['wavelet']),
        'level': int(d['level']),
        'qrs_window_ms': int(d['qrs_window_ms']),
        'FS': float(d['FS']),
        'hpf_fc': float(d['hpf_fc']),
        'hpf_order': int(d['hpf_order']),
        'notch_fc': float(d['notch_fc']),
        'notch_q': float(d['notch_q']),
        'filter_type': 'EMG_WAVELET',
    }


def load_ma_coeffs(path: str = str(MA_SOS_PATH)) -> Dict[str, Any]:
    """Load MA (Motion Artifact) HPF SOS coefficients."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"MA coeffs not found: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        'sos': d['sos'],
        'fs': float(d['fs']),
        'fc': float(d['fc']),
        'order': int(d['order']),
        'filter_type': 'HPF_MA',
    }


# ---------------------------------------------------------------------------
# Filter application functions
# ---------------------------------------------------------------------------
def apply_sos_filter(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Apply SOS (second-order sections) filter using zero-phase
    forward-backward filtering (sosfiltfilt).

    Parameters
    ----------
    sos : np.ndarray
        SOS matrix of shape (n_sections, 6).
    x : np.ndarray
        1-D input signal.

    Returns
    -------
    np.ndarray — filtered signal (same length as input).
    """
    return signal.sosfiltfilt(sos, x)


def apply_hpf_bw(x: np.ndarray, hpf_coeffs: Optional[Dict] = None) -> np.ndarray:
    """Apply HPF 0.5 Hz for Baseline Wander removal."""
    if hpf_coeffs is None:
        hpf_coeffs = load_hpf_coeffs()
    return apply_sos_filter(hpf_coeffs['sos'], x)


def apply_notch_pli(x: np.ndarray, notch_coeffs: Optional[Dict] = None) -> np.ndarray:
    """Apply Notch 50 Hz for Power Line Interference removal."""
    if notch_coeffs is None:
        notch_coeffs = load_notch_coeffs()
    return apply_sos_filter(notch_coeffs['sos'], x)


def apply_hpf_ma(x: np.ndarray, ma_coeffs: Optional[Dict] = None) -> np.ndarray:
    """Apply HPF 1.0 Hz for Motion Artifact removal."""
    if ma_coeffs is None:
        ma_coeffs = load_ma_coeffs()
    return apply_sos_filter(ma_coeffs['sos'], x)


# ---------------------------------------------------------------------------
# EMG Wavelet Filter (reuses logic from filters/emg/scripts/emg_pipeline.py)
# ---------------------------------------------------------------------------
def _design_prefilter_sos(FS: float, hpf_fc: float, hpf_order: int,
                          notch_fc: float, notch_q: float) -> np.ndarray:
    """Design combined HPF + Notch SOS for EMG pre-filtering."""
    sos_hpf = signal.butter(hpf_order, hpf_fc / (FS / 2.0), btype='high', output='sos')
    b, a = signal.iirnotch(notch_fc, notch_q, FS)
    sos_notch = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])
    return np.vstack([sos_hpf, sos_notch])


def _detect_r_peaks(ecg: np.ndarray, FS: float = 128.0) -> np.ndarray:
    """Pan-Tompkins R-peak detection."""
    sos_bp = signal.butter(2, [5.0 / (FS / 2.0), 15.0 / (FS / 2.0)],
                           btype='band', output='sos')
    filtered = signal.sosfiltfilt(sos_bp, ecg)
    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    window_len = int(0.15 * FS)
    integrated = np.convolve(squared, np.ones(window_len) / window_len, mode='same')
    init_len = int(2 * FS)
    threshold = 0.5 * np.max(integrated[:init_len]) if len(integrated) > init_len else 0.5 * np.max(integrated)
    peaks = []
    refractory = int(0.2 * FS)
    last_peak = -refractory
    for i in range(1, len(integrated) - 1):
        if (integrated[i] > integrated[i - 1] and
                integrated[i] > integrated[i + 1]):
            if integrated[i] > threshold and i - last_peak >= refractory:
                peaks.append(i)
                last_peak = i
    return np.array(peaks, dtype=int)


def _create_qrs_mask(r_peaks: np.ndarray, signal_len: int,
                     window_ms: int, FS: float) -> np.ndarray:
    """Create QRS mask: True in QRS regions (±window_ms around R-peak)."""
    mask = np.zeros(signal_len, dtype=bool)
    half_window = int(window_ms / 1000.0 * FS)
    for r in r_peaks:
        start = max(0, r - half_window)
        end = min(signal_len, r + half_window)
        mask[start:end] = True
    return mask


def apply_emg_wavelet(
    x: np.ndarray,
    emg_config: Optional[Dict] = None,
    FS: float = 128.0,
) -> np.ndarray:
    """
    Apply EMG wavelet filter: db6 Wavelet L6 + Universal Threshold on
    Non-QRS regions (QRS preserved).

    Pipeline:
      1. Pre-filter: HPF(0.5Hz) + Notch(50Hz)
      2. Detect R-peaks on pre-filtered signal
      3. Create QRS mask (±100ms)
      4. Wavelet denoising on NON-QRS only (universal threshold)
      5. Combine: denoised non-QRS + original pre-filtered QRS

    Parameters
    ----------
    x : np.ndarray
        1-D input ECG signal.
    emg_config : dict, optional
        EMG config from load_emg_config(). If None, loads from file.
    FS : float
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray — filtered signal (same length as input).
    """
    if emg_config is None:
        emg_config = load_emg_config()

    wavelet = emg_config['wavelet']
    level = emg_config['level']
    qrs_window_ms = emg_config['qrs_window_ms']
    hpf_fc = emg_config['hpf_fc']
    hpf_order = emg_config['hpf_order']
    notch_fc = emg_config['notch_fc']
    notch_q = emg_config['notch_q']

    # 1. Pre-filter: HPF + Notch
    sos_pre = _design_prefilter_sos(FS, hpf_fc, hpf_order, notch_fc, notch_q)
    x_pre = apply_sos_filter(sos_pre, x)

    # 2. Detect R-peaks on pre-filtered signal
    r_peaks = _detect_r_peaks(x_pre, FS)

    # 3. Create QRS mask
    mask = _create_qrs_mask(r_peaks, len(x_pre), window_ms=qrs_window_ms, FS=FS)

    # 4. Zero out QRS regions for denoising
    non_qrs = x_pre.copy()
    non_qrs[mask] = 0

    # 5. Wavelet decomposition
    coeffs = pywt.wavedec(non_qrs, wavelet, level=level)
    cA, details = coeffs[0], coeffs[1:]

    # 6. Universal threshold (Donoho-Johnstone)
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2.0 * np.log(len(d))) for s, d in zip(sigmas, details)]

    # 7. Soft threshold
    thresholded = [pywt.threshold(d, t, mode='soft')
                   for d, t in zip(details, thresholds)]

    # 8. Reconstruct denoised non-QRS
    denoised_non_qrs = pywt.waverec([cA] + thresholded, wavelet)
    if len(denoised_non_qrs) > len(x_pre):
        denoised_non_qrs = denoised_non_qrs[:len(x_pre)]
    elif len(denoised_non_qrs) < len(x_pre):
        denoised_non_qrs = np.pad(denoised_non_qrs,
                                  (0, len(x_pre) - len(denoised_non_qrs)))

    # 9. Combine: denoised non-QRS + original pre-filtered QRS
    result = denoised_non_qrs.copy()
    result[mask] = x_pre[mask]

    return result


# ---------------------------------------------------------------------------
# Unified filter dispatcher
# ---------------------------------------------------------------------------
def apply_filter(
    x: np.ndarray,
    filter_name: str,
    coeffs_cache: Optional[Dict[str, Dict]] = None,
) -> np.ndarray:
    """
    Apply a single named filter to a signal.

    Parameters
    ----------
    x : np.ndarray
        1-D input signal.
    filter_name : str
        One of: 'HPF_BW', 'NOTCH_PLI', 'EMG_WAVELET', 'HPF_MA'.
    coeffs_cache : dict, optional
        Cache of already-loaded coefficient dicts to avoid reloading from disk.

    Returns
    -------
    np.ndarray — filtered signal.
    """
    if coeffs_cache is None:
        coeffs_cache = {}

    if filter_name == 'HPF_BW':
        if 'HPF_BW' not in coeffs_cache:
            coeffs_cache['HPF_BW'] = load_hpf_coeffs()
        return apply_hpf_bw(x, coeffs_cache['HPF_BW'])

    elif filter_name == 'NOTCH_PLI':
        if 'NOTCH_PLI' not in coeffs_cache:
            coeffs_cache['NOTCH_PLI'] = load_notch_coeffs()
        return apply_notch_pli(x, coeffs_cache['NOTCH_PLI'])

    elif filter_name == 'EMG_WAVELET':
        if 'EMG_WAVELET' not in coeffs_cache:
            coeffs_cache['EMG_WAVELET'] = load_emg_config()
        return apply_emg_wavelet(x, coeffs_cache['EMG_WAVELET'])

    elif filter_name == 'HPF_MA':
        if 'HPF_MA' not in coeffs_cache:
            coeffs_cache['HPF_MA'] = load_ma_coeffs()
        return apply_hpf_ma(x, coeffs_cache['HPF_MA'])

    else:
        raise ValueError(f"Unknown filter name: {filter_name}")


def apply_filter_chain(
    x: np.ndarray,
    filter_chain: List[str],
    coeffs_cache: Optional[Dict[str, Dict]] = None,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Apply an ordered chain of filters to a signal.

    Parameters
    ----------
    x : np.ndarray
        1-D input signal.
    filter_chain : list of str
        Ordered list of filter names (from get_filter_chain_for_classes()).
    coeffs_cache : dict, optional
        Cache of already-loaded coefficient dicts.

    Returns
    -------
    filtered : np.ndarray — signal after all filters applied.
    applied : list of dict — each entry has 'filter_name' and 'input_len'/'output_len'.
    """
    if coeffs_cache is None:
        coeffs_cache = {}

    current = x.copy()
    applied = []

    for filter_name in filter_chain:
        input_len = len(current)
        current = apply_filter(current, filter_name, coeffs_cache)
        applied.append({
            'filter_name': filter_name,
            'input_len': input_len,
            'output_len': len(current),
        })

    return current, applied


if __name__ == "__main__":
    # Quick self-test
    print("=== Filter Bank Self-Test ===")

    # Verify coefficient files exist
    for name, path in [('HPF', HPF_SOS_PATH), ('NOTCH', NOTCH_SOS_PATH),
                       ('EMG', EMG_CONFIG_PATH), ('MA', MA_SOS_PATH)]:
        exists = os.path.exists(path)
        print(f"  {name}: {path} -> {'FOUND' if exists else 'MISSING'}")

    # Test on a dummy signal
    dummy = np.random.randn(384).astype(np.float64)
    filtered, applied = apply_filter_chain(
        dummy, ['HPF_BW', 'NOTCH_PLI', 'HPF_MA']
    )
    print(f"\n  Test chain: HPF_BW -> NOTCH_PLI -> HPF_MA")
    print(f"  Input length: {len(dummy)}, Output length: {len(filtered)}")
    for step in applied:
        print(f"    {step['filter_name']}: {step['input_len']} -> {step['output_len']} samples")

    # Test EMG wavelet
    filtered_emg, applied_emg = apply_filter_chain(dummy, ['EMG_WAVELET'])
    print(f"\n  Test chain: EMG_WAVELET")
    for step in applied_emg:
        print(f"    {step['filter_name']}: {step['input_len']} -> {step['output_len']} samples")

    print("\nFilter bank self-test complete.")