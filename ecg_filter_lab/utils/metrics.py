#!/usr/bin/env python3
"""
====================================================================
Metrics Utilities — Compute signal quality metrics
====================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


# ============================================================
# CORE METRICS
# ============================================================

def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Compute SNR in dB."""
    clean = np.asarray(clean, dtype=float)
    noisy = np.asarray(noisy, dtype=float)
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((noisy - clean) ** 2)
    if noise_power == 0:
        return np.inf
    return 10 * np.log10(signal_power / noise_power)


def compute_mse(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    return np.mean((clean - filtered) ** 2)


def compute_rmse(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return np.sqrt(compute_mse(clean, filtered))


def compute_correlation(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Compute Pearson correlation coefficient."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    valid = ~(np.isnan(clean) | np.isnan(filtered))
    if np.sum(valid) < 10:
        return 0.0
    return np.corrcoef(clean[valid], filtered[valid])[0, 1]


def compute_prd(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Compute Percent Root-mean-square Difference."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    mse = np.mean((clean - filtered) ** 2)
    rms_clean = np.sqrt(np.mean(clean ** 2))
    if rms_clean == 0:
        return np.inf
    return 100 * np.sqrt(mse) / rms_clean


def compute_max_error(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Compute maximum absolute error."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    return np.max(np.abs(clean - filtered))


# ============================================================
# COMPUTE ALL METRICS
# ============================================================

def compute_all_metrics(
    clean: np.ndarray,
    noisy: np.ndarray,
    filtered: np.ndarray,
    fs: float = 128.0
) -> Dict[str, float]:
    """
    Compute all quality metrics at once.
    Returns dict with all metrics.
    """
    snr_in = compute_snr(clean, noisy)
    snr_out = compute_snr(clean, filtered)

    return {
        'snr_in_db': float(snr_in),
        'snr_out_db': float(snr_out),
        'snr_improvement_db': float(snr_out - snr_in) if np.isfinite(snr_in) and np.isfinite(snr_out) else 0.0,
        'mse': float(compute_mse(clean, filtered)),
        'rmse': float(compute_rmse(clean, filtered)),
        'correlation': float(compute_correlation(clean, filtered)),
        'prd': float(compute_prd(clean, filtered)),
        'max_error': float(compute_max_error(clean, filtered)),
    }


# ============================================================
# FORMAT METRICS FOR DISPLAY
# ============================================================

def format_metrics_table(metrics: Dict[str, float]) -> pd.DataFrame:
    """Format metrics as a pandas DataFrame for display."""
    rows = [
        ("Input SNR", f"{metrics['snr_in_db']:.2f} dB"),
        ("Output SNR", f"{metrics['snr_out_db']:.2f} dB"),
        ("SNR Improvement", f"{metrics['snr_improvement_db']:+.2f} dB"),
        ("Correlation (ρ)", f"{metrics['correlation']:.6f}"),
        ("MSE", f"{metrics['mse']:.6f}"),
        ("RMSE", f"{metrics['rmse']:.6f}"),
        ("PRD", f"{metrics['prd']:.2f}%"),
        ("Max Absolute Error", f"{metrics['max_error']:.6f}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


# ============================================================
# METRICS INTERPRETATION
# ============================================================

def interpret_metrics(metrics: Dict[str, float], noise_type: str = "") -> Dict[str, str]:
    """
    Provide human-readable interpretation of metrics.
    Returns dict with 'snr', 'correlation', 'prd', 'overall' keys.
    """
    snr_imp = metrics['snr_improvement_db']
    corr = metrics['correlation']
    prd = metrics['prd']

    # SNR interpretation
    if snr_imp > 10:
        snr_interp = "Excellent noise reduction"
    elif snr_imp > 5:
        snr_interp = "Good noise reduction"
    elif snr_imp > 0:
        snr_interp = "Modest noise reduction"
    elif snr_imp > -3:
        snr_interp = "Minimal change (expected for low-noise input)"
    else:
        snr_interp = "Signal degradation — filter may be too aggressive"

    # Correlation interpretation
    if corr > 0.995:
        corr_interp = "Excellent morphology preservation"
    elif corr > 0.99:
        corr_interp = "Very good morphology preservation"
    elif corr > 0.95:
        corr_interp = "Good morphology preservation"
    elif corr > 0.90:
        corr_interp = "Moderate morphology distortion"
    else:
        corr_interp = "Significant morphology distortion"

    # PRD interpretation
    if prd < 2:
        prd_interp = "Excellent (PRD < 2%)"
    elif prd < 5:
        prd_interp = "Good (PRD < 5%)"
    elif prd < 10:
        prd_interp = "Acceptable (PRD < 10%)"
    elif prd < 20:
        prd_interp = "Poor (PRD > 10%)"
    else:
        prd_interp = "Unacceptable (PRD > 20%)"

    # Overall assessment
    if snr_imp > 5 and corr > 0.99 and prd < 5:
        overall = "✅ **FILTER PERFORMS WELL** — Strong noise reduction with excellent morphology preservation"
    elif snr_imp > 0 and corr > 0.95 and prd < 10:
        overall = "✅ **FILTER ACCEPTABLE** — Reasonable trade-off between noise reduction and morphology"
    elif snr_imp <= 0 and corr > 0.99:
        overall = "⚠️ **FILTER UNNECESSARY** — Input already clean; filter preserves morphology but adds no value"
    else:
        overall = "❌ **FILTER NEEDS TUNING** — Consider adjusting parameters or filter type"

    return {
        'snr': snr_interp,
        'correlation': corr_interp,
        'prd': prd_interp,
        'overall': overall
    }


# ============================================================
# BATCH METRICS (for multiple signals)
# ============================================================

def compute_batch_metrics(
    clean_signals: list,
    noisy_signals: list,
    filtered_signals: list,
    fs: float = 128.0
) -> pd.DataFrame:
    """
    Compute metrics for multiple signals at once.
    Returns DataFrame with one row per signal.
    """
    results = []
    for i, (clean, noisy, filtered) in enumerate(zip(clean_signals, noisy_signals, filtered_signals)):
        m = compute_all_metrics(clean, noisy, filtered, fs)
        m['signal_idx'] = i
        results.append(m)
    return pd.DataFrame(results)