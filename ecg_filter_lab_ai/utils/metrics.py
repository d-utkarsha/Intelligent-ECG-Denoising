"""
==============================================================================
Metrics Utilities — AI-Integrated Filter Lab
==============================================================================

Computes signal quality metrics: SNR, MSE, Correlation, PRD.
Mirrors the original ecg_filter_lab metrics module.

Author: Intelligent ECG Denoising project
"""

import numpy as np
from typing import Dict, Optional


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR in dB between clean reference and signal."""
    clean = np.asarray(clean, dtype=float)
    noisy = np.asarray(noisy, dtype=float)
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((noisy - clean) ** 2)
    if noise_power == 0:
        return float('inf')
    return float(10.0 * np.log10(signal_power / noise_power))


def compute_mse(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Mean squared error."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    return float(np.mean((clean - filtered) ** 2))


def compute_correlation(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Pearson correlation coefficient."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    valid = ~(np.isnan(clean) | np.isnan(filtered))
    if np.sum(valid) < 10:
        return 0.0
    return float(np.corrcoef(clean[valid], filtered[valid])[0, 1])


def compute_prd(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Percent Root-mean-square Difference."""
    clean = np.asarray(clean, dtype=float)
    filtered = np.asarray(filtered, dtype=float)
    mse = np.mean((clean - filtered) ** 2)
    rms_clean = np.sqrt(np.mean(clean ** 2))
    if rms_clean == 0:
        return 0.0
    return float(100.0 * np.sqrt(mse) / rms_clean)


def compute_all_metrics(
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: np.ndarray,
    fs: float,
) -> Dict[str, float]:
    """Compute all metrics and return as dict."""
    if clean is None:
        return {}

    # Ensure same length
    min_len = min(len(clean), len(noisy), len(filtered))
    clean_c = clean[:min_len]
    noisy_c = noisy[:min_len]
    filtered_c = filtered[:min_len]

    snr_in = compute_snr(clean_c, noisy_c)
    snr_out = compute_snr(clean_c, filtered_c)

    return {
        'snr_in_db': float(snr_in),
        'snr_out_db': float(snr_out),
        'snr_improvement_db': float(snr_out - snr_in),
        'mse': float(compute_mse(clean_c, filtered_c)),
        'correlation': float(compute_correlation(clean_c, filtered_c)),
        'prd': float(compute_prd(clean_c, filtered_c)),
    }


def format_metrics_table(metrics: Dict[str, float]) -> str:
    """Format metrics as a readable string table."""
    if not metrics:
        return "No clean reference available for metrics."

    lines = [
        f"SNR (input):   {metrics['snr_in_db']:.2f} dB",
        f"SNR (output):  {metrics['snr_out_db']:.2f} dB",
        f"SNR improvement: {metrics['snr_improvement_db']:+.2f} dB",
        f"MSE:           {metrics['mse']:.6f}",
        f"Correlation:   {metrics['correlation']:.6f}",
        f"PRD:           {metrics['prd']:.2f}%",
    ]
    return "\n".join(lines)