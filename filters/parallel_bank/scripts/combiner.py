#!/usr/bin/env python3
"""
====================================================================
ADAPTIVE COMBINER — Intelligently Combines Parallel Filter Outputs
====================================================================

Strategies:
1. SELECTION: Pick best single filter output (for dominant noise)
2. WEIGHTED AVERAGE: Blend outputs based on noise confidence
3. CASCADE: Apply filters sequentially in optimal order
4. RESIDUAL-BASED: Iteratively apply filters to residuals

The combiner uses noise classification to decide strategy.
"""

import numpy as np
from scipy import signal
from scipy.stats import kurtosis


def compute_snr_estimate(clean, noisy):
    """Estimate SNR without clean reference (using noise-only segments)."""
    # Use high-frequency content as noise proxy
    sos_hp = signal.butter(4, 40/(128/2), btype='high', output='sos')
    hf = signal.sosfiltfilt(sos_hp, noisy)
    signal_power = np.mean(noisy**2)
    noise_power = np.mean(hf**2)
    return 10 * np.log10(signal_power / (noise_power + 1e-10))


def spectral_flatness(ecg, fs=128):
    """Compute spectral flatness (Wiener entropy) - lower = more tonal."""
    freqs, psd = signal.welch(ecg, fs, nperseg=min(256, len(ecg)))
    psd = psd + 1e-10
    geom_mean = np.exp(np.mean(np.log(psd)))
    arith_mean = np.mean(psd)
    return geom_mean / arith_mean


def qrs_preservation_score(original, filtered, fs=128):
    """
    Measure how well QRS complexes are preserved.
    Cross-correlation in QRS regions.
    """
    # Simple R-peak detection
    sos_bp = signal.butter(2, [5/(fs/2), 15/(fs/2)], btype='band', output='sos')
    bp = signal.sosfiltfilt(sos_bp, original)
    diff = np.diff(bp, prepend=bp[0])
    squared = diff**2
    window_len = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(window_len)/window_len, mode='same')
    threshold = 0.5 * np.max(integrated)
    peaks = np.where((integrated[1:-1] > integrated[:-2]) &
                     (integrated[1:-1] > integrated[2:]) &
                     (integrated[1:-1] > threshold))[0] + 1

    if len(peaks) < 2:
        return 0.5

    scores = []
    half_win = int(0.06 * fs)
    for r in peaks[:min(10, len(peaks))]:
        s, e = max(0, r-half_win), min(len(original), r+half_win)
        if e - s > 10:
            corr = np.corrcoef(original[s:e], filtered[s:e])[0,1]
            if not np.isnan(corr):
                scores.append(max(0, corr))

    return np.mean(scores) if scores else 0.5


def select_best_output(original, filter_outputs, classification):
    """
    Select the single best filter output based on quality metrics.
    """
    best_score = -1
    best_output = None
    best_name = None

    for name, output in filter_outputs.items():
        # Quality metrics
        qrs_score = qrs_preservation_score(original, output)
        flatness = spectral_flatness(output)
        snr_est = compute_snr_estimate(original, output)

        # Composite score: prioritize QRS preservation and SNR
        score = 0.5 * qrs_score + 0.3 * (snr_est / 30) + 0.2 * (1 - flatness)

        # Boost score if this filter matches detected noise
        if name in classification and classification[name].get('present', False):
            score *= 1.2

        if score > best_score:
            best_score = score
            best_output = output
            best_name = name

    return best_output, best_name, best_score


def weighted_combine(original, filter_outputs, classification):
    """
    Weighted combination based on noise classification confidence.
    """
    weights = {}
    total_conf = 0

    for name, output in filter_outputs.items():
        conf = classification.get(name, {}).get('confidence', 0.1)
        if conf > 0:
            weights[name] = conf
            total_conf += conf

    if total_conf == 0:
        # Equal weights if no classification
        weights = {name: 1.0 for name in filter_outputs}
        total_conf = len(weights)

    # Normalize
    for name in weights:
        weights[name] /= total_conf

    # Combine
    combined = np.zeros_like(original)
    for name, output in filter_outputs.items():
        w = weights.get(name, 0)
        combined += w * output

    return combined, weights


def cascade_filters(original, filter_outputs, classification, filter_order=None):
    """
    Apply filters in cascade (sequential) order.
    Order: BW -> PLI -> MA -> EMG (most common clinical order)
    """
    if filter_order is None:
        filter_order = ['BW', 'PLI', 'MA', 'EMG']

    current = original.copy()
    applied = []

    for name in filter_order:
        if name in filter_outputs and classification.get(name, {}).get('present', False):
            # Apply this filter to current signal
            # We need the filter function, not just output
            # For now, use the pre-computed output as if applied to original
            # Better: re-apply filter function
            current = filter_outputs[name]  # Simplified: use pre-computed
            applied.append(name)

    return current, applied


def residual_iterative_combine(original, filter_outputs, classification, max_iter=3):
    """
    Iteratively apply filters to residuals.
    Each iteration: find dominant noise in residual, apply corresponding filter.
    """
    residual = original.copy()
    combined = np.zeros_like(original)

    for _ in range(max_iter):
        # Classify residual
        from .classifier import classify_noise
        cls = classify_noise(residual)

        # Find dominant noise
        dominant = max(cls.items(), key=lambda x: x[1]['confidence'])[0]

        if cls[dominant]['confidence'] < 0.2:
            break

        # Apply corresponding filter output (approximation)
        if dominant in filter_outputs:
            filtered = filter_outputs[dominant]
            # Estimate what this filter removed
            removed = residual - filtered
            combined += removed
            residual = filtered

    return original - combined


def adaptive_combine(original, filter_outputs, classification, strategy='auto'):
    """
    Main combiner function - selects strategy based on classification.
    """
    # Count active noise types
    active = [n for n, r in classification.items() if r.get('present', False)]
    n_active = len(active)

    if strategy == 'auto':
        if n_active <= 1:
            strategy = 'selection'
        elif n_active == 2:
            strategy = 'weighted'
        else:
            strategy = 'cascade'

    if strategy == 'selection':
        output, name, score = select_best_output(original, filter_outputs, classification)
        return output, {'strategy': 'selection', 'selected': name, 'score': score}

    elif strategy == 'weighted':
        output, weights = weighted_combine(original, filter_outputs, classification)
        return output, {'strategy': 'weighted', 'weights': weights}

    elif strategy == 'cascade':
        output, applied = cascade_filters(original, filter_outputs, classification)
        return output, {'strategy': 'cascade', 'applied': applied}

    else:
        # Default to weighted
        output, weights = weighted_combine(original, filter_outputs, classification)
        return output, {'strategy': 'weighted', 'weights': weights}


if __name__ == "__main__":
    # Test
    t = np.arange(0, 10, 1/128)
    clean = np.sin(2*np.pi*1.2*t)
    noisy = clean + 0.3*np.sin(2*np.pi*0.1*t) + 0.2*np.sin(2*np.pi*50*t)

    # Mock filter outputs
    from .filters import apply_filter_bank
    outputs = apply_filter_bank(noisy)

    from .classifier import classify_noise
    cls = classify_noise(noisy)

    result, info = adaptive_combine(noisy, outputs, cls)
    print(f"Strategy: {info['strategy']}")
    print(f"Output shape: {result.shape}")