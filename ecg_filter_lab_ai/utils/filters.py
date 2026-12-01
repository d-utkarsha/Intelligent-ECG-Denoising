"""
==============================================================================
Filter Utilities — AI-Integrated Filter Lab
==============================================================================

Loads filter coefficients and applies filters to ECG signals using the
AI+Filters pipeline (src/pipeline.py, src/filter_bank.py). Does not modify
any existing filter files — only reads saved coefficients.

Author: Intelligent ECG Denoising project
"""

import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Add AI+Filters src to path for pipeline import
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # Intelligent-ECG-Denoising/
_AI_FILTERS_SRC = _PROJECT_ROOT / "AI+Filters" / "src"
if str(_AI_FILTERS_SRC) not in sys.path:
    sys.path.insert(0, str(_AI_FILTERS_SRC))

from ai_classifier import (
    classify, get_filter_chain_for_classes,
    CLASS_NAMES, DEFAULT_THRESHOLDS,
)
from filter_bank import apply_filter_chain, apply_filter, load_hpf_coeffs


# ---------------------------------------------------------------------------
# Filter specifications (mirror original filter lab)
# ---------------------------------------------------------------------------
FILTER_DESCRIPTIONS = {
    'HPF_BW':    'HPF 0.5 Hz (4th-order Butterworth)',
    'NOTCH_PLI': 'Notch 50 Hz (Q=35)',
    'EMG_WAVELET': 'db6 Wavelet L6 + Universal Threshold (Non-QRS)',
    'HPF_MA':    'HPF 1.0 Hz (4th-order Butterworth)',
}

FILTER_DISPLAY_NAMES = {
    'BW': 'Baseline Wander → HPF 0.5 Hz',
    'PLI': 'Power Line Interference → Notch 50 Hz',
    'EMG': 'Electromyographic → db6 Wavelet L6',
    'MA': 'Motion Artifact → HPF 1.0 Hz',
}

# Map data noise_class to short filter key (for manual override)
NOISE_TO_FILTER_KEY = {
    'BW': 'HPF_BW',
    'BASELINE_WANDER': 'HPF_BW',
    'PLI': 'NOTCH_PLI',
    'EMG': 'EMG_WAVELET',
    'MA': 'HPF_MA',
    'MOTION_ARTIFACT': 'HPF_MA',
}


def load_filter_coeffs(filter_key: str, project_root: Path) -> Optional[Dict]:
    """Load filter coefficients for a given filter key.

    filter_key: one of 'HPF_BW', 'NOTCH_PLI', 'EMG_WAVELET', 'HPF_MA'.
    project_root: path to Intelligent-ECG-Denoising/.
    """
    project_root = Path(project_root)

    try:
        if filter_key == 'HPF_BW':
            from filter_bank import load_hpf_coeffs
            return load_hpf_coeffs()
        elif filter_key == 'NOTCH_PLI':
            from filter_bank import load_notch_coeffs
            return load_notch_coeffs()
        elif filter_key == 'EMG_WAVELET':
            from filter_bank import load_emg_config
            return load_emg_config()
        elif filter_key == 'HPF_MA':
            from filter_bank import load_ma_coeffs
            return load_ma_coeffs()
        else:
            return None
    except Exception as e:
        print(f"[Filter Utils] Error loading {filter_key}: {e}")
        return None


def apply_single_filter(
    signal: np.ndarray,
    filter_key: str,
    fs: float = 128.0,
) -> np.ndarray:
    """Apply a single named filter to a signal."""
    from filter_bank import apply_filter
    return apply_filter(signal.copy(), filter_key)


def apply_filter_cascade(
    signal: np.ndarray,
    filter_chain: List[str],
) -> Tuple[np.ndarray, List[Dict]]:
    """Apply an ordered chain of filters to a signal."""
    from filter_bank import apply_filter_chain
    return apply_filter_chain(signal.copy(), filter_chain)


def run_ai_classification(
    signal: np.ndarray,
    fs: float = 128.0,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict:
    """Run AI classifier on a signal segment.

    Returns dict with probabilities, detected classes, raw output.
    """
    return classify(signal, fs=fs, thresholds=thresholds)


def get_ai_filter_chain(detected_classes: List[str]) -> List[str]:
    """Get ordered filter chain from detected AI classes."""
    return get_filter_chain_for_classes(detected_classes)


def get_filter_info(filter_key: str, coeffs: Dict) -> Dict[str, str]:
    """Get human-readable filter info for display."""
    info = {'Filter': FILTER_DISPLAY_NAMES.get(filter_key, filter_key)}
    if coeffs is None:
        return info

    if filter_key == 'HPF_BW':
        info.update({
            'Type': 'Butterworth High-Pass',
            'Cutoff': f"{coeffs.get('fc', 'N/A')} Hz",
            'Order': f"{coeffs.get('order', 'N/A')}-th order",
            'Sampling Rate': f"{coeffs.get('fs', 'N/A')} Hz",
            'Sections': f"{coeffs['sos'].shape[0]} biquad" if 'sos' in coeffs else 'N/A',
        })
    elif filter_key == 'NOTCH_PLI':
        info.update({
            'Type': 'IIR Notch',
            'Cutoff': f"{coeffs.get('fc', 'N/A')} Hz",
            'Q Factor': f"{coeffs.get('q', 'N/A')}",
            'Order': f"{coeffs.get('order', 'N/A')}-th order",
            'Sampling Rate': f"{coeffs.get('fs', 'N/A')} Hz",
        })
    elif filter_key == 'EMG_WAVELET':
        info.update({
            'Type': 'Wavelet Denoising',
            'Wavelet': coeffs.get('wavelet', 'db6'),
            'Level': f"{coeffs.get('level', 'N/A')}",
            'QRS Window': f"{coeffs.get('qrs_window_ms', 'N/A')} ms",
            'Sampling Rate': f"{coeffs.get('FS', 'N/A')} Hz",
            'Pre-filter': f"HPF {coeffs.get('hpf_fc', 'N/A')}Hz + Notch {coeffs.get('notch_fc', 'N/A')}Hz",
        })
    elif filter_key == 'HPF_MA':
        info.update({
            'Type': 'Butterworth High-Pass',
            'Cutoff': f"{coeffs.get('fc', 'N/A')} Hz",
            'Order': f"{coeffs.get('order', 'N/A')}-th order",
            'Sampling Rate': f"{coeffs.get('fs', 'N/A')} Hz",
            'Sections': f"{coeffs['sos'].shape[0]} biquad" if 'sos' in coeffs else 'N/A',
        })

    return info