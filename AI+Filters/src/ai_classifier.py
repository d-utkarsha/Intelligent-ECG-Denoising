"""
==============================================================================
AI CLASSIFIER MODULE — GPX10 Pro 1D-CNN Noise Classifier
==============================================================================

Loads the trained Keras model (ecg_noise_classifier_gpx10.h5) and classifies
ECG segments into noise types: BW (Baseline Wander), PLI (Power Line
Interference), EMG (Electromyographic), MA (Motion Artifact).

The model uses 4 independent sigmoid outputs (multi-label), so a single
segment can be classified as having multiple simultaneous noise types.

Output mapping (determined from model testing):
  out[0] -> BW   (Baseline Wander)
  out[1] -> EMG  (Electromyographic / Muscle Tremor)
  out[2] -> PLI  (Power Line Interference / 50 Hz Hum)
  out[3] -> MA   (Motion Artifact / Electrode Motion)

NOTE: EMG and MA outputs are somewhat confounded in the trained model
(both out[1] and out[3] fire on EMG and Motion segments). Adjust per-class
thresholds as needed for your application.

FPGA/Verilog note: The classification stage (CNN inference) is the part
that would need to be re-implemented in Verilog/HLS for deployment on
GPX10 or an FPGA board. The filtering stage (SOS biquads + wavelet) is
more directly portable.

Author: Intelligent ECG Denoising project
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Suppress TensorFlow info/warning logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow import keras


# ---------------------------------------------------------------------------
# Paths — reference the original model file (do not duplicate)
# ---------------------------------------------------------------------------
PROJECT_ROOT_INT = Path(__file__).resolve().parent.parent.parent  # Intelligent-ECG-Denoising/
# src/ -> AI+Filters/ -> Intelligent-ECG-Denoising/
# The AI model folder may be named "AI classification" (Windows) or
# "AI identification" (Linux VM mount). Try both.
# Try retrained model first, then fall back to original
_MODEL_CANDIDATES = [
    PROJECT_ROOT_INT / "AI+Filters" / "models" / "ecg_noise_classifier_gpx10_v2.h5",
    PROJECT_ROOT_INT / "AI classification" / "ecg_noise_classifier_gpx10.h5",
    PROJECT_ROOT_INT / "AI identification" / "ecg_noise_classifier_gpx10.h5",
]
MODEL_PATH = str(next((p for p in _MODEL_CANDIDATES if os.path.exists(p)), _MODEL_CANDIDATES[0]))

# ---------------------------------------------------------------------------
# Model I/O shape (from the trained .h5)
# ---------------------------------------------------------------------------
EXPECTED_INPUT_SHAPE = (1, 384, 1)   # (batch, samples, channels) = 3 s @ 128 Hz
EXPECTED_OUTPUT_SHAPE = (1, 4)       # 4 sigmoid outputs

# Class names mapped to output indices
CLASS_NAMES = ['BW', 'EMG', 'PLI', 'MA']
CLASS_FULL_NAMES = {
    'BW':  'Baseline Wander',
    'EMG': 'Electromyographic (Muscle Tremor)',
    'PLI': 'Power Line Interference (50 Hz Hum)',
    'MA':  'Motion Artifact',
}

# Default per-class decision thresholds (tunable)
DEFAULT_THRESHOLDS = {
    'BW':  0.50,
    'EMG': 0.50,
    'PLI': 0.50,
    'MA':  0.50,
}


# ---------------------------------------------------------------------------
# Model loader (singleton pattern — load once, reuse)
# ---------------------------------------------------------------------------
_classifier_model: Optional[keras.Model] = None


def load_classifier(model_path: str = MODEL_PATH) -> keras.Model:
    """
    Load the Keras .h5 classifier model. Uses a module-level cache so the
    model is loaded only once per process.

    Parameters
    ----------
    model_path : str
        Path to the ecg_noise_classifier_gpx10.h5 file.

    Returns
    -------
    keras.Model
        The loaded model.
    """
    global _classifier_model
    if _classifier_model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Classifier model not found at: {model_path}\n"
                f"Expected location: AI classification/ecg_noise_classifier_gpx10.h5"
            )
        _classifier_model = keras.models.load_model(model_path, compile=False)
        print(f"[AI Classifier] Loaded model from: {model_path}")
        print(f"[AI Classifier] Input shape:  {_classifier_model.input_shape}")
        print(f"[AI Classifier] Output shape: {_classifier_model.output_shape}")
    return _classifier_model


def preprocess_segment(ecg_segment: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """
    Preprocess a raw ECG segment into the shape expected by the classifier.

    The model expects input of shape (1, 384, 1) — i.e., a single
    3-second segment at 128 Hz with 1 channel.

    If the segment is shorter than 384 samples, it is zero-padded.
    If longer, it is truncated to the first 384 samples.

    Parameters
    ----------
    ecg_segment : np.ndarray
        1-D array of ECG samples.
    fs : float
        Sampling frequency in Hz (default 128 Hz).

    Returns
    -------
    np.ndarray
        Array of shape (1, 384, 1) ready for model.predict().
    """
    segment = np.asarray(ecg_segment, dtype=np.float32).flatten()
    target_len = EXPECTED_INPUT_SHAPE[1]  # 384

    if len(segment) < target_len:
        # Zero-pad to 384 samples
        padded = np.zeros(target_len, dtype=np.float32)
        padded[:len(segment)] = segment
        segment = padded
    elif len(segment) > target_len:
        segment = segment[:target_len]

    # Reshape to (1, 384, 1)
    return segment.reshape(1, target_len, 1)


def classify(
    ecg_segment: np.ndarray,
    fs: float = 128.0,
    thresholds: Optional[Dict[str, float]] = None,
    model_path: str = MODEL_PATH,
) -> Dict:
    """
    Classify an ECG segment into detected noise types.

    Parameters
    ----------
    ecg_segment : np.ndarray
        1-D array of ECG samples (any length; will be padded/truncated to 384).
    fs : float
        Sampling frequency in Hz.
    thresholds : dict, optional
        Per-class decision thresholds. Keys: 'BW', 'EMG', 'PLI', 'MA'.
        If None, uses DEFAULT_THRESHOLDS.
    model_path : str
        Path to the .h5 model file.

    Returns
    -------
    dict with keys:
        'probabilities' : dict mapping class name -> float probability (0-1)
        'detected'      : list of detected class names (above threshold)
        'raw_output'    : np.ndarray of shape (4,) — raw sigmoid outputs
        'input_shape'   : tuple — shape of preprocessed input
        'fs'            : float — sampling frequency used
    """
    model = load_classifier(model_path)

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    # Preprocess
    x = preprocess_segment(ecg_segment, fs=fs)

    # Run inference
    raw_output = model.predict(x, verbose=0)[0]  # shape (4,)

    # Build probability dict
    probabilities = {}
    detected = []
    for i, class_name in enumerate(CLASS_NAMES):
        prob = float(raw_output[i])
        probabilities[class_name] = prob
        thresh = thresholds.get(class_name, DEFAULT_THRESHOLDS[class_name])
        if prob >= thresh:
            detected.append(class_name)

    return {
        'probabilities': probabilities,
        'detected': detected,
        'raw_output': raw_output,
        'input_shape': x.shape,
        'fs': fs,
        'thresholds_used': thresholds,
    }


def classify_batch(
    segments: List[np.ndarray],
    fs: float = 128.0,
    thresholds: Optional[Dict[str, float]] = None,
    model_path: str = MODEL_PATH,
) -> List[Dict]:
    """
    Classify multiple ECG segments in a single batch (more efficient than
    calling classify() in a loop).

    Parameters
    ----------
    segments : list of np.ndarray
        List of 1-D ECG arrays.
    fs : float
        Sampling frequency in Hz.
    thresholds : dict, optional
        Per-class decision thresholds.
    model_path : str
        Path to the .h5 model file.

    Returns
    -------
    list of dict — one result dict per segment (same format as classify()).
    """
    model = load_classifier(model_path)

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    # Preprocess all segments
    preprocessed = []
    for seg in segments:
        preprocessed.append(preprocess_segment(seg, fs=fs))
    x_batch = np.vstack(preprocessed)  # shape (N, 384, 1)

    # Run inference on batch
    raw_outputs = model.predict(x_batch, verbose=0)  # shape (N, 4)

    results = []
    for i, raw_output in enumerate(raw_outputs):
        probabilities = {}
        detected = []
        for j, class_name in enumerate(CLASS_NAMES):
            prob = float(raw_output[j])
            probabilities[class_name] = prob
            thresh = thresholds.get(class_name, DEFAULT_THRESHOLDS[class_name])
            if prob >= thresh:
                detected.append(class_name)

        results.append({
            'probabilities': probabilities,
            'detected': detected,
            'raw_output': raw_output,
            'input_shape': x_batch[i].shape,
            'fs': fs,
            'thresholds_used': thresholds,
        })

    return results


def get_filter_chain_for_classes(
    detected_classes: List[str],
) -> List[str]:
    """
    Given a list of detected noise classes, return the ordered filter chain
    to apply. Order matters for cascaded filtering:

      BW (HPF 0.5Hz) -> PLI (Notch 50Hz) -> EMG (Wavelet) -> MA (HPF 1.0Hz)

    If EMG is detected, the EMG wavelet filter internally applies its own
    HPF(0.5Hz) + Notch(50Hz) pre-filter, so separate BW/PLI filters are
    skipped before EMG to avoid redundancy.

    Parameters
    ----------
    detected_classes : list of str
        Detected class names (subset of ['BW', 'EMG', 'PLI', 'MA']).

    Returns
    -------
    list of str — ordered filter names to apply.
    """
    detected_set = set(detected_classes)
    chain = []

    has_emg = 'EMG' in detected_set

    # 1. Baseline Wander — HPF 0.5 Hz
    #    Skip if EMG is also detected (EMG wavelet pre-filters with HPF+Notch)
    if 'BW' in detected_set and not has_emg:
        chain.append('HPF_BW')      # 0.5 Hz Butterworth HPF

    # 2. Power Line Interference — Notch 50 Hz
    #    Skip if EMG is also detected (EMG wavelet pre-filters with HPF+Notch)
    if 'PLI' in detected_set and not has_emg:
        chain.append('NOTCH_PLI')   # 50 Hz IIR Notch

    # 3. Electromyographic — Wavelet db6 L6 (includes HPF+Notch pre-filter)
    if 'EMG' in detected_set:
        chain.append('EMG_WAVELET') # db6 wavelet, universal threshold, non-QRS

    # 4. Motion Artifact — HPF 1.0 Hz
    if 'MA' in detected_set:
        chain.append('HPF_MA')      # 1.0 Hz Butterworth HPF

    # 5. If nothing detected, signal is clean — pass through unchanged
    return chain


if __name__ == "__main__":
    # Quick self-test: create a dummy segment and classify
    print("=== AI Classifier Self-Test ===")
    dummy = np.random.randn(384).astype(np.float32)
    result = classify(dummy)
    print(f"Input shape: {result['input_shape']}")
    print(f"Probabilities: {result['probabilities']}")
    print(f"Detected: {result['detected']}")
    print(f"Filter chain: {get_filter_chain_for_classes(result['detected'])}")
    print("Self-test complete.")