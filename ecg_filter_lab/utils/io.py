#!/usr/bin/env python3
"""
====================================================================
I/O Utilities — Load signals from various formats
====================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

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
# NPZ FORMAT (Project Standard)
# ============================================================

def load_npz_signal(filepath: Path) -> Dict[str, Any]:
    """Load signal from project NPZ format."""
    data = np.load(filepath, allow_pickle=True)

    # Standard keys in project NPZ files
    result = {
        'noisy_ecg': data['noisy_ecg'] if 'noisy_ecg' in data else data['filtered_ecg'],
        'clean_ecg': data['clean_ecg'] if 'clean_ecg' in data else None,
        'time': data['time'] if 'time' in data else None,
        'sampling_rate': float(data['sampling_rate']) if 'sampling_rate' in data else 128.0,
        'noise_class': str(data['noise_class']) if 'noise_class' in data else 'UNKNOWN',
        'snr_db': float(data['snr_db']) if 'snr_db' in data else None,
        'filter_type': str(data['filter_type']) if 'filter_type' in data else None,
    }

    # If clean_ecg not in NPZ, try to load from shared CSV
    if result['clean_ecg'] is None:
        result['clean_ecg'] = load_clean_reference(filepath)

    return result


def load_clean_reference(npz_path: Path) -> Optional[np.ndarray]:
    """Try to load clean ECG reference from shared CSV."""
    # Look for clean CSV in common locations
    project_root = npz_path.parent.parent.parent.parent
    csv_locations = [
        project_root / "filters" / "shared_data" / "16265_ECG1_clean.csv",
        project_root / "filters" / "hpf" / "data" / "16265_ECG1_clean.csv",
        project_root / "filters" / "notch" / "data" / "16265_ECG1_clean.csv",
    ]

    for csv_path in csv_locations:
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                ecg = df['ecg1_mV'].values if 'ecg1_mV' in df.columns else df['ecg'].values
                # Load the NPZ again to get length
                data = np.load(npz_path, allow_pickle=True)
                n_samples = len(data['noisy_ecg']) if 'noisy_ecg' in data else len(data['filtered_ecg'])
                return ecg[:n_samples]
            except Exception:
                continue
    return None


# ============================================================
# CSV FORMAT
# ============================================================

def load_csv_signal(filepath: Path) -> Dict[str, Any]:
    """Load signal from CSV format."""
    df = pd.read_csv(filepath)

    # Detect columns
    time_col = None
    ecg_col = None

    for col in df.columns:
        col_lower = col.lower()
        if 'time' in col_lower or 't_' in col_lower:
            time_col = col
        elif 'ecg' in col_lower or 'signal' in col_lower or 'voltage' in col_lower:
            ecg_col = col

    if ecg_col is None:
        # Default to second column
        ecg_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    ecg = df[ecg_col].values.astype(float)

    if time_col:
        time = df[time_col].values.astype(float)
    else:
        # Assume uniform sampling, try to infer fs
        time = np.arange(len(ecg)) / 128.0  # default fs

    return {
        'noisy_ecg': ecg,
        'clean_ecg': None,
        'time': time,
        'sampling_rate': 128.0,  # default, user can override
        'noise_class': 'UNKNOWN',
        'snr_db': None,
        'filter_type': None,
    }


# ============================================================
# WFDB FORMAT (PhysioNet)
# ============================================================

def load_wfdb_signal(filepath: Path) -> Dict[str, Any]:
    """Load signal from WFDB format (.dat + .hea)."""
    try:
        import wfdb
    except ImportError:
        raise ImportError("wfdb package required for WFDB files. Install: pip install wfdb")

    # If .hea file given, use record name without extension
    if filepath.suffix == '.hea':
        record_path = filepath.with_suffix('')
    else:
        record_path = filepath

    record = wfdb.rdrecord(str(record_path))
    ecg = record.p_signal[:, 0]  # First channel
    fs = record.fs
    time = np.arange(len(ecg)) / fs

    return {
        'noisy_ecg': ecg,
        'clean_ecg': None,
        'time': time,
        'sampling_rate': float(fs),
        'noise_class': 'UNKNOWN',
        'snr_db': None,
        'filter_type': None,
    }


# ============================================================
# MAIN LOAD FUNCTION
# ============================================================

@cache_data
def load_signal_file(filepath: str | Path) -> Dict[str, Any]:
    """
    Load signal from file, auto-detecting format.
    Returns standardized dictionary.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    suffix = filepath.suffix.lower()

    if suffix == '.npz':
        return load_npz_signal(filepath)
    elif suffix == '.csv':
        return load_csv_signal(filepath)
    elif suffix in ['.dat', '.hea']:
        return load_wfdb_signal(filepath)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


# ============================================================
# LIST AVAILABLE SIGNALS IN PROJECT
# ============================================================

@cache_data
def list_available_signals(project_root: Path) -> List[Dict[str, Any]]:
    """
    Scan project for available signal files.
    Returns list of dicts with metadata for UI display.
    """
    results = []

    # Search directories
    search_dirs = [
        project_root / "filters" / "shared_data",
        project_root / "filters" / "hpf" / "data",
        project_root / "filters" / "notch" / "data",
        project_root / "filters" / "emg" / "data",
        project_root / "filters" / "ma" / "data",
        project_root / "filters" / "hpf" / "outputs",
        project_root / "filters" / "notch" / "outputs",
        project_root / "filters" / "emg" / "outputs",
        project_root / "filters" / "ma" / "outputs",
        project_root / "dataset" / "python" / "noise_generation 10s",
    ]

    for search_dir in search_dirs:
        if not search_dir.exists():
            continue

        # Find NPZ files
        for npz_file in search_dir.rglob("*.npz"):
            try:
                data = np.load(npz_file, allow_pickle=True)

                # Get signal length
                sig_key = 'noisy_ecg' if 'noisy_ecg' in data else 'filtered_ecg'
                n_samples = len(data[sig_key]) if sig_key in data else 0
                duration = n_samples / float(data['sampling_rate']) if 'sampling_rate' in data and n_samples > 0 else 0

                results.append({
                    'path': str(npz_file),
                    'name': npz_file.name,
                    'folder': npz_file.parent.name,
                    'noise_class': str(data['noise_class']) if 'noise_class' in data else 'UNKNOWN',
                    'snr_db': float(data['snr_db']) if 'snr_db' in data else None,
                    'n_samples': n_samples,
                    'duration': duration,
                    'sampling_rate': float(data['sampling_rate']) if 'sampling_rate' in data else 128.0,
                })
            except Exception:
                continue

    # Sort by folder then name
    results.sort(key=lambda x: (x['folder'], x['name']))
    return results


# ============================================================
# CREATE MIXED NOISE SIGNAL
# ============================================================

def create_mixed_signal(mixed_config: list, available_files: list, project_root: Path) -> dict | None:
    """
    Create a mixed noise signal by combining multiple noise components.
    Each component is loaded at its specified SNR and added to clean ECG.

    Args:
        mixed_config: List of dicts with 'noise' and 'snr' keys
        available_files: List of available file metadata from list_available_signals
        project_root: Project root path

    Returns:
        Dict with mixed signal data, or None on failure
    """
    # Load clean ECG reference
    clean_ecg_full, time_full = load_clean_ecg(project_root)
    if clean_ecg_full is None:
        return None

    fs = 128.0
    n_samples = int(10 * fs)  # 10 seconds standard

    # Truncate clean ECG to standard length
    clean_ecg = clean_ecg_full[:n_samples].astype(np.float64)
    time = time_full[:n_samples] if time_full is not None else np.arange(n_samples) / fs

    # Start with clean signal
    mixed_noisy = clean_ecg.copy()

    noise_to_filter = {
        'BASELINE_WANDER': 'BW',
        'PLI': 'PLI',
        'EMG': 'EMG',
        'MOTION_ARTIFACT': 'MA',
    }

    component_infos = []

    for comp in mixed_config:
        noise_type = comp['noise']
        target_snr = comp['snr']

        # Find matching file
        matching = [f for f in available_files
                   if f.get('noise_class') == noise_type and f.get('snr_db') == target_snr]
        if not matching:
            continue

        file_info = matching[0]
        data = load_signal_file(file_info['path'])
        comp_noisy = data['noisy_ecg'].astype(np.float64)
        comp_clean = data.get('clean_ecg', clean_ecg).astype(np.float64)

        # Ensure all signals are same length (10s = 1280 samples)
        target_len = n_samples

        def resize_signal(sig, target_len):
            """Resize signal to target length (truncate or pad)."""
            sig = np.asarray(sig, dtype=np.float64)
            if len(sig) > target_len:
                return sig[:target_len]
            elif len(sig) < target_len:
                padded = np.zeros(target_len, dtype=np.float64)
                padded[:len(sig)] = sig
                return padded
            return sig

        comp_noisy = resize_signal(comp_noisy, target_len)
        comp_clean = resize_signal(comp_clean, target_len)

        # Extract noise component: noisy - clean
        noise_component = comp_noisy - comp_clean

        # Scale noise to achieve target SNR when added to clean
        signal_power = np.mean(clean_ecg ** 2)
        noise_power = np.mean(noise_component ** 2)

        if noise_power > 0:
            # Desired noise power for target SNR
            desired_noise_power = signal_power / (10 ** (target_snr / 10))
            scale = np.sqrt(desired_noise_power / noise_power)
            noise_component = noise_component * scale

        mixed_noisy = mixed_noisy + noise_component
        component_infos.append(f"{noise_to_filter.get(noise_type, noise_type)} @ {target_snr}dB")

    return {
        'noisy_ecg': mixed_noisy,
        'clean_ecg': clean_ecg,
        'time': time,
        'sampling_rate': fs,
        'noise_class': 'MIXED_' + '_'.join(component_infos),
        'snr_db': None,  # Mixed - no single SNR
        'filter_type': None,
        'mixed_components': mixed_config,
    }


def load_clean_ecg(project_root: Path) -> tuple:
    """Load clean ECG reference from shared CSV."""
    csv_locations = [
        project_root / "filters" / "shared_data" / "16265_ECG1_clean.csv",
        project_root / "filters" / "hpf" / "data" / "16265_ECG1_clean.csv",
        project_root / "filters" / "notch" / "data" / "16265_ECG1_clean.csv",
    ]

    for csv_path in csv_locations:
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path, low_memory=False)
                ecg_col = 'ecg1_mV' if 'ecg1_mV' in df.columns else 'ecg'
                time_col = 'time_seconds' if 'time_seconds' in df.columns else None

                # Ensure numeric conversion
                ecg = pd.to_numeric(df[ecg_col], errors='coerce').values
                ecg = ecg[~np.isnan(ecg)]

                if time_col:
                    time = pd.to_numeric(df[time_col], errors='coerce').values
                    time = time[~np.isnan(time)]
                else:
                    time = np.arange(len(ecg)) / 128.0

                return ecg, time
            except Exception:
                continue
    return None, None


# ============================================================
# SAVE FILTERED OUTPUT
# ============================================================

def save_filtered_output(
    filepath: Path,
    time: np.ndarray,
    clean_ecg: np.ndarray,
    filtered_ecg: np.ndarray,
    sampling_rate: float,
    filter_type: str,
    snr_db: float = None,
    noise_class: str = None,
    **extra
):
    """Save filtered output in project NPZ format."""
    np.savez(filepath,
             time=time,
             clean_ecg=clean_ecg,
             filtered_ecg=filtered_ecg,
             sampling_rate=sampling_rate,
             filter_type=filter_type,
             snr_db=snr_db,
             noise_class=noise_class,
             **extra)