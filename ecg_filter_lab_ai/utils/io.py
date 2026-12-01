"""
==============================================================================
I/O Utilities — Load signals from various formats (AI-Integrated Filter Lab)
==============================================================================

Loads ECG signals from NPZ, CSV, and WFDB formats for the AI-integrated
filter lab. References the original project data directories — does not
modify any existing files.

Author: Intelligent ECG Denoising project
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


# ============================================================================
# NPZ FORMAT (Project Standard)
# ============================================================================

def load_npz_signal(filepath: Path) -> Dict[str, Any]:
    """Load signal from project NPZ format."""
    data = np.load(filepath, allow_pickle=True)

    result = {
        'noisy_ecg': data['noisy_ecg'].astype(np.float64).flatten()
        if 'noisy_ecg' in data else None,
        'clean_ecg': data['clean_ecg'].astype(np.float64).flatten()
        if 'clean_ecg' in data else None,
        'time': data['time'].astype(np.float64).flatten()
        if 'time' in data else None,
        'sampling_rate': float(data['sampling_rate'])
        if 'sampling_rate' in data else 128.0,
        'noise_class': str(data['noise_class'])
        if 'noise_class' in data else 'UNKNOWN',
        'snr_db': float(data['snr_db'])
        if 'snr_db' in data else None,
        'filter_type': str(data['filter_type'])
        if 'filter_type' in data else None,
        'source_file': Path(filepath).name,
        'source_path': str(filepath),
    }

    # If clean_ecg not in NPZ, try to load from shared CSV
    if result['clean_ecg'] is None:
        result['clean_ecg'] = load_clean_reference(filepath)

    return result


def load_clean_reference(npz_path: Path) -> Optional[np.ndarray]:
    """Try to load clean ECG reference from shared CSV."""
    npz_path = Path(npz_path)
    project_root = npz_path.parent.parent.parent  # Intelligent-ECG-Denoising/

    # Try dataset/processed clean CSV first
    clean_csv = project_root / "dataset" / "processed" / "16265_ECG1_clean.csv"
    if clean_csv.exists():
        try:
            df = pd.read_csv(clean_csv)
            col = 'ecg1_mV' if 'ecg1_mV' in df.columns else df.columns[1]
            return df[col].values.astype(np.float64).flatten()
        except Exception:
            pass

    return None


def load_csv_signal(filepath: Path, fs: float = 128.0) -> Dict[str, Any]:
    """Load signal from CSV file with time, ecg columns."""
    df = pd.read_csv(filepath)
    col_lower = {c.lower(): c for c in df.columns}

    # Find ECG column
    ecg_col = None
    for key in ['ecg1_mv', 'ecg', 'signal', 'amplitude', 'mvl']:
        if key in col_lower:
            ecg_col = col_lower[key]
            break

    if ecg_col is None:
        ecg_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    # Find time column
    time_col = None
    for key in ['time', 'time_seconds', 't']:
        if key in col_lower:
            time_col = col_lower[key]
            break

    ecg = df[ecg_col].values.astype(np.float64).flatten()
    time = df[time_col].values.astype(np.float64).flatten() if time_col else np.arange(len(ecg)) / fs

    return {
        'noisy_ecg': ecg,
        'clean_ecg': None,
        'time': time,
        'sampling_rate': fs,
        'noise_class': 'UNKNOWN',
        'snr_db': None,
        'filter_type': None,
        'source_file': Path(filepath).name,
        'source_path': str(filepath),
    }


def load_wfdb_signal(dat_path: Path, hea_path: Path) -> Dict[str, Any]:
    """Load signal from WFDB .dat + .hea pair (requires wfdb package)."""
    try:
        import wfdb
    except ImportError:
        raise ImportError(
            "WFDB support requires the 'wfdb' package. "
            "Install with: pip install wfdb"
        )

    record = wfdb.rdrecord(str(dat_path.with_suffix('')))
    sig = record.p_signal[:, 0].astype(np.float64).flatten()
    fs = float(record.fs)
    time = np.arange(len(sig)) / fs

    return {
        'noisy_ecg': sig,
        'clean_ecg': None,
        'time': time,
        'sampling_rate': fs,
        'noise_class': 'UNKNOWN',
        'snr_db': None,
        'filter_type': None,
        'source_file': dat_path.name,
        'source_path': str(dat_path),
    }


def load_signal_file(filepath: str, fs: float = 128.0) -> Dict[str, Any]:
    """Auto-detect file format and load signal."""
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix == '.npz':
        return load_npz_signal(filepath)
    elif suffix == '.csv':
        return load_csv_signal(filepath, fs=fs)
    elif suffix == '.dat':
        hea_path = filepath.with_suffix('.hea')
        if not hea_path.exists():
            raise ValueError(
                f"WFDB .dat file found but missing .hea header: {hea_path.name}. "
                f"Please upload both .dat and .hea files together."
            )
        return load_wfdb_signal(filepath, hea_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def list_available_signals(project_root: Path) -> List[Dict[str, Any]]:
    """List all available NPZ signal files in the project data directories."""
    project_root = Path(project_root)
    search_dirs = [
        project_root / "dataset" / "python" / "noise_generation 3s",
        project_root / "dataset" / "python" / "noise_generation 10s",
        project_root / "dataset" / "processed",
    ]

    results = []
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for npz_file in sorted(search_dir.rglob('*.npz')):
            try:
                data = np.load(npz_file, allow_pickle=True)
                results.append({
                    'name': npz_file.name,
                    'path': str(npz_file),
                    'folder': str(npz_file.parent),
                    'noise_class': str(data['noise_class']) if 'noise_class' in data else 'UNKNOWN',
                    'snr_db': float(data['snr_db']) if 'snr_db' in data else None,
                    'n_samples': len(data['noisy_ecg']) if 'noisy_ecg' in data else 0,
                    'duration': (len(data['noisy_ecg']) / float(data.get('sampling_rate', 128.0)))
                    if 'noisy_ecg' in data else 0,
                    'sampling_rate': float(data.get('sampling_rate', 128.0)),
                })
            except Exception:
                continue

    return results


def create_mixed_signal(
    mixed_config: List[Dict],
    available_files: List[Dict],
    project_root: Path
) -> Optional[Dict[str, Any]]:
    """Create a mixed noise signal by combining multiple noise components."""
    try:
        # Load the first component as base
        base = mixed_config[0]
        base_file = None
        for f in available_files:
            if (f['noise_class'] == base['noise'] and
                    f['snr_db'] == base['snr']):
                base_file = f
                break

        if base_file is None:
            return None

        base_data = load_npz_signal(Path(base_file['path']))
        mixed_ecg = base_data['noisy_ecg'].copy()
        clean_ecg = base_data.get('clean_ecg')
        fs = base_data['sampling_rate']
        time = base_data.get('time')

        # Add other components
        for comp in mixed_config[1:]:
            comp_file = None
            for f in available_files:
                if (f['noise_class'] == comp['noise'] and
                        f['snr_db'] == comp['snr']):
                    comp_file = f
                    break

            if comp_file is None:
                continue

            comp_data = load_npz_signal(Path(comp_file['path']))
            comp_ecg = comp_data['noisy_ecg']

            # Align lengths
            min_len = min(len(mixed_ecg), len(comp_ecg))
            mixed_ecg = mixed_ecg[:min_len] + comp_ecg[:min_len]
            if clean_ecg is not None:
                clean_ecg = clean_ecg[:min_len]
            if time is not None:
                time = time[:min_len]

        noise_str = '+'.join([c['noise'] for c in mixed_config])

        return {
            'noisy_ecg': mixed_ecg,
            'clean_ecg': clean_ecg,
            'time': time,
            'sampling_rate': fs,
            'noise_class': noise_str,
            'snr_db': None,
            'filter_type': None,
            'source_file': 'MIXED_' + noise_str,
            'source_path': 'mixed',
            'mixed_components': mixed_config,
        }
    except Exception:
        return None