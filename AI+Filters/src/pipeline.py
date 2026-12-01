"""
==============================================================================
MAIN PIPELINE — AI Classifier -> Filter Routing
==============================================================================

End-to-end pipeline:
  1. Load ECG segment (from .npz, .csv, or raw array)
  2. Run AI classifier -> detected noise classes
  3. Route through appropriate filters in order:
       BW(HPF 0.5Hz) -> PLI(Notch 50Hz) -> EMG(Wavelet) -> MA(HPF 1.0Hz)
  4. Compute denoising metrics (SNR, MSE, correlation, PRD) if clean reference available
  5. Save filtered output + metadata

Uses:
  - src/ai_classifier.py    — h5 model inference
  - src/filter_bank.py      — saved filter coefficients
  - filters/*/outputs/      — pre-designed filter coefficients (read-only)

FPGA/Verilog note: This pipeline is structured so that each stage
(classifier, biquad filters, wavelet) is independently replaceable.
For FPGA deployment, the biquad SOS filters map directly to Verilog;
the CNN classifier would need HLS/Verilog re-implementation.

Author: Intelligent ECG Denoising project
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

# Add src to path for imports
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ai_classifier import (
    classify, classify_batch, get_filter_chain_for_classes,
    CLASS_NAMES, CLASS_FULL_NAMES, DEFAULT_THRESHOLDS, MODEL_PATH,
)
from filter_bank import (
    apply_filter_chain, apply_filter,
    load_hpf_coeffs, load_notch_coeffs, load_emg_config, load_ma_coeffs,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# ECG segment loader
# ---------------------------------------------------------------------------
def load_segment_from_npz(npz_path: str) -> Dict[str, Any]:
    """
    Load a noisy ECG segment and its metadata from an .npz file.

    Expected keys (from dataset/python/noise_generation 3s/):
      noisy_ecg, clean_ecg, time, sampling_rate, snr_db,
      record, channel, noise_class (may be missing in some files)

    Returns dict with: noisy_ecg, clean_ecg (may be None), time, fs,
    snr_db, noise_class (from filename if not in file), source_path.
    """
    data = np.load(npz_path, allow_pickle=True)

    noisy = data['noisy_ecg'].astype(np.float64).flatten()
    fs = float(data.get('sampling_rate', 128.0))

    clean = None
    if 'clean_ecg' in data.files:
        clean = data['clean_ecg'].astype(np.float64).flatten()

    snr_db = None
    if 'snr_db' in data.files:
        snr_db = float(data['snr_db'])

    # Derive noise_class from filename if not in file
    noise_class_from_file = None
    if 'noise_class' in data.files:
        nc = data['noise_class']
        noise_class_from_file = str(nc) if not isinstance(nc, np.ndarray) else str(nc.item())

    # Derive from filename as fallback
    fname = Path(npz_path).name.upper()
    if 'BW' in fname or 'BASELINE' in fname:
        noise_class_from_filename = 'BW'
    elif 'PLI' in fname:
        noise_class_from_filename = 'PLI'
    elif 'EMG' in fname:
        noise_class_from_filename = 'EMG'
    elif 'MOTION' in fname:
        noise_class_from_filename = 'MA'
    elif 'MIXED' in fname or 'QUAD' in fname:
        noise_class_from_filename = 'MIXED'
    else:
        noise_class_from_filename = 'UNKNOWN'

    noise_class = noise_class_from_file if noise_class_from_file else noise_class_from_filename

    return {
        'noisy_ecg': noisy,
        'clean_ecg': clean,
        'time': data.get('time', None),
        'fs': fs,
        'snr_db': snr_db,
        'noise_class': noise_class,
        'source_path': str(npz_path),
        'source_file': Path(npz_path).name,
    }


def load_segment_from_csv(csv_path: str, ecg_column: str = 'ecg1_mV',
                          time_column: str = 'time_seconds',
                          fs: float = 128.0) -> Dict[str, Any]:
    """Load ECG from CSV file."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    ecg = df[ecg_column].values.astype(np.float64).flatten()
    time = df[time_column].values.astype(np.float64).flatten() if time_column in df.columns else None
    return {
        'noisy_ecg': ecg,
        'clean_ecg': None,
        'time': time,
        'fs': fs,
        'snr_db': None,
        'noise_class': 'UNKNOWN',
        'source_path': str(csv_path),
        'source_file': Path(csv_path).name,
    }


# ---------------------------------------------------------------------------
# Core pipeline function
# ---------------------------------------------------------------------------
def run_pipeline_on_segment(
    noisy_ecg: np.ndarray,
    clean_ecg: Optional[np.ndarray] = None,
    fs: float = 128.0,
    thresholds: Optional[Dict[str, float]] = None,
    model_path: Optional[str] = None,
    save_output: bool = False,
    output_dir: Optional[str] = None,
    source_file: str = 'unknown',
) -> Dict[str, Any]:
    """
    Run the full AI -> filter pipeline on a single ECG segment.

    Parameters
    ----------
    noisy_ecg : np.ndarray
        1-D noisy ECG signal.
    clean_ecg : np.ndarray, optional
        Clean reference ECG for metric computation.
    fs : float
        Sampling frequency in Hz.
    thresholds : dict, optional
        Per-class classification thresholds.
    model_path : str, optional
        Path to the .h5 model file.
    save_output : bool
        Whether to save filtered output as .npz.
    output_dir : str, optional
        Directory to save outputs (required if save_output=True).
    source_file : str
        Name of the source file (for metadata).

    Returns
    -------
    result : dict with keys:
        'noisy_ecg'           : original input signal
        'filtered_ecg'        : denoised output signal
        'clean_ecg'           : clean reference (or None)
        'classification'      : dict from ai_classifier.classify()
        'filter_chain'        : list of filter names applied
        'filter_steps'        : list of per-filter step info
        'metrics'             : dict of SNR/MSE/correlation/PRD (if clean available)
        'fs'                  : sampling frequency
        'source_file'         : source filename
        'saved_path'          : path where output was saved (or None)
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    # --- Step 1: AI Classification ---
    classification = classify(noisy_ecg, fs=fs, thresholds=thresholds,
                              model_path=model_path or MODEL_PATH)
    detected_classes = classification['detected']

    # --- Step 2: Determine filter chain ---
    filter_chain = get_filter_chain_for_classes(detected_classes)

    # --- Step 3: Apply filters ---
    filtered_ecg, filter_steps = apply_filter_chain(
        noisy_ecg, filter_chain
    )

    # --- Step 4: Compute metrics (if clean reference available) ---
    metrics = {}
    if clean_ecg is not None:
        # Ensure same length for comparison
        min_len = min(len(clean_ecg), len(filtered_ecg), len(noisy_ecg))
        clean_c = clean_ecg[:min_len]
        filtered_c = filtered_ecg[:min_len]
        noisy_c = noisy_ecg[:min_len]

        metrics = {
            'snr_in_db': compute_snr(clean_c, noisy_c),
            'snr_out_db': compute_snr(clean_c, filtered_c),
            'snr_improvement_db': compute_snr(clean_c, filtered_c) - compute_snr(clean_c, noisy_c),
            'mse': compute_mse(clean_c, filtered_c),
            'correlation': compute_correlation(clean_c, filtered_c),
            'prd': compute_prd(clean_c, filtered_c),
        }

    # --- Step 5: Save output ---
    saved_path = None
    if save_output and output_dir is not None:
        output_dir = Path(output_dir)
        (output_dir / 'filtered').mkdir(parents=True, exist_ok=True)
        (output_dir / 'metrics').mkdir(parents=True, exist_ok=True)

        stem = Path(source_file).stem
        out_path = output_dir / 'filtered' / f"{stem}_denoised.npz"
        np.savez(out_path,
                 time=None,
                 clean_ecg=clean_ecg,
                 filtered_ecg=filtered_ecg,
                 noisy_ecg=noisy_ecg,
                 sampling_rate=fs,
                 filter_chain=json.dumps(filter_chain),
                 detected_classes=json.dumps(detected_classes),
                 probabilities=json.dumps(classification['probabilities']),
                 snr_db=classification.get('fs', fs),
                 source_file=source_file)

        # Save metrics JSON
        metrics_path = output_dir / 'metrics' / f"{stem}_metrics.json"
        metrics_record = {
            'source_file': source_file,
            'true_noise_class': None,  # set by caller if known
            'detected_classes': detected_classes,
            'probabilities': classification['probabilities'],
            'filter_chain': filter_chain,
            'filter_steps': filter_steps,
            'metrics': metrics,
            'fs': fs,
        }
        with open(metrics_path, 'w') as f:
            json.dump(metrics_record, f, indent=2)
        saved_path = str(out_path)

    return {
        'noisy_ecg': noisy_ecg,
        'filtered_ecg': filtered_ecg,
        'clean_ecg': clean_ecg,
        'classification': classification,
        'filter_chain': filter_chain,
        'filter_steps': filter_steps,
        'metrics': metrics,
        'fs': fs,
        'source_file': source_file,
        'saved_path': saved_path,
    }


def run_pipeline_on_npz_file(
    npz_path: str,
    thresholds: Optional[Dict[str, float]] = None,
    model_path: Optional[str] = None,
    save_output: bool = True,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the full pipeline on an .npz test file.

    Parameters
    ----------
    npz_path : str
        Path to the .npz file.
    thresholds : dict, optional
        Classification thresholds.
    model_path : str, optional
        Path to the .h5 model.
    save_output : bool
        Save filtered output and metrics.
    output_dir : str, optional
        Output directory (defaults to AI+Filters/outputs/).

    Returns
    -------
    result dict (same as run_pipeline_on_segment) plus 'true_noise_class'.
    """
    if output_dir is None:
        output_dir = str(Path(__file__).resolve().parent.parent / 'outputs')

    # Load segment
    seg = load_segment_from_npz(npz_path)

    # Run pipeline
    result = run_pipeline_on_segment(
        noisy_ecg=seg['noisy_ecg'],
        clean_ecg=seg['clean_ecg'],
        fs=seg['fs'],
        thresholds=thresholds,
        model_path=model_path,
        save_output=save_output,
        output_dir=output_dir,
        source_file=seg['source_file'],
    )

    # Add true noise class from file
    result['true_noise_class'] = seg['noise_class']
    result['source_path'] = seg['source_path']

    # Update the saved metrics JSON with true class
    if save_output and result['saved_path'] is not None:
        metrics_path = Path(result['saved_path']).parent.parent / 'metrics' / \
                       (Path(result['saved_path']).stem.replace('_denoised', '_metrics') + '.json')
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                metrics_record = json.load(f)
            metrics_record['true_noise_class'] = seg['noise_class']
            with open(metrics_path, 'w') as f:
                json.dump(metrics_record, f, indent=2)

    return result


def run_batch_on_folder(
    folder_path: str,
    thresholds: Optional[Dict[str, float]] = None,
    model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    pattern: str = '*.npz',
) -> List[Dict[str, Any]]:
    """
    Run the pipeline on all .npz files in a folder (and subfolders).

    Parameters
    ----------
    folder_path : str
        Root folder to search for .npz files.
    thresholds : dict, optional
        Classification thresholds.
    model_path : str, optional
        Path to the .h5 model.
    output_dir : str, optional
        Output directory.
    pattern : str
        Glob pattern for files (default '*.npz').

    Returns
    -------
    list of result dicts — one per file.
    """
    if output_dir is None:
        output_dir = str(Path(__file__).resolve().parent.parent / 'outputs')

    folder = Path(folder_path)
    npz_files = sorted(folder.rglob(pattern))

    print(f"[Pipeline] Found {len(npz_files)} files matching '{pattern}' in {folder}")
    print(f"[Pipeline] Output directory: {output_dir}")
    print(f"[Pipeline] Thresholds: {thresholds or DEFAULT_THRESHOLDS}")
    print("=" * 70)

    results = []
    for i, npz_path in enumerate(npz_files, 1):
        print(f"\n[{i}/{len(npz_files)}] {npz_path.name}")
        try:
            result = run_pipeline_on_npz_file(
                npz_path=str(npz_path),
                thresholds=thresholds,
                model_path=model_path,
                save_output=True,
                output_dir=output_dir,
            )
            results.append(result)

            # Print summary line
            det = result['classification']['detected']
            chain = result['filter_chain']
            m = result['metrics']
            m_str = (f"SNR_in={m.get('snr_in_db', float('nan')):.1f} dB, "
                     f"SNR_out={m.get('snr_out_db', float('nan')):.1f} dB, "
                     f"Corr={m.get('correlation', float('nan')):.4f}") if m else "no clean ref"
            print(f"    True class: {result['true_noise_class']:15s} | "
                  f"Detected: {det} | "
                  f"Chain: {chain if chain else '(clean/passthrough)'} | "
                  f"{m_str}")

        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"[Pipeline] Batch complete: {len(results)}/{len(npz_files)} files processed")
    print(f"[Pipeline] Results saved to: {output_dir}")

    return results


def generate_batch_summary(
    results: List[Dict[str, Any]],
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a summary report from batch results.

    Parameters
    ----------
    results : list of dict
        Pipeline results from run_batch_on_folder().
    output_dir : str, optional
        Directory to save summary files.

    Returns
    -------
    summary dict with overall stats and per-class breakdown.
    """
    if output_dir is None:
        output_dir = str(Path(__file__).resolve().parent.parent / 'outputs')
    output_dir = Path(output_dir)
    (output_dir / 'tables').mkdir(parents=True, exist_ok=True)

    total = len(results)
    successful = [r for r in results if r['metrics']]
    no_clean = [r for r in results if not r['metrics']]

    # Overall metrics
    if successful:
        snr_in = [r['metrics']['snr_in_db'] for r in successful]
        snr_out = [r['metrics']['snr_out_db'] for r in successful]
        snr_imp = [r['metrics']['snr_improvement_db'] for r in successful]
        mse_vals = [r['metrics']['mse'] for r in successful]
        corr_vals = [r['metrics']['correlation'] for r in successful]
        prd_vals = [r['metrics']['prd'] for r in successful]

        overall = {
            'total_files': total,
            'files_with_clean_ref': len(successful),
            'files_without_clean_ref': len(no_clean),
            'avg_snr_in_db': float(np.mean(snr_in)),
            'avg_snr_out_db': float(np.mean(snr_out)),
            'avg_snr_improvement_db': float(np.mean(snr_imp)),
            'avg_mse': float(np.mean(mse_vals)),
            'avg_correlation': float(np.mean(corr_vals)),
            'avg_prd': float(np.mean(prd_vals)),
            'min_correlation': float(np.min(corr_vals)),
            'max_correlation': float(np.max(corr_vals)),
        }
    else:
        overall = {
            'total_files': total,
            'files_with_clean_ref': 0,
            'files_without_clean_ref': len(no_clean),
        }

    # Per true-class breakdown
    class_breakdown = {}
    for r in results:
        true_cls = r['true_noise_class'] or 'UNKNOWN'
        if true_cls not in class_breakdown:
            class_breakdown[true_cls] = {
                'count': 0,
                'detected_as': {},
                'filter_chains_used': {},
                'metrics': [],
            }
        cb = class_breakdown[true_cls]
        cb['count'] += 1

        # Track what the AI detected
        det_key = '+'.join(sorted(r['classification']['detected'])) if r['classification']['detected'] else 'CLEAN'
        cb['detected_as'][det_key] = cb['detected_as'].get(det_key, 0) + 1

        # Track filter chains used
        chain_key = '->'.join(r['filter_chain']) if r['filter_chain'] else 'PASSTHROUGH'
        cb['filter_chains_used'][chain_key] = cb['filter_chains_used'].get(chain_key, 0) + 1

        # Track metrics
        if r['metrics']:
            cb['metrics'].append(r['metrics'])

    # Compute per-class average metrics
    for true_cls, cb in class_breakdown.items():
        if cb['metrics']:
            snr_imp = [m['snr_improvement_db'] for m in cb['metrics']]
            corr = [m['correlation'] for m in cb['metrics']]
            cb['avg_snr_improvement_db'] = float(np.mean(snr_imp))
            cb['avg_correlation'] = float(np.mean(corr))
            cb['avg_prd'] = float(np.mean([m['prd'] for m in cb['metrics']]))

    summary = {
        'overall': overall,
        'per_class': class_breakdown,
        'thresholds_used': results[0]['classification']['thresholds_used'] if results else DEFAULT_THRESHOLDS,
    }

    # Save summary JSON
    summary_path = output_dir / 'tables' / 'batch_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Save summary CSV
    csv_path = output_dir / 'tables' / 'batch_summary.csv'
    with open(csv_path, 'w') as f:
        f.write('source_file,true_noise_class,detected_classes,filter_chain,')
        f.write('snr_in_db,snr_out_db,snr_improvement_db,mse,correlation,prd,saved_path\n')
        for r in results:
            m = r['metrics']
            f.write(f"{r['source_file']},{r['true_noise_class']},")
            f.write(f"{'+'.join(sorted(r['classification']['detected'])) or 'CLEAN'},")
            f.write(f"{'->'.join(r['filter_chain']) or 'PASSTHROUGH'},")
            if m:
                f.write(f"{m['snr_in_db']:.4f},{m['snr_out_db']:.4f},{m['snr_improvement_db']:.4f},")
                f.write(f"{m['mse']:.6f},{m['correlation']:.6f},{m['prd']:.4f},")
            else:
                f.write("N/A,N/A,N/A,N/A,N/A,N/A,")
            f.write(f"{r['saved_path'] or ''}\n")

    print(f"\n[Summary] Saved JSON: {summary_path}")
    print(f"[Summary] Saved CSV:  {csv_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("BATCH SUMMARY")
    print("=" * 70)
    print(f"Total files:        {overall.get('total_files', 0)}")
    print(f"With clean ref:     {overall.get('files_with_clean_ref', 0)}")
    print(f"Without clean ref:  {overall.get('files_without_clean_ref', 0)}")
    if 'avg_snr_improvement_db' in overall:
        print(f"Avg SNR in:         {overall['avg_snr_in_db']:.2f} dB")
        print(f"Avg SNR out:        {overall['avg_snr_out_db']:.2f} dB")
        print(f"Avg SNR improvement: {overall['avg_snr_improvement_db']:+.2f} dB")
        print(f"Avg correlation:    {overall['avg_correlation']:.4f}")
        print(f"Avg PRD:            {overall['avg_prd']:.2f}%")

    print("\nPer true-class breakdown:")
    for true_cls, cb in sorted(class_breakdown.items()):
        print(f"  {true_cls:20s} count={cb['count']:3d}  "
              f"avg_corr={cb.get('avg_correlation', float('nan')):.4f}  "
              f"avg_SNR_imp={cb.get('avg_snr_improvement_db', float('nan')):+.2f} dB")
        print(f"    Detected as: {cb['detected_as']}")
        print(f"    Chains used: {cb['filter_chains_used']}")

    return summary


if __name__ == "__main__":
    print("=== Pipeline Module Self-Test ===")
    # Test with dummy data
    dummy_noisy = np.random.randn(384).astype(np.float64)
    dummy_clean = np.random.randn(384).astype(np.float64) * 0.5

    result = run_pipeline_on_segment(
        noisy_ecg=dummy_noisy,
        clean_ecg=dummy_clean,
        fs=128.0,
        source_file='dummy_test.npz',
    )
    print(f"Detected classes: {result['classification']['detected']}")
    print(f"Filter chain: {result['filter_chain']}")
    print(f"Filter steps: {result['filter_steps']}")
    if result['metrics']:
        print(f"Metrics: SNR_in={result['metrics']['snr_in_db']:.1f} dB, "
              f"SNR_out={result['metrics']['snr_out_db']:.1f} dB, "
              f"Corr={result['metrics']['correlation']:.4f}")
    print("Pipeline self-test complete.")