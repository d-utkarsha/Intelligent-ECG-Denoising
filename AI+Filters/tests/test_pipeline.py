"""
==============================================================================
TEST HARNESS — AI+Filters Pipeline Validation
==============================================================================

Runs the full AI classifier -> filter routing pipeline on all test cases
from dataset/python/noise_generation 3s/ (and 10s if available).

Test coverage:
  - Single noise: BW, PLI, EMG, MA (at 6, 12, 18, 24 dB SNR)
  - Mixed noise: BW+EMG, BW+PLI, BW+MA, EMG+MA, BW+PLI+EMG,
                 BW+PLI+MA, BW+EMG+MA, PLI+EMG+MA, quad-noise
  - Clean signal (passthrough case)

Outputs saved to AI+Filters/outputs/:
  - outputs/filtered/*_denoised.npz      — denoised signals
  - outputs/metrics/*_metrics.json       — per-file metrics
  - results/plots/*.png                  — before/after time-domain plots
  - results/tables/batch_summary.json    — overall summary
  - results/tables/batch_summary.csv     — per-file CSV

FPGA/Verilog note: Results here are the golden reference (float64, Python).
When porting to Verilog later, compare FPGA output against these saved
results to verify bit-accurate behavior within tolerance.

Author: Intelligent ECG Denoising project
"""

import os
import sys
import glob
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional

# Add src to path (tests/ -> AI+Filters/src/)
_SRC_DIR = Path(__file__).resolve().parent.parent / 'src'
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pipeline import (
    run_pipeline_on_npz_file,
    run_batch_on_folder,
    generate_batch_summary,
    compute_snr, compute_mse, compute_correlation, compute_prd,
)
from ai_classifier import DEFAULT_THRESHOLDS, CLASS_NAMES


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # Intelligent-ECG-Denoising/
# tests/ -> AI+Filters/ -> Intelligent-ECG-Denoising/
DATA_DIR_3S = _PROJECT_ROOT / "dataset" / "python" / "noise_generation 3s"
DATA_DIR_10S = _PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s"

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------
def plot_before_after(
    time: np.ndarray,
    noisy: np.ndarray,
    filtered: np.ndarray,
    clean: Optional[np.ndarray],
    snr_db: Optional[float],
    true_class: str,
    detected: List[str],
    filter_chain: List[str],
    metrics: Optional[Dict],
    save_path: str,
):
    """
    Create a before/after comparison plot for a single test case.
    """
    n_samples = min(len(time), len(noisy), len(filtered))
    time = time[:n_samples]
    noisy = noisy[:n_samples]
    filtered = filtered[:n_samples]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel 1: Clean reference (if available)
    if clean is not None:
        clean_c = clean[:n_samples]
        axes[0].plot(time, clean_c, 'k-', linewidth=0.5)
        axes[0].set_ylabel('Amplitude (mV)')
        axes[0].set_title(f'Clean ECG Reference — True class: {true_class}')
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, 'No clean reference available',
                     ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_ylabel('Amplitude (mV)')
        axes[0].set_title(f'Clean ECG Reference — True class: {true_class}')

    # Panel 2: Noisy input
    axes[1].plot(time, noisy, 'r-', linewidth=0.5)
    axes[1].set_ylabel('Amplitude (mV)')
    snr_str = f' (SNR: {snr_db} dB)' if snr_db is not None else ''
    axes[1].set_title(f'Noisy ECG Input{str(snr_str)} — Detected: {"+".join(detected) if detected else "CLEAN"}')
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Filtered output
    chain_str = ' -> '.join(filter_chain) if filter_chain else 'PASSTHROUGH'
    axes[2].plot(time, filtered, 'b-', linewidth=0.5)
    axes[2].set_ylabel('Amplitude (mV)')
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_title(f'Denoised Output — Chain: {chain_str}')
    axes[2].grid(True, alpha=0.3)

    # Add metrics text box if available
    if metrics:
        textstr = (
            f"SNR in:  {metrics['snr_in_db']:.2f} dB\n"
            f"SNR out: {metrics['snr_out_db']:.2f} dB\n"
            f"Improv:  {metrics['snr_improvement_db']:+.2f} dB\n"
            f"MSE:     {metrics['mse']:.6f}\n"
            f"Corr:    {metrics['correlation']:.4f}\n"
            f"PRD:     {metrics['prd']:.2f}%"
        )
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        axes[2].text(0.02, 0.98, textstr, transform=axes[2].transAxes,
                     fontsize=9, verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# ---------------------------------------------------------------------------
# Main test runner
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("AI+Filters TEST HARNESS")
    print("=" * 70)
    print(f"Data directory (3s): {DATA_DIR_3S}")
    print(f"Data directory (10s): {DATA_DIR_10S}")
    print(f"Outputs directory:   {OUTPUTS_DIR}")
    print(f"Results directory:   {RESULTS_DIR}")
    print(f"Classification thresholds: {DEFAULT_THRESHOLDS}")
    print("=" * 70)

    # Ensure output directories exist
    for d in [OUTPUTS_DIR / 'filtered', OUTPUTS_DIR / 'metrics',
              PLOTS_DIR, TABLES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Check data exists
    if not DATA_DIR_3S.exists():
        print(f"\nERROR: Data directory not found: {DATA_DIR_3S}")
        print("Please ensure dataset/python/noise_generation 3s/ exists.")
        return

    # Find all .npz files
    npz_files = sorted(DATA_DIR_3S.rglob('*.npz'))
    print(f"\nFound {len(npz_files)} test .npz files in 3s dataset")

    # Also check 10s dataset
    if DATA_DIR_10S.exists():
        npz_files_10s = sorted(DATA_DIR_10S.rglob('*.npz'))
        print(f"Found {len(npz_files_10s)} test .npz files in 10s dataset")
    else:
        npz_files_10s = []
        print("\n10s dataset not found (optional)")

    # Run batch pipeline on 3s dataset
    print("\n" + "=" * 70)
    print("RUNNING PIPELINE ON 3s DATASET")
    print("=" * 70)

    results_3s = run_batch_on_folder(
        folder_path=str(DATA_DIR_3S),
        thresholds=DEFAULT_THRESHOLDS,
        output_dir=str(OUTPUTS_DIR),
        pattern='*.npz',
    )

    # Generate summary
    print("\n" + "=" * 70)
    print("GENERATING SUMMARY")
    print("=" * 70)
    summary = generate_batch_summary(results_3s, output_dir=str(OUTPUTS_DIR))

    # Generate plots for each result
    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)

    for i, result in enumerate(results_3s, 1):
        source_file = result['source_file']
        stem = Path(source_file).stem

        # Load original segment to get time array
        seg_path = result['source_path']
        seg_data = np.load(seg_path, allow_pickle=True)
        time = seg_data.get('time', None)
        if time is None:
            # Generate synthetic time array
            fs = result['fs']
            time = np.arange(len(result['noisy_ecg'])) / fs

        plot_save_path = PLOTS_DIR / f"{stem}_before_after.png"

        plot_before_after(
            time=time,
            noisy=result['noisy_ecg'],
            filtered=result['filtered_ecg'],
            clean=result['clean_ecg'],
            snr_db=result.get('snr_db') if 'snr_db' in result else None,
            true_class=result['true_noise_class'],
            detected=result['classification']['detected'],
            filter_chain=result['filter_chain'],
            metrics=result['metrics'],
            save_path=str(plot_save_path),
        )

        if i % 10 == 0 or i == len(results_3s):
            print(f"  Plots: {i}/{len(results_3s)}")

    print(f"\n  Plots saved to: {PLOTS_DIR}")

    # Print final summary
    print("\n" + "=" * 70)
    print("TEST HARNESS COMPLETE")
    print("=" * 70)
    overall = summary.get('overall', {})
    print(f"Total files tested:   {overall.get('total_files', 0)}")
    print(f"With clean ref:       {overall.get('files_with_clean_ref', 0)}")
    print(f"Without clean ref:    {overall.get('files_without_clean_ref', 0)}")
    if 'avg_snr_improvement_db' in overall:
        print(f"Avg SNR improvement:  {overall['avg_snr_improvement_db']:+.2f} dB")
        print(f"Avg correlation:      {overall.get('avg_correlation', 0):.4f}")
        print(f"Avg PRD:              {overall.get('avg_prd', 0):.2f}%")

    print(f"\nOutputs:")
    print(f"  Filtered signals:  {OUTPUTS_DIR / 'filtered'}")
    print(f"  Per-file metrics:  {OUTPUTS_DIR / 'metrics'}")
    print(f"  Summary JSON:      {TABLES_DIR / 'batch_summary.json'}")
    print(f"  Summary CSV:       {TABLES_DIR / 'batch_summary.csv'}")
    print(f"  Plots:             {PLOTS_DIR}")

    print("\nAll test cases completed.")


if __name__ == "__main__":
    main()