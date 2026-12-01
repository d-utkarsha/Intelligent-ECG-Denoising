#!/usr/bin/env python3
"""
====================================================================
PARALLEL FILTER BANK — Main Pipeline
====================================================================

Complete parallel filter bank for ECG denoising:
1. Noise Classification
2. Parallel Filter Application
3. Adaptive Combination
4. Quality Assessment

Usage:
    from pipeline import ParallelFilterBank
    pfb = ParallelFilterBank()
    clean_ecg, info = pfb.process(noisy_ecg)
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent))

from filters import apply_filter_bank, FILTER_BANK, NOISE_TYPES
from classifier import classify_noise, get_active_filters
from combiner import adaptive_combine, select_best_output, weighted_combine

FS = 128.0
N_SAMPLES = 1280  # 10 seconds


def compute_snr(clean, noisy):
    clean, noisy = np.asarray(clean, dtype=float), np.asarray(noisy, dtype=float)
    signal_power = np.mean(clean**2)
    noise_power = np.mean((noisy - clean)**2)
    return np.inf if noise_power == 0 else 10 * np.log10(signal_power / noise_power)


def compute_prd(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    mse = np.mean((clean - filtered)**2)
    rms_clean = np.sqrt(np.mean(clean**2))
    return 100 * np.sqrt(mse) / rms_clean


def compute_correlation(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    valid = ~(np.isnan(clean) | np.isnan(filtered))
    return 0.0 if np.sum(valid) < 10 else np.corrcoef(clean[valid], filtered[valid])[0, 1]


class ParallelFilterBank:
    """
    Parallel Filter Bank for Intelligent ECG Denoising.

    Architecture:
    ┌─────────────┐
    │  Noisy ECG  │
    └──────┬──────┘
           ▼
    ┌─────────────────┐
    │ Noise Classifier│
    └────────┬────────┘
             │
    ┌────────┼────────┐
    ▼        ▼        ▼
    BW       PLI      EMG       MA
    (HPF)   (Notch)  (Wavelet)  (Morph+LMS)
             │
             ▼
    ┌──────────────────┐
    │ Adaptive Combiner│
    └────────┬─────────┘
             ▼
       Clean ECG
    """

    def __init__(self, fs=FS, combiner_strategy='auto'):
        self.fs = fs
        self.combiner_strategy = combiner_strategy
        self.last_classification = None
        self.last_filter_outputs = None
        self.last_combiner_info = None

    def process(self, noisy_ecg, clean_reference=None):
        """
        Main processing function.

        Args:
            noisy_ecg: Input noisy ECG signal (array-like)
            clean_reference: Optional clean ECG for metrics (not used in processing)

        Returns:
            filtered_ecg: Denoised ECG
            info: Dictionary with classification, filter outputs, combiner details
        """
        noisy_ecg = np.asarray(noisy_ecg, dtype=float)

        # Step 1: Noise Classification
        classification = classify_noise(noisy_ecg, self.fs)
        self.last_classification = classification

        # Step 2: Apply Filter Bank (parallel)
        filter_outputs = apply_filter_bank(noisy_ecg, self.fs)
        self.last_filter_outputs = filter_outputs

        # Step 3: Adaptive Combination
        filtered_ecg, combiner_info = adaptive_combine(
            noisy_ecg, filter_outputs, classification, self.combiner_strategy
        )
        self.last_combiner_info = combiner_info

        # Step 4: Compile info
        info = {
            'classification': classification,
            'active_filters': get_active_filters(classification),
            'filter_outputs': {k: v for k, v in filter_outputs.items()},
            'combiner': combiner_info,
            'input_length': len(noisy_ecg),
        }

        # Compute metrics if reference provided
        if clean_reference is not None:
            clean_reference = np.asarray(clean_reference, dtype=float)
            info['metrics'] = {
                'snr_in': compute_snr(clean_reference, noisy_ecg),
                'snr_out': compute_snr(clean_reference, filtered_ecg),
                'snr_improvement': compute_snr(clean_reference, filtered_ecg) - compute_snr(clean_reference, noisy_ecg),
                'prd': compute_prd(clean_reference, filtered_ecg),
                'correlation': compute_correlation(clean_reference, filtered_ecg),
            }

            # Per-filter metrics
            info['per_filter_metrics'] = {}
            for name, output in filter_outputs.items():
                info['per_filter_metrics'][name] = {
                    'snr_out': compute_snr(clean_reference, output),
                    'prd': compute_prd(clean_reference, output),
                    'correlation': compute_correlation(clean_reference, output),
                }

        return filtered_ecg, info

    def process_batch(self, noisy_batch, clean_batch=None):
        """
        Process multiple signals.
        """
        results = []
        for i, noisy in enumerate(noisy_batch):
            clean = clean_batch[i] if clean_batch is not None else None
            filtered, info = self.process(noisy, clean)
            results.append((filtered, info))
        return results


def load_test_data():
    """Load test data from existing dataset."""
    import numpy as np

    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    DATASET_DIRS = [
        PROJECT_ROOT / "filters" / "hpf" / "data",
        PROJECT_ROOT / "filters" / "notch" / "data",
        PROJECT_ROOT / "filters" / "shared_data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "EMG" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "MOTION_ARTIFACT" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "BASELINE_WANDER" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "PLI" / "output" / "data",
    ]

    # Load clean ECG
    df = pd.read_csv(PROJECT_ROOT / "filters" / "hpf" / "data" / "16265_ECG1_clean.csv")
    clean_ecg = df['ecg1_mV'].values[:N_SAMPLES]

    # Load noisy versions
    noise_map = {
        'EMG': 'EMG',
        'MOTION_ARTIFACT': 'MOTION',
        'BASELINE_WANDER': 'BW',
        'PLI': 'PLI',
    }

    test_data = {}
    for noise_type, prefix in noise_map.items():
        test_data[noise_type] = {}
        for snr in [24, 18, 12, 6]:
            filename = f"16265_ECG1_{prefix}_{snr}dB.npz"
            for base_dir in DATASET_DIRS:
                filepath = base_dir / filename
                if filepath.exists():
                    data = np.load(filepath, allow_pickle=True)
                    noisy = data['filtered_ecg'] if 'filtered_ecg' in data else data['noisy_ecg']
                    test_data[noise_type][snr] = noisy[:N_SAMPLES]
                    break

    return clean_ecg, test_data


def run_full_evaluation():
    """Run complete evaluation on all noise types and SNRs."""
    print("=" * 70)
    print("PARALLEL FILTER BANK — Full Evaluation")
    print("=" * 70)

    clean_ecg, test_data = load_test_data()
    pfb = ParallelFilterBank()

    all_results = []

    for noise_type in ['EMG', 'MOTION_ARTIFACT', 'BASELINE_WANDER', 'PLI']:
        print(f"\n{'='*60}")
        print(f"NOISE TYPE: {noise_type}")
        print(f"{'='*60}")

        if noise_type not in test_data:
            print(f"  No test data for {noise_type}")
            continue

        for snr in [24, 18, 12, 6]:
            if snr not in test_data[noise_type]:
                continue

            noisy = test_data[noise_type][snr]

            # Process
            filtered, info = pfb.process(noisy, clean_ecg)

            # Print results
            m = info['metrics']
            cls = info['classification']
            active = info['active_filters']

            print(f"\n  SNR {snr}dB:")
            print(f"    Input SNR: {m['snr_in']:.1f} dB")
            print(f"    Output SNR: {m['snr_out']:.1f} dB (Δ={m['snr_improvement']:+.1f} dB)")
            print(f"    PRD: {m['prd']:.1f}% | Corr: {m['correlation']:.4f}")
            cls_str = [(k, v['present'], f'{v["confidence"]:.2f}') for k, v in cls.items()]
            print(f"    Classification: {cls_str}")
            print(f"    Active filters: {active}")
            print(f"    Combiner: {info['combiner']['strategy']}")

            all_results.append({
                'Noise_Type': noise_type,
                'Input_SNR_dB': snr,
                'Output_SNR_dB': m['snr_out'],
                'SNR_Improvement_dB': m['snr_improvement'],
                'PRD_percent': m['prd'],
                'Correlation': m['correlation'],
                'Active_Filters': ','.join(active),
                'Combiner_Strategy': info['combiner']['strategy'],
            })

    # Summary
    df = pd.DataFrame(all_results)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for noise_type in ['EMG', 'MOTION_ARTIFACT', 'BASELINE_WANDER', 'PLI']:
        subset = df[df['Noise_Type'] == noise_type]
        if len(subset) == 0:
            continue
        print(f"\n{noise_type}:")
        for _, row in subset.iterrows():
            print(f"  {row['Input_SNR_dB']}dB: ΔSNR={row['SNR_Improvement_dB']:+.1f} "
                  f"PRD={row['PRD_percent']:.1f}% Corr={row['Correlation']:.3f} "
                  f"[{row['Active_Filters']}] {row['Combiner_Strategy']}")

    # Save results
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "parallel_bank_results.csv", index=False)
    print(f"\nResults saved to {output_dir / 'parallel_bank_results.csv'}")

    return df


def plot_comparison(clean, noisy, filtered, info, noise_type, snr, save_path):
    """Generate comparison plot."""
    time = np.arange(len(clean)) / FS

    fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)

    # Clean
    axes[0].plot(time, clean, 'k-', linewidth=0.5)
    axes[0].set_ylabel('Amplitude (mV)')
    axes[0].set_title(f'Clean ECG (16265 ECG1)')
    axes[0].grid(True, alpha=0.3)

    # Noisy
    axes[1].plot(time, noisy, 'r-', linewidth=0.5)
    axes[1].set_ylabel('Amplitude (mV)')
    axes[1].set_title(f'Noisy ECG ({noise_type} + {snr} dB SNR)')
    axes[1].grid(True, alpha=0.3)

    # Parallel filter outputs
    for i, name in enumerate(NOISE_TYPES):
        if name in info['filter_outputs']:
            ax_idx = 2 + i // 2
            if ax_idx < 5:
                axes[ax_idx].plot(time, info['filter_outputs'][name], linewidth=0.5,
                                 label=f"{FILTER_BANK[name]['name']}")
                axes[ax_idx].legend(loc='upper right', fontsize=8)
                axes[ax_idx].grid(True, alpha=0.3)

    # Combined output
    axes[4].plot(time, filtered, 'b-', linewidth=0.5)
    axes[4].set_ylabel('Amplitude (mV)')
    axes[4].set_xlabel('Time (seconds)')
    axes[4].set_title(f'Parallel Bank Output (Strategy: {info["combiner"]["strategy"]})')
    axes[4].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


if __name__ == "__main__":
    # Run evaluation
    df = run_full_evaluation()

    # Generate plots for 6dB cases
    clean_ecg, test_data = load_test_data()
    pfb = ParallelFilterBank()

    output_dir = Path(__file__).parent.parent / "results"

    for noise_type in ['EMG', 'MOTION_ARTIFACT', 'BASELINE_WANDER', 'PLI']:
        if noise_type in test_data and 6 in test_data[noise_type]:
            noisy = test_data[noise_type][6]
            filtered, info = pfb.process(noisy, clean_ecg)
            plot_comparison(clean_ecg, noisy, filtered, info, noise_type, 6,
                           output_dir / f"parallel_bank_{noise_type}_6dB.png")

    print("\nPlots generated in results/")