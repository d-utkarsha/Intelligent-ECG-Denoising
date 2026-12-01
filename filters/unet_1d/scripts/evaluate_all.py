#!/usr/bin/env python3
"""
====================================================================
COMPREHENSIVE EVALUATION — All Filters × All Noise Types × All SNRs
====================================================================

Evaluates:
1. HPF (BW filter) — 0.5 Hz
2. Notch (PLI filter) — 50 Hz
3. EMG Wavelet — db6 L6 + Universal threshold (Non-QRS)
4. MA HPF — 1.0 Hz
5. Tiny U-Net (verified)

Test matrix: 4 noise types × 4 SNRs = 16 test cases per filter
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import pywt
from pathlib import Path
import json
import torch

# Add filter scripts to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "filters" / "hpf" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "filters" / "notch" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "filters" / "emg" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "filters" / "ma" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "filters" / "unet_1d" / "scripts"))

# Import filter functions
from hpf_pipeline import load_clean_ecg as hpf_load_clean, load_noisy_ecg as hpf_load_noisy
from hpf_pipeline import apply_filter_sos as hpf_apply, design_hpf_sos as hpf_design
from notch_pipeline import apply_filter_sos as notch_apply, design_notch_sos as notch_design
from emg_pipeline import emg_wavelet_filter
from ma_pipeline import apply_filter_sos as ma_apply, design_ma_hpf_sos as ma_design
from model import UNet1D

FS = 128.0
SNR_LEVELS = [24, 18, 12, 6]
N_SAMPLES = int(10 * FS)

# Noise type mapping for file loading
NOISE_FILE_MAP = {
    'BW': 'BW',
    'PLI': 'PLI',
    'EMG': 'EMG',
    'MOTION_ARTIFACT': 'MOTION',
}

# ============================================================
# METRICS
# ============================================================

def compute_snr(clean, noisy):
    clean, noisy = np.asarray(clean, dtype=float), np.asarray(noisy, dtype=float)
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((noisy - clean) ** 2)
    return np.inf if noise_power == 0 else 10 * np.log10(signal_power / noise_power)

def compute_prd(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    mse = np.mean((clean - filtered) ** 2)
    rms_clean = np.sqrt(np.mean(clean ** 2))
    return 100 * np.sqrt(mse) / rms_clean

def compute_correlation(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    valid = ~(np.isnan(clean) | np.isnan(filtered))
    return 0.0 if np.sum(valid) < 10 else np.corrcoef(clean[valid], filtered[valid])[0, 1]


# ============================================================
# FILTER IMPLEMENTATIONS
# ============================================================

def hpf_bw_filter(ecg):
    """HPF 0.5 Hz for BW"""
    sos = hpf_design(FS, 0.5, 4)
    return hpf_apply(sos, ecg)

def notch_pli_filter(ecg):
    """Notch 50 Hz for PLI"""
    sos = notch_design(FS, 50.0, 35.0)
    return notch_apply(sos, ecg)

def emg_wavelet_filter_wrapper(ecg):
    """EMG Wavelet db6 L6 + Universal threshold (Non-QRS)"""
    filtered, _ = emg_wavelet_filter(ecg)
    return filtered

def ma_hpf_filter(ecg):
    """HPF 1.0 Hz for MA"""
    sos = ma_design()
    return ma_apply(sos, ecg)

def unet_tiny_filter(ecg, model):
    """Tiny U-Net inference"""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(ecg).unsqueeze(0).unsqueeze(0).float()
        y = model(x)
        return y.squeeze().numpy()


# ============================================================
# DATA LOADING
# ============================================================

def load_clean_ecg_local():
    """Load clean ECG from shared_data"""
    clean_csv = PROJECT_ROOT / "filters" / "shared_data" / "16265_ECG1_clean.csv"
    df = pd.read_csv(clean_csv, low_memory=False)
    df = df[pd.to_numeric(df['ecg1_mV'], errors='coerce').notna()]
    ecg = df['ecg1_mV'].values.astype(np.float64)
    time = df['time_seconds'].values.astype(np.float64)
    return ecg[:N_SAMPLES], time[:N_SAMPLES]

def load_noisy_local(noise_prefix, snr_db):
    """Load noisy ECG from shared_data"""
    filename = f"16265_ECG1_{noise_prefix}_{snr_db}dB.npz"
    data_dirs = [
        PROJECT_ROOT / "filters" / "shared_data",
        PROJECT_ROOT / "filters" / "hpf" / "data",
        PROJECT_ROOT / "filters" / "notch" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "EMG" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "MOTION_ARTIFACT" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "BASELINE_WANDER" / "output" / "data",
        PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "PLI" / "output" / "data",
    ]
    for base_dir in data_dirs:
        filepath = base_dir / filename
        if filepath.exists():
            data = np.load(filepath, allow_pickle=True)
            return data['noisy_ecg'].astype(np.float64), data['clean_ecg'].astype(np.float64)
    raise FileNotFoundError(f"File not found: {filename}")

def load_test_data():
    """Load clean ECG and all noisy versions"""
    # Load clean directly
    clean_ecg, time = load_clean_ecg_local()
    clean_ecg = clean_ecg[:N_SAMPLES]
    time = time[:N_SAMPLES]

    # Load all noisy data
    test_data = {}
    for noise_type, file_prefix in NOISE_FILE_MAP.items():
        test_data[noise_type] = {}
        for snr in SNR_LEVELS:
            try:
                noisy, clean_ref = load_noisy_local(file_prefix, snr)
                if not np.allclose(clean_ecg, clean_ref[:N_SAMPLES], rtol=1e-5):
                    print(f"  WARNING: Clean reference mismatch for {noise_type} {snr}dB")
                test_data[noise_type][snr] = noisy[:N_SAMPLES]
            except Exception as e:
                print(f"  Could not load {noise_type} {snr}dB: {e}")

    return clean_ecg, time, test_data


# ============================================================
# EVALUATION
# ============================================================

def evaluate_filter(filter_func, filter_name, clean_ecg, test_data, model=None):
    """Evaluate one filter across all noise types and SNRs"""
    results = []

    for noise_type in ['BW', 'PLI', 'EMG', 'MOTION_ARTIFACT']:
        if noise_type not in test_data:
            continue
        for snr in SNR_LEVELS:
            if snr not in test_data[noise_type]:
                continue

            noisy = test_data[noise_type][snr]

            # Apply filter
            if filter_name == 'U-Net_Tiny':
                filtered = filter_func(noisy, model)
            else:
                filtered = filter_func(noisy)

            # Compute metrics
            snr_in = compute_snr(clean_ecg, noisy)
            snr_out = compute_snr(clean_ecg, filtered)
            prd = compute_prd(clean_ecg, filtered)
            corr = compute_correlation(clean_ecg, filtered)

            results.append({
                'Filter': filter_name,
                'Noise_Type': noise_type,
                'Input_SNR_dB': snr,
                'SNR_In_dB': round(snr_in, 2),
                'SNR_Out_dB': round(snr_out, 2),
                'SNR_Improvement_dB': round(snr_out - snr_in, 2),
                'PRD_percent': round(prd, 2),
                'Correlation': round(corr, 4),
            })

            print(f"  {filter_name:15s} | {noise_type:18s} | {snr:2d}dB | "
                  f"SNR: {snr_in:5.1f}->{snr_out:5.1f} ({snr_out-snr_in:+5.1f}) | "
                  f"PRD: {prd:5.1f}% | ρ: {corr:.4f}")

    return results


def run_full_evaluation():
    print("=" * 80)
    print("COMPREHENSIVE FILTER EVALUATION")
    print("=" * 80)

    # Load data
    print("\n[1/3] Loading test data...")
    clean_ecg, time, test_data = load_test_data()
    print(f"Clean ECG: {len(clean_ecg)} samples")

    # Load U-Net model (trained full model)
    print("\n[2/3] Loading U-Net model...")
    unet_model = UNet1D(in_ch=1, base_ch=16, depth=4)
    unet_path = PROJECT_ROOT / "filters" / "unet_1d" / "outputs" / "unet_fp32_best.pth"
    if unet_path.exists():
        checkpoint = torch.load(unet_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in checkpoint:
            unet_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            unet_model.load_state_dict(checkpoint)
        unet_model.eval()
        print("Trained U-Net loaded successfully")
    else:
        print("Trained U-Net not found, skipping...")
        unet_model = None

    # Define filters to evaluate
    filters = [
        ('HPF_0.5Hz (BW)', hpf_bw_filter),
        ('Notch_50Hz (PLI)', notch_pli_filter),
        ('EMG_Wavelet (db6)', emg_wavelet_filter_wrapper),
        ('HPF_1.0Hz (MA)', ma_hpf_filter),
    ]
    filter_names = [f[0] for f in filters]
    if unet_model:
        # Use proper full U-Net inference
        class FullUNetDenoiser:
            def __init__(self, model):
                self.model = model
                self.model.eval()
            def denoise(self, ecg):
                self.model.eval()
                with torch.no_grad():
                    x = torch.from_numpy(ecg).unsqueeze(0).unsqueeze(0).float()
                    y = self.model(x)
                    return y.squeeze().numpy()
        full_unet_denoiser = FullUNetDenoiser(unet_model)
        filters.append(('U-Net_Full', full_unet_denoiser.denoise))
        filter_names.append('U-Net_Full')

    # Run evaluation
    print("\n[3/3] Running evaluation...")
    print("-" * 80)
    all_results = []

    for filter_name, filter_func in filters:
        print(f"\n{'='*80}")
        print(f"FILTER: {filter_name}")
        print(f"{'='*80}")
        if 'U-Net' in filter_name:
            results = evaluate_filter(filter_func, filter_name, clean_ecg, test_data, unet_model)
        else:
            results = evaluate_filter(filter_func, filter_name, clean_ecg, test_data)
        all_results.extend(results)

    # Convert to DataFrame
    df = pd.DataFrame(all_results)

    # Save results
    output_dir = PROJECT_ROOT / "filters" / "unet_1d" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "comprehensive_evaluation.csv", index=False)
    print(f"\nResults saved to {output_dir / 'comprehensive_evaluation.csv'}")

    # Generate summary tables
    generate_summary_tables(df, output_dir)
    generate_comparison_plots(df, output_dir)

    return df


def generate_summary_tables(df, output_dir):
    """Generate summary tables in multiple formats"""

    # 1. Main comparison table
    print("\n" + "=" * 80)
    print("SUMMARY: SNR Improvement (dB) by Filter, Noise Type, and Input SNR")
    print("=" * 80)

    pivot_snr = df.pivot_table(
        index=['Filter', 'Noise_Type'],
        columns='Input_SNR_dB',
        values='SNR_Improvement_dB'
    )
    print(pivot_snr.to_string(float_format=lambda x: f"{x:+5.1f}"))

    # 2. PRD table
    print("\n" + "=" * 80)
    print("SUMMARY: PRD (%) by Filter, Noise Type, and Input SNR")
    print("=" * 80)

    pivot_prd = df.pivot_table(
        index=['Filter', 'Noise_Type'],
        columns='Input_SNR_dB',
        values='PRD_percent'
    )
    print(pivot_prd.to_string(float_format=lambda x: f"{x:5.1f}"))

    # 3. Correlation table
    print("\n" + "=" * 80)
    print("SUMMARY: Correlation by Filter, Noise Type, and Input SNR")
    print("=" * 80)

    pivot_corr = df.pivot_table(
        index=['Filter', 'Noise_Type'],
        columns='Input_SNR_dB',
        values='Correlation'
    )
    print(pivot_corr.to_string(float_format=lambda x: f"{x:.4f}"))

    # Save pivot tables
    pivot_snr.to_csv(output_dir / "summary_snr_improvement.csv")
    pivot_prd.to_csv(output_dir / "summary_prd.csv")
    pivot_corr.to_csv(output_dir / "summary_correlation.csv")

    # 4. Best filter per condition
    print("\n" + "=" * 80)
    print("BEST FILTER PER CONDITION (Max SNR Improvement)")
    print("=" * 80)
    best = df.loc[df.groupby(['Noise_Type', 'Input_SNR_dB'])['SNR_Improvement_dB'].idxmax()]
    for _, row in best.iterrows():
        print(f"  {row['Noise_Type']:18s} @ {row['Input_SNR_dB']:2d}dB: "
              f"{row['Filter']:20s} (ΔSNR={row['SNR_Improvement_dB']:+.1f} dB, PRD={row['PRD_percent']:.1f}%)")


def generate_comparison_plots(df, output_dir):
    """Generate comparison plots"""

    filters = df['Filter'].unique()
    noise_types = ['BW', 'PLI', 'EMG', 'MOTION_ARTIFACT']
    colors = plt.cm.Set1(np.linspace(0, 1, len(filters)))

    # Plot 1: SNR Improvement vs Input SNR (grouped by noise type)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, noise_type in enumerate(noise_types):
        ax = axes[idx]
        subset = df[df['Noise_Type'] == noise_type]

        for f_idx, filter_name in enumerate(filters):
            f_data = subset[subset['Filter'] == filter_name].sort_values('Input_SNR_dB')
            if len(f_data) > 0:
                ax.plot(f_data['Input_SNR_dB'], f_data['SNR_Improvement_dB'],
                       'o-', label=filter_name, color=colors[f_idx], linewidth=2, markersize=6)

        ax.axhline(y=0, color='k', linestyle=':', alpha=0.3)
        ax.set_xlabel('Input SNR (dB)')
        ax.set_ylabel('SNR Improvement (dB)')
        ax.set_title(f'{noise_type} Noise')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()  # 24 dB on left, 6 dB on right

    plt.suptitle('SNR Improvement vs Input SNR by Noise Type', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "snr_improvement_by_noise.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # Plot 2: PRD vs Input SNR
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, noise_type in enumerate(noise_types):
        ax = axes[idx]
        subset = df[df['Noise_Type'] == noise_type]

        for f_idx, filter_name in enumerate(filters):
            f_data = subset[subset['Filter'] == filter_name].sort_values('Input_SNR_dB')
            if len(f_data) > 0:
                ax.plot(f_data['Input_SNR_dB'], f_data['PRD_percent'],
                       's-', label=filter_name, color=colors[f_idx], linewidth=2, markersize=6)

        ax.set_xlabel('Input SNR (dB)')
        ax.set_ylabel('PRD (%)')
        ax.set_title(f'{noise_type} Noise - PRD')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()

    plt.suptitle('PRD vs Input SNR by Noise Type', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "prd_by_noise.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # Plot 3: Heatmap - Best filter per condition
    pivot_best = df.pivot_table(
        index='Noise_Type',
        columns='Input_SNR_dB',
        values='SNR_Improvement_dB',
        aggfunc='max'
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot_best.values, aspect='auto', cmap='RdYlGn', vmin=-10, vmax=20)
    ax.set_xticks(range(len(pivot_best.columns)))
    ax.set_xticklabels([f"{c}dB" for c in pivot_best.columns])
    ax.set_yticks(range(len(pivot_best.index)))
    ax.set_yticklabels(pivot_best.index)
    ax.set_xlabel('Input SNR (dB)')
    ax.set_ylabel('Noise Type')
    ax.set_title('Max SNR Improvement (dB) Across All Filters')

    # Add text annotations
    for i in range(len(pivot_best.index)):
        for j in range(len(pivot_best.columns)):
            val = pivot_best.iloc[i, j]
            ax.text(j, i, f"{val:+.1f}", ha='center', va='center',
                   color='white' if val < 5 else 'black', fontweight='bold')

    plt.colorbar(im, ax=ax, label='SNR Improvement (dB)')
    plt.tight_layout()
    plt.savefig(output_dir / "best_snr_heatmap.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # Plot 4: Time-domain comparison at 6 dB (worst case)
    # This requires the actual signals - we'll load and filter for 6 dB
    clean_ecg, time, test_data = load_test_data()

    for noise_type in noise_types:
        if noise_type not in test_data or 6 not in test_data[noise_type]:
            continue

        noisy = test_data[noise_type][6]

        fig, axes = plt.subplots(len(filters) + 2, 1, figsize=(14, 3 * (len(filters) + 2)), sharex=True)

        # Clean
        axes[0].plot(time, clean_ecg, 'k-', linewidth=0.5)
        axes[0].set_ylabel('Amplitude')
        axes[0].set_title(f'Clean ECG')
        axes[0].grid(True, alpha=0.3)

        # Noisy
        axes[1].plot(time, noisy, 'r-', linewidth=0.5)
        axes[1].set_ylabel('Amplitude')
        axes[1].set_title(f'Noisy ({noise_type} 6 dB)')
        axes[1].grid(True, alpha=0.3)

        # Each filter output
        for f_idx, filter_item in enumerate(filters):
            filter_name = filter_item[0]
            filter_func = filter_item[1]
            ax = axes[f_idx + 2]
            # U-Net filter functions only take the ECG signal
            filtered = filter_func(noisy)

            ax.plot(time, filtered, 'b-', linewidth=0.5)
            ax.set_ylabel('Amplitude')
            snr_out = compute_snr(clean_ecg, filtered)
            prd = compute_prd(clean_ecg, filtered)
            ax.set_title(f'{filter_name} | SNR_out={snr_out:.1f}dB PRD={prd:.1f}%')
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time (seconds)')
        plt.suptitle(f'{noise_type} 6 dB - Filter Outputs Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_dir / f"time_comparison_{noise_type}_6dB.png", dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    print(f"\nPlots saved to {output_dir}")


if __name__ == "__main__":
    df = run_full_evaluation()
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)