#!/usr/bin/env python3
"""
====================================================================
MA COMPLETE PIPELINE — Motion Artifact Removal
====================================================================

Single comprehensive script for:
1. MA Filter Design (HPF 1.0Hz - optimal for MA noise characteristics)
2. Verification on MA datasets (4 SNR levels)
3. Frequency response + time-domain + zoom plots
4. Summary table generation
5. Save filtered outputs + config for next stage

Pipeline:
- Motion artifact noise is primarily low-frequency baseline wander (~0.5 Hz)
- Optimal filter: 4th order Butterworth HPF @ 1.0 Hz (higher than BW's 0.5 Hz)
- Zero-phase filtering preserves morphology

Usage:
    python ma_pipeline.py              # Run full pipeline
    python ma_pipeline.py --zoom-only  # Regenerate 6 dB zoom only
    python ma_pipeline.py --summary    # Regenerate summary table only
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path
import json

# ============================================================
# PATHS & SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
FILTER_DIR = PROJECT_ROOT / "filters" / "ma"
SCRIPTS_DIR = FILTER_DIR / "scripts"
DATA_DIR = FILTER_DIR / "data"
OUTPUTS_DIR = FILTER_DIR / "outputs"
RESULTS_DIR = FILTER_DIR / "results"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Filter specifications
FS = 128.0
FC_HPF = 1.0          # Optimal cutoff for MA (vs 0.5Hz for BW)
ORDER = 4
SNR_LEVELS = [24, 18, 12, 6]

# Upstream data locations
SHARED_DATA_DIRS = [
    PROJECT_ROOT / "filters" / "shared_data",
    PROJECT_ROOT / "filters" / "hpf" / "data",
    PROJECT_ROOT / "filters" / "notch" / "data",
    PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "MOTION_ARTIFACT" / "output" / "data",
]

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_clean_ecg():
    """Load clean reference ECG."""
    df = pd.read_csv(DATA_DIR / "16265_ECG1_clean.csv", low_memory=False)
    df = df[pd.to_numeric(df['ecg1_mV'], errors='coerce').notna()]
    ecg = df['ecg1_mV'].values.astype(np.float64)
    time = df['time_seconds'].values.astype(np.float64)
    n_samples = int(10 * FS)
    return ecg[:n_samples], time[:n_samples]

def load_noisy_ecg(noise_type, snr_db):
    """Load noisy ECG from shared data directories."""
    filename = f"16265_ECG1_{noise_type}_{snr_db}dB.npz"
    for base_dir in SHARED_DATA_DIRS:
        filepath = base_dir / filename
        if filepath.exists():
            data = np.load(filepath, allow_pickle=True)
            return data['noisy_ecg'].astype(np.float64), data['clean_ecg'].astype(np.float64)
    raise FileNotFoundError(f"File not found: {filename} in {SHARED_DATA_DIRS}")

def compute_snr(clean, noisy):
    clean, noisy = np.asarray(clean, dtype=float), np.asarray(noisy, dtype=float)
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((noisy - clean) ** 2)
    return np.inf if noise_power == 0 else 10 * np.log10(signal_power / noise_power)

def compute_mse(clean, filtered):
    return np.mean((np.asarray(clean, dtype=float) - np.asarray(filtered, dtype=float)) ** 2)

def compute_correlation(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    valid = ~(np.isnan(clean) | np.isnan(filtered))
    return 0.0 if np.sum(valid) < 10 else np.corrcoef(clean[valid], filtered[valid])[0, 1]

def compute_prd(clean, filtered):
    clean, filtered = np.asarray(clean, dtype=float), np.asarray(filtered, dtype=float)
    mse = np.mean((clean - filtered) ** 2)
    rms_clean = np.sqrt(np.mean(clean ** 2))
    return 100 * np.sqrt(mse) / rms_clean

# ============================================================
# FILTER DESIGN
# ============================================================

def design_ma_hpf_sos(fs=FS, fc=FC_HPF, order=ORDER):
    """Design 4th order Butterworth HPF for motion artifact."""
    nyquist = fs / 2
    return signal.butter(order, fc / nyquist, btype='high', output='sos')

def apply_filter_sos(sos, x):
    return signal.sosfiltfilt(sos, x)

def get_frequency_response_sos(sos, fs, n_freq=2048):
    w, h = signal.sosfreqz(sos, worN=n_freq, fs=fs)
    return w, h

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_frequency_response(sos, save_path):
    w, h = get_frequency_response_sos(sos, FS)
    mag_db = 20 * np.log10(np.abs(h) + 1e-12)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(w, mag_db, 'b-', linewidth=1)
    axes[0].axvline(FC_HPF, color='r', linestyle='--', label=f'fc = {FC_HPF} Hz')
    axes[0].axvline(0.5, color='orange', linestyle=':', label='BW typical (0.5 Hz)')
    axes[0].axvline(5, color='g', linestyle=':', label='MA upper (5 Hz)')
    axes[0].axhline(-3, color='k', linestyle=':', alpha=0.5)
    axes[0].set_ylabel('Magnitude (dB)')
    axes[0].set_title(f'{ORDER}th-Order Butterworth HPF @ {FC_HPF} Hz (fs={FS} Hz) — MA Filter')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim([-80, 5])

    phase = np.unwrap(np.angle(h))
    axes[1].plot(w, phase, 'g-', linewidth=1)
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Phase (rad)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def plot_time_comparison(time, clean, noisy, filtered, snr_db, save_path):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(time, clean, 'k-', linewidth=0.5)
    axes[0].set_ylabel('Amplitude (mV)')
    axes[0].set_title(f'Clean ECG (16265 ECG1)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time, noisy, 'r-', linewidth=0.5)
    axes[1].set_ylabel('Amplitude (mV)')
    axes[1].set_title(f'Noisy ECG (Motion Artifact + {snr_db} dB SNR)')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time, filtered, 'b-', linewidth=0.5)
    axes[2].set_ylabel('Amplitude (mV)')
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_title(f'MA Filter Output (HPF @ {FC_HPF} Hz, {ORDER}th order Butterworth)')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def plot_zoom_6db(time, clean, filtered, save_path):
    start_idx, end_idx = int(2 * FS), int(5 * FS)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(time[start_idx:end_idx], clean[start_idx:end_idx], 'k-', linewidth=1, label='Clean')
    axes[0].set_ylabel('Amplitude (mV)')
    axes[0].set_title('Clean ECG (Zoom: 2-5 seconds)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(time[start_idx:end_idx], filtered[start_idx:end_idx], 'b-', linewidth=1, label='MA Filter Output (6 dB SNR)')
    axes[1].set_ylabel('Amplitude (mV)')
    axes[1].set_xlabel('Time (seconds)')
    axes[1].set_title('MA Filter Output — 6 dB SNR Input (Worst Case for Morphology Check)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def generate_summary_table(metrics, save_path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    columns = ['SNR (dB)', 'SNR_in (dB)', 'SNR_out (dB)', 'Improvement (dB)', 'MSE', 'Correlation (ρ)', 'PRD (%)']
    rows = []
    for snr in SNR_LEVELS:
        m = metrics[snr]
        rows.append([str(snr), f"{m['snr_in_db']:.2f}", f"{m['snr_out_db']:.2f}",
                     f"{m['snr_improvement_db']:+.2f}", f"{m['mse']:.6f}", f"{m['correlation']:.6f}", f"{m['prd']:.2f}"])
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center', loc='center',
                     colWidths=[0.10, 0.14, 0.14, 0.16, 0.14, 0.16, 0.16])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#2c3e50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    for i, snr in enumerate(SNR_LEVELS):
        imp = metrics[snr]['snr_improvement_db']
        color = '#ffeaea' if imp < 0 else ('#fff8e1' if imp < 3 else '#e8f5e9')
        for j in range(len(columns)):
            table[(i+1, j)].set_facecolor(color)
    plt.title(f'MA Filter Results Summary — {ORDER}th-Order Butterworth HPF @ {FC_HPF} Hz (fs={FS} Hz)\n'
              'Motion Artifact Removal on 10s ECG (Record 16265, Channel ECG1)',
              fontsize=13, weight='bold', pad=20)
    plt.figtext(0.5, 0.02,
        f'Cutoff: {FC_HPF} Hz (optimized for MA noise at ~0.5 Hz) | Order: {ORDER} | Zero-phase (filtfilt)\n'
        'Higher cutoff than BW (0.5 Hz) to better remove MA baseline drift',
        ha='center', fontsize=9, style='italic', color='gray')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

# ============================================================
# MAIN PIPELINE
# ============================================================

def run_full_pipeline():
    print("=" * 70)
    print("MA COMPLETE PIPELINE")
    print(f"Filter: {ORDER}th-order Butterworth HPF @ {FC_HPF} Hz, fs={FS} Hz")
    print("=" * 70)

    clean_ecg, time = load_clean_ecg()
    print(f"\n[1/5] Loaded clean ECG: {len(clean_ecg)} samples ({len(clean_ecg)/FS:.1f}s)")

    sos = design_ma_hpf_sos()
    print(f"\n[2/5] MA HPF designed: {sos.shape[0]} biquad sections")

    plot_frequency_response(sos, RESULTS_DIR / "ma_frequency_response.png")
    print(f"\n[3/5] Frequency response saved")

    metrics = {}
    for snr_db in SNR_LEVELS:
        print(f"\n    --- SNR = {snr_db} dB ---")
        noisy_ecg, clean_ref = load_noisy_ecg("MOTION", snr_db)
        if not np.allclose(clean_ecg, clean_ref, rtol=1e-5):
            print("    WARNING: Clean reference mismatch!")
        filtered = apply_filter_sos(sos, noisy_ecg)

        snr_in = compute_snr(clean_ecg, noisy_ecg)
        snr_out = compute_snr(clean_ecg, filtered)
        metrics[snr_db] = {
            'snr_in_db': float(snr_in),
            'snr_out_db': float(snr_out),
            'snr_improvement_db': float(snr_out - snr_in),
            'mse': float(compute_mse(clean_ecg, filtered)),
            'correlation': float(compute_correlation(clean_ecg, filtered)),
            'prd': float(compute_prd(clean_ecg, filtered))
        }
        print(f"      SNR_in: {snr_in:.2f} dB | SNR_out: {snr_out:.2f} dB | "
              f"Improv: {metrics[snr_db]['snr_improvement_db']:+.2f} dB | "
              f"Corr: {metrics[snr_db]['correlation']:.6f} | PRD: {metrics[snr_db]['prd']:.2f}%")

        plot_time_comparison(time, clean_ecg, noisy_ecg, filtered, snr_db,
                            RESULTS_DIR / f"ma_motion_{snr_db}dB_time.png")

        # Save filtered output
        np.savez(OUTPUTS_DIR / f"16265_ECG1_MOTION_{snr_db}dB_ma.npz",
                 time=time, clean_ecg=clean_ecg, filtered_ecg=filtered,
                 sampling_rate=FS, filter_type=f'MA_HPF_Butterworth_{ORDER}th_{FC_HPF}Hz',
                 snr_db=snr_db, noise_class='MOTION_ARTIFACT')

    # 6 dB zoom (worst case)
    print("\n[4/5] Generating 6 dB morphology zoom...")
    noisy_6, _ = load_noisy_ecg("MOTION", 6)
    filtered_6 = apply_filter_sos(sos, noisy_6)
    plot_zoom_6db(time, clean_ecg, filtered_6, RESULTS_DIR / "ma_motion_6dB_zoom.png")

    # Summary table
    print("\n[5/5] Generating summary table...")
    generate_summary_table(metrics, RESULTS_DIR / "ma_results_summary_table.png")

    # Save metrics & coefficients
    with open(OUTPUTS_DIR / "ma_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez(OUTPUTS_DIR / "ma_sos_coeffs.npz", sos=sos, fs=FS, fc=FC_HPF, order=ORDER)

    print("\n" + "=" * 70)
    print("MA PIPELINE COMPLETE")
    print(f"Results: {RESULTS_DIR}")
    print(f"Outputs: {OUTPUTS_DIR}")
    print("=" * 70)

    # Print summary
    print(f"\n{'SNR':>6} | {'SNR_in':>8} | {'SNR_out':>8} | {'Improv':>8} | {'MSE':>10} | {'Corr':>8} | {'PRD':>6}")
    print("-" * 75)
    for snr in SNR_LEVELS:
        m = metrics[snr]
        print(f"{snr:>6} | {m['snr_in_db']:>8.2f} | {m['snr_out_db']:>8.2f} | "
              f"{m['snr_improvement_db']:>+8.2f} | {m['mse']:>10.6f} | {m['correlation']:>8.6f} | {m['prd']:>6.2f}")

def regenerate_zoom():
    print("Regenerating 6 dB zoom...")
    clean_ecg, time = load_clean_ecg()
    sos = design_ma_hpf_sos()
    noisy_6, _ = load_noisy_ecg("MOTION", 6)
    filtered_6 = apply_filter_sos(sos, noisy_6)
    plot_zoom_6db(time, clean_ecg, filtered_6, RESULTS_DIR / "ma_motion_6dB_zoom.png")
    print(f"Saved: {RESULTS_DIR / 'ma_motion_6dB_zoom.png'}")

def regenerate_summary():
    print("Regenerating summary table...")
    with open(OUTPUTS_DIR / "ma_metrics.json", 'r') as f:
        metrics = json.load(f)
    generate_summary_table(metrics, RESULTS_DIR / "ma_results_summary_table.png")
    print(f"Saved: {RESULTS_DIR / 'ma_results_summary_table.png'}")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MA Complete Pipeline")
    parser.add_argument('--zoom-only', action='store_true', help='Regenerate 6 dB zoom only')
    parser.add_argument('--summary', action='store_true', help='Regenerate summary table only')
    args = parser.parse_args()

    if args.zoom_only:
        regenerate_zoom()
    elif args.summary:
        regenerate_summary()
    else:
        run_full_pipeline()