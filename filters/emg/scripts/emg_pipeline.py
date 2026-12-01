#!/usr/bin/env python3
"""
====================================================================
EMG COMPLETE PIPELINE — Electromyographic Noise Removal
====================================================================

Single comprehensive script for:
1. EMG Filter Design (db6 Wavelet Level 6 + Universal Threshold on Non-QRS)
2. Verification on EMG datasets (4 SNR levels)
3. Frequency response + time-domain + zoom plots
4. Summary table generation
5. Save filtered outputs + config for next stage

Pipeline:
- Pre-filter: HPF(0.5Hz) + Notch(50Hz) for cleaner R-peak detection
- R-peak detection (Pan-Tompkins) on pre-filtered signal
- QRS mask: ±100ms around R-peaks
- Wavelet denoising (db6, L6, universal threshold) on NON-QRS regions only
- Combine: denoised non-QRS + original pre-filtered QRS

Usage:
    python emg_pipeline.py              # Run full pipeline
    python emg_pipeline.py --zoom-only  # Regenerate 6 dB zoom only
    python emg_pipeline.py --summary    # Regenerate summary table only
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
from scipy import signal
from pathlib import Path
import json

# ============================================================
# PATHS & SETTINGS
# ============================================================

FILTER_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = FILTER_DIR / "scripts"
DATA_DIR = FILTER_DIR / "data"
OUTPUTS_DIR = FILTER_DIR / "outputs"
RESULTS_DIR = FILTER_DIR / "results"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Filter specifications
FS = 128.0
WAVELET = 'db6'
WAVELET_LEVEL = 6
QRS_WINDOW_MS = 100      # ±100ms = 200ms total
SNR_LEVELS = [24, 18, 12, 6]

# Pre-filter settings (for R-peak detection)
HPF_FC = 0.5
HPF_ORDER = 4
NOTCH_FC = 50.0
NOTCH_Q = 35.0

# Upstream data locations (shared data)
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
SHARED_DATA_DIRS = [
    PROJECT_ROOT / "filters" / "shared_data",
    PROJECT_ROOT / "filters" / "hpf" / "data",
    PROJECT_ROOT / "filters" / "notch" / "data",
    PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s" / "EMG" / "output" / "data",
]

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_clean_ecg():
    """Load clean reference ECG."""
    df = pd.read_csv(DATA_DIR / "16265_ECG1_clean.csv")
    ecg = df['ecg1_mV'].values
    time = df['time_seconds'].values
    n_samples = int(10 * FS)
    return ecg[:n_samples], time[:n_samples]

def load_noisy_ecg(noise_type, snr_db):
    """Load noisy ECG from shared data directories."""
    filename = f"16265_ECG1_{noise_type}_{snr_db}dB.npz"
    for base_dir in SHARED_DATA_DIRS:
        filepath = base_dir / filename
        if filepath.exists():
            data = np.load(filepath, allow_pickle=True)
            return data['noisy_ecg'], data['clean_ecg']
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

def design_prefilter_sos(FS=FS):
    """Design HPF + Notch cascade for pre-filtering."""
    sos_hpf = signal.butter(HPF_ORDER, HPF_FC/(FS/2), btype='high', output='sos')
    b, a = signal.iirnotch(NOTCH_FC, NOTCH_Q, FS)
    sos_notch = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])
    # Combine: HPF then Notch
    sos_combined = np.vstack([sos_hpf, sos_notch])
    return sos_combined

def apply_filter_sos(sos, x):
    return signal.sosfiltfilt(sos, x)

# ============================================================
# R-PEAK DETECTION (Pan-Tompkins)
# ============================================================

def detect_r_peaks(ecg, FS=FS):
    """Pan-Tompkins R-peak detection."""
    sos_bp = signal.butter(2, [5.0/(FS/2), 15.0/(FS/2)], btype='band', output='sos')
    filtered = signal.sosfiltfilt(sos_bp, ecg)
    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    window_len = int(0.15 * FS)
    integrated = np.convolve(squared, np.ones(window_len)/window_len, mode='same')
    init_len = int(2 * FS)
    threshold = 0.5 * np.max(integrated[:init_len]) if len(integrated) > init_len else 0.5 * np.max(integrated)
    peaks = []
    refractory = int(0.2 * FS)
    last_peak = -refractory
    for i in range(1, len(integrated)-1):
        if integrated[i] > integrated[i-1] and integrated[i] > integrated[i+1]:
            if integrated[i] > threshold and i - last_peak >= refractory:
                peaks.append(i)
                last_peak = i
    return np.array(peaks)

def create_qrs_mask(r_peaks, signal_len, window_ms=QRS_WINDOW_MS, FS=FS):
    """Create QRS mask: True in QRS regions (±window_ms around R-peak)."""
    mask = np.zeros(signal_len, dtype=bool)
    half_window = int(window_ms / 1000 * FS)
    for r in r_peaks:
        start = max(0, r - half_window)
        end = min(signal_len, r + half_window)
        mask[start:end] = True
    return mask

# ============================================================
# EMG WAVELET FILTER
# ============================================================

def emg_wavelet_filter(ecg, FS=FS, wavelet=WAVELET, level=WAVELET_LEVEL):
    """
    EMG Filter: db6 Wavelet + Universal Threshold on Non-QRS Regions.

    Pipeline:
    1. Pre-filter: HPF(0.5Hz) + Notch(50Hz)
    2. Detect R-peaks on pre-filtered signal
    3. Create QRS mask (±100ms)
    4. Wavelet denoising on NON-QRS only (universal threshold)
    5. Combine: denoised non-QRS + original pre-filtered QRS
    """
    # 1. Pre-filter
    sos_pre = design_prefilter_sos(FS)
    x = apply_filter_sos(sos_pre, ecg)

    # 2. Detect R-peaks on pre-filtered signal
    r_peaks = detect_r_peaks(x, FS)

    # 3. Create QRS mask
    mask = create_qrs_mask(r_peaks, len(x), window_ms=QRS_WINDOW_MS, FS=FS)

    # 4. Zero out QRS regions for denoising
    non_qrs = x.copy()
    non_qrs[mask] = 0

    # 5. Wavelet decomposition
    coefFS = pywt.wavedec(non_qrs, wavelet, level=level)
    cA, details = coefFS[0], coefFS[1:]

    # 6. Universal threshold (Donoho-Johnstone)
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2 * np.log(len(d))) for s, d in zip(sigmas, details)]

    # 7. Soft threshold
    thresholded = [pywt.threshold(d, t, mode='soft') for d, t in zip(details, thresholds)]

    # 8. Reconstruct denoised non-QRS
    denoised_non_qrs = pywt.waverec([cA] + thresholded, wavelet)
    if len(denoised_non_qrs) > len(x):
        denoised_non_qrs = denoised_non_qrs[:len(x)]
    elif len(denoised_non_qrs) < len(x):
        denoised_non_qrs = np.pad(denoised_non_qrs, (0, len(x) - len(denoised_non_qrs)))

    # 9. Combine: denoised non-QRS + original pre-filtered QRS
    result = denoised_non_qrs.copy()
    result[mask] = x[mask]

    return result, {
        'r_peaks': r_peaks,
        'qrs_mask': mask,
        'thresholds': thresholds,
        'sigmas': sigmas,
        'pre_filter_sos': sos_pre
    }

# ============================================================
# FREQUENCY RESPONSE (Approximate for Wavelet)
# ============================================================

def get_wavelet_frequency_response(wavelet=WAVELET, level=WAVELET_LEVEL, FS=FS, n_freq=2048):
    """Approximate frequency response of wavelet filter bank."""
    # Impulse response
    impulse = np.zeros(1024)
    impulse[512] = 1.0
    # Apply wavelet thresholding to impulse
    coefFS = pywt.wavedec(impulse, wavelet, level=level)
    cA, details = coefFS[0], coefFS[1:]
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2 * np.log(len(d))) for s, d in zip(sigmas, details)]
    thresholded = [pywt.threshold(d, t, mode='soft') for d, t in zip(details, thresholds)]
    recon = pywt.waverec([cA] + thresholded, wavelet)
    # Frequency response via FFT
    n_fft = 4096
    h = np.fft.fft(recon, n_fft)
    freq = np.fft.fftfreq(n_fft, 1/FS)
    # Take positive frequencies
    pos = freq >= 0
    return freq[pos], h[pos]

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_frequency_response(save_path):
    """Plot approximate frequency response of EMG wavelet filter."""
    freq, h = get_wavelet_frequency_response()
    mag_db = 20 * np.log10(np.abs(h) + 1e-12)

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=False)

    # Full range
    axes[0].plot(freq[freq <= FS/2], mag_db[freq <= FS/2], 'b-', linewidth=1)
    axes[0].axvline(0.5, color='orange', linestyle='--', label='HPF fc = 0.5 Hz')
    axes[0].axvline(50, color='r', linestyle='--', label='Notch fc = 50 Hz')
    axes[0].axvline(20, color='g', linestyle=':', label='EMG lower (20 Hz)')
    axes[0].axvline(100, color='g', linestyle=':', label='EMG upper (100 Hz)')
    axes[0].axhline(-3, color='k', linestyle=':', alpha=0.5)
    axes[0].set_ylabel('Magnitude (dB)')
    axes[0].set_title(f'EMG Filter: db{WAVELET[-1]} Wavelet L{WAVELET_LEVEL} + Universal Threshold (Non-QRS)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim([-60, 5])
    axes[0].set_xlim([0, FS/2])

    # Zoom: 0-60 Hz
    axes[1].plot(freq[(freq >= 0) & (freq <= 60)], mag_db[(freq >= 0) & (freq <= 60)], 'b-', linewidth=2)
    axes[1].axvline(0.5, color='orange', linestyle='--', label='HPF fc = 0.5 Hz')
    axes[1].axvline(50, color='r', linestyle='--', label='Notch fc = 50 Hz')
    axes[1].axhline(-3, color='k', linestyle=':', alpha=0.5)
    axes[1].set_ylabel('Magnitude (dB)')
    axes[1].set_title('Zoom: 0–60 Hz (Pre-filter Response)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_ylim([-60, 5])

    # Phase
    phase = np.unwrap(np.angle(h))
    axes[2].plot(freq[freq <= FS/2], phase[freq <= FS/2], 'g-', linewidth=1)
    axes[2].axvline(0.5, color='orange', linestyle='--')
    axes[2].axvline(50, color='r', linestyle='--')
    axes[2].set_xlabel('Frequency (Hz)')
    axes[2].set_ylabel('Phase (rad)')
    axes[2].set_title('Phase Response')
    axes[2].grid(True, alpha=0.3)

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
    axes[1].set_title(f'Noisy ECG (EMG + {snr_db} dB SNR)')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time, filtered, 'b-', linewidth=0.5)
    axes[2].set_ylabel('Amplitude (mV)')
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_title(f'EMG Filter Output (db{WAVELET[-1]} Wavelet L{WAVELET_LEVEL} + Universal Threshold on Non-QRS)')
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
    axes[1].plot(time[start_idx:end_idx], filtered[start_idx:end_idx], 'b-', linewidth=1, label='EMG Filter Output (6 dB SNR)')
    axes[1].set_ylabel('Amplitude (mV)')
    axes[1].set_xlabel('Time (seconds)')
    axes[1].set_title('EMG Filter Output — 6 dB SNR Input (Worst Case for Morphology Check)')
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
    plt.title(f'EMG Filter Results Summary — db{WAVELET[-1]} Wavelet L{WAVELET_LEVEL} + Universal Threshold (Non-QRS)\n'
              'EMG Noise Removal on 10s ECG (Record 16265, Channel ECG1)',
              fontsize=13, weight='bold', pad=20)
    plt.figtext(0.5, 0.02,
        f'Wavelet: {WAVELET}, Level: {WAVELET_LEVEL} | QRS Preservation: ±{QRS_WINDOW_MS}ms | Universal Threshold (Donoho-Johnstone)\n'
        'Pre-filter: HPF 0.5Hz (4th) + Notch 50Hz (Q=35) | Zero-phase filtering preserves QRS morphology',
        ha='center', fontsize=9, style='italic', color='gray')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

# ============================================================
# MAIN PIPELINE
# ============================================================

def run_full_pipeline():
    print("=" * 70)
    print("EMG COMPLETE PIPELINE")
    print(f"Filter: db{WAVELET[-1]} Wavelet Level {WAVELET_LEVEL} + Universal Threshold (Non-QRS)")
    print(f"Pre-filter: HPF {HPF_FC}Hz ({HPF_ORDER}th) + Notch {NOTCH_FC}Hz (Q={NOTCH_Q})")
    print(f"QRS Preservation: ±{QRS_WINDOW_MS}ms")
    print("=" * 70)

    clean_ecg, time = load_clean_ecg()
    print(f"\n[1/6] Loaded clean ECG: {len(clean_ecg)} samples ({len(clean_ecg)/FS:.1f}s)")

    # Test filter on clean ECG
    test_filtered, filter_info = emg_wavelet_filter(clean_ecg)
    print(f"\n[2/6] EMG Filter designed: db{WAVELET[-1]} Wavelet L{WAVELET_LEVEL}")
    print(f"    R-peaks detected: {len(filter_info['r_peaks'])}")
    print(f"    QRS coverage: {np.sum(filter_info['qrs_mask'])/len(clean_ecg)*100:.1f}%")
    print(f"    Thresholds: {[f'{t:.4f}' for t in filter_info['thresholds']]}")

    plot_frequency_response(RESULTS_DIR / "emg_frequency_response.png")
    print(f"\n[3/6] Frequency response saved")

    metrics = {}
    for snr_db in SNR_LEVELS:
        print(f"\n    --- SNR = {snr_db} dB ---")
        noisy_ecg, clean_ref = load_noisy_ecg("EMG", snr_db)
        if not np.allclose(clean_ecg, clean_ref, rtol=1e-5):
            print("    WARNING: Clean reference mismatch!")
        filtered, info = emg_wavelet_filter(noisy_ecg)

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
                            RESULTS_DIR / f"emg_emg_{snr_db}dB_time.png")

        # Save filtered output
        np.savez(OUTPUTS_DIR / f"16265_ECG1_EMG_{snr_db}dB_emg.npz",
                 time=time, clean_ecg=clean_ecg, filtered_ecg=filtered,
                 sampling_rate=FS, filter_type=f'EMG_Wavelet_db{WAVELET[-1]}_L{WAVELET_LEVEL}_Universal_NonQRS',
                 snr_db=snr_db, noise_class='EMG',
                 r_peaks=info['r_peaks'], qrs_mask=info['qrs_mask'],
                 thresholds=info['thresholds'], sigmas=info['sigmas'])

    # 6 dB zoom (worst case)
    print("\n[5/6] Generating 6 dB morphology zoom...")
    noisy_6, _ = load_noisy_ecg("EMG", 6)
    filtered_6, _ = emg_wavelet_filter(noisy_6)
    plot_zoom_6db(time, clean_ecg, filtered_6, RESULTS_DIR / "emg_emg_6dB_zoom.png")

    # Summary table
    print("\n[6/6] Generating summary table...")
    generate_summary_table(metrics, RESULTS_DIR / "emg_results_summary_table.png")

    # Save metrics & config
    with open(OUTPUTS_DIR / "emg_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez(OUTPUTS_DIR / "emg_config.npz",
             wavelet=WAVELET, level=WAVELET_LEVEL, qrs_window_ms=QRS_WINDOW_MS,
             FS=FS, hpf_fc=HPF_FC, hpf_order=HPF_ORDER,
             notch_fc=NOTCH_FC, notch_q=NOTCH_Q)

    print("\n" + "=" * 70)
    print("EMG PIPELINE COMPLETE")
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
    noisy_6, _ = load_noisy_ecg("EMG", 6)
    filtered_6, _ = emg_wavelet_filter(noisy_6)
    plot_zoom_6db(time, clean_ecg, filtered_6, RESULTS_DIR / "emg_emg_6dB_zoom.png")
    print(f"Saved: {RESULTS_DIR / 'emg_emg_6dB_zoom.png'}")

def regenerate_summary():
    print("Regenerating summary table...")
    with open(OUTPUTS_DIR / "emg_metrics.json", 'r') as f:
        metrics = json.load(f)
    generate_summary_table(metrics, RESULTS_DIR / "emg_results_summary_table.png")
    print(f"Saved: {RESULTS_DIR / 'emg_results_summary_table.png'}")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EMG Complete Pipeline")
    parser.add_argument('--zoom-only', action='store_true', help='Regenerate 6 dB zoom only')
    parser.add_argument('--summary', action='store_true', help='Regenerate summary table only')
    args = parser.parse_args()

    if args.zoom_only:
        regenerate_zoom()
    elif args.summary:
        regenerate_summary()
    else:
        run_full_pipeline()