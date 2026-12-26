"""
================================================================================
GPX10 v3 DATASET BUILDER (Runs in standard Python 3.12 with wfdb)
================================================================================
Extracts patient-disjoint MIT-BIH NSRDB + NSTDB training/val/test tensors
across all 16 single/mixed/clean classes and caches to v3_dataset_cache.npz.
================================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NSRDB_DIR = PROJECT_ROOT / "dataset" / "NSRDB"
NSTDB_DIR = PROJECT_ROOT / "dataset" / "NSTDB"
AI_DIR = Path(__file__).resolve().parent

FS_TARGET = 128.0
SEG_LEN = 384
CLASS_NAMES = ["BW", "EMG", "PLI", "MA"]

TRAIN_RECORDS = ["16265", "16272", "16273", "16420", "16483", "16539", "16773", "16786", "16795", "17052", "17453", "18177"]
VAL_RECORDS = ["18184", "19088", "19090"]
TEST_RECORDS = ["19093", "19140", "19830"]
SNR_LEVELS = [6, 12, 18, 24]
SEED = 42


def load_clean_segments(record_ids: List[str], max_segs_per_rec: int = 120) -> List[np.ndarray]:
    segments: List[np.ndarray] = []
    sos_clean = signal.butter(2, 0.5 / (FS_TARGET / 2.0), btype="high", output="sos")
    for rec in record_ids:
        rec_path = NSRDB_DIR / rec
        if not rec_path.with_suffix(".hea").exists():
            continue
        sig, fields = wfdb.rdsamp(str(rec_path), channels=[0], sampto=520000)
        ecg = sig.flatten().astype(np.float64)
        fs_orig = float(fields["fs"])
        if abs(fs_orig - FS_TARGET) > 1e-3:
            num_samples = int(len(ecg) * FS_TARGET / fs_orig)
            ecg = signal.resample(ecg, num_samples)
        ecg = signal.sosfiltfilt(sos_clean, ecg)
        n_segs = min(max_segs_per_rec, len(ecg) // SEG_LEN)
        for i in range(n_segs):
            seg = ecg[i * SEG_LEN : (i + 1) * SEG_LEN].copy()
            seg = seg - np.mean(seg)
            scale = float(np.std(seg)) + 1e-6
            if scale < 1e-4:
                continue
            segments.append((seg / scale).astype(np.float32))
    return segments


def load_nstdb_noises() -> Dict[str, np.ndarray]:
    noises: Dict[str, np.ndarray] = {}
    for label, rec in [("BW", "bw"), ("EMG", "em"), ("MA", "ma")]:
        sig, fields = wfdb.rdsamp(str(NSTDB_DIR / rec), channels=[0])
        x = sig.flatten().astype(np.float64)
        fs_orig = float(fields["fs"])
        num_samples = int(len(x) * FS_TARGET / fs_orig)
        x = signal.resample(x, num_samples)
        x = (x - np.mean(x)) / (np.std(x) + 1e-8)
        noises[label] = x.astype(np.float32)
    return noises


def synthesize_dataset(
    clean_segs: List[np.ndarray],
    noises: Dict[str, np.ndarray],
    samples_per_combo: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    t = np.arange(SEG_LEN, dtype=np.float64) / FS_TARGET

    for mask_bits in range(16):
        y_vec = np.array(
            [
                1.0 if (mask_bits & 1) else 0.0,
                1.0 if (mask_bits & 2) else 0.0,
                1.0 if (mask_bits & 4) else 0.0,
                1.0 if (mask_bits & 8) else 0.0,
            ],
            dtype=np.float32,
        )
        n_count = samples_per_combo * (2 if mask_bits in (0, 1, 2, 4, 8) else 1)
        for _ in range(n_count):
            clean = clean_segs[int(rng.integers(0, len(clean_segs)))].astype(np.float64)
            gain = float(rng.uniform(0.45, 1.55))
            clean_scaled = clean * gain
            sig_pwr = float(np.mean(clean_scaled ** 2)) + 1e-8

            total_noise = np.zeros(SEG_LEN, dtype=np.float64)
            for idx, cls in enumerate(CLASS_NAMES):
                if y_vec[idx] < 0.5:
                    continue
                snr_db = float(SNR_LEVELS[int(rng.integers(0, len(SNR_LEVELS)))])
                target_noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
                if cls == "PLI":
                    f0 = float(rng.uniform(49.5, 50.5))
                    phase = float(rng.uniform(0.0, 2.0 * np.pi))
                    raw_n = np.sin(2.0 * np.pi * f0 * t + phase)
                else:
                    src = noises[cls]
                    start = int(rng.integers(0, len(src) - SEG_LEN))
                    raw_n = src[start : start + SEG_LEN].astype(np.float64)
                n_pwr = float(np.mean(raw_n ** 2)) + 1e-12
                total_noise += raw_n * np.sqrt(target_noise_pwr / n_pwr)

            noisy = clean_scaled + total_noise
            noisy = noisy - np.mean(noisy)
            denom = float(np.std(noisy)) + 1e-6
            noisy = np.clip(noisy / denom, -8.0, 8.0).astype(np.float32)

            X_list.append(noisy.reshape(SEG_LEN, 1))
            Y_list.append(y_vec)

    idx_perm = rng.permutation(len(X_list))
    return np.array(X_list, dtype=np.float32)[idx_perm], np.array(Y_list, dtype=np.float32)[idx_perm]


def main() -> None:
    rng = np.random.default_rng(SEED)
    train_clean = load_clean_segments(TRAIN_RECORDS, max_segs_per_rec=120)
    val_clean = load_clean_segments(VAL_RECORDS, max_segs_per_rec=80)
    test_clean = load_clean_segments(TEST_RECORDS, max_segs_per_rec=80)
    noises = load_nstdb_noises()
    print(f"Clean segments -> train: {len(train_clean)}, val: {len(val_clean)}, test: {len(test_clean)}")

    X_train, Y_train = synthesize_dataset(train_clean, noises, samples_per_combo=260, rng=rng)
    X_val, Y_val = synthesize_dataset(val_clean, noises, samples_per_combo=70, rng=rng)
    X_test, Y_test = synthesize_dataset(test_clean, noises, samples_per_combo=80, rng=rng)

    out_path = AI_DIR / "v3_dataset_cache.npz"
    np.savez_compressed(out_path, X_train=X_train, Y_train=Y_train, X_val=X_val, Y_val=Y_val, X_test=X_test, Y_test=Y_test)
    print(f"Saved cached dataset: {out_path} -> X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")


if __name__ == "__main__":
    main()
