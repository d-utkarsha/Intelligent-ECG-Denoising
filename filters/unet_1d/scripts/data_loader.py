#!/usr/bin/env python3
"""
====================================================================
Data Loader with Noise Augmentation for 1D U-Net Training
====================================================================

Generates (noisy, clean) pairs on-the-fly from clean ECG segments.
Supports all 4 noise types: BW, PLI, EMG, MA
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal


class ECGNoiseDataset(Dataset):
    """
    Dataset that generates noisy/clean ECG pairs on-the-fly.

    Clean source: 16265_ECG1_clean.csv (10.4M samples)
    Segments: 1280 samples (10 seconds at 128 Hz)
    Noise: BW, PLI, EMG, MA with random SNR 0-24 dB
    """

    def __init__(self, clean_csv_path, segment_len=1280, num_segments=10000,
                 snr_range=(0, 24), noise_types=None, fs=128.0, transform=None):
        self.segment_len = segment_len
        self.num_segments = num_segments
        self.snr_range = snr_range
        self.fs = fs
        self.transform = transform

        if noise_types is None:
            noise_types = ['BW', 'PLI', 'EMG', 'MA']
        self.noise_types = noise_types

        # Load clean ECG
        print(f"Loading clean ECG from {clean_csv_path}...")
        df = pd.read_csv(clean_csv_path, low_memory=False)
        df = df[pd.to_numeric(df['ecg1_mV'], errors='coerce').notna()]
        self.clean_ecg = df['ecg1_mV'].values.astype(np.float32)
        print(f"Clean ECG: {len(self.clean_ecg)} samples ({len(self.clean_ecg)/fs:.1f} seconds)")

        # Pre-compute valid segment start indices (avoid edges)
        self.max_start = len(self.clean_ecg) - segment_len
        if self.max_start <= 0:
            raise ValueError(f"ECG too short: {len(self.clean_ecg)} < {segment_len}")

        # Noise generators
        self.noise_generators = {
            'BW': self._generate_bw,
            'PLI': self._generate_pli,
            'EMG': self._generate_emg,
            'MA': self._generate_ma,
        }

    def _generate_bw(self, n_samples):
        """Baseline wander: 0.1-0.5 Hz sine wander"""
        t = np.arange(n_samples) / self.fs
        # Random frequency 0.05-0.5 Hz
        f = np.random.uniform(0.05, 0.5)
        # Random amplitude and phase
        amp = np.random.uniform(0.1, 0.5)
        phase = np.random.uniform(0, 2*np.pi)
        wander = amp * np.sin(2 * np.pi * f * t + phase)
        # Add slow drift
        drift = np.random.uniform(-0.1, 0.1) * t / (n_samples / self.fs)
        return wander + drift

    def _generate_pli(self, n_samples):
        """Power line interference: 50 Hz + harmonics"""
        t = np.arange(n_samples) / self.fs
        # Fundamental 50 Hz
        f0 = 50.0
        amp = np.random.uniform(0.05, 0.3)
        phase = np.random.uniform(0, 2*np.pi)
        pli = amp * np.sin(2 * np.pi * f0 * t + phase)
        # Add harmonics (100, 150 Hz) at lower amplitude
        for h in [2, 3]:
            if h * f0 < self.fs / 2:
                h_amp = amp * np.random.uniform(0.1, 0.3)
                h_phase = np.random.uniform(0, 2*np.pi)
                pli += h_amp * np.sin(2 * np.pi * h * f0 * t + h_phase)
        return pli

    def _generate_emg(self, n_samples):
        """EMG: Bandpass filtered Gaussian noise (20-100 Hz)"""
        # Generate white noise
        noise = np.random.randn(n_samples)
        # Bandpass 20-100 Hz
        sos = signal.butter(4, [20/(self.fs/2), min(100, self.fs/2-1)/(self.fs/2)],
                           btype='band', output='sos')
        emg = signal.sosfiltfilt(sos, noise)
        # Scale
        emg = emg / (np.std(emg) + 1e-8) * np.random.uniform(0.05, 0.4)
        return emg

    def _generate_ma(self, n_samples):
        """Motion artifact: Low-freq drift + sudden shifts"""
        t = np.arange(n_samples) / self.fs
        # Slow baseline drift
        f_drift = np.random.uniform(0.1, 1.0)
        amp_drift = np.random.uniform(0.2, 0.6)
        phase = np.random.uniform(0, 2*np.pi)
        drift = amp_drift * np.sin(2 * np.pi * f_drift * t + phase)
        # Sudden shifts (step changes)
        n_shifts = np.random.randint(0, 4)
        shifts = np.zeros(n_samples)
        for _ in range(n_shifts):
            pos = np.random.randint(0, n_samples)
            amp = np.random.uniform(-0.5, 0.5)
            shifts[pos:] += amp
        # High-freq jitter
        jitter = np.random.randn(n_samples) * np.random.uniform(0.01, 0.05)
        return drift + shifts + jitter

    def _add_noise_at_snr(self, clean, noise, snr_db):
        """Add noise to achieve target SNR"""
        clean_power = np.mean(clean ** 2)
        noise_power = np.mean(noise ** 2)
        if noise_power == 0:
            return clean
        # Scale noise to achieve target SNR
        target_noise_power = clean_power / (10 ** (snr_db / 10))
        scale = np.sqrt(target_noise_power / noise_power)
        return clean + noise * scale

    def __len__(self):
        return self.num_segments

    def __getitem__(self, idx):
        # Random segment
        start = np.random.randint(0, self.max_start)
        clean = self.clean_ecg[start:start + self.segment_len].copy()

        # Random noise type
        noise_type = np.random.choice(self.noise_types)
        noise = self.noise_generators[noise_type](self.segment_len)

        # Random SNR
        snr_db = np.random.uniform(*self.snr_range)

        # Add noise
        noisy = self._add_noise_at_snr(clean, noise, snr_db)

        # Normalize (zero mean, unit variance per segment)
        # Use NOISY stats for both (realistic - no oracle access to clean)
        noisy_mean = np.mean(noisy)
        noisy_std = np.std(noisy) + 1e-8
        clean_norm = (clean - noisy_mean) / noisy_std
        noisy_norm = (noisy - noisy_mean) / noisy_std

        # Convert to tensors
        clean_tensor = torch.from_numpy(clean_norm).unsqueeze(0).float()  # (1, 1280)
        noisy_tensor = torch.from_numpy(noisy_norm).unsqueeze(0).float()

        if self.transform:
            noisy_tensor, clean_tensor = self.transform(noisy_tensor, clean_tensor)

        return noisy_tensor, clean_tensor


def get_dataloaders(clean_csv_path, batch_size=32, num_train=8000, num_val=2000,
                    num_workers=4, pin_memory=True):
    """Create train and validation dataloaders"""
    train_dataset = ECGNoiseDataset(
        clean_csv_path, segment_len=1280, num_segments=num_train,
        snr_range=(0, 24), fs=128.0
    )
    val_dataset = ECGNoiseDataset(
        clean_csv_path, segment_len=1280, num_segments=num_val,
        snr_range=(0, 24), fs=128.0
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    clean_csv = PROJECT_ROOT / "filters" / "shared_data" / "16265_ECG1_clean.csv"

    dataset = ECGNoiseDataset(clean_csv, num_segments=100)
    print(f"Dataset size: {len(dataset)}")

    noisy, clean = dataset[0]
    print(f"Noisy shape: {noisy.shape}, Clean shape: {clean.shape}")
    print(f"Noisy range: [{noisy.min():.3f}, {noisy.max():.3f}]")
    print(f"Clean range: [{clean.min():.3f}, {clean.max():.3f}]")

    # Test dataloader
    train_loader, val_loader = get_dataloaders(clean_csv, batch_size=4, num_train=10, num_val=5)
    for noisy_b, clean_b in train_loader:
        print(f"Batch noisy: {noisy_b.shape}, clean: {clean_b.shape}")
        break
    print("✓ Data loader test passed")