#!/usr/bin/env python3
"""
====================================================================
1D U-Net — PRIMARY ECG DENOISER (Top-Level Entry Point)
====================================================================

This is the MAIN filter interface. U-Net sits at the TOP of the pipeline:
    Raw Noisy ECG → [U-Net] → Clean ECG

Traditional filters (HPF, Notch, Wavelet) are now optional POST-REFINEMENT.

Usage:
    from unet_primary import PrimaryECGDenoiser
    denoiser = PrimaryECGDenoiser()
    clean = denoiser.denoise(noisy_ecg)

Or CLI:
    python unet_primary.py --input noisy.npy --output clean.npy
"""

import argparse
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from model import ECGUNetDenoiser, UNet1D


class PrimaryECGDenoiser:
    """
    PRIMARY ECG Denoiser — U-Net at the top of the pipeline.

    Pipeline:
        Noisy ECG → [U-Net] → Clean ECG
                         │
                         └─► Optional: HPF/Notch post-refinement
    """
    def __init__(self, model_path=None, device=None, use_post_refinement=False):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_post_refinement = use_post_refinement

        # Load U-Net as primary denoiser
        self.unet = ECGUNetDenoiser(model_path=model_path, device=device)

        # Optional post-refinement filters
        if use_post_refinement:
            self._init_post_filters()

        print(f"Primary ECG Denoiser ready on {self.device}")
        print(f"  Primary: U-Net ({'with' if use_post_refinement else 'without'} post-refinement)")

    def _init_post_filters(self):
        """Initialize traditional filters for post-refinement"""
        from scipy import signal
        self.fs = 128.0

        # HPF 0.5 Hz
        self.sos_hpf = signal.butter(4, 0.5/(self.fs/2), btype='high', output='sos')

        # Notch 50 Hz
        b, a = signal.iirnotch(50, 35, self.fs)
        self.sos_notch = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])

    def _post_refine(self, ecg):
        """Apply HPF + Notch as light post-processing"""
        from scipy.signal import sosfiltfilt
        x = sosfiltfilt(self.sos_hpf, ecg)
        x = sosfiltfilt(self.sos_notch, x)
        return x

    def denoise(self, ecg):
        """
        Primary denoising function.

        Args:
            ecg: numpy array (1280,) or (N,) — raw noisy ECG

        Returns:
            numpy array (1280,) — denoised ECG
        """
        # 1. PRIMARY: U-Net denoising
        clean = self.unet.denoise(ecg)

        # 2. OPTIONAL: Light post-refinement
        if self.use_post_refinement:
            clean = self._post_refine(clean)

        return clean

    def denoise_batch(self, ecg_batch):
        """Denoise batch of ECG segments"""
        results = []
        for ecg in ecg_batch:
            results.append(self.denoise(ecg))
        return np.stack(results)


def main():
    parser = argparse.ArgumentParser(description="Primary ECG Denoiser (U-Net)")
    parser.add_argument('--input', type=str, help='Input noisy ECG (.npy or .npz)')
    parser.add_argument('--output', type=str, help='Output clean ECG (.npy)')
    parser.add_argument('--model', type=str, help='Path to trained U-Net weights')
    parser.add_argument('--post-refine', action='store_true', help='Apply HPF+Notch post-refinement')
    parser.add_argument('--test', action='store_true', help='Run quick test with synthetic data')
    args = parser.parse_args()

    # Initialize denoiser
    denoiser = PrimaryECGDenoiser(
        model_path=args.model,
        use_post_refinement=args.post_refine
    )

    if args.test:
        # Quick test with synthetic data
        print("\nRunning test...")
        t = np.arange(0, 10, 1/128)
        clean = np.sin(2*np.pi*1.2*t) + 0.5*np.sin(2*np.pi*2.4*t)  # Synthetic ECG-like
        noisy = clean + 0.3*np.random.randn(len(t)) + 0.2*np.sin(2*np.pi*50*t)  # + noise

        denoised = denoiser.denoise(noisy)

        # Compute SNR improvement
        def snr(a, b):
            return 10*np.log10(np.mean(a**2)/np.mean((a-b)**2))

        print(f"Input SNR: {snr(clean, noisy):.2f} dB")
        print(f"Output SNR: {snr(clean, denoised):.2f} dB")
        print(f"Improvement: {snr(clean, denoised)-snr(clean, noisy):.2f} dB")
        return

    if args.input and args.output:
        # Load input
        if args.input.endswith('.npy'):
            noisy = np.load(args.input)
        elif args.input.endswith('.npz'):
            data = np.load(args.input)
            noisy = data['noisy_ecg'] if 'noisy_ecg' in data else data['ecg']
        else:
            raise ValueError("Input must be .npy or .npz")

        # Denoise
        clean = denoiser.denoise(noisy)

        # Save output
        np.save(args.output, clean)
        print(f"Denoised ECG saved to {args.output}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()