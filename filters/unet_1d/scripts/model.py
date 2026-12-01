#!/usr/bin/env python3
"""
====================================================================
1D U-Net — Primary ECG Denoiser (Top-Level Filter)
====================================================================

Full U-Net architecture for end-to-end ECG denoising.
Takes raw noisy ECG → outputs clean ECG.

Architecture: ~1.4M parameters
- Encoder: 4 downsampling blocks (16→32→64→128 channels)
- Bottleneck: 256 channels
- Decoder: 4 upsampling blocks with skip connections
- Output: 1 channel, Tanh activation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv1D + BatchNorm + ReLU"""
    def __init__(self, in_ch, out_ch, kernel=7, stride=1):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride, padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DownBlock(nn.Module):
    """Encoder block: ConvBlock + MaxPool"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool1d(2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x_pool = self.pool(x)
        return x_pool, x


class UpBlock(nn.Module):
    """Decoder block: ConvTranspose1d + ConvBlock + Skip Connection"""
    def __init__(self, in_ch, out_ch, skip_ch):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch
        if x.shape[-1] != skip.shape[-1]:
            diff = skip.shape[-1] - x.shape[-1]
            if diff > 0:
                x = F.pad(x, (0, diff))
            elif diff < 0:
                x = x[..., :diff]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet1D(nn.Module):
    """
    1D U-Net for ECG Denoising — PRIMARY FILTER

    Input:  (B, 1, 1280) — Raw noisy ECG (10s @ 128 Hz)
    Output: (B, 1, 1280) — Denoised ECG

    Parameters: ~1.4M (FP32)
    """
    def __init__(self, in_ch=1, base_ch=16, depth=4):
        super().__init__()
        self.depth = depth
        self.in_ch = in_ch

        # Encoder
        self.down_blocks = nn.ModuleList()
        ch = in_ch
        for i in range(depth):
            out_ch = base_ch * (2 ** i)
            self.down_blocks.append(DownBlock(ch, out_ch))
            ch = out_ch

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBlock(ch, ch * 2),
            ConvBlock(ch * 2, ch * 2)
        )
        bottleneck_ch = ch * 2

        # Decoder
        self.up_blocks = nn.ModuleList()
        for i in reversed(range(depth)):
            skip_ch = base_ch * (2 ** i)
            in_ch = bottleneck_ch if i == depth - 1 else base_ch * (2 ** (i + 1))
            out_ch = skip_ch
            self.up_blocks.append(UpBlock(in_ch, out_ch, skip_ch))

        # Output
        self.output_conv = nn.Conv1d(base_ch, 1, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        # x: (B, 1, 1280)
        skips = []

        # Encoder
        for down in self.down_blocks:
            x_pool, x_skip = down(x)
            skips.append(x_skip)
            x = x_pool

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for i, up in enumerate(self.up_blocks):
            skip = skips[-(i + 1)]
            x = up(x, skip)

        # Output
        x = self.output_conv(x)
        x = self.tanh(x)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


# ============================================================
# INFERENCE WRAPPER — Primary Filter Interface
# ============================================================

class ECGUNetDenoiser:
    """
    Primary ECG Denoiser using 1D U-Net.

    Usage:
        denoiser = ECGUNetDenoiser(model_path='unet_fp32_best.pth')
        clean_ecg = denoiser.denoise(noisy_ecg)  # (1280,) → (1280,)
    """
    def __init__(self, model_path=None, device=None, base_ch=16, depth=4):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = UNet1D(in_ch=1, base_ch=base_ch, depth=depth).to(self.device)
        self.model.eval()

        if model_path:
            self.load(model_path)

        print(f"ECG U-Net Denoiser initialized on {self.device}")
        print(f"Parameters: {count_parameters(self.model):,}")

    def load(self, model_path):
        """Load trained weights"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"Loaded weights from {model_path}")

    @torch.no_grad()
    def denoise(self, ecg):
        """
        Denoise single ECG segment.

        Args:
            ecg: numpy array (1280,) or (N,) — raw noisy ECG

        Returns:
            numpy array same shape — denoised ECG
        """
        # Handle variable length (pad/truncate to 1280)
        target_len = 1280
        if len(ecg) != target_len:
            if len(ecg) > target_len:
                ecg = ecg[:target_len]
            else:
                ecg = np.pad(ecg, (0, target_len - len(ecg)), mode='constant')

        # Normalize (zero mean, unit std)
        ecg_mean = np.mean(ecg)
        ecg_std = np.std(ecg) + 1e-8
        ecg_norm = (ecg - ecg_mean) / ecg_std

        # Inference
        x = torch.from_numpy(ecg_norm).unsqueeze(0).unsqueeze(0).float().to(self.device)
        y = self.model(x)

        # Denormalize
        y = y.squeeze().cpu().numpy()
        y = y * ecg_std + ecg_mean

        return y

    @torch.no_grad()
    def denoise_batch(self, ecg_batch):
        """
        Denoise batch of ECG segments.

        Args:
            ecg_batch: numpy array (B, 1280) or (B, N)

        Returns:
            numpy array (B, 1280) — denoised ECG
        """
        results = []
        for ecg in ecg_batch:
            results.append(self.denoise(ecg))
        return np.stack(results)


# Need numpy for inference wrapper
import numpy as np


if __name__ == "__main__":
    # Test model
    model = UNet1D(in_ch=1, base_ch=16, depth=4)
    print(f"Model: {model}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Size (FP32): {get_model_size_mb(model):.2f} MB")

    x = torch.randn(2, 1, 1280)
    with torch.no_grad():
        y = model(x)
    print(f"Input: {x.shape} → Output: {y.shape}")
    assert y.shape == x.shape
    print("✓ Full U-Net OK")

    # Test inference wrapper
    denoiser = ECGUNetDenoiser()
    test_ecg = np.random.randn(1280)
    out = denoiser.denoise(test_ecg)
    print(f"Inference: {test_ecg.shape} → {out.shape}")
    print("✓ Inference wrapper OK")