#!/usr/bin/env python3
"""
====================================================================
Tiny 1D U-Net for Quick CPU Verification
====================================================================

Minimal model (~50k params) for fast CPU training verification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=5, stride=1):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride, padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool1d(2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x_pool = self.pool(x)
        return x_pool, x


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            diff = skip.shape[-1] - x.shape[-1]
            if diff > 0:
                x = F.pad(x, (0, diff))
            elif diff < 0:
                x = x[..., :diff]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TinyUNet1D(nn.Module):
    """Tiny U-Net: ~50k params, 3 depth levels"""
    def __init__(self, in_ch=1, base_ch=8, depth=3):
        super().__init__()
        self.depth = depth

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
        skips = []
        for down in self.down_blocks:
            x_pool, x_skip = down(x)
            skips.append(x_skip)
            x = x_pool

        x = self.bottleneck(x)

        for i, up in enumerate(self.up_blocks):
            skip = skips[-(i + 1)]
            x = up(x, skip)

        x = self.output_conv(x)
        x = self.tanh(x)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = TinyUNet1D(in_ch=1, base_ch=8, depth=3)
    print(f"Parameters: {count_parameters(model):,}")
    x = torch.randn(1, 1, 1280)
    with torch.no_grad():
        y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    assert y.shape == x.shape
    print("✓ Tiny U-Net OK")