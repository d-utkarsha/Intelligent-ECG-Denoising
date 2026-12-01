#!/usr/bin/env python3
"""
====================================================================
Quick U-Net Training Verification (1-2 epochs)
====================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path

from model_tiny import TinyUNet1D, count_parameters
from data_loader import ECGNoiseDataset


def main():
    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    clean_csv = PROJECT_ROOT / "filters" / "shared_data" / "16265_ECG1_clean.csv"
    save_dir = PROJECT_ROOT / "filters" / "unet_1d" / "outputs"
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cpu')
    print(f"Device: {device}")

    # Tiny model
    model = TinyUNet1D(in_ch=1, base_ch=8, depth=3).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Small dataset
    train_dataset = ECGNoiseDataset(str(clean_csv), segment_len=1280,
                                     num_segments=200, snr_range=(0, 24), fs=128.0)
    val_dataset = ECGNoiseDataset(str(clean_csv), segment_len=1280,
                                   num_segments=50, snr_range=(0, 24), fs=128.0)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("Training for 1 epoch...")
    model.train()
    total_loss = 0
    for batch_idx, (noisy, clean) in enumerate(train_loader):
        noisy, clean = noisy.to(device), clean.to(device)
        optimizer.zero_grad()
        output = model(noisy)
        loss = criterion(output, clean)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}: loss={loss.item():.6f}")

    avg_train_loss = total_loss / len(train_loader)
    print(f"Avg train loss: {avg_train_loss:.6f}")

    # Quick validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for noisy, clean in val_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            output = model(noisy)
            loss = criterion(output, clean)
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Avg val loss: {avg_val_loss:.6f}")

    # Save
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {'base_ch': 8, 'depth': 3},
    }, save_dir / 'unet_tiny_verified.pth')
    print(f"Saved to {save_dir / 'unet_tiny_verified.pth'}")
    print("✓ Quick training verified!")


if __name__ == "__main__":
    main()