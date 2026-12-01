#!/usr/bin/env python3
"""
====================================================================
1D U-Net Training — Primary ECG Denoiser
====================================================================

Trains U-Net as the PRIMARY denoiser:
- Input: Noisy ECG (BW + PLI + EMG + MA mixed)
- Target: Clean ECG
- Loss: MSE + Spectral (emphasizes QRS frequencies)
- Mixed precision (AMP) for GPU
- Cosine annealing LR scheduler
- Gradient clipping
- Best model checkpointing

NOTE: Requires GPU for reasonable training time (~30 min on GPU).
      CPU training will be very slow (~hours).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime

from model import UNet1D, count_parameters, get_model_size_mb
from data_loader import ECGNoiseDataset, get_dataloaders


class SpectralLoss(nn.Module):
    """Spectral convergence + log STFT magnitude loss"""
    def __init__(self, n_fft=256, hop_length=64):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer('window', torch.hann_window(n_fft))

    def forward(self, pred, target):
        pred = pred.squeeze(1)
        target = target.squeeze(1)

        pred_stft = torch.stft(pred, self.n_fft, self.hop_length,
                               window=self.window, return_complex=True)
        target_stft = torch.stft(target, self.n_fft, self.hop_length,
                                 window=self.window, return_complex=True)

        pred_mag = torch.abs(pred_stft)
        target_mag = torch.abs(target_stft)

        sc = torch.norm(pred_mag - target_mag, p='fro') / (torch.norm(target_mag, p='fro') + 1e-8)
        log_pred = torch.log(pred_mag + 1e-8)
        log_target = torch.log(target_mag + 1e-8)
        mag_loss = F.l1_loss(log_pred, log_target)

        return sc + mag_loss


class CombinedLoss(nn.Module):
    """MSE + Spectral loss"""
    def __init__(self, spectral_weight=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.spectral = SpectralLoss()
        self.spectral_weight = spectral_weight

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        spec_loss = self.spectral(pred, target)
        return mse_loss + self.spectral_weight * spec_loss


def get_autocast(device):
    """Return appropriate autocast context for device."""
    if device.type == 'cuda':
        return lambda: torch.autocast(device_type='cuda', enabled=True)
    else:
        return lambda: torch.autocast(device_type='cpu', enabled=False)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0
    num_batches = 0

    autocast_ctx = get_autocast(device)

    for batch_idx, (noisy, clean) in enumerate(loader):
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast_ctx():
            output = model(noisy)
            loss = criterion(output, clean)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % 20 == 0:
            print(f"  Batch {batch_idx}/{len(loader)}: loss={loss.item():.6f}")

    return total_loss / num_batches


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    num_batches = 0

    autocast_ctx = get_autocast(device)

    with torch.no_grad():
        for noisy, clean in loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with autocast_ctx():
                output = model(noisy)
                loss = criterion(output, clean)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def main():
    # Configuration — optimized for RTX 4050 (6 GB VRAM)
    config = {
        'clean_csv': 'filters/shared_data/16265_ECG1_clean.csv',
        'batch_size': 16,        # Reduced for 6 GB VRAM
        'num_train': 10000,
        'num_val': 2000,
        'epochs': 50,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'spectral_weight': 0.1,
        'base_ch': 16,
        'depth': 4,
        'mixed_precision': True,
        'gradient_clip': 1.0,
        'save_dir': 'filters/unet_1d/outputs',
        'log_dir': 'filters/unet_1d/logs',
    }

    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    config['clean_csv'] = str(PROJECT_ROOT / config['clean_csv'])
    config['save_dir'] = str(PROJECT_ROOT / config['save_dir'])
    config['log_dir'] = str(PROJECT_ROOT / config['log_dir'])

    save_dir = Path(config['save_dir'])
    log_dir = Path(config['log_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  CPU ONLY — Training will be SLOW. Consider GPU for production.")

    # Model
    model = UNet1D(in_ch=1, base_ch=config['base_ch'], depth=config['depth']).to(device)
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Model size: {get_model_size_mb(model):.2f} MB")

    # Data
    train_loader, val_loader = get_dataloaders(
        config['clean_csv'],
        batch_size=config['batch_size'],
        num_train=config['num_train'],
        num_val=config['num_val'],
        num_workers=2 if device.type == 'cuda' else 0,
        pin_memory=device.type == 'cuda'
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Loss, Optimizer, Scheduler
    criterion = CombinedLoss(spectral_weight=config['spectral_weight']).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'],
                            weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

    # Mixed precision (new API)
    scaler = torch.amp.GradScaler('cuda', enabled=config['mixed_precision'] and device.type == 'cuda')

    # Logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(log_dir / f"unet_{timestamp}")

    # Save config
    with open(save_dir / 'train_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Training loop
    best_val_loss = float('inf')
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Starting training for {config['epochs']} epochs")
    print(f"{'='*60}")

    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)

        # Validate
        val_loss = validate(model, val_loader, criterion, device)

        # Scheduler step
        scheduler.step()

        # Logging
        lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('LR', lr, epoch)

        epoch_time = time.time() - epoch_start
        total_time = time.time() - start_time

        # Save best model
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
            }, save_dir / 'unet_fp32_best.pth')

        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'config': config,
        }, save_dir / 'unet_fp32_latest.pth')

        status = "★ BEST" if is_best else ""
        print(f"Epoch {epoch:3d}/{config['epochs']} | "
              f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
              f"LR: {lr:.2e} | Time: {epoch_time:.1f}s | Total: {total_time/60:.1f}m {status}")

    writer.close()
    total_time = time.time() - start_time
    print(f"\nTraining complete! Total time: {total_time/60:.1f} minutes")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_dir}")


if __name__ == "__main__":
    main()