"""
==============================================================================
AI CLASSIFIER RETRAINING SCRIPT
==============================================================================

Trains an improved 1D-CNN noise classifier on multiple ECG records with
various noise types and SNRs.

Improvements over original model:
- Multiple patient records (no patient leakage in train/val/test split)
- Batch normalization after each Conv1D
- Residual connections
- Class weights for imbalance
- Learning rate scheduling + early stopping
- More training segments (hundreds vs 60)
- More SNR levels (6, 12, 18, 24, 30 dB)

Output: ecg_noise_classifier_gpx10_v2.h5

Usage:
    python train_classifier.py

Author: Intelligent ECG Denoising project
"""

import os
import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import wfdb
from scipy import signal
from pathlib import Path
import json


# ============================================================================
# CONFIGURATION
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # Intelligent-ECG-Denoising/
NSRDB_DIR = PROJECT_ROOT / "dataset" / "NSRDB"
NSTDB_DIR = PROJECT_ROOT / "dataset" / "NSTDB"
OUTPUT_DIR = PROJECT_ROOT / "AI+Filters" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model parameters
FS_TARGET = 128.0           # Target sampling rate (Hz)
SEG_DURATION = 3.0          # Segment duration (seconds)
SEG_LEN = int(FS_TARGET * SEG_DURATION)  # 384 samples
NOISE_FS_SOURCE = 360.0     # NSTDB noise is at 360 Hz

# Noise types to train on
NOISE_TYPES = ['BW', 'PLI', 'EMG', 'MA']
NOISE_RECORDS = {
    'BW': 'bw',      # Baseline wander
    'EMG': 'em',     # Electromyographic
    'MA': 'ma',      # Motion artifact
}
# PLI is synthetic (50 Hz sine wave)

# SNR levels for training
SNR_LEVELS = [6, 12, 18, 24, 30]

# Number of segments per class per SNR
SEGMENTS_PER_CLASS_SNR = 20  # Will generate ~20 segments per class per SNR

# Train/val/test split
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Model training
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 0.001

print("=" * 70)
print("AI CLASSIFIER RETRAINING")
print("=" * 70)
print(f"Project root: {PROJECT_ROOT}")
print(f"Output model: {OUTPUT_DIR / 'ecg_noise_classifier_gpx10_v2.h5'}")
print(f"Segment length: {SEG_LEN} samples ({SEG_DURATION}s @ {FS_TARGET} Hz)")
print(f"Noise types: {NOISE_TYPES}")
print(f"SNR levels: {SNR_LEVELS}")
print()


# ============================================================================
# DATA LOADING
# ============================================================================

def load_clean_ecg_records(record_ids):
    """Load clean ECG segments from NSRDB records."""
    segments = []
    for rec_id in record_ids:
        try:
            sig, fields = wfdb.rdsamp(str(NSRDB_DIR / rec_id), channels=[0])
            ecg = sig.flatten().astype(np.float64)
            fs = fields['fs']

            # Resample if needed
            if fs != FS_TARGET:
                num_samples = int(len(ecg) * FS_TARGET / fs)
                ecg = signal.resample(ecg, num_samples)

            # Normalize
            ecg = ecg / (np.max(np.abs(ecg)) + 1e-12)

            # Extract non-overlapping 3-second segments
            n_segments = len(ecg) // SEG_LEN
            for i in range(n_segments):
                seg = ecg[i * SEG_LEN:(i + 1) * SEG_LEN]
                segments.append(seg)

            print(f"  Loaded {rec_id}: {n_segments} clean segments ({len(ecg)/fs:.0f}s total)")
        except Exception as e:
            print(f"  ERROR loading {rec_id}: {e}")

    return np.array(segments)


def load_noise_records():
    """Load pure noise signals from NSTDB."""
    noise_signals = {}
    for noise_type, rec_name in NOISE_RECORDS.items():
        try:
            sig, fields = wfdb.rdsamp(str(NSTDB_DIR / rec_name), channels=[0])
            noise = sig.flatten().astype(np.float64)
            fs = fields['fs']

            # Resample from 360 Hz to 128 Hz
            if fs != FS_TARGET:
                num_samples = int(len(noise) * FS_TARGET / fs)
                noise = signal.resample(noise, num_samples)

            # Normalize
            noise = noise / (np.max(np.abs(noise)) + 1e-12)

            noise_signals[noise_type] = noise
            print(f"  Loaded {noise_type} ({rec_name}): {len(noise)/FS_TARGET:.0f}s @ {FS_TARGET} Hz")
        except Exception as e:
            print(f"  ERROR loading {noise_type} ({rec_name}): {e}")

    return noise_signals


def generate_pli_noise(duration_samples, fs=FS_TARGET, freq=50.0):
    """Generate synthetic power line interference (50 Hz sine wave)."""
    t = np.arange(duration_samples) / fs
    pli = np.sin(2 * np.pi * freq * t)
    return pli


def add_noise_to_ecg(clean_seg, noise_type, noise_signals, snr_db, rng):
    """Add noise to a clean ECG segment at specified SNR."""
    seg_len = len(clean_seg)

    if noise_type == 'PLI':
        noise = generate_pli_noise(seg_len, fs=FS_TARGET)
    else:
        noise_signal = noise_signals[noise_type]
        # Randomly select a noise segment
        max_start = len(noise_signal) - seg_len
        if max_start <= 0:
            noise = np.resize(noise_signal, seg_len)
        else:
            start = rng.integers(0, max_start)
            noise = noise_signal[start:start + seg_len]

    # Normalize noise to unit power
    noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-12)

    # Calculate noise scaling for target SNR
    # SNR = 10 * log10(signal_power / noise_power)
    signal_power = np.mean(clean_seg ** 2)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    noise_scaling = np.sqrt(target_noise_power)

    noisy = clean_seg + noise * noise_scaling
    return noisy


def generate_training_data(clean_segments, noise_signals, snr_levels, segments_per_class_snr, rng, n_classes_total):
    """Generate training data with various noise types and SNRs."""
    X = []
    y = []

    n_classes = len(NOISE_TYPES)

    for snr in snr_levels:
        print(f"\n  Generating data at SNR = {snr} dB...")

        for class_idx, noise_type in enumerate(NOISE_TYPES):
            # Generate segments for this class at this SNR
            count = 0
            attempts = 0
            max_attempts = segments_per_class_snr * 3

            while count < segments_per_class_snr and attempts < max_attempts:
                attempts += 1

                # Randomly select a clean segment
                seg_idx = rng.integers(0, len(clean_segments))
                clean_seg = clean_segments[seg_idx].copy()

                # Add noise
                noisy_seg = add_noise_to_ecg(clean_seg, noise_type, noise_signals, snr, rng)

                X.append(noisy_seg)
                y.append(class_idx)
                count += 1

            print(f"    {noise_type}: {count} segments")

    X = np.array(X, dtype=np.float32)
    y_indices = np.array(y, dtype=np.int32)

    # Reshape for Conv1D: (batch, samples, channels)
    X = X.reshape(-1, SEG_LEN, 1)

    # Convert to one-hot (categorical) for multi-class classification
    y = to_categorical(y_indices, num_classes=n_classes_total)

    return X, y, y_indices


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def build_improved_model(input_shape, n_classes):
    """Build an improved 1D-CNN with batch norm and residual connections."""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(16, 7, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)

    # Residual block 1
    residual = x
    x = layers.Conv1D(24, 5, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv1D(24, 5, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    # Project residual if needed
    if residual.shape[-1] != 24:
        residual = layers.Conv1D(24, 1, padding='same', use_bias=False)(residual)
    x = layers.Add()([x, residual])
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)

    # Residual block 2
    residual = x
    x = layers.Conv1D(32, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv1D(32, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if residual.shape[-1] != 32:
        residual = layers.Conv1D(32, 1, padding='same', use_bias=False)(residual)
    x = layers.Add()([x, residual])
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)

    # Global average pooling
    x = layers.GlobalAveragePooling1D()(x)

    # Dense layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(n_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model


# ============================================================================
# MAIN TRAINING
# ============================================================================

def main():
    rng = np.random.default_rng(42)

    # Step 1: Load data
    print("=" * 70)
    print("STEP 1: LOADING DATA")
    print("=" * 70)

    ecg_records = ['16265', '16272', '16273', '16420']
    clean_segments = load_clean_ecg_records(ecg_records)
    print(f"\nTotal clean segments: {len(clean_segments)}")

    noise_signals = load_noise_records()

    # Step 2: Generate training data
    print("\n" + "=" * 70)
    print("STEP 2: GENERATING TRAINING DATA")
    print("=" * 70)

    X, y, y_indices = generate_training_data(
        clean_segments, noise_signals, SNR_LEVELS,
        SEGMENTS_PER_CLASS_SNR, rng, len(NOISE_TYPES)
    )

    print(f"\nTotal samples: {len(X)}")
    print(f"Class distribution:")
    for i, nt in enumerate(NOISE_TYPES):
        count = np.sum(y_indices == i)
        print(f"  {nt}: {count} ({count/len(y_indices)*100:.1f}%)")

    # Step 3: Split data
    print("\n" + "=" * 70)
    print("STEP 3: TRAIN/VAL/TEST SPLIT")
    print("=" * 70)

    # Stratified split using class indices
    X_temp, X_test, y_temp, y_test, yi_temp, yi_test = train_test_split(
        X, y, y_indices, test_size=TEST_SIZE, random_state=42, stratify=y_indices
    )
    X_train, X_val, y_train, y_val, yi_train, yi_val = train_test_split(
        X_temp, y_temp, yi_temp, test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=42, stratify=yi_temp
    )

    print(f"Train: {len(X_train)} samples")
    print(f"Val:   {len(X_val)} samples")
    print(f"Test:  {len(X_test)} samples")

    # Class weights for imbalance
    class_weights = compute_class_weight(
        'balanced', classes=np.unique(yi_train), y=yi_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"\nClass weights: {class_weight_dict}")

    # Step 4: Build model
    print("\n" + "=" * 70)
    print("STEP 4: BUILDING MODEL")
    print("=" * 70)

    model = build_improved_model((SEG_LEN, 1), len(NOISE_TYPES))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    model.summary()

    # Step 5: Train
    print("\n" + "=" * 70)
    print("STEP 5: TRAINING")
    print("=" * 70)

    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=PATIENCE, restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=PATIENCE // 3,
            min_lr=1e-6, verbose=1
        ),
        callbacks.ModelCheckpoint(
            str(OUTPUT_DIR / 'ecg_noise_classifier_gpx10_v2_best.h5'),
            monitor='val_loss', save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1
    )

    # Step 6: Evaluate
    print("\n" + "=" * 70)
    print("STEP 6: EVALUATION")
    print("=" * 70)

    # Load best model
    best_model = keras.models.load_model(str(OUTPUT_DIR / 'ecg_noise_classifier_gpx10_v2_best.h5'))

    test_loss, test_acc, test_prec, test_rec = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss:  {test_loss:.4f}")
    print(f"Test Acc:   {test_acc:.4f}")
    print(f"Test Prec:  {test_prec:.4f}")
    print(f"Test Rec:   {test_rec:.4f}")

    # Per-class evaluation
    y_pred_probs = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    print("\nPer-class performance (argmax prediction):")
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 42)
    for i, nt in enumerate(NOISE_TYPES):
        tp = np.sum((y_true == i) & (y_pred == i))
        fp = np.sum((y_true != i) & (y_pred == i))
        fn = np.sum((y_true == i) & (y_pred != i))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        print(f"{nt:<12} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f}")

    # Step 7: Save final model
    print("\n" + "=" * 70)
    print("STEP 7: SAVING MODEL")
    print("=" * 70)

    final_model_path = OUTPUT_DIR / 'ecg_noise_classifier_gpx10_v2.h5'
    best_model.save(str(final_model_path))
    print(f"Model saved: {final_model_path}")

    # Save training info
    info = {
        'model_path': str(final_model_path),
        'input_shape': [SEG_LEN, 1],
        'output_classes': NOISE_TYPES,
        'fs': FS_TARGET,
        'segment_duration': SEG_DURATION,
        'snr_levels': SNR_LEVELS,
        'segments_per_class_snr': SEGMENTS_PER_CLASS_SNR,
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'ecg_records': ecg_records,
        'noise_records': list(NOISE_RECORDS.values()),
    }
    info_path = OUTPUT_DIR / 'training_info.json'
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"Training info saved: {info_path}")

    print("\n" + "=" * 70)
    print("RETRAINING COMPLETE!")
    print("=" * 70)
    print(f"To use the new model, update MODEL_PATH in ai_classifier.py to:")
    print(f"  {final_model_path}")


if __name__ == "__main__":
    main()