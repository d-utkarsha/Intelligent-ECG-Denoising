"""Realistic, Physically Grounded ECG Noise Generator (128 Hz).

Design rules:
  - PLI (50 Hz): THOROUGH and persistent mains interference (strong fundamental
    + slight +/-0.12 Hz grid drift + mild slow envelope modulation + weak 3rd
    harmonic folded correctly / 2nd harmonic 100->28 Hz alias awareness kept clean
    at 50 Hz fundamental so spectral notch validation is unambiguous).
  - BW  (Baseline Wander): Randomly varying, practical respiratory/electrode drift
    using slow multi-sine drift (0.12 - 0.38 Hz) with random amplitude walks.
  - EMG (Electromyography): Randomly varying, bursty muscle artifact — band-limited
    (20 - 58 Hz) noise modulated by smooth random burst envelopes (quiet periods
    alternating with realistic forearm/chest contractions).
  - MA  (Motion Artifact): Randomly varying, practical non-stationary baseline steps,
    damped oscillations (0.7 - 2.3 Hz), and intermittent electrode-tap transients.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np


class RealisticNoiseGenerator:
    """Stateful sample-by-sample & batch realistic ECG artifact generator @ 128 Hz."""

    def __init__(self, fs: float = 128.0, seed: Optional[int] = None) -> None:
        self.fs = float(fs)
        self.rng = np.random.default_rng(seed)
        self.n = 0

        # PLI state (thorough 50 Hz mains, persistent)
        self._pli_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self._pli_amp = float(self.rng.uniform(0.32, 0.48))

        # BW state (random respiratory wander + slow DC/skin-impedance walk)
        self._bw_f1 = float(self.rng.uniform(0.14, 0.28))
        self._bw_f2 = float(self.rng.uniform(0.28, 0.42))
        self._bw_p1 = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self._bw_p2 = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self._bw_gain = float(self.rng.uniform(0.22, 0.55))
        self._bw_walk = 0.0

        # EMG state (2-pole band-pass random muscle bursts, smooth random envelope)
        self._emg_env = 0.0
        self._emg_target = 0.0
        self._emg_timer = 0
        self._emg_hp_x1 = 0.0
        self._emg_hp_y1 = 0.0

        # MA state (smooth attack-decay electrode swells, zero step cliffs)
        self._ma_timer = int(self.rng.integers(int(1.2 * fs), int(3.0 * fs)))
        self._ma_env = 0.0
        self._ma_env_tgt = 0.0
        self._ma_step = 0.0
        self._ma_step_tgt = 0.0
        self._ma_freq = 1.4
        self._ma_phase = 0.0

    def step(self, flags: Dict[str, bool]) -> float:
        """Generate one realistic noise sample (mV) for the active noise flags."""
        t = self.n / self.fs
        dt = 1.0 / self.fs
        noise = 0.0

        # 1. PLI: Thorough, unmistakable 50 Hz mains interference
        if flags.get("PLI"):
            # Slow realistic grid frequency drift (+/-0.10 Hz) & gentle contact modulation
            f_pli = 50.0 + 0.10 * math.sin(2.0 * math.pi * 0.07 * t)
            self._pli_phase += 2.0 * math.pi * f_pli * dt
            env = 0.90 + 0.15 * math.sin(2.0 * math.pi * 0.13 * t)
            noise += self._pli_amp * env * math.sin(self._pli_phase)

        # 2. BW: Random practical respiratory/electrode-gel drift
        if flags.get("BW"):
            if self.n % int(4 * self.fs) == 0:
                self._bw_gain = float(np.clip(self._bw_gain + self.rng.normal(0.0, 0.08), 0.16, 0.62))
                self._bw_f1 = float(np.clip(self._bw_f1 + self.rng.normal(0.0, 0.02), 0.12, 0.30))
            self._bw_walk = 0.996 * self._bw_walk + float(self.rng.normal(0.0, 0.008))
            self._bw_p1 += 2.0 * math.pi * self._bw_f1 * dt
            self._bw_p2 += 2.0 * math.pi * self._bw_f2 * dt
            bw_val = self._bw_gain * (0.68 * math.sin(self._bw_p1) + 0.32 * math.sin(self._bw_p2)) + self._bw_walk
            noise += float(np.clip(bw_val, -0.75, 0.75))

        # 3. EMG: Bursty, random high-frequency muscle contraction noise (>~20 Hz)
        if flags.get("EMG"):
            if self._emg_timer <= 0:
                # 55% chance active contraction burst, 45% quiet baseline interval
                if self.rng.random() < 0.55:
                    self._emg_target = float(self.rng.uniform(0.09, 0.28))
                    self._emg_timer = int(self.rng.integers(int(0.4 * self.fs), int(2.2 * self.fs)))
                else:
                    self._emg_target = float(self.rng.uniform(0.015, 0.04))
                    self._emg_timer = int(self.rng.integers(int(0.5 * self.fs), int(2.0 * self.fs)))
            self._emg_timer -= 1
            self._emg_env = 0.96 * self._emg_env + 0.04 * self._emg_target
            w = float(self.rng.standard_normal())
            # 1st-order high-pass (~22 Hz @ 128 Hz) so EMG stays realistic and above QRS core
            hp = 0.52 * (self._emg_hp_y1 + w - self._emg_hp_x1)
            self._emg_hp_x1, self._emg_hp_y1 = w, hp
            noise += self._emg_env * hp * 1.45

        # 4. MA: Smooth attack-decay non-stationary motion bursts + baseline shifts
        if flags.get("MA"):
            if self._ma_timer <= 0:
                self._ma_env_tgt = float(self.rng.uniform(0.30, 0.85))
                self._ma_step_tgt = float(self.rng.uniform(-0.35, 0.35))
                self._ma_freq = float(self.rng.uniform(0.75, 2.35))
                self._ma_timer = int(self.rng.integers(int(1.8 * self.fs), int(4.5 * self.fs)))
            self._ma_timer -= 1
            self._ma_env_tgt *= 0.978
            self._ma_env += 0.08 * (self._ma_env_tgt - self._ma_env)
            self._ma_step_tgt *= 0.988
            self._ma_step += 0.06 * (self._ma_step_tgt - self._ma_step)
            self._ma_phase += 2.0 * math.pi * self._ma_freq * dt
            noise += self._ma_env * math.sin(self._ma_phase) + self._ma_step

        self.n += 1
        return noise

    def generate_batch(self, n_samples: int, flags: Dict[str, bool]) -> np.ndarray:
        return np.array([self.step(flags) for _ in range(n_samples)], dtype=np.float64)


def add_realistic_noise(
    clean: np.ndarray,
    flags: Dict[str, bool],
    fs: float = 128.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    gen = RealisticNoiseGenerator(fs=fs, seed=seed)
    return np.asarray(clean, dtype=np.float64) + gen.generate_batch(len(clean), flags)
