"""Streaming db6 EMG denoiser: the same algorithm as GPX10_LIVE/firmware_mx8/src/ecg_wavelet_emg.c
(96-sample window every 16 samples, 2-level periodic DWT, non-negative garrote at the universal threshold,
per-level MAD noise estimate smoothed 0.9, QRS-protected samples passed through, constant 40-sample delay).
Reference loop model and self-test: gpx_compile/analysis/wavelet_emg_model.py (EMGTEST matches the board).
db6 filter taps are written out so pywt is not needed."""

from __future__ import annotations

from typing import Tuple

import numpy as np

LO = np.array([0.11154074335008017, 0.4946238903983854, 0.7511339080215775, 0.3152503517092432,
               -0.22626469396516913, -0.12976686756709563, 0.09750160558707936, 0.02752286553001629,
               -0.031582039318031156, 0.0005538422009938016, 0.004777257511010651, -0.00107730108499558])
HI = np.array([((-1) ** k) * LO[len(LO) - 1 - k] for k in range(len(LO))])
N, H, R = 96, 16, 24
DELAY = R + H                       # 40 samples = 312.5 ms at 128 Hz
_UNIV = float(np.sqrt(2.0 * np.log(256.0)))
_PROT = 7


def _idx(n: int) -> np.ndarray:
    return (2 * np.arange(n // 2)[:, None] + np.arange(len(LO))[None, :]) % n


_I96, _I48 = _idx(96), _idx(48)


def _dwt(x: np.ndarray, ix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = x[ix]
    return v @ LO, v @ HI


def _idwt(a: np.ndarray, d: np.ndarray, ix: np.ndarray) -> np.ndarray:
    out = np.zeros(2 * len(a))
    np.add.at(out, ix.ravel(), (a[:, None] * LO[None, :] + d[:, None] * HI[None, :]).ravel())
    return out


def _garrote(d: np.ndarray, th: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(d) > th, d - th * th / d, 0.0)


def denoise(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run the streaming denoiser over x. Returns (bypass, denoised), both re-aligned to x (delay removed);
    samples the board would pass through unprocessed (start-up, protected QRS) equal x."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    den = x.copy()
    # QRS protection: slope detector, same constants as the firmware
    prot = np.zeros(n, dtype=bool)
    thr_q, last_q, prot_until, x1 = 0.0, -1000, -1, 0.0
    for t in range(n):
        dx = abs(x[t] - x1); x1 = x[t]
        thr_q *= (1.0 - 1.0 / 256.0)
        if dx > 0.5 * thr_q and t - last_q > 26:
            last_q, prot_until = t, t + _PROT
            prot[max(0, t - _PROT):t] = True
        thr_q = max(thr_q, dx)
        if t <= prot_until:
            prot[t] = True
    sig = None
    for e in range(N, n + 1, H):                   # window = samples e-N .. e-1, computed when sample e-1 arrives
        w = x[e - N:e]
        mu = w.mean()
        a1, d1 = _dwt(w - mu, _I96)
        a2, d2 = _dwt(a1, _I48)
        s_now = np.array([np.median(np.abs(d1)), np.median(np.abs(d2))]) / 0.6745
        sig = s_now if sig is None else 0.9 * sig + 0.1 * s_now
        r = _idwt(_idwt(a2, _garrote(d2, _UNIV * sig[1]), _I48), _garrote(d1, _UNIV * sig[0]), _I96) + mu
        den[e - R - H:e - R] = r[N - R - H:N - R]
    den[:N - DELAY] = x[:N - DELAY]        # the firmware passes samples through until its first block
    den[prot] = x[prot]
    return x.copy(), den
