"""Zero-dependency NumPy inference helpers for GPX10 v4 models (DSP40 MLP & DSP40+v3 Fusion).
Matches GPX10_LIVE/ai/train_gpx10_v4.py bit-for-bit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pywt

FS = 128.0
_BANDS = [
    (0.0, 0.5),
    (0.5, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 15.0),
    (15.0, 22.0),
    (22.0, 32.0),
    (32.0, 44.0),
    (44.0, 48.0),
    (48.5, 51.5),
    (52.0, 56.0),
    (56.0, 64.0),
]


def extract_features_40(seg_384: np.ndarray) -> np.ndarray:
    """Compute 40 patient-invariant DSP + wavelet + sub-window features for one 384-sample window."""
    x = np.asarray(seg_384, dtype=np.float64).reshape(1, -1)
    x = x - x.mean(axis=1, keepdims=True)
    x = np.clip(x / (x.std(axis=1, keepdims=True) + 1e-6), -8.0, 8.0)

    n_win = x.shape[1]
    if n_win < 384:
        pad = np.zeros((1, 384), dtype=np.float64)
        pad[0, :n_win] = x[0]
        x = pad
    elif n_win > 384:
        x = x[:, -384:]

    win = np.hanning(384)[None, :]
    spec = np.abs(np.fft.rfft(x * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(384, d=1.0 / FS)
    pnorm = spec / (spec.sum(axis=1, keepdims=True) + 1e-12)

    feats = []
    bp_list = []
    for lo, hi in _BANDS:
        bp = pnorm[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
        bp_list.append(bp)
        feats.append(np.log10(bp + 1e-7))

    qrs = bp_list[4] + bp_list[5] + 1e-6
    bw_tot = bp_list[0] + bp_list[1]
    ma_tot = bp_list[1] + bp_list[2]
    emg_tot = bp_list[7] + bp_list[8] + bp_list[12]
    pli_p = bp_list[10]
    pli_nb = 0.5 * (bp_list[9] + bp_list[11]) + 1e-7

    feats.extend([
        np.log10((bw_tot + 1e-7) / qrs),
        np.log10((ma_tot + 1e-7) / qrs),
        np.log10((emg_tot + 1e-7) / qrs),
        np.log10((pli_p + 1e-7) / pli_nb),
        np.log10(pli_p + 1e-7),
    ])

    f_arr = freqs[None, :]
    centroid = (pnorm * f_arr).sum(axis=1)
    bw_spec = np.sqrt(((pnorm * (f_arr - centroid[:, None]) ** 2).sum(axis=1)) + 1e-8)
    ent = -(pnorm * np.log(pnorm + 1e-12)).sum(axis=1) / np.log(pnorm.shape[1])
    flat = np.exp(np.log(spec + 1e-12).mean(axis=1)) / (spec.mean(axis=1) + 1e-12)
    feats.extend([centroid / 32.0, bw_spec / 20.0, ent, np.log10(flat + 1e-7)])

    dx = np.diff(x, axis=1)
    d2x = np.diff(dx, axis=1)
    zcr_x = (np.sign(x[:, 1:]) != np.sign(x[:, :-1])).mean(axis=1)
    zcr_dx = (np.sign(dx[:, 1:]) != np.sign(dx[:, :-1])).mean(axis=1)
    mad_dx = np.median(np.abs(dx), axis=1) / 0.6745
    mad_d2x = np.median(np.abs(d2x), axis=1) / 0.6745
    csum = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    slow_std = ((csum[:, 64:] - csum[:, :-64]) / 64.0).std(axis=1)
    kurt = np.mean(x ** 4, axis=1)
    feats.extend([
        np.log10(mad_dx + 1e-6),
        np.log10(mad_d2x + 1e-6),
        zcr_x,
        zcr_dx,
        np.log10(slow_std + 1e-6),
        np.log10(kurt + 1e-6),
    ])

    sub = x.reshape(1, 6, 64)
    sub_mean = sub.mean(axis=2)
    sub_std = sub.std(axis=2) + 1e-6
    sub_ptp = np.ptp(sub, axis=2)
    sub_dx_mad = np.median(np.abs(np.diff(sub, axis=2)), axis=2) / 0.6745
    feats.extend([
        np.log10(sub_mean.std(axis=1) + 1e-6),
        np.log10(np.ptp(sub_mean, axis=1) + 1e-6),
        np.log10(sub_std.max(axis=1) / (np.median(sub_std, axis=1) + 1e-6) + 1e-6),
        np.log10(sub_ptp.max(axis=1) / (np.median(sub_ptp, axis=1) + 1e-6) + 1e-6),
        np.log10(sub_dx_mad.min(axis=1) + 1e-6),
        np.log10(sub_dx_mad.std(axis=1) + 1e-6),
    ])

    cA2, cD2, cD1 = pywt.wavedec(x, "db4", level=2, axis=1)
    d1_mad = np.median(np.abs(cD1), axis=1) / 0.6745
    d2_mad = np.median(np.abs(cD2), axis=1) / 0.6745
    d1_rms = np.sqrt(np.mean(cD1 ** 2, axis=1))
    d2_rms = np.sqrt(np.mean(cD2 ** 2, axis=1))
    a2_rms = np.sqrt(np.mean(cA2 ** 2, axis=1))
    feats.extend([
        np.log10(d1_mad + 1e-6),
        np.log10(d2_mad + 1e-6),
        np.log10((d1_rms + 1e-6) / (a2_rms + 1e-6)),
        np.log10((d2_rms + 1e-6) / (a2_rms + 1e-6)),
        np.log10((d1_rms + 1e-6) / (d1_mad + 1e-6)),
        np.log10((d2_rms + 1e-6) / (d2_mad + 1e-6)),
    ])
    return np.stack(feats, axis=1)[0].astype(np.float32)


def load_v4_mlp_weights(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k].astype(np.float32) for k in d.files}


def predict_v4_mlp(seg_384: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    f = extract_features_40(seg_384)
    z = (f - weights["feat_mean"]) / weights["feat_std"]
    h = np.maximum(z @ weights["fc1_w"] + weights["fc1_b"], 0.0)
    h = np.maximum(h @ weights["fc2_w"] + weights["fc2_b"], 0.0)
    logits = np.clip(h @ weights["out_w"] + weights["out_b"], -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)


def predict_v4_fuse(
    seg_384: np.ndarray,
    mlp_weights: Dict[str, np.ndarray],
    v3_predict_fn,
    alphas: Tuple[float, float, float, float] = (1.0, 0.90, 0.85, 0.50),
) -> np.ndarray:
    p_mlp = predict_v4_mlp(seg_384, mlp_weights)
    p_v3 = np.asarray(v3_predict_fn(seg_384), dtype=np.float64)
    a = np.asarray(alphas, dtype=np.float64)
    return a * p_mlp + (1.0 - a) * p_v3
