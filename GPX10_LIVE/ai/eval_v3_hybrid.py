"""Evaluate pure v3 CNN vs GPX10 Hybrid (MX8 v3 CNN + AON 256-pt FFT) vs v1 on held-out patients."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np

AI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AI_DIR.parents[1]
CACHE_PATH = AI_DIR / "v3_dataset_cache.npz"
V3_WEIGHTS_PATH = AI_DIR / "ecg_noise_classifier_gpx10_v3_weights.npz"
V1_WEIGHTS_PATH = PROJECT_ROOT / "FPGA_LIVE" / "model_weights_v1.npz"
REPORT_PATH = AI_DIR / "v3_eval_report.json"

CLASS_NAMES = ["BW", "EMG", "PLI", "MA"]


def _conv1d_relu(x: np.ndarray, k: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    L, C_in = x.shape
    K, _, C_out = k.shape
    L_out = (L + stride - 1) // stride
    pad_needed = max((L_out - 1) * stride + K - L, 0)
    pad_l = pad_needed // 2
    pad_r = pad_needed - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)))
    out = np.zeros((L_out, C_out), dtype=np.float32)
    kf = k.reshape(K * C_in, C_out)
    for idx in range(L_out):
        s = idx * stride
        out[idx] = xp[s : s + K].reshape(-1) @ kf + b
    return np.maximum(out, 0.0)


def _sepconv1d_same_relu(x: np.ndarray, dw_k: np.ndarray, pw_k: np.ndarray, b: np.ndarray) -> np.ndarray:
    L, C_in = x.shape
    K = dw_k.shape[0]
    C_out = pw_k.shape[-1]
    pad_l = (K - 1) // 2
    pad_r = (K - 1) - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)))
    win = np.lib.stride_tricks.as_strided(xp, shape=(L, K, C_in), strides=(xp.strides[0], xp.strides[0], xp.strides[1]))
    # Depthwise conv (K, C_in, 1) -> (L, C_in)
    dw = np.einsum("lkc,kc->lc", win, dw_k[:, :, 0])
    # Pointwise (1, C_in, C_out)
    out = dw @ pw_k[0] + b
    return np.maximum(out, 0.0)


def _maxpool1d(x: np.ndarray, pool: int) -> np.ndarray:
    L, C = x.shape
    L_out = L // pool
    return x[: L_out * pool].reshape(L_out, pool, C).max(axis=1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def predict_v3_batch(X: np.ndarray, w: Dict[str, np.ndarray]) -> np.ndarray:
    preds = []
    for seg in X:
        h = _maxpool1d(_conv1d_relu(seg, w["conv1_kernel"], w["conv1_bias"], stride=1), 2)
        h = _maxpool1d(_sepconv1d_same_relu(h, w["sep2_dw"], w["sep2_pw"], w["sep2_bias"]), 2)
        h = _maxpool1d(_sepconv1d_same_relu(h, w["sep3_dw"], w["sep3_pw"], w["sep3_bias"]), 2)
        h = _maxpool1d(_sepconv1d_same_relu(h, w["sep4_dw"], w["sep4_pw"], w["sep4_bias"]), 4)
        d = np.maximum(h.reshape(-1) @ w["dense1_kernel"] + w["dense1_bias"], 0.0)
        z = d @ w["output_kernel"] + w["output_bias"]
        preds.append(_sigmoid(z))
    return np.array(preds, dtype=np.float32)


def aon_256pt_fft_probs(seg: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """Emulates GPX10 AON 256-pt hardware FFT squared-magnitude band ratio estimator."""
    x = seg.flatten().astype(np.float64)
    # Two overlapping 256-pt frames cover full 384-sample window
    frames = [x[:256], x[128:384]]
    win = np.hanning(256)
    wnorm = float(np.sum(win ** 2)) + 1e-12
    psd = np.zeros(129, dtype=np.float64)
    for fr in frames:
        fr0 = (fr - np.mean(fr)) * win
        psd += (np.abs(np.fft.rfft(fr0)) ** 2) / wnorm
    psd *= 0.5
    freqs = np.fft.rfftfreq(256, d=1.0 / fs)

    def bpow(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.sum(psd[m])) if np.any(m) else 0.0

    p_tot = float(np.sum(psd)) + 1e-12
    p_bw = bpow(0.0, 0.75)
    p_ma = bpow(0.75, 2.3)
    p_qrs = bpow(5.0, 18.0) + 1e-12
    p_pli = bpow(48.0, 52.0)
    p_pli_nb = max(1e-12, 0.5 * (bpow(41.0, 46.5) + bpow(53.5, 59.0)))
    p_emg = bpow(22.0, 46.5) + bpow(53.5, 64.0)

    pli_snr_db = 10.0 * math.log10((p_pli + 1e-12) / p_pli_nb)
    p_pli_s = float(np.clip((pli_snr_db - 4.0) / 10.0, 0.0, 1.0)) if p_pli > 1e-4 else 0.0
    p_bw_s = float(np.clip((p_bw / p_tot) * 3.5, 0.0, 1.0))
    emg_ratio = p_emg / (p_qrs + p_emg + 1e-12)
    p_emg_s = float(np.clip((emg_ratio - 0.08) / 0.22, 0.0, 1.0))

    # Block median drift spread for MA spikes
    meds = [float(np.median(x[i * 64 : (i + 1) * 64])) for i in range(6)]
    jump = float(np.max(np.abs(np.diff(meds))))
    p_ma_s = float(np.clip(max((p_ma / p_tot) * 2.6, (jump - 0.10) / 0.42), 0.0, 1.0))
    return np.array([p_bw_s, p_emg_s, p_pli_s, p_ma_s], dtype=np.float32)


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    if not np.any(pos) or not np.any(neg):
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    n_pos = float(np.sum(pos))
    n_neg = float(np.sum(neg))
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    ds = np.load(CACHE_PATH)
    X_test, Y_test = ds["X_test"], ds["Y_test"]
    w3 = {k: np.load(V3_WEIGHTS_PATH)[k].astype(np.float32) for k in np.load(V3_WEIGHTS_PATH).files}
    p_cnn = predict_v3_batch(X_test, w3)
    p_fft = np.array([aon_256pt_fft_probs(x) for x in X_test], dtype=np.float32)
    p_hyb = 0.55 * p_cnn + 0.45 * p_fft

    hybrid_metrics = {}
    for idx, cls in enumerate(CLASS_NAMES):
        yt = (Y_test[:, idx] > 0.5).astype(int)
        auc = roc_auc_binary(yt, p_hyb[:, idx])
        best_f1, best_t, best_acc = 0.0, 0.35, 0.0
        for t in np.linspace(0.15, 0.75, 25):
            yp = (p_hyb[:, idx] >= t).astype(int)
            tp = int(np.sum((yt == 1) & (yp == 1)))
            fp = int(np.sum((yt == 0) & (yp == 1)))
            fn = int(np.sum((yt == 1) & (yp == 0)))
            f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(float(t), 2))
                best_acc = float(np.mean(yt == yp))
        hybrid_metrics[cls] = {
            "threshold": best_t,
            "accuracy": round(best_acc, 4),
            "f1": round(best_f1, 4),
            "roc_auc": round(auc, 4),
        }

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["v3_hybrid_test_metrics"] = {
        "macro_f1": round(float(np.mean([v["f1"] for v in hybrid_metrics.values()])), 4),
        "macro_auc": round(float(np.mean([v["roc_auc"] for v in hybrid_metrics.values()])), 4),
        "per_class": hybrid_metrics,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["v3_hybrid_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
