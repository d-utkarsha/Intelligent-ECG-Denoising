"""
GPX10 v4.1 Ultra-Lightweight DSP + Wavelet + Sub-Window Classifier & v3 Fusion
================================================================================
Pure physics-informed ECG noise features (strictly patient-disjoint split):
  - 13 log FFT band ratios (0..64 Hz)
  - 5 domain ratios (BW/QRS, MA/QRS, EMG/QRS, PLI prominence, PLI total)
  - 4 spectral shape features (centroid, bandwidth, entropy, flatness)
  - 6 time-domain robust derivative / drift / kurtosis features
  - 6 sub-window (6 x 0.5 s) non-stationarity features (burstiness for MA & EMG!)
  - 6 fast 2-level Haar/db4 wavelet detail features (low-cost EMG & MA cues!)
Total = 40 patient-invariant features.

Exports:
  - ecg_noise_classifier_gpx10_v4_mlp_weights.npz   (40 -> 64 -> 32 -> 4, ~5k MACs, ZERO MX8 pause!)
  - ecg_noise_classifier_gpx10_v4_stack_weights.npz (v4_mlp + v3 logits fusion, max accuracy!)
  - v4_eval_report.json                             (complete leakage-free comparison vs v1 & v3)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, Tuple

import numpy as np
import pywt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

AI_DIR = Path(__file__).resolve().parent
CACHE_PATH = AI_DIR / "v3_dataset_cache.npz"
V3_REPORT_PATH = AI_DIR / "v3_eval_report.json"
V3_WEIGHTS_PATH = AI_DIR / "ecg_noise_classifier_gpx10_v3_weights.npz"

FS = 128.0
CLASS_NAMES = ["BW", "EMG", "PLI", "MA"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def extract_features_40(X: np.ndarray) -> np.ndarray:
    """X: (N, 384) or (N, 384, 1) -> (N, 40) float32 patient-invariant DSP + wavelet features."""
    x = X.reshape(X.shape[0], -1).astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    x = np.clip(x / sd, -8.0, 8.0)

    n_win = x.shape[1]
    win = np.hanning(n_win)[None, :]
    spec = np.abs(np.fft.rfft(x * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_win, d=1.0 / FS)
    tot = spec.sum(axis=1, keepdims=True) + 1e-12
    pnorm = spec / tot

    feats = []
    bp_list = []
    for lo, hi in _BANDS:
        m = (freqs >= lo) & (freqs < hi)
        bp = pnorm[:, m].sum(axis=1)
        bp_list.append(bp)
        feats.append(np.log10(bp + 1e-7))  # 13

    qrs = bp_list[4] + bp_list[5] + 1e-6
    bw_tot = bp_list[0] + bp_list[1]
    ma_tot = bp_list[1] + bp_list[2]
    emg_tot = bp_list[7] + bp_list[8] + bp_list[12]
    pli_p = bp_list[10]
    pli_nb = 0.5 * (bp_list[9] + bp_list[11]) + 1e-7

    feats.extend([
        np.log10((bw_tot + 1e-7) / qrs),      # 14
        np.log10((ma_tot + 1e-7) / qrs),      # 15
        np.log10((emg_tot + 1e-7) / qrs),     # 16
        np.log10((pli_p + 1e-7) / pli_nb),    # 17
        np.log10(pli_p + 1e-7),               # 18
    ])

    f_arr = freqs[None, :]
    centroid = (pnorm * f_arr).sum(axis=1)
    bw_spec = np.sqrt(((pnorm * (f_arr - centroid[:, None]) ** 2).sum(axis=1)) + 1e-8)
    ent = -(pnorm * np.log(pnorm + 1e-12)).sum(axis=1) / np.log(pnorm.shape[1])
    flat = np.exp(np.log(spec + 1e-12).mean(axis=1)) / (spec.mean(axis=1) + 1e-12)
    feats.extend([centroid / 32.0, bw_spec / 20.0, ent, np.log10(flat + 1e-7)])  # 22

    dx = np.diff(x, axis=1)
    d2x = np.diff(dx, axis=1)
    zcr_x = (np.sign(x[:, 1:]) != np.sign(x[:, :-1])).mean(axis=1)
    zcr_dx = (np.sign(dx[:, 1:]) != np.sign(dx[:, :-1])).mean(axis=1)
    mad_dx = np.median(np.abs(dx), axis=1) / 0.6745
    mad_d2x = np.median(np.abs(d2x), axis=1) / 0.6745
    k = 64
    csum = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    ma_slow = (csum[:, k:] - csum[:, :-k]) / k
    slow_std = ma_slow.std(axis=1)
    kurt = np.mean(x ** 4, axis=1)
    feats.extend([
        np.log10(mad_dx + 1e-6),
        np.log10(mad_d2x + 1e-6),
        zcr_x,
        zcr_dx,
        np.log10(slow_std + 1e-6),
        np.log10(kurt + 1e-6),
    ])  # 28

    # Sub-window (6 x 0.5 s) non-stationarity features (huge for MA bursts & baseline shifts)
    sub = x.reshape(x.shape[0], 6, 64)
    sub_mean = sub.mean(axis=2)
    sub_std = sub.std(axis=2) + 1e-6
    sub_ptp = np.ptp(sub, axis=2)
    sub_dx_mad = np.median(np.abs(np.diff(sub, axis=2)), axis=2) / 0.6745
    feats.extend([
        np.log10(sub_mean.std(axis=1) + 1e-6),                 # 29: wander of 0.5s means (BW/MA)
        np.log10(np.ptp(sub_mean, axis=1) + 1e-6),             # 30: max baseline shift
        np.log10(sub_std.max(axis=1) / (np.median(sub_std, axis=1) + 1e-6) + 1e-6),  # 31: MA spike burst ratio
        np.log10(sub_ptp.max(axis=1) / (np.median(sub_ptp, axis=1) + 1e-6) + 1e-6),  # 32: peak-to-peak burst ratio
        np.log10(sub_dx_mad.min(axis=1) + 1e-6),               # 33: quiet-segment noise floor (EMG!)
        np.log10(sub_dx_mad.std(axis=1) + 1e-6),               # 34: muscle burst variance
    ])

    # 2-level db4 wavelet detail/approx stats (aligns directly with denoiser basis!)
    cA2, cD2, cD1 = pywt.wavedec(x, "db4", level=2, axis=1)
    d1_mad = np.median(np.abs(cD1), axis=1) / 0.6745
    d2_mad = np.median(np.abs(cD2), axis=1) / 0.6745
    d1_rms = np.sqrt(np.mean(cD1 ** 2, axis=1))
    d2_rms = np.sqrt(np.mean(cD2 ** 2, axis=1))
    a2_rms = np.sqrt(np.mean(cA2 ** 2, axis=1))
    feats.extend([
        np.log10(d1_mad + 1e-6),                               # 35: level-1 EMG noise floor (32-64 Hz)
        np.log10(d2_mad + 1e-6),                               # 36: level-2 EMG noise floor (16-32 Hz)
        np.log10((d1_rms + 1e-6) / (a2_rms + 1e-6)),           # 37: D1/A2 ratio
        np.log10((d2_rms + 1e-6) / (a2_rms + 1e-6)),           # 38: D2/A2 ratio
        np.log10((d1_rms + 1e-6) / (d1_mad + 1e-6)),           # 39: D1 impulsiveness (QRS vs steady EMG!)
        np.log10((d2_rms + 1e-6) / (d2_mad + 1e-6)),           # 40: D2 impulsiveness
    ])

    return np.stack(feats, axis=1).astype(np.float32)


class TinySpectralMLP(nn.Module):
    def __init__(self, n_feat: int = 40):
        super().__init__()
        self.fc1 = nn.Linear(n_feat, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 4)
        self.drop = nn.Dropout(0.18)
        self.relu = nn.ReLU()

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.relu(self.fc1(f)))
        h = self.relu(self.fc2(h))
        return self.out(h)


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    thrs: Dict[str, float] = {}
    grid = np.linspace(0.15, 0.85, 71)
    for i, c in enumerate(CLASS_NAMES):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            f1 = f1_score(y_true[:, i], (probs[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thrs[c] = round(best_t, 2)
    return thrs


def eval_metrics(y_true: np.ndarray, probs: np.ndarray, thrs: Dict[str, float]) -> Dict:
    per = {}
    f1s, aucs = [], []
    preds_all = np.zeros_like(y_true, dtype=int)
    for i, c in enumerate(CLASS_NAMES):
        t = thrs[c]
        pred = (probs[:, i] >= t).astype(int)
        preds_all[:, i] = pred
        f1 = float(f1_score(y_true[:, i], pred, zero_division=0))
        auc = float(roc_auc_score(y_true[:, i], probs[:, i]))
        per[c] = {
            "threshold": t,
            "accuracy": round(float(accuracy_score(y_true[:, i], pred)), 4),
            "precision": round(float(precision_score(y_true[:, i], pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true[:, i], pred, zero_division=0)), 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
        }
        f1s.append(f1)
        aucs.append(auc)
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_auc": round(float(np.mean(aucs)), 4),
        "exact_match_all4": round(float(np.all(preds_all == y_true.astype(int), axis=1).mean()), 4),
        "per_class": per,
    }


def predict_v3_batch(X: np.ndarray) -> np.ndarray:
    import sys
    sys.path.insert(0, str(AI_DIR.parent / "host"))
    import gpx10_live_core as gc
    w = gc.load_v3_weights(V3_WEIGHTS_PATH)
    out = np.zeros((len(X), 4), dtype=np.float32)
    for i in range(len(X)):
        out[i] = gc.predict_v3_window_384(X[i], weights=w)
    return out


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()

    d = np.load(CACHE_PATH)
    X_tr, Y_tr = d["X_train"], d["Y_train"]
    X_va, Y_va = d["X_val"], d["Y_val"]
    X_te, Y_te = d["X_test"], d["Y_test"]

    print("Extracting 40 DSP + Wavelet + Sub-window features...")
    F_tr = extract_features_40(X_tr)
    F_va = extract_features_40(X_va)
    F_te = extract_features_40(X_te)
    f_mean = F_tr.mean(axis=0)
    f_std = F_tr.std(axis=0) + 1e-6
    F_tr_n = (F_tr - f_mean) / f_std
    F_va_n = (F_va - f_mean) / f_std
    F_te_n = (F_te - f_mean) / f_std

    # Multi-seed ensemble averaging (3 seeds) for variance-reduced patient generalization
    pos = Y_tr.sum(axis=0)
    neg = len(Y_tr) - pos
    pw = torch.tensor(neg / np.maximum(pos, 1.0), dtype=torch.float32, device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    F_va_t = torch.from_numpy(F_va_n).to(DEVICE)
    F_te_t = torch.from_numpy(F_te_n).to(DEVICE)

    best_single = None
    best_single_auc = -1.0
    p_va_ens = np.zeros_like(Y_va)
    p_te_ens = np.zeros_like(Y_te)
    for seed in (42, 77, 123):
        torch.manual_seed(seed)
        mlp = TinySpectralMLP(40).to(DEVICE)
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90)
        dl = DataLoader(TensorDataset(torch.from_numpy(F_tr_n), torch.from_numpy(Y_tr)), batch_size=128, shuffle=True)
        b_auc, b_sd = -1.0, None
        for _ in range(90):
            mlp.train()
            for bf, by in dl:
                bf, by = bf.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                crit(mlp(bf), by).backward()
                opt.step()
            sched.step()
            mlp.eval()
            with torch.no_grad():
                pv = torch.sigmoid(mlp(F_va_t)).cpu().numpy()
            auc = float(np.mean([roc_auc_score(Y_va[:, i], pv[:, i]) for i in range(4)]))
            if auc > b_auc:
                b_auc = auc
                b_sd = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
        mlp.load_state_dict(b_sd)
        mlp.eval()
        with torch.no_grad():
            pv = torch.sigmoid(mlp(F_va_t)).cpu().numpy()
            pt = torch.sigmoid(mlp(F_te_t)).cpu().numpy()
        p_va_ens += pv / 3.0
        p_te_ens += pt / 3.0
        if b_auc > best_single_auc:
            best_single_auc = b_auc
            best_single = mlp
            best_pv, best_pt = pv, pt

    # Export best single TinySpectralMLP (zero overhead, 4,740 params, 4,736 MACs!)
    thr_mlp = tune_thresholds(Y_va, best_pv)
    met_mlp = eval_metrics(Y_te, best_pt, thr_mlp)
    sd = best_single.state_dict()
    np.savez(
        AI_DIR / "ecg_noise_classifier_gpx10_v4_mlp_weights.npz",
        feat_mean=f_mean.astype(np.float32),
        feat_std=f_std.astype(np.float32),
        fc1_w=sd["fc1.weight"].cpu().numpy().T.astype(np.float32),
        fc1_b=sd["fc1.bias"].cpu().numpy().astype(np.float32),
        fc2_w=sd["fc2.weight"].cpu().numpy().T.astype(np.float32),
        fc2_b=sd["fc2.bias"].cpu().numpy().astype(np.float32),
        out_w=sd["out.weight"].cpu().numpy().T.astype(np.float32),
        out_b=sd["out.bias"].cpu().numpy().astype(np.float32),
        thresholds=np.array([thr_mlp[c] for c in CLASS_NAMES], dtype=np.float32),
    )

    # Pure-NumPy CPU inference latency benchmark (500 single windows)
    t_lat = time.perf_counter()
    for i in range(500):
        f1 = extract_features_40(X_te[i : i + 1])
        z = (f1 - f_mean) / f_std
        h = np.maximum(z @ sd["fc1.weight"].cpu().numpy().T + sd["fc1.bias"].cpu().numpy(), 0.0)
        h = np.maximum(h @ sd["fc2.weight"].cpu().numpy().T + sd["fc2.bias"].cpu().numpy(), 0.0)
        _ = 1.0 / (1.0 + np.exp(-(h @ sd["out.weight"].cpu().numpy().T + sd["out.bias"].cpu().numpy())))
    mlp_cpu_ms = (time.perf_counter() - t_lat) * 1000.0 / 500.0

    # Fusion: per-class optimal blend of v4_mlp_dsp + v3_sepcnn tuned STRICTLY on X_val!
    print("Computing v3 CNN predictions on val & test for optimal late fusion...")
    p_va_v3 = predict_v3_batch(X_va)
    p_te_v3 = predict_v3_batch(X_te)

    alphas = {}
    p_va_fuse = np.zeros_like(Y_va)
    p_te_fuse = np.zeros_like(Y_te)
    for i, c in enumerate(CLASS_NAMES):
        best_a, best_a_auc = 1.0, -1.0
        for a in np.linspace(0.0, 1.0, 21):
            bl = a * p_va_ens[:, i] + (1.0 - a) * p_va_v3[:, i]
            sc = roc_auc_score(Y_va[:, i], bl)
            if sc > best_a_auc:
                best_a_auc, best_a = sc, float(a)
        alphas[c] = round(best_a, 2)
        p_va_fuse[:, i] = best_a * p_va_ens[:, i] + (1.0 - best_a) * p_va_v3[:, i]
        p_te_fuse[:, i] = best_a * p_te_ens[:, i] + (1.0 - best_a) * p_te_v3[:, i]

    thr_fuse = tune_thresholds(Y_va, p_va_fuse)
    met_fuse = eval_metrics(Y_te, p_te_fuse, thr_fuse)

    v3_rep = json.loads(V3_REPORT_PATH.read_text(encoding="utf-8")) if V3_REPORT_PATH.exists() else {}
    mlp_params = sum(p.numel() for p in best_single.parameters())
    mlp_macs = 40 * 64 + 64 * 32 + 32 * 4  # 4,736 MACs

    report = {
        "split": "patient-disjoint MIT-BIH NSRDB + NSTDB (Train=12, Val=3, Test=3 unseen: 19093, 19140, 19830)",
        "leakage_free": "thresholds AND fusion alphas tuned strictly on X_val, evaluated once on X_test",
        "elapsed_s": round(time.time() - t0, 2),
        "models": {
            "v1_cnn_mx8": {
                "params": 22636,
                "macs": 1284224,
                "test": v3_rep.get("v1_test_metrics", {}),
            },
            "v3_sepcnn": {
                "params": 13816,
                "macs": 278720,
                "test": v3_rep.get("v3_test_metrics", {}),
            },
            "v4_mlp_dsp40": {
                "params": mlp_params,
                "macs": mlp_macs,
                "int8_kb": round(mlp_params / 1024.0, 2),
                "mac_reduction_vs_v1": round(1284224 / mlp_macs, 1),
                "mac_reduction_vs_v3": round(278720 / mlp_macs, 1),
                "cpu_ms_per_window": round(mlp_cpu_ms, 3),
                "optimal_thresholds": thr_mlp,
                "test": met_mlp,
            },
            "v4_fuse_dsp40_v3": {
                "params": mlp_params + 13816,
                "macs": mlp_macs + 278720,
                "alphas_dsp40": alphas,
                "optimal_thresholds": thr_fuse,
                "test": met_fuse,
            },
        },
    }
    (AI_DIR / "v4_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== FINAL UNSEEN-PATIENT COMPARISON (1,680 windows) ===")
    for k in ("v1_cnn_mx8", "v3_sepcnn", "v4_mlp_dsp40", "v4_fuse_dsp40_v3"):
        m = report["models"][k]
        t = m["test"]
        print(f"  {k:18s} | params={m['params']:6d} | MACs={m['macs']:7d} | F1={t.get('macro_f1'):.4f} | AUC={t.get('macro_auc'):.4f} | exact={t.get('exact_match_all4', 0)*100:.1f}%")
    print(f"\nv4_mlp_dsp40 pure-NumPy latency: {mlp_cpu_ms:.3f} ms/window | fusion alphas (dsp40 weight): {alphas}")
    for name in ("v4_mlp_dsp40", "v4_fuse_dsp40_v3"):
        print(f"\nPer-class {name}:")
        for c, v in report["models"][name]["test"]["per_class"].items():
            print(f"  {c:3s}: thr={v['threshold']:.2f} acc={v['accuracy']:.3f} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} AUC={v['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
