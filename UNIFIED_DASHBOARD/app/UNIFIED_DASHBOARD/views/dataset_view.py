"""Dataset Lab: multi-patient AI-gated ECG denoising benchmark (MIT-BIH NSRDB + NSTDB + uploads).

Supports:
  - Prebuilt (16265): instant load from filters/shared_data/16265_ECG1_<NOISE>_<SNR>dB.npz
  - NSRDB + NSTDB (18 patients): real patient records tagged Train / Val / Test (unseen) with real NSTDB noise
    (BW/EMG/MA) + 50 Hz PLI at exact SNR (or clean reference when no noise is selected)
  - Upload file: .npz, .csv, or WFDB (.dat + .hea) resampled to 128 Hz
  - AI model switch: v1 CNN (running on GPX10 MX8 core) vs v3 SeparableConv1D (patient-disjoint, 4.61x fewer MACs)
  - Cascades: GPX10 (ecg_chain_coeffs.h + streaming db6 wavelet), FPGA (PL Q2.14 biquads + ARM wavelet), Fixed always-on
  - Guarded expanders: Multi-patient unseen-test batch benchmark (CSV export) and saved U-Net/classic baseline table
"""

from __future__ import annotations

import io
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal as sg
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DASHBOARD_DIR.parent
SIGNALS_DIR = PROJECT_ROOT / "filters" / "shared_data"
FPGA_LIVE_DIR = PROJECT_ROOT / "FPGA_LIVE"
GPX10_HOST_DIR = PROJECT_ROOT / "GPX10_LIVE" / "host"
CHAIN_COEFFS_H = PROJECT_ROOT / "GPX10_LIVE" / "firmware_mx8" / "inc" / "ecg_chain_coeffs.h"

# Auto-locate full R&D workspace root (when running inside <WS>/UNIFIED_DASHBOARD/app/UNIFIED_DASHBOARD)
_CANDIDATES = [PROJECT_ROOT]
if len(PROJECT_ROOT.parents) >= 2:
    _CANDIDATES.append(PROJECT_ROOT.parents[1])
WS_ROOT = next((c for c in _CANDIDATES if (c / "dataset" / "NSRDB").exists()), PROJECT_ROOT)
NSRDB_DIR = WS_ROOT / "dataset" / "NSRDB"
NSTDB_DIR = WS_ROOT / "dataset" / "NSTDB"
V3_WEIGHTS_PATH = WS_ROOT / "GPX10_LIVE" / "ai" / "ecg_noise_classifier_gpx10_v3_weights.npz"
V4_MLP_WEIGHTS_PATH = WS_ROOT / "GPX10_LIVE" / "ai" / "ecg_noise_classifier_gpx10_v4_mlp_weights.npz"
PAPER_AI_CSV = WS_ROOT / "benchmarks" / "paper_ai_comparison.csv"
UNET_EVAL_CSV = WS_ROOT / "benchmarks" / "baseline_unet_classic_eval.csv"

for p in (str(DASHBOARD_DIR), str(FPGA_LIVE_DIR), str(GPX10_HOST_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fpga_live_core as fc  # type: ignore  # noqa: E402
from dash_utils import demo_common as dc  # type: ignore  # noqa: E402
from dash_utils import optimized_cascade as oc  # type: ignore  # noqa: E402
from dash_utils import v4_classifier as v4c  # type: ignore  # noqa: E402
from dash_utils import wavelet_emg_db6 as wdb6  # type: ignore  # noqa: E402

try:
    import wfdb  # type: ignore
    WFDB_OK = True
except ImportError:
    wfdb = None
    WFDB_OK = False

try:
    import gpx10_live_core as gc  # type: ignore
    V3_AVAILABLE = V3_WEIGHTS_PATH.exists() and hasattr(gc, "predict_v3_window_384")
except Exception:
    gc = None
    V3_AVAILABLE = False

V4_AVAILABLE = V4_MLP_WEIGHTS_PATH.exists()
V4_FUSE_AVAILABLE = V4_AVAILABLE and V3_AVAILABLE

FS = 128.0
CLASSES = ["BW", "EMG", "PLI", "MA"]
FILE_NOISE = {"BW": "BW", "EMG": "EMG", "PLI": "PLI", "MA": "MOTION"}
THR_DEFAULTS = {
    "v4_mlp (271× lighter)": {"BW": 0.31, "EMG": 0.38, "PLI": 0.59, "MA": 0.26},
    "v4_fuse (max acc)": {"BW": 0.35, "EMG": 0.31, "PLI": 0.39, "MA": 0.29},
    "v3 (patient-disjoint)": {"BW": 0.30, "EMG": 0.20, "PLI": 0.65, "MA": 0.40},
    "v1 (MX8 on-board)": {"BW": 0.43, "EMG": 0.66, "PLI": 0.15, "MA": 0.17},
}
WINDOW_OPTIONS = [2.0, 3.0, 5.0, 10.0, 15.0]
HOP = 128  # 1 s AI decision hop (3 s = 384-sample window)
PLAT_COLOR = {
    "Optimized v4 (db4)": "#0284C7",
    "GPX10 (db6)": "#059669",
    "FPGA (PL Q2.14)": "#DB2777",
    "Fixed (always on)": "#6B7280",
}

TRAIN_RECORDS = ["16265", "16272", "16273", "16420", "16483", "16539", "16773", "16786", "16795", "17052", "17453", "18177"]
VAL_RECORDS = ["18184", "19088", "19090"]
TEST_RECORDS = ["19093", "19140", "19830"]
SPLIT_MAP = {
    **{r: "Train" for r in TRAIN_RECORDS},
    **{r: "Val" for r in VAL_RECORDS},
    **{r: "Test (unseen)" for r in TEST_RECORDS},
}


# ------------------------------------------------------------------------------------------------
# Cached data loaders & helpers
# ------------------------------------------------------------------------------------------------


@st.cache_data(max_entries=16, show_spinner=False)
def _list_nsrdb_records() -> List[str]:
    if not NSRDB_DIR.exists():
        return []
    recs = sorted(p.stem for p in NSRDB_DIR.glob("*.hea") if p.stem.isdigit())
    # Put unseen Test records first so reviewers/users see them right away
    return sorted(recs, key=lambda r: ({"Test (unseen)": 0, "Val": 1, "Train": 2}.get(SPLIT_MAP.get(r, "Train"), 3), r))


@st.cache_data(max_entries=24, show_spinner=False)
def _load_prebuilt(noise: str, snr: int) -> Dict[str, np.ndarray]:
    d = np.load(SIGNALS_DIR / f"16265_ECG1_{FILE_NOISE[noise]}_{snr}dB.npz", allow_pickle=True)
    return {"clean": d["clean_ecg"].astype(np.float64), "noisy": d["noisy_ecg"].astype(np.float64)}


def _mix_prebuilt(noises: List[str], snr: int) -> Dict[str, np.ndarray]:
    base = _load_prebuilt(noises[0] if noises else "BW", snr)
    clean = base["clean"]
    x = clean.copy()
    for k in noises:
        d = _load_prebuilt(k, snr)
        x = x + (d["noisy"] - d["clean"])
    return {"clean": clean, "noisy": x}


@st.cache_data(max_entries=24, show_spinner=False)
def _load_nsrdb_clean(record_id: str, duration_s: int = 30, seg_idx: int = 0) -> np.ndarray:
    rec_path = NSRDB_DIR / record_id
    sig, fields = wfdb.rdsamp(str(rec_path), channels=[0], sampto=min(520000, max(128000, (seg_idx + 2) * duration_s * 128)))
    ecg = sig.flatten().astype(np.float64)
    fs_orig = float(fields["fs"])
    if abs(fs_orig - FS) > 1e-3:
        ecg = sg.resample(ecg, max(1, int(round(len(ecg) * FS / fs_orig))))
    # Light 0.5 Hz zero-phase baseline removal for reference clean ground truth
    sos_clean = sg.butter(2, 0.5 / (FS / 2.0), btype="high", output="sos")
    ecg = sg.sosfiltfilt(sos_clean, ecg)
    n_seg = int(duration_s * FS)
    start = seg_idx * n_seg
    if start + n_seg > len(ecg):
        start = max(0, len(ecg) - n_seg)
    seg = ecg[start : start + n_seg].copy()
    return seg - np.mean(seg)


@st.cache_data(max_entries=2, show_spinner=False)
def _load_nstdb_noises() -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for label, rec in [("BW", "bw"), ("EMG", "em"), ("MA", "ma")]:
        p = NSTDB_DIR / rec
        if not p.with_suffix(".hea").exists():
            continue
        sig, fields = wfdb.rdsamp(str(p), channels=[0])
        x = sig.flatten().astype(np.float64)
        fs_orig = float(fields["fs"])
        if abs(fs_orig - FS) > 1e-3:
            x = sg.resample(x, max(1, int(round(len(x) * FS / fs_orig))))
        x = (x - np.mean(x)) / (np.std(x) + 1e-8)
        out[label] = x
    return out


def _synthesize_nsrdb_mix(record_id: str, noises: List[str], snr_db: int, duration_s: int, seg_idx: int) -> Dict[str, np.ndarray]:
    clean = _load_nsrdb_clean(record_id, duration_s=duration_s, seg_idx=seg_idx)
    if not noises:
        return {"clean": clean, "noisy": clean.copy()}
    bank = _load_nstdb_noises()
    n = len(clean)
    sig_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-9
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    t = np.arange(n, dtype=np.float64) / FS
    noisy = clean.copy()
    for k in noises:
        rng = np.random.default_rng(abs(hash((record_id, seg_idx, k))) % (2 ** 32))
        if k == "PLI":
            nz = np.sin(2.0 * np.pi * 50.0 * t + float(rng.uniform(0.0, 2.0 * np.pi)))
        elif k in bank and len(bank[k]) >= n:
            s0 = int(rng.integers(0, len(bank[k]) - n + 1))
            nz = bank[k][s0 : s0 + n].copy()
        else:
            continue
        nz_rms = float(np.sqrt(np.mean(nz ** 2))) + 1e-9
        noisy = noisy + nz * (target_noise_rms / nz_rms)
    return {"clean": clean, "noisy": noisy}


def _resample_to_128(x: np.ndarray, fs_in: float) -> np.ndarray:
    if abs(fs_in - FS) <= 1.0 or len(x) < 8:
        return x.astype(np.float64)
    return sg.resample(x.astype(np.float64), max(1, int(round(len(x) * FS / fs_in))))


def _load_uploaded(uploaded: List[Any], fs_override: float) -> Optional[Tuple[Dict[str, np.ndarray], str]]:
    dat_f = next((f for f in uploaded if f.name.lower().endswith(".dat")), None)
    hea_f = next((f for f in uploaded if f.name.lower().endswith(".hea")), None)
    if dat_f is not None and hea_f is not None:
        if not WFDB_OK:
            st.error("WFDB package is not installed; upload .npz or .csv instead.")
            return None
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / dat_f.name).write_bytes(dat_f.getvalue())
            (Path(td) / hea_f.name).write_bytes(hea_f.getvalue())
            sig, fields = wfdb.rdsamp(str(Path(td) / Path(dat_f.name).stem), channels=[0])
            x = _resample_to_128(sig.flatten(), float(fields["fs"]))
            return {"clean": None, "noisy": x - np.mean(x)}, f"{dat_f.name} ({fields['fs']:.0f} Hz → 128 Hz)"
    if dat_f is not None:
        st.warning("Upload both the .dat and .hea files for a WFDB record.", icon=":material/warning:")
        return None
    f = uploaded[0]
    raw = f.getvalue()
    if f.name.lower().endswith(".npz"):
        d = np.load(io.BytesIO(raw), allow_pickle=True)
        fs_in = float(d["fs"]) if "fs" in d.files else fs_override
        if "noisy_ecg" in d.files:
            noisy = _resample_to_128(d["noisy_ecg"].flatten(), fs_in)
            clean = _resample_to_128(d["clean_ecg"].flatten(), fs_in) if "clean_ecg" in d.files else None
        else:
            key = "ecg" if "ecg" in d.files else d.files[0]
            noisy = _resample_to_128(d[key].flatten(), fs_in)
            clean = None
        return {"clean": clean, "noisy": noisy}, f"{f.name} ({len(noisy)} pts @ 128 Hz)"
    if f.name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            st.error("CSV contains no numeric columns.")
            return None
        n_col = next((c for c in num_cols if "noisy" in c.lower()), num_cols[-1])
        c_col = next((c for c in num_cols if "clean" in c.lower()), None)
        noisy = _resample_to_128(df[n_col].to_numpy(dtype=np.float64), fs_override)
        clean = _resample_to_128(df[c_col].to_numpy(dtype=np.float64), fs_override) if c_col and c_col != n_col else None
        return {"clean": clean, "noisy": noisy}, f"{f.name} (col: {n_col}, {len(noisy)} pts @ 128 Hz)"
    return None


@st.cache_data(max_entries=2, show_spinner=False)
def _gpx_coeffs(coeffs_path_str: str) -> Dict[str, np.ndarray]:
    coeffs: Dict[str, np.ndarray] = {}
    txt = Path(coeffs_path_str).read_text(encoding="utf-8")
    for name, body in re.findall(r"static const float (ECG_\w+)\[\d+\]\[5\] = \{(.*?)\};", txt, re.S):
        rows = re.findall(r"\{([^{}]*)\}", body)
        b = np.array([[float(v.strip().rstrip("f")) for v in r.split(",")] for r in rows])
        coeffs[name] = np.column_stack([b[:, 0:3], np.ones(len(b)), b[:, 3:5]])
    return coeffs


@st.cache_data(max_entries=32, show_spinner=False)
def _ai_track(x: np.ndarray, model_key: str) -> Dict[str, np.ndarray]:
    ends = list(range(384, len(x) + 1, HOP))
    if not ends:
        return {"ends": np.array([], dtype=np.int64), "probs": np.zeros((0, 4))}
    probs = np.zeros((len(ends), 4), dtype=np.float64)
    if model_key.startswith("v4_mlp") and V4_AVAILABLE:
        w4 = v4c.load_v4_mlp_weights(V4_MLP_WEIGHTS_PATH)
        for i, e in enumerate(ends):
            probs[i] = v4c.predict_v4_mlp(x[e - 384 : e], w4)
    elif model_key.startswith("v4_fuse") and V4_FUSE_AVAILABLE:
        w4 = v4c.load_v4_mlp_weights(V4_MLP_WEIGHTS_PATH)
        w3 = gc.load_v3_weights(V3_WEIGHTS_PATH)
        for i, e in enumerate(ends):
            seg = x[e - 384 : e]
            z = ((seg - np.mean(seg)) / (np.std(seg) + 1e-6)).astype(np.float32)
            probs[i] = v4c.predict_v4_fuse(seg, w4, lambda _s, _z=z: gc.predict_v3_window_384(_z, weights=w3))
    elif model_key.startswith("v3") and V3_AVAILABLE:
        w3 = gc.load_v3_weights(V3_WEIGHTS_PATH)
        for i, e in enumerate(ends):
            w = x[e - 384 : e]
            z = ((w - np.mean(w)) / (np.std(w) + 1e-6)).astype(np.float32)
            probs[i] = gc.predict_v3_window_384(z, weights=w3)
    else:
        for i, e in enumerate(ends):
            w = x[e - 384 : e]
            z = ((w - np.mean(w)) / (np.std(w) + 1e-6)).astype(np.float32)
            probs[i] = fc.predict_window_384(z)
    return {"ends": np.array(ends, dtype=np.int64), "probs": probs}


def _masks(track: Dict[str, np.ndarray], thr: Dict[str, float], n: int) -> np.ndarray:
    m = np.zeros((n, 4), dtype=bool)
    ends, probs = track["ends"], track["probs"]
    if len(ends) == 0:
        return m
    tv = np.array([thr[k] for k in CLASSES])
    for i, e in enumerate(ends):
        s0 = 0 if i == 0 else int(e)
        s1 = int(ends[i + 1]) if i + 1 < len(ends) else n
        m[s0:s1] = probs[i] >= tv
    return m


def _filter_1d(x: np.ndarray, sos: np.ndarray, zero_phase: bool = False) -> np.ndarray:
    return sg.sosfiltfilt(sos, x) if zero_phase else sg.sosfilt(sos, x)


def _dc_block(x: np.ndarray, zero_phase: bool = False) -> np.ndarray:
    a = 1.0 - 2.0 * np.pi * 0.05 / FS
    x0 = x - x[0]
    return sg.filtfilt([1.0, -1.0], [1.0, -a], x0) if zero_phase else sg.lfilter([1.0, -1.0], [1.0, -a], x0)


def _gpx10(x: np.ndarray, m: np.ndarray, emg: str = "db6", zero_phase: bool = False) -> np.ndarray:
    c = _gpx_coeffs(str(CHAIN_COEFFS_H))
    d = _dc_block(x, zero_phase=zero_phase)
    s1 = np.where(m[:, 3], _filter_1d(d, c["ECG_HP_ALT"], zero_phase), np.where(m[:, 0], _filter_1d(d, c["ECG_HP_BASE"], zero_phase), d))
    s2 = np.where(m[:, 2], _filter_1d(s1, c["ECG_NOTCH_BASE"], zero_phase), s1)
    if emg == "lp":
        return np.where(m[:, 1], _filter_1d(s2, c["ECG_LP_ALT"], zero_phase), s2)
    return np.where(m[:, 1], wdb6.denoise(s2)[1], s2)


def _q14_sos(sections: Any) -> np.ndarray:
    return np.array([[b0, b1, b2, 16384, a1, a2] for b0, b1, b2, a1, a2 in sections], dtype=np.float64) / 16384.0


def _fpga(x: np.ndarray, m: np.ndarray, zero_phase: bool = False) -> np.ndarray:
    x0 = x - x[0]
    s1 = np.where(m[:, 0], _filter_1d(x0, _q14_sos(fc.HPF_BW_SECTIONS), zero_phase), x0)
    s2 = np.where(m[:, 2], _filter_1d(s1, _q14_sos(fc.NOTCH_PLI_SECTIONS), zero_phase), s1)
    s3 = np.where(m[:, 3], _filter_1d(s2, _q14_sos(fc.HPF_MA_SECTIONS), zero_phase), s2)
    return np.where(m[:, 1], fc.apply_emg_wavelet_arm(s3, fs=FS), s3)


def _spectral_snr_gain(clean: np.ndarray, noisy: np.ndarray, out: np.ndarray) -> float:
    """Phase-invariant magnitude-spectrum SNR gain (dB) — fair for causal IIR HPFs."""
    n = min(len(clean), len(noisy), len(out))
    win = np.hanning(n)
    mc = np.abs(np.fft.rfft((clean[:n] - np.mean(clean[:n])) * win))
    mn = np.abs(np.fft.rfft((noisy[:n] - np.mean(noisy[:n])) * win))
    mo = np.abs(np.fft.rfft((out[:n] - np.mean(out[:n])) * win))
    sig_e = max(float(np.sum(mc ** 2)), 1e-12)
    err_in = max(float(np.sum((mn - mc) ** 2)), 1e-12)
    err_out = max(float(np.sum((mo - mc) ** 2)), 1e-12)
    return 10.0 * np.log10(sig_e / err_out) - 10.0 * np.log10(sig_e / err_in)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(val) else val


def _metrics(clean: np.ndarray, noisy: np.ndarray, out: np.ndarray, skip: int = 256) -> Tuple[Dict[str, float], int]:
    """Delay-compensated denoising metrics against clean reference; returns (metrics_dict, best_lag_samples)."""
    skip = min(skip, max(0, len(clean) // 4))
    n_ = len(clean)
    best = max(range(0, 9), key=lambda L: _safe_corr(clean[skip : n_ - L], out[skip + L :]))
    c = clean[skip : n_ - best] - np.mean(clean[skip : n_ - best])
    y = out[skip + best :] - np.mean(out[skip + best :])
    nz = noisy[skip : n_ - best] - np.mean(noisy[skip : n_ - best])
    denom_in = max(float(np.sum((nz - c) ** 2)), 1e-12)
    denom_out = max(float(np.sum((y - c) ** 2)), 1e-12)
    sig_pow = max(float(np.sum(c ** 2)), 1e-12)
    snr_in = 10.0 * np.log10(sig_pow / denom_in)
    snr_out = 10.0 * np.log10(sig_pow / denom_out)
    return {
        "SNR in dB": snr_in,
        "SNR out dB": snr_out,
        "SNR gain dB": snr_out - snr_in,
        "Spec SNR gain dB": _spectral_snr_gain(c, nz, y),
        "Correlation": _safe_corr(c, y),
        "PRD %": 100.0 * float(np.sqrt(denom_out / sig_pow)),
        "RMSE mV": float(np.sqrt(np.mean((y - c) ** 2))),
        "Delay ms": best * 1000.0 / FS,
    }, best


@st.cache_data(max_entries=2, show_spinner=False)
def _load_unet_baseline_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(max_entries=16, show_spinner=False)
def _run_unseen_batch(
    noises: Tuple[str, ...], snr_db: int, duration_s: int, model_keys: Tuple[str, ...], zero_phase: bool = False
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for rec in TEST_RECORDS:
        if not (NSRDB_DIR / f"{rec}.hea").exists():
            continue
        sig = _synthesize_nsrdb_mix(rec, list(noises), snr_db, duration_s=duration_s, seg_idx=0)
        clean, x = sig["clean"], sig["noisy"]
        n = len(x)
        for mk in model_keys:
            track = _ai_track(x, mk)
            thr = THR_DEFAULTS[mk]
            m = _masks(track, thr, n)
            det = [k for i, k in enumerate(CLASSES) if m[:, i].any()]
            for cname, y in (
                ("Optimized v4 (db4)", oc.run_optimized_cascade(x, m, zero_phase=zero_phase)[0]),
                ("GPX10 (db6)", _gpx10(x, m, zero_phase=zero_phase)),
                ("FPGA (PL Q2.14)", _fpga(x, m, zero_phase=zero_phase)),
                ("Fixed (always on)", _gpx10(x, np.ones_like(m), emg="lp", zero_phase=zero_phase)),
            ):
                met, _ = _metrics(clean, x, y)
                rows.append({
                    "Record": rec,
                    "Model": mk,
                    "Cascade": cname,
                    "Detected": ", ".join(det) or "clean",
                    "SNR in (dB)": round(met["SNR in dB"], 2),
                    "SNR out (dB)": round(met["SNR out dB"], 2),
                    "SNR gain (dB)": round(met["SNR gain dB"], 2),
                    "Spec SNR gain (dB)": round(met["Spec SNR gain dB"], 2),
                    "Correlation": round(met["Correlation"], 3),
                    "PRD (%)": round(met["PRD %"], 2),
                    "RMSE (mV)": round(met["RMSE mV"], 3),
                    "Delay (ms)": round(met["Delay ms"], 1),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Page render
# ------------------------------------------------------------------------------------------------


def render_dataset_view() -> None:
    nsrdb_recs = _list_nsrdb_records()
    sources = ["Prebuilt (16265)"]
    if nsrdb_recs and WFDB_OK:
        sources.append("NSRDB + NSTDB (18 patients)")
    sources.append("Upload file")

    model_opts = []
    if V4_AVAILABLE:
        model_opts.append("v4_mlp (271× lighter)")
    if V4_FUSE_AVAILABLE:
        model_opts.append("v4_fuse (max acc)")
    if V3_AVAILABLE:
        model_opts.append("v3 (patient-disjoint)")
    model_opts.append("v1 (MX8 on-board)")

    with st.container(border=True):
        top1, top2 = st.columns([1.65, 1.35], vertical_alignment="bottom")
        with top1:
            src_mode = st.segmented_control(
                "Dataset source",
                options=sources,
                default=sources[0],
                key="ds_source_mode",
                width="stretch",
            ) or sources[0]
        with top2:
            model_key = st.segmented_control(
                "AI noise classifier",
                options=model_opts,
                default=model_opts[0],
                key="ds_model_key",
                width="stretch",
            ) or model_opts[0]

        sig: Optional[Dict[str, Any]] = None
        noises: List[str] = []
        snr = 12
        sig_label = ""
        dur_s = 30

        if src_mode == "Prebuilt (16265)":
            if not SIGNALS_DIR.exists():
                st.warning(f"Signal records not found: {SIGNALS_DIR}")
                return
            r = st.columns([1.7, 0.8, 0.9, 1.2], vertical_alignment="bottom")
            with r[0]:
                noises = list(
                    st.pills(
                        "Noise added (empty = clean)",
                        options=CLASSES,
                        default=["BW"],
                        selection_mode="multi",
                        format_func=lambda k: dc.NOISE_SHORT[k],
                        key="ds_pb_noises",
                    ) or []
                )
            with r[1]:
                snr = int(st.selectbox("SNR / noise", [6, 12, 18, 24], index=1, format_func=lambda v: f"{v} dB", key="ds_pb_snr"))
            with r[2]:
                win_s = float(st.select_slider("Window (s)", WINDOW_OPTIONS, value=5.0, key="ds_win_s"))
            sig = _mix_prebuilt(noises, snr)
            dur = len(sig["noisy"]) / FS
            with r[3]:
                t0 = float(st.slider("Window start (s)", 0.0, max(0.0, dur - win_s), min(3.0, max(0.0, dur - win_s)), 0.5, key="ds_t0"))
            sig_label = f"MIT-BIH NSR 16265 (prebuilt) · {len(sig['noisy']) / FS:.1f} s"

        elif src_mode == "NSRDB + NSTDB (18 patients)":
            r1 = st.columns([1.35, 0.7, 0.7, 1.45, 0.75], vertical_alignment="bottom")
            with r1[0]:
                rec_id = st.selectbox(
                    "Patient record",
                    options=nsrdb_recs,
                    format_func=lambda rid: f"{rid} — {SPLIT_MAP.get(rid, 'Train')}",
                    key="ds_nsrdb_rec",
                )
            with r1[1]:
                dur_s = int(st.selectbox("Length", [15, 30, 60], index=1, format_func=lambda v: f"{v} s", key="ds_nsrdb_dur"))
            with r1[2]:
                seg_idx = int(st.number_input("Segment", min_value=0, max_value=20, value=0, step=1, key="ds_nsrdb_seg"))
            with r1[3]:
                noises = list(
                    st.pills(
                        "Noise added (empty = clean)",
                        options=CLASSES,
                        default=["BW"],
                        selection_mode="multi",
                        format_func=lambda k: dc.NOISE_SHORT[k],
                        key="ds_nsrdb_noises",
                    ) or []
                )
            with r1[4]:
                snr = int(st.selectbox("SNR", [6, 12, 18, 24], index=1, format_func=lambda v: f"{v} dB", key="ds_nsrdb_snr"))
            sig = _synthesize_nsrdb_mix(rec_id, noises, snr, duration_s=dur_s, seg_idx=seg_idx)
            dur = len(sig["noisy"]) / FS
            r2 = st.columns([1.0, 2.0], vertical_alignment="bottom")
            with r2[0]:
                win_s = float(st.select_slider("View window (s)", WINDOW_OPTIONS, value=5.0, key="ds_win_s"))
            with r2[1]:
                t0 = float(st.slider("Window start (s)", 0.0, max(0.0, dur - win_s), min(3.0, max(0.0, dur - win_s)), 0.5, key="ds_t0"))
            sig_label = f"NSRDB {rec_id} [{SPLIT_MAP.get(rec_id, 'Train')}] · seg {seg_idx} · {dur:.1f} s"

        else:
            u1, u2 = st.columns([2.4, 0.8], vertical_alignment="bottom")
            with u1:
                uploaded = st.file_uploader(
                    "Upload ECG (.npz, .csv, or WFDB .dat + .hea pair)",
                    type=["npz", "csv", "dat", "hea"],
                    accept_multiple_files=True,
                    key="ds_uploader",
                )
            with u2:
                fs_in = float(st.number_input("Sampling rate (Hz)", min_value=32.0, max_value=2000.0, value=128.0, step=1.0, key="ds_up_fs"))
            if not uploaded:
                st.info("Upload an ECG file above to run the AI classifier and GPX10/FPGA cascades.")
                return
            res = _load_uploaded(uploaded, fs_in)
            if res is None:
                return
            sig, sig_label = res
            dur = len(sig["noisy"]) / FS
            u3, u4 = st.columns([1.0, 2.0], vertical_alignment="bottom")
            with u3:
                win_s = float(st.select_slider("View window (s)", WINDOW_OPTIONS, value=min(5.0, max(2.0, dur)), key="ds_win_s"))
            with u4:
                t0 = float(st.slider("Window start (s)", 0.0, max(0.0, dur - win_s), 0.0, 0.5, key="ds_t0"))

        # Threshold + filter phase row
        defaults = THR_DEFAULTS[model_key]
        a = st.columns([1.25, 1.15, 0.7, 0.7, 0.7, 0.7], vertical_alignment="bottom")
        with a[0]:
            fixed_thr = st.toggle(
                "Calibrated thresholds",
                value=True,
                key="ds_thr_def",
                help="Off: adjust the four AI detection thresholds manually.",
            )
        with a[1]:
            zero_phase = st.toggle(
                "Zero-phase (offline)",
                value=False,
                key="ds_zero_phase",
                help="Off = causal real-time board filters (matches hardware, shows phase shift on HPFs). On = offline filtfilt.",
            )
        thr: Dict[str, float] = {}
        for i, k in enumerate(CLASSES):
            with a[2 + i]:
                thr[k] = (
                    defaults[k]
                    if fixed_thr
                    else float(st.slider(dc.NOISE_SHORT[k], 0.05, 0.95, defaults[k], 0.01, key=f"ds_thr_{model_key[:2]}_{k}"))
                )
        cap_parts = [sig_label, "Zero-phase (offline)" if zero_phase else "Causal (real-time)"]
        if fixed_thr:
            cap_parts.append("Thresholds: " + " · ".join(f"{dc.NOISE_SHORT[k]} {defaults[k]:.2f}" for k in CLASSES))
        st.caption("  |  ".join(cap_parts))

    assert sig is not None
    x: np.ndarray = sig["noisy"]
    clean: Optional[np.ndarray] = sig.get("clean")
    n = len(x)

    if n < 384:
        st.warning(f"Signal is only {n} samples ({n / FS:.1f} s). Need at least 384 samples (3.0 s) for the CNN window.")
        return

    track = _ai_track(x, model_key)
    m = _masks(track, thr, n)
    y_opt, opt_stats = oc.run_optimized_cascade(x, m, zero_phase=zero_phase)
    outs = {
        "Optimized v4 (db4)": y_opt,
        "GPX10 (db6)": _gpx10(x, m, zero_phase=zero_phase),
        "FPGA (PL Q2.14)": _fpga(x, m, zero_phase=zero_phase),
        "Fixed (always on)": _gpx10(x, np.ones_like(m), emg="lp", zero_phase=zero_phase),
    }
    cascade_meta = {
        "Optimized v4 (db4)": (opt_stats["avg_macs_per_sample"], opt_stats["bypass_pct"], opt_stats["est_delay_ms"]),
        "GPX10 (db6)": (round(1.0 + 5.0 * float(m[:, [0, 3]].any(1).mean()) + 5.0 * float(m[:, 2].mean()) + 36.0 * float(m[:, 1].mean()), 2), opt_stats["bypass_pct"], 0.0 if zero_phase else (312.5 if m[:, 1].any() else 12.0)),
        "FPGA (PL Q2.14)": (round(10.0 * float(m[:, 0].mean()) + 5.0 * float(m[:, 2].mean()) + 10.0 * float(m[:, 3].mean()) + 36.0 * float(m[:, 1].mean()), 2), opt_stats["bypass_pct"], 0.0 if zero_phase else 23.0),
        "Fixed (always on)": (33.0, 0.0, 0.0 if zero_phase else 35.0),
    }
    det_any = [k for i, k in enumerate(CLASSES) if m[:, i].any()]

    # Compute metrics once per cascade and reuse lags for plot alignment
    metrics_map: Dict[str, Dict[str, float]] = {}
    lags_map: Dict[str, int] = {name: 0 for name in outs}
    if clean is not None:
        for name, y in outs.items():
            met, lag = _metrics(clean, x, y)
            metrics_map[name] = met
            lags_map[name] = lag

    # ---- AI result + metrics -------------------------------------------------------------------
    k_left, k_right = st.columns([1.0, 2.2])
    with k_left:
        with st.container(border=True):
            if src_mode != "Upload file":
                truth = ", ".join(dc.NOISE_SHORT[v] for v in noises) or "clean"
                hit = sorted(det_any) == sorted(noises)
                badge = ":green-badge[match]" if hit else ":orange-badge[differs]"
                st.markdown(f"**AI detected:** {', '.join(dc.NOISE_SHORT[v] for v in det_any) or 'clean'}  \n"
                            f"**Actually added:** {truth}  {badge}")
            else:
                st.markdown(f"**AI detected:** {', '.join(dc.NOISE_SHORT[v] for v in det_any) or 'clean'}")
            mean_probs = track["probs"].mean(axis=0)
            st.plotly_chart(
                dc.plot_prob_bars(dict(zip(CLASSES, mean_probs)), thr, height=180),
                width="stretch",
                key="ds_bars",
                config={"displayModeBar": False},
                alt="Mean AI noise detection probabilities compared against active thresholds",
            )
            st.caption(f"{model_key} · {len(track['ends'])} decisions (3 s windows, 1 s hop).")

    with k_right:
        with st.container(border=True):
            if clean is not None:
                rows = [
                    {
                        "Cascade": name,
                        **{kk: round(v, 3 if kk == "Correlation" else 1 if kk == "Delay ms" else 2) for kk, v in met.items()},
                        "MACs/smp": cascade_meta[name][0],
                        "Bypass %": cascade_meta[name][1],
                        "Est lat ms": cascade_meta[name][2],
                    }
                    for name, met in metrics_map.items()
                ]
                st.markdown("**Denoising quality against clean ECG** *(causal, delay-compensated)*")
                st.dataframe(
                    rows,
                    hide_index=True,
                    width="stretch",
                    alt="Denoising quality metrics comparing GPX10, FPGA, and fixed filter cascades",
                )
                st.caption("`Spec SNR gain` is phase-invariant (fair for real-time causal IIR HPFs); toggle `Zero-phase` above to remove HPF phase shift for offline comparison.")
            else:
                st.markdown("**Uploaded signal — no clean reference provided**")
                rms_in = float(np.std(x))
                rms_opt = float(np.std(outs["Optimized v4 (db4)"]))
                rms_gpx = float(np.std(outs["GPX10 (db6)"]))
                rms_fpga = float(np.std(outs["FPGA (PL Q2.14)"]))
                st.dataframe(
                    [
                        {"Signal": "Input", "Samples": n, "Duration (s)": round(n / FS, 2), "Std (mV)": round(rms_in, 4)},
                        {"Signal": "Optimized v4 (db4)", "Samples": n, "Duration (s)": round(n / FS, 2), "Std (mV)": round(rms_opt, 4)},
                        {"Signal": "GPX10 (db6)", "Samples": n, "Duration (s)": round(n / FS, 2), "Std (mV)": round(rms_gpx, 4)},
                        {"Signal": "FPGA (PL Q2.14)", "Samples": n, "Duration (s)": round(n / FS, 2), "Std (mV)": round(rms_fpga, 4)},
                    ],
                    hide_index=True,
                    width="stretch",
                    alt="Summary statistics for uploaded ECG signal before and after denoising",
                )
                st.caption("To compute SNR/PRD/RMSE, upload an `.npz` with `clean_ecg` + `noisy_ecg` or a `.csv` with `clean` and `noisy` columns.")

    # ---- Waveforms -----------------------------------------------------------------------------
    s0, s1 = int(t0 * FS), int(min(n, (t0 + win_s) * FS))
    t = np.arange(s0, s1) / FS
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.5],
        vertical_spacing=0.08,
        subplot_titles=(
            "Noisy input vs clean reference" if clean is not None else "Raw uploaded ECG",
            "Filtered output vs clean reference" if clean is not None else "Filtered output",
        ),
    )
    fig.add_trace(go.Scatter(x=t, y=x[s0:s1], name="Noisy input", line=dict(color="#9CA3AF", width=1.2)), 1, 1)
    if clean is not None:
        for r_idx in (1, 2):
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=clean[s0:s1],
                    name="Clean reference",
                    showlegend=(r_idx == 1),
                    line=dict(color="#111827", width=1.4, dash="dot"),
                ),
                r_idx,
                1,
            )
    for name, y in outs.items():
        L = lags_map[name]
        seg = y[s0 + L : s1 + L] if s1 + L <= n else np.pad(y[s0 + L :], (0, s1 + L - n), mode="edge")
        yy = (seg - np.median(seg) + np.median(clean[s0:s1])) if clean is not None else seg
        fig.add_trace(
            go.Scatter(
                x=t,
                y=yy,
                name=name,
                line=dict(color=PLAT_COLOR[name], width=1.5),
                visible=True if ("Optimized v4" in name or "GPX10" in name) else "legendonly",
            ),
            2,
            1,
        )
    fig.update_layout(
        height=520,
        template="plotly_white",
        margin=dict(l=8, r=8, t=70, b=30),
        legend=dict(orientation="h", y=1.14, x=0, xanchor="left"),
        uirevision="ds_sig",
    )
    fig.update_annotations(x=0.0, xanchor="left", font_size=13)
    fig.update_yaxes(title_text="mV")
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    with st.container(border=True):
        st.plotly_chart(
            fig,
            width="stretch",
            key="ds_sig",
            alt="Top panel noisy ECG waveform and bottom panel denoised output waveform",
        )
        st.caption("Click a legend item to toggle FPGA or fixed-filter outputs. Filtered traces are lag-aligned to the clean reference.")

    # ---- AI decisions + spectrum ---------------------------------------------------------------
    b0, b1 = st.columns(2)
    with b0:
        with st.container(border=True):
            f2 = go.Figure()
            te = track["ends"] / FS
            for i, kk in enumerate(CLASSES):
                f2.add_trace(
                    go.Scatter(
                        x=te,
                        y=track["probs"][:, i],
                        name=dc.NOISE_SHORT[kk],
                        mode="lines",
                        line=dict(color=dc.NOISE_COLOR[kk], width=2, shape="hv"),
                    )
                )
                f2.add_hline(y=thr[kk], line=dict(color=dc.NOISE_COLOR[kk], width=1, dash="dot"))
            f2.update_layout(
                height=300,
                template="plotly_white",
                margin=dict(l=8, r=8, t=36, b=30),
                title=dict(text="AI decisions over the record (dotted = threshold)", font_size=13),
                yaxis=dict(range=[0, 1.05], title="p"),
                xaxis_title="time (s)",
                legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
            )
            st.plotly_chart(
                f2,
                width="stretch",
                key="ds_ai",
                config={"displayModeBar": False},
                alt="AI noise probability trace over time with detection thresholds",
            )

    with b1:
        with st.container(border=True):
            f3 = go.Figure()
            skip = min(256, max(0, n // 4))
            series = [("Noisy input", x, "#9CA3AF")]
            if clean is not None:
                series.append(("Clean reference", clean, "#111827"))
            series.extend([
                ("Optimized v4 (db4)", outs["Optimized v4 (db4)"], PLAT_COLOR["Optimized v4 (db4)"]),
                ("GPX10 (db6)", outs["GPX10 (db6)"], PLAT_COLOR["GPX10 (db6)"]),
                ("FPGA (PL Q2.14)", outs["FPGA (PL Q2.14)"], PLAT_COLOR["FPGA (PL Q2.14)"]),
            ])
            for name, y, col in series:
                fr, pwr = sg.welch(y[skip:] - np.mean(y[skip:]), fs=FS, nperseg=min(256, len(y) - skip))
                f3.add_trace(go.Scatter(x=fr, y=10.0 * np.log10(pwr + 1e-12), name=name, line=dict(color=col, width=1.5)))
            f3.update_layout(
                height=300,
                template="plotly_white",
                margin=dict(l=8, r=8, t=36, b=30),
                title=dict(text="Power spectrum (Welch PSD)", font_size=13),
                xaxis_title="Hz",
                yaxis_title="dB",
                legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
            )
            st.plotly_chart(
                f3,
                width="stretch",
                key="ds_psd",
                config={"displayModeBar": False},
                alt="Welch power spectral density comparing noisy, clean, GPX10, and FPGA signals",
            )

    # ---- Research-paper expanders (guarded by .open so collapsed costs zero compute) -----------
    if nsrdb_recs and WFDB_OK:
        exp_batch = st.expander(
            "Batch benchmark on unseen test patients (19093, 19140, 19830) — v1 vs v3",
            icon=":material/science:",
            on_change="rerun",
            key="ds_exp_batch",
        )
        if exp_batch.open:
            with exp_batch:
                bc1, bc2, bc3 = st.columns([1.8, 0.8, 0.8], vertical_alignment="bottom")
                with bc1:
                    b_noises = list(
                        st.pills(
                            "Test noise(s)",
                            options=CLASSES,
                            default=noises or ["BW"],
                            selection_mode="multi",
                            format_func=lambda k: dc.NOISE_SHORT[k],
                            key="ds_batch_noises",
                        ) or []
                    )
                with bc2:
                    b_snr = int(st.selectbox("Test SNR", [6, 12, 18, 24], index=1, format_func=lambda v: f"{v} dB", key="ds_batch_snr"))
                with bc3:
                    b_dur = int(st.selectbox("Duration", [15, 30], index=1, format_func=lambda v: f"{v} s", key="ds_batch_dur"))
                df_batch = _run_unseen_batch(tuple(b_noises), b_snr, b_dur, tuple(model_opts), zero_phase=zero_phase)
                st.dataframe(
                    df_batch,
                    hide_index=True,
                    width="stretch",
                    alt="Unseen patient benchmark table comparing v1 and v3 models across GPX10, FPGA, and fixed filters",
                )
                st.download_button(
                    "Download CSV for paper",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name=f"unseen_benchmark_{'_'.join(b_noises) or 'clean'}_{b_snr}dB.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="ds_batch_dl",
                )

    if UNET_EVAL_CSV.exists():
        exp_base = st.expander(
            "Saved classic vs 1D U-Net baseline evaluation (comprehensive_evaluation.csv)",
            icon=":material/table_chart:",
            on_change="rerun",
            key="ds_exp_base",
        )
        if exp_base.open:
            with exp_base:
                df_u = _load_unet_baseline_csv(str(UNET_EVAL_CSV))
                st.dataframe(
                    df_u,
                    hide_index=True,
                    width="stretch",
                    alt="Saved evaluation CSV comparing classical filters and 1D U-Net across noise types and SNRs",
                )
                st.download_button(
                    "Download baseline CSV",
                    data=df_u.to_csv(index=False).encode("utf-8"),
                    file_name="comprehensive_evaluation.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="ds_base_dl",
                )
