"""
================================================================================
GPX10 LIVE CORE — Cranium (CRTPRO) Hardware Streamer + Bit-Accurate Engine
================================================================================
Provides:
  1. Pure-NumPy v3 SeparableConv1D CNN inference (zero TensorFlow runtime needed)
  2. GPX10 AON 256-pt FFT + IMU + Closed-Loop Residual Feedback arbiter
  3. Exact Q1.15 x Q2.14 DF2T biquads (HPF 0.5Hz, Notch Q35/Q18, HPF 1.0Hz)
     + QRS-gated DWT + IMU-NLMS (mirrors GPX10_LIVE/firmware/src/*.c)
  4. Native Windows Win32 COM port & pyserial telemetry receiver (COM7 / BLE)
================================================================================
"""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
from fractions import Fraction
import json
import math
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

LIVE_CORE_VERSION = 31

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore
    HAS_PYSERIAL = True
except ImportError:
    serial = None  # type: ignore
    HAS_PYSERIAL = False

GPX10_LIVE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GPX10_LIVE_DIR.parent
V3_WEIGHTS_PATH = GPX10_LIVE_DIR / "ai" / "ecg_noise_classifier_gpx10_v3_weights.npz"
V3_REPORT_PATH = GPX10_LIVE_DIR / "ai" / "v3_eval_report.json"

FS_HZ = 128.0
WINDOW_SAMPLES = 384
BLOCK_HOP = 32
CLASS_NAMES = ["BW", "EMG", "PLI", "MA"]

DEFAULT_THRESHOLDS_V3 = {
    "BW": 0.23,
    "EMG": 0.24,
    "PLI": 0.45,
    "MA": 0.25,
}

FILTER_BIT_BW = 1 << 0
FILTER_BIT_EMG = 1 << 1
FILTER_BIT_PLI = 1 << 2
FILTER_BIT_MA = 1 << 3
FILTER_BIT_PLI_WIDE = 1 << 4
FILTER_BIT_IMU_NLMS = 1 << 5

FEEDBACK_LABELS = {
    0: "Clean Bypass (ARM Sleep)",
    1: "Adaptive Cascade Active",
    2: "Closed-Loop Wide Notch (Q=18)",
    3: "IMU Motion + NLMS Engaged",
}


def _s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def _sat16(val: int) -> int:
    if val > 32767:
        return 32767
    if val < -32768:
        return -32768
    return val


def _mul_q14_round(coeff_q14: int, x_q15: int) -> int:
    p = int(coeff_q14) * int(x_q15)
    return ((p + 8192) >> 14) if p >= 0 else -((-p + 8192) >> 14)


# Exact Q2.14 SOS coefficients matching GPX10_LIVE/firmware/src/dsp_biquad_q15.c & FPGA_LIVE
COEFF_HPF_BW = [
    (_s16(0x3DFB), _s16(0x840A), _s16(0x3DFB), _s16(0x82E0), _s16(0x3D2A)),
    (_s16(0x4000), _s16(0x8000), _s16(0x4000), _s16(0x813B), _s16(0x3ECF)),
]
COEFF_NOTCH_Q35 = [
    (_s16(0x3DD5), _s16(0x5F98), _s16(0x3DD5), _s16(0x5F98), _s16(0x3BAA)),
]
COEFF_NOTCH_Q18 = [
    (_s16(0x3BE9), _s16(0x5C9F), _s16(0x3BE9), _s16(0x5C9F), _s16(0x37D2)),
]
COEFF_HPF_MA = [
    (_s16(0x3C06), _s16(0x87F4), _s16(0x3C06), _s16(0x85B3), _s16(0x3A73)),
    (_s16(0x4000), _s16(0x8000), _s16(0x4000), _s16(0x8283), _s16(0x3DA4)),
]

_V3_CACHE: Optional[Dict[str, np.ndarray]] = None


def load_v3_weights(path: Path = V3_WEIGHTS_PATH) -> Dict[str, np.ndarray]:
    global _V3_CACHE
    if _V3_CACHE is None:
        if not path.exists():
            raise FileNotFoundError(f"v3 weights not found: {path}")
        d = np.load(path)
        _V3_CACHE = {k: d[k].astype(np.float32) for k in d.files}
    return _V3_CACHE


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
    pad_l = (K - 1) // 2
    pad_r = (K - 1) - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)))
    win = np.lib.stride_tricks.as_strided(
        xp, shape=(L, K, C_in), strides=(xp.strides[0], xp.strides[0], xp.strides[1])
    )
    dw = np.einsum("lkc,kc->lc", win, dw_k[:, :, 0])
    return np.maximum(dw @ pw_k[0] + b, 0.0)


def _maxpool1d(x: np.ndarray, pool: int) -> np.ndarray:
    L, C = x.shape
    L_out = L // pool
    return x[: L_out * pool].reshape(L_out, pool, C).max(axis=1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def predict_v3_window_384(seg_384: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """Run GPX10 v3 SeparableConv1D classifier on a 384-sample window."""
    if weights is None:
        weights = load_v3_weights()
    x = np.asarray(seg_384, dtype=np.float32).flatten()
    if len(x) < WINDOW_SAMPLES:
        buf = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        buf[: len(x)] = x
        x = buf
    elif len(x) > WINDOW_SAMPLES:
        x = x[-WINDOW_SAMPLES:]

    x = x - float(np.mean(x))
    denom = float(np.std(x)) + 1e-6
    h = np.clip(x / denom, -8.0, 8.0).reshape(WINDOW_SAMPLES, 1)

    h = _maxpool1d(_conv1d_relu(h, weights["conv1_kernel"], weights["conv1_bias"], stride=1), 2)
    h = _maxpool1d(_sepconv1d_same_relu(h, weights["sep2_dw"], weights["sep2_pw"], weights["sep2_bias"]), 2)
    h = _maxpool1d(_sepconv1d_same_relu(h, weights["sep3_dw"], weights["sep3_pw"], weights["sep3_bias"]), 2)
    h = _maxpool1d(_sepconv1d_same_relu(h, weights["sep4_dw"], weights["sep4_pw"], weights["sep4_bias"]), 4)
    d = np.maximum(h.reshape(-1) @ weights["dense1_kernel"] + weights["dense1_bias"], 0.0)
    z = d @ weights["output_kernel"] + weights["output_bias"]
    return _sigmoid(z)


def compute_aon_fft_probs(seg: np.ndarray, fs: float = FS_HZ) -> Dict[str, float]:
    """Emulate GPX10 AON 256-pt hardware FFT squared-magnitude band ratio check."""
    x = np.asarray(seg, dtype=np.float64).flatten()
    if len(x) < 64:
        return {c: 0.0 for c in CLASS_NAMES}
    n_fft = 256 if len(x) >= 256 else len(x)
    frames = [x[:n_fft], x[-n_fft:]] if len(x) >= 256 else [x]
    win = np.hanning(n_fft)
    wnorm = float(np.sum(win ** 2)) + 1e-12
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for fr in frames:
        fr0 = (fr - np.mean(fr)) * win
        psd += (np.abs(np.fft.rfft(fr0)) ** 2) / wnorm
    psd /= float(len(frames))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    def bpow(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.sum(psd[m])) if np.any(m) else 0.0

    p_tot = float(np.sum(psd)) + 1e-12
    p_bw = bpow(0.0, 0.75)
    p_ma = bpow(0.75, 2.3)
    p_qrs = bpow(5.0, 18.0) + 1e-12
    p_pli = bpow(48.0, 52.0)
    p_pli_nb = max(1e-12, 0.5 * (bpow(41.0, 46.5) + bpow(53.5, 59.0)))
    p_emg = bpow(24.0, 46.5) + bpow(53.5, 64.0)

    pli_snr_db = 10.0 * math.log10((p_pli + 1e-12) / p_pli_nb)
    p_pli_s = float(np.clip((pli_snr_db - 4.0) / 10.0, 0.0, 1.0)) if p_pli > 1e-4 else 0.0
    p_bw_s = float(np.clip((p_bw / p_tot) * 3.5, 0.0, 1.0))
    emg_ratio = p_emg / (p_qrs + p_emg + 1e-12)
    p_emg_s = float(np.clip((emg_ratio - 0.12) / 0.25, 0.0, 1.0))

    meds = [float(np.median(x[i * 64 : (i + 1) * 64])) for i in range(max(1, len(x) // 64))]
    jump = float(np.max(np.abs(np.diff(meds)))) if len(meds) >= 2 else 0.0
    p_ma_s = float(np.clip(max((p_ma / p_tot) * 2.6, (jump - 0.10) / 0.42), 0.0, 1.0))
    return {"BW": p_bw_s, "EMG": p_emg_s, "PLI": p_pli_s, "MA": p_ma_s}


def _apply_sos_q15(sections: List[Tuple[int, int, int, int, int]], x_q15: np.ndarray) -> np.ndarray:
    y = x_q15.astype(np.int64).copy()
    for b0, b1, b2, a1, a2 in sections:
        w1 = 0
        w2 = 0
        out = np.empty_like(y)
        for i in range(len(y)):
            xi = int(y[i])
            yi = _sat16(_mul_q14_round(b0, xi) + w1)
            w1 = _mul_q14_round(b1, xi) - _mul_q14_round(a1, yi) + w2
            w2 = _mul_q14_round(b2, xi) - _mul_q14_round(a2, yi)
            out[i] = yi
        y = out
    return y.astype(np.int16)


def _apply_sos_zerophase_q15(sections: List[Tuple[int, int, int, int, int]], x_q15: np.ndarray) -> np.ndarray:
    """Zero-phase (forward-backward) Q1.15 x Q2.14 DF2T filtering for zero QRS phase lag."""
    y = x_q15.astype(np.int16).copy()
    n = len(y)
    if n < 8:
        return _apply_sos_q15(sections, y)
    pad = min(n - 1, 18)
    left_pad = np.clip(2 * int(y[0]) - y[pad:0:-1].astype(np.int32), -32768, 32767).astype(np.int16)
    right_pad = np.clip(2 * int(y[-1]) - y[-2 : -pad - 2 : -1].astype(np.int32), -32768, 32767).astype(np.int16)
    y_pad = np.concatenate([left_pad, y, right_pad])
    y_fwd = _apply_sos_q15(sections, y_pad)
    y_rev = _apply_sos_q15(sections, y_fwd[::-1])[::-1]
    return y_rev[pad : pad + n].astype(np.int16)


def _emg_qrs_gated_dwt_q15(buf_q15: np.ndarray) -> np.ndarray:
    """2-level integer Haar soft-thresholding preserving +/-10-sample QRS complexes."""
    out = buf_q15.astype(np.int32).copy()
    n = len(out)
    if n < 16:
        return buf_q15.copy()
    diffs = np.abs(np.diff(out, prepend=out[0]))
    max_slope = int(np.max(diffs))
    qrs_slope_thr = (max_slope * 45) // 100
    soft_thr = max(24, (max_slope * 8) // 100)

    qrs_mask = np.zeros(n, dtype=bool)
    for idx in np.where(diffs >= qrs_slope_thr)[0]:
        qrs_mask[max(0, idx - 10) : min(n, idx + 11)] = True

    for lvl in range(2):
        step = 1 if lvl == 0 else 2
        lvl_thr = soft_thr if lvl == 0 else ((soft_thr * 3) >> 1)
        for i in range(0, n - step, step * 2):
            if qrs_mask[i] or qrs_mask[i + step]:
                continue
            a = int(out[i])
            b = int(out[i + step])
            approx = (a + b) >> 1
            detail = (a - b) >> 1
            if detail > lvl_thr:
                detail -= lvl_thr
            elif detail < -lvl_thr:
                detail += lvl_thr
            else:
                detail = 0
            out[i] = _sat16(approx + detail)
            out[i + step] = _sat16(approx - detail)
    return out.astype(np.int16)


def _resample_signal(sig: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Anti-aliased polyphase resample preserving 0..64 Hz ECG + 50 Hz PLI accurately."""
    x = np.asarray(sig, dtype=np.float64).flatten()
    if len(x) < 4 or abs(float(fs_in) - float(fs_out)) <= 1.0:
        return x.copy()
    frac = Fraction(float(fs_out) / max(float(fs_in), 1e-3)).limit_denominator(128)
    y = scipy_signal.resample_poly(x, frac.numerator, frac.denominator, padtype="line")
    target_n = max(4, int(round(len(x) * (float(fs_out) / float(fs_in)))))
    if len(y) > target_n:
        return y[:target_n]
    if len(y) < target_n:
        return np.pad(y, (0, target_n - len(y)), mode="edge")
    return y


def _condition_qrs_probe(ecg_mv: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase 0.7-30 Hz bandpass + 50 Hz notch for clean QRS beat localization."""
    x = np.asarray(ecg_mv, dtype=np.float64).flatten()
    x = x - np.median(x)
    if fs >= 24.0 and len(x) >= 32:
        try:
            if fs >= 110.0:
                b_n, a_n = scipy_signal.iirnotch(50.0, 20.0, fs=fs)
                x = scipy_signal.filtfilt(b_n, a_n, x)
            hi = min(30.0, 0.45 * fs)
            lo = 0.7
            if hi > lo * 2.0:
                sos = scipy_signal.butter(2, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="bandpass", output="sos")
                x = scipy_signal.sosfiltfilt(sos, x)
        except Exception:
            pass
    elif fs >= 16.0:
        win_bg = max(5, int(round(0.60 * fs)))
        if len(x) > win_bg * 2:
            x = x - np.convolve(x, np.ones(win_bg) / win_bg, mode="same")
    return x


def analyze_qrs_regularity(ecg_mv: np.ndarray, fs: float = FS_HZ) -> Tuple[float, int, float]:
    """Return (bpm, n_peaks, rr_cv) to distinguish genuine periodic QRS from random floating noise."""
    x = np.asarray(ecg_mv, dtype=np.float64).flatten()
    if len(x) < max(8, int(1.5 * fs)):
        return 0.0, 0, 1.0
    x = _condition_qrs_probe(x, fs)
    # Light 3-tap smoothing when fs >= 12 Hz suppresses 1-sample HF ripples before slope envelope
    if fs >= 12.0 and len(x) >= 6:
        xs = np.convolve(x, np.array([0.25, 0.50, 0.25]), mode="same")
    else:
        xs = x
    diff = np.abs(np.diff(xs, prepend=xs[0]))
    win = max(1, int(0.12 * fs))
    env = np.convolve(diff ** 2, np.ones(win) / win, mode="same")
    p98 = float(np.percentile(env, 98))
    p50 = float(np.median(env))
    env_max = float(np.max(env))
    thr = max(min(0.45 * p98, 0.35 * env_max), 3.0 * p50)
    if thr <= 1e-12:
        return 0.0, 0, 1.0
    refrac = max(2, int(0.32 * fs))
    peaks: List[int] = []
    last = -refrac
    for i in range(1, len(env) - 1):
        if env[i] > env[i - 1] and env[i] > env[i + 1] and env[i] > thr and (i - last) >= refrac:
            peaks.append(i)
            last = i
    if len(peaks) < 2:
        return 0.0, len(peaks), 1.0
    rr_all = np.diff(peaks) / fs
    rr = rr_all[(rr_all >= 0.3) & (rr_all <= 2.0)]
    if len(rr) == 0:
        return 0.0, len(peaks), 1.0
    bpm = float(round(60.0 / float(np.median(rr)), 1))
    # Include all beat-to-beat gaps (and missing >2s gaps) when scoring rhythm regularity
    rr_cv = float(np.std(rr_all) / (np.mean(rr_all) + 1e-9)) if len(rr_all) >= 2 else 0.0
    if len(rr) < len(rr_all):
        rr_cv = max(rr_cv, 0.55 * (1.0 - (len(rr) / len(rr_all))) + rr_cv * 0.5)
    return float(round(bpm, 1)), len(peaks), rr_cv


def estimate_heart_rate_bpm(ecg_mv: np.ndarray, fs: float = FS_HZ) -> float:
    bpm, _, _ = analyze_qrs_regularity(ecg_mv, fs=fs)
    return bpm


def run_gpx10_pipeline(
    ecg_signal: np.ndarray,
    thresholds: Optional[Dict[str, float]] = None,
    imu_rms_mg: float = 0.0,
    imu_waveform: Optional[np.ndarray] = None,
    fs: float = FS_HZ,
    zero_phase: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete GPX10PRO pipeline on any ECG segment:
      1. Hybrid AI (v3 SeparableConv1D on MX8 + AON 256-pt FFT + IMU RMS)
      2. Adaptive Q1.15 DF2T biquads / QRS-gated DWT / IMU-NLMS (0-cycle bypass if clean)
      3. Closed-loop post-filter residual check (widens Notch Q35->Q18 if residual 50 Hz persists)
      4. Power & latency breakdown calibrated to GPX10PRO AON/M4F timings
    """
    thr = DEFAULT_THRESHOLDS_V3.copy()
    if thresholds:
        thr.update(thresholds)

    raw_f = np.asarray(ecg_signal, dtype=np.float64).flatten()
    fs_in = float(fs) if fs else FS_HZ
    need_resample = abs(fs_in - FS_HZ) > 1.0 and len(raw_f) >= 8
    proc_128 = _resample_signal(raw_f, fs_in, FS_HZ) if need_resample else raw_f
    imu_128 = (
        _resample_signal(np.asarray(imu_waveform, dtype=np.float64).flatten(), fs_in, FS_HZ)
        if (imu_waveform is not None and need_resample and len(imu_waveform) == len(raw_f))
        else imu_waveform
    )
    t0_ai = time.perf_counter()

    # Flat quantization noise floor guard: never amplify < 8 uV LSB jitter into fake noise/BPM alerts
    ac_ptp = float(np.max(proc_128) - np.min(proc_128)) if len(proc_128) >= 2 else 0.0
    if ac_ptp < 0.008:
        zero_p = {c: 0.0 for c in CLASS_NAMES}
        return {
            "raw": raw_f,
            "filtered": proc_128.copy(),
            "probs": zero_p.copy(),
            "cnn_probs": zero_p.copy(),
            "fft_probs": zero_p.copy(),
            "post_fft_probs": zero_p.copy(),
            "detected": [],
            "filter_mask": 0,
            "filter_chain": [],
            "feedback_state_id": 0,
            "feedback_state_label": FEEDBACK_LABELS[0],
            "bpm": 0.0,
            "imu_rms_mg": float(imu_rms_mg),
            "host_ai_ms": 0.0,
            "host_dsp_ms": 0.0,
            "gpx10_mx8_ai_us_100mhz": 2.18,
            "gpx10_mx8_ai_us_10mhz": 21.8,
            "gpx10_m4f_dsp_us": 0.0,
            "gpx10_est_power_mw": 0.38,
            "bypassed": True,
        }

    # Window-based hybrid classification on true 128 Hz domain
    seg_ref = proc_128[-WINDOW_SAMPLES:] if len(proc_128) >= WINDOW_SAMPLES else proc_128
    cnn_vec = predict_v3_window_384(seg_ref)
    fft_probs = compute_aon_fft_probs(seg_ref, fs=FS_HZ)

    fused = {
        "BW": float(np.clip(max(0.80 * cnn_vec[0] + 0.20 * fft_probs["BW"], fft_probs["BW"]), 0.0, 1.0)),
        "EMG": float(np.clip(max(0.80 * cnn_vec[1] + 0.20 * fft_probs["EMG"], fft_probs["EMG"]), 0.0, 1.0)),
        "PLI": float(np.clip(max(0.65 * cnn_vec[2] + 0.35 * fft_probs["PLI"], fft_probs["PLI"]), 0.0, 1.0)),
        "MA": float(np.clip(0.80 * cnn_vec[3] + 0.20 * fft_probs["MA"], 0.0, 1.0)),
    }
    if imu_rms_mg > 35.0:
        imu_boost = float(np.clip((imu_rms_mg - 35.0) / 120.0, 0.0, 1.0))
        fused["MA"] = float(np.clip(fused["MA"] + 0.45 * imu_boost, 0.0, 1.0))

    detected = [c for c in CLASS_NAMES if fused[c] >= thr[c]]

    # Quantize 128 Hz signal to Q1.15 full-scale
    peak = float(np.max(np.abs(proc_128))) if len(proc_128) > 0 else 1.0
    scale = max(peak, 1e-6)
    x_q15 = np.clip(np.round((proc_128 / scale) * 16384.0), -32768, 32767).astype(np.int16)

    def _run_q15_chain(mask_bits: int) -> np.ndarray:
        if mask_bits == 0:
            return x_q15.copy()
        y_q = x_q15.copy()
        sos_fn = _apply_sos_zerophase_q15 if zero_phase else _apply_sos_q15
        if mask_bits & FILTER_BIT_BW:
            y_q = sos_fn(COEFF_HPF_BW, y_q)
        if mask_bits & FILTER_BIT_PLI_WIDE:
            y_q = sos_fn(COEFF_NOTCH_Q18, y_q)
        elif mask_bits & FILTER_BIT_PLI:
            y_q = sos_fn(COEFF_NOTCH_Q35, y_q)
        if mask_bits & FILTER_BIT_MA:
            y_q = sos_fn(COEFF_HPF_MA, y_q)
        if (mask_bits & FILTER_BIT_IMU_NLMS) and (imu_128 is not None) and len(imu_128) == len(y_q):
            # Lightweight normalized NLMS projection against correlated IMU movement
            ref = np.asarray(imu_128, dtype=np.float64)
            yf = y_q.astype(np.float64)
            w = 0.0
            for i in range(len(yf)):
                est = w * ref[i]
                err = yf[i] - est
                w += 0.12 * err * ref[i] / (ref[i] * ref[i] + 1024.0)
                yf[i] = err
            y_q = np.clip(np.round(yf), -32768, 32767).astype(np.int16)
        if mask_bits & FILTER_BIT_EMG:
            y_q = _emg_qrs_gated_dwt_q15(y_q)
        return y_q

    mask = 0
    if "BW" in detected:
        mask |= FILTER_BIT_BW
    if "EMG" in detected:
        mask |= FILTER_BIT_EMG
    if "PLI" in detected:
        mask |= FILTER_BIT_PLI
    if "MA" in detected:
        mask |= FILTER_BIT_MA
        if imu_rms_mg > 35.0:
            mask |= FILTER_BIT_IMU_NLMS

    t1_ai = time.perf_counter()
    t0_dsp = time.perf_counter()
    y_q15 = _run_q15_chain(mask)

    # Closed-loop post-filter residual check in true 128 Hz domain
    filt_128 = (y_q15.astype(np.float64) / 16384.0) * scale
    post_fft = compute_aon_fft_probs(filt_128[-WINDOW_SAMPLES:] if len(filt_128) >= WINDOW_SAMPLES else filt_128, fs=FS_HZ)
    fb_state_id = 0 if mask == 0 else (3 if (mask & FILTER_BIT_IMU_NLMS) else 1)

    if (mask & FILTER_BIT_PLI) and post_fft["PLI"] > 0.35:
        mask = (mask & ~FILTER_BIT_PLI) | FILTER_BIT_PLI_WIDE
        y_q15 = _run_q15_chain(mask)
        filt_128 = (y_q15.astype(np.float64) / 16384.0) * scale
        post_fft = compute_aon_fft_probs(filt_128[-WINDOW_SAMPLES:] if len(filt_128) >= WINDOW_SAMPLES else filt_128, fs=FS_HZ)
        fb_state_id = 2

    if need_resample:
        if mask == 0:
            filtered_mv = raw_f.copy()
        else:
            filtered_mv = _resample_signal(filt_128, FS_HZ, fs_in)
            if len(filtered_mv) > len(raw_f):
                filtered_mv = filtered_mv[: len(raw_f)]
            elif len(filtered_mv) < len(raw_f):
                filtered_mv = np.pad(filtered_mv, (0, len(raw_f) - len(filtered_mv)), mode="edge")
    else:
        filtered_mv = filt_128

    t1_dsp = time.perf_counter()

    filter_chain: List[str] = []
    if mask & FILTER_BIT_BW:
        filter_chain.append("HPF_BW (0.5Hz Q2.14)")
    if mask & FILTER_BIT_PLI_WIDE:
        filter_chain.append("Notch_PLI_Wide (50Hz Q18)")
    elif mask & FILTER_BIT_PLI:
        filter_chain.append("Notch_PLI (50Hz Q35)")
    if mask & FILTER_BIT_MA:
        filter_chain.append("HPF_MA (1.0Hz Q2.14)")
    if mask & FILTER_BIT_IMU_NLMS:
        filter_chain.append("IMU_NLMS (MC3419/LSM6DSO)")
    if mask & FILTER_BIT_EMG:
        filter_chain.append("EMG_QRS_DWT (Int Haar)")

    # Datasheet-grounded GPX10PRO active compute timings:
    # v3 (aliasing-free) = 278,720 MACs across 5 MX8 arrays (1,280 MAC/clk) ~= 218 cycles
    # -> 2.18 us @ 100 MHz (21.8 us @ 10 MHz)
    n_active_biquads = (2 if (mask & FILTER_BIT_BW) else 0) + (1 if (mask & (FILTER_BIT_PLI | FILTER_BIT_PLI_WIDE)) else 0) + (2 if (mask & FILTER_BIT_MA) else 0)
    pass_mult = 2.0 if zero_phase else 1.0
    m4f_filter_us = 0.0 if mask == 0 else (len(proc_128) * (n_active_biquads * 0.14 * pass_mult + (0.34 if (mask & FILTER_BIT_EMG) else 0.0)))
    # AON mode base power ~0.38 mW idle (vs 1,666 mW PYNQ-Z2); scales modestly with active M4F DSP
    est_power_mw = 0.38 if mask == 0 else (0.64 + 0.05 * n_active_biquads + (0.14 if (mask & FILTER_BIT_EMG) else 0.0))

    return {
        "raw": raw_f,
        "filtered": filtered_mv,
        "probs": fused,
        "cnn_probs": {c: float(cnn_vec[i]) for i, c in enumerate(CLASS_NAMES)},
        "fft_probs": fft_probs,
        "post_fft_probs": post_fft,
        "detected": detected,
        "filter_mask": mask,
        "filter_chain": filter_chain,
        "feedback_state_id": fb_state_id,
        "feedback_state_label": FEEDBACK_LABELS[fb_state_id],
        "bpm": estimate_heart_rate_bpm(filt_128, fs=FS_HZ),
        "imu_rms_mg": float(imu_rms_mg),
        "host_ai_ms": round((t1_ai - t0_ai) * 1000.0, 3),
        "host_dsp_ms": round((t1_dsp - t0_dsp) * 1000.0, 3),
        "gpx10_mx8_ai_us_100mhz": 2.18,
        "gpx10_mx8_ai_us_10mhz": 21.8,
        "gpx10_m4f_dsp_us": round(m4f_filter_us, 2),
        "gpx10_est_power_mw": round(est_power_mw, 3),
        "bypassed": (mask == 0),
    }


def list_serial_ports() -> List[str]:
    if HAS_PYSERIAL:
        return sorted(p.device for p in serial.tools.list_ports.comports())
    # Pure-Python Windows Registry lookup fallback (works cleanly without pyserial)
    try:
        import winreg
        ports: List[str] = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            i = 0
            while True:
                try:
                    _, val, _ = winreg.EnumValue(key, i)
                    ports.append(str(val))
                    i += 1
                except OSError:
                    break
        return sorted(ports)
    except Exception:
        return []


def describe_serial_ports() -> List[Dict[str, Any]]:
    """All COM ports with a description; 'board' = True for the GPX10's CP210x USB-UART (VID 0x10C4)."""
    out: List[Dict[str, Any]] = []
    if HAS_PYSERIAL:
        for p in serial.tools.list_ports.comports():
            out.append({"device": p.device, "desc": p.description or "", "board": (p.vid == 0x10C4)})
    else:
        out = [{"device": d, "desc": "", "board": False} for d in list_serial_ports()]
    return sorted(out, key=lambda d: (not d["board"], d["device"]))


def guess_board_port() -> Optional[str]:
    """The GPX10 board's COM port on this PC (CP210x USB-UART), or None."""
    for d in describe_serial_ports():
        if d["board"]:
            return d["device"]
    return None


REPLAY_PREFIX = "replay:"


class ReplaySerial:
    """Serial-port stand-in that plays back a raw byte capture of a board session in real time,
    looping. Pacing follows the packets' own sample counter (128 per second, MX8 pauses included),
    and the bytes go through exactly the same parser as a live port."""

    def __init__(self, path: str, baudrate: int = 9600, fs: float = FS_HZ) -> None:
        data = Path(path).read_bytes()
        chunks: List[Tuple[int, bytes, int, bytes]] = []   # (due sample, text before packet, rel seq, packet)
        i, start, last_seq, base = 0, 0, None, None
        while True:
            j = data.find(b"\xaa\x55\xb1", i)
            if j < 0 or j + 8 > len(data):
                break
            cnt = data[j + 3]
            end = j + 17 + cnt * 4
            if cnt == 0 or cnt > 32 or end > len(data):
                i = j + 1
                continue
            seq = int.from_bytes(data[j + 4:j + 8], "little")
            if base is None:
                base = seq
            if last_seq is not None and not (0 < seq - last_seq < 4096):   # firmware restarted inside capture
                base = seq - (last_seq - base) - cnt
            chunks.append((seq - base + cnt, data[start:j], seq - base, data[j:end]))
            last_seq, start, i = seq, end, end
        if not chunks:
            raise ValueError(f"no board packets in capture: {path}")
        self._chunks = chunks
        self._span = chunks[-1][0] + 16                      # samples per loop
        self._fs = fs
        self._k = 0
        self._loop = 0
        self._t0 = time.monotonic()

    def read(self, size: int = 256) -> bytes:
        now_smp = (time.monotonic() - self._t0) * self._fs
        out = bytearray()
        while len(out) < size:
            due, text, rel, pkt = self._chunks[self._k]
            off = self._loop * self._span
            if due + off > now_smp:
                break
            # sequence numbers keep counting up across loops (checksum = xor of bytes 2..n-2)
            b = bytearray(pkt)
            b[4:8] = int(rel + off).to_bytes(4, "little")
            c = 0
            for v in b[2:-1]:
                c ^= v
            b[-1] = c
            out += text + bytes(b)
            self._k += 1
            if self._k >= len(self._chunks):
                self._k = 0
                self._loop += 1
        if not out:
            time.sleep(0.03)
        return bytes(out)

    def close(self) -> None:
        pass


class Win32SerialPort:
    """Zero-dependency 64-bit safe Windows Win32 COM port reader for CP2102 (COM7) / BLE."""

    def __init__(self, port: str, baudrate: int = 9600, timeout_ms: int = 150) -> None:
        dev_name = port if port.startswith(r"\\.") else f"\\\\.\\{port}"
        k32 = ctypes.windll.kernel32
        self._k32 = k32
        self._invalid = wintypes.HANDLE(-1).value

        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.PurgeComm.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.PurgeComm.restype = wintypes.BOOL
        k32.ReadFile.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        k32.ReadFile.restype = wintypes.BOOL

        self.handle = k32.CreateFileW(dev_name, 0xC0000000, 0, None, 3, 0, None)
        if self.handle == self._invalid or not self.handle:
            err = k32.GetLastError()
            if err == 5:
                raise OSError(
                    f"Cannot open serial port {port} (Win32 Error 5: Access Denied). "
                    "Another app (Tera Term, PuTTY, Eclipse Terminal, or an earlier session) holds this port — close it and click Connect."
                )
            if err == 2:
                raise OSError(
                    f"Cannot open serial port {port} (Win32 Error 2: Not Found). Check Micro-USB J1 cable and COM port number."
                )
            raise OSError(f"Cannot open serial port {port} (Win32 Error {err}: {ctypes.FormatError(err).strip()})")

        class DCB(ctypes.Structure):
            _fields_ = [
                ("DCBlength", wintypes.DWORD),
                ("BaudRate", wintypes.DWORD),
                ("fBinary_flags", wintypes.DWORD),
                ("wReserved", wintypes.WORD),
                ("XonLim", wintypes.WORD),
                ("XoffLim", wintypes.WORD),
                ("ByteSize", wintypes.BYTE),
                ("Parity", wintypes.BYTE),
                ("StopBits", wintypes.BYTE),
                ("XonChar", ctypes.c_char),
                ("XoffChar", ctypes.c_char),
                ("ErrorChar", ctypes.c_char),
                ("EofChar", ctypes.c_char),
                ("EvtChar", ctypes.c_char),
                ("wReserved1", wintypes.WORD),
            ]

        class COMMTIMEOUTS(ctypes.Structure):
            _fields_ = [
                ("ReadIntervalTimeout", wintypes.DWORD),
                ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
                ("ReadTotalTimeoutConstant", wintypes.DWORD),
                ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
                ("WriteTotalTimeoutConstant", wintypes.DWORD),
            ]

        k32.GetCommState.argtypes = [wintypes.HANDLE, ctypes.POINTER(DCB)]
        k32.SetCommState.argtypes = [wintypes.HANDLE, ctypes.POINTER(DCB)]
        k32.SetCommTimeouts.argtypes = [wintypes.HANDLE, ctypes.POINTER(COMMTIMEOUTS)]

        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(self.handle, ctypes.byref(dcb))
        dcb.BaudRate = baudrate
        dcb.ByteSize = 8
        dcb.Parity = 0
        dcb.StopBits = 0
        # Enable fBinary (bit 0), DTR_CONTROL_ENABLE (bit 4), RTS_CONTROL_ENABLE (bit 12)
        dcb.fBinary_flags = (dcb.fBinary_flags & ~0x3030) | 0x1011
        k32.SetCommState(self.handle, ctypes.byref(dcb))

        timeouts = COMMTIMEOUTS(20, 0, timeout_ms, 0, 100)
        k32.SetCommTimeouts(self.handle, ctypes.byref(timeouts))
        k32.PurgeComm(self.handle, 0x000F)
        self._buf = b""

    def read(self, size: int = 256) -> bytes:
        n_req = max(1, int(size))
        chunk = ctypes.create_string_buffer(n_req)
        read_n = wintypes.DWORD(0)
        ok = self._k32.ReadFile(self.handle, chunk, n_req, ctypes.byref(read_n), None)
        if not ok or read_n.value == 0:
            data = self._buf
            self._buf = b""
            return data
        if self._buf:
            out = self._buf + chunk.raw[: read_n.value]
            self._buf = b""
            return out
        return chunk.raw[: read_n.value]

    def readline(self) -> bytes:
        chunk = ctypes.create_string_buffer(256)
        read_n = wintypes.DWORD(0)
        while b"\n" not in self._buf:
            ok = self._k32.ReadFile(self.handle, chunk, 256, ctypes.byref(read_n), None)
            if not ok or read_n.value == 0:
                line = self._buf
                self._buf = b""
                return line
            self._buf += chunk.raw[: read_n.value]
        idx = self._buf.index(b"\n") + 1
        line = self._buf[:idx]
        self._buf = self._buf[idx:]
        return line

    def write(self, data: bytes) -> int:
        n = wintypes.DWORD(0)
        self._k32.WriteFile(self.handle, data, len(data), ctypes.byref(n), None)
        return n.value

    def close(self) -> None:
        if self.handle and self.handle != self._invalid:
            self._k32.CloseHandle(self.handle)
            self.handle = self._invalid


def parse_ready_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FS=128,IMU=1 boot banner."""
    text = line.strip()
    if not text.startswith("CRTPRO_READY"):
        return None
    info: Dict[str, Any] = {"board": "Cranium CRTPRO", "fs": 128, "imu_ready": None}
    for part in text.split(",")[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            k, v = k.strip().upper(), v.strip()
            if k == "BOARD":
                info["board"] = v
            elif k == "FS":
                try:
                    info["fs"] = int(v)
                except ValueError:
                    pass
            elif k == "TXFS":
                try:
                    info["tx_fs"] = int(v)
                except ValueError:
                    pass
            elif k == "IMU":
                info["imu_ready"] = (v == "1")
            elif k == "DIAG":
                info["imu_diag"] = v
            elif k == "LO":
                info["lo_bits"] = v
            elif k == "CH6":
                info["ch6_range"] = v
            elif k == "FD":
                info["fd"] = int(v) if v.isdigit() else 0
            elif k == "FW":
                info["fw"] = v.upper()
            elif k == "CLK":
                info["clk_khz"] = int(v) if v.isdigit() else 0
    return info


def parse_telemetry_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Parse one telemetry line from GPX10 CRTPRO:
      ECG,<seq>,<raw_q15>,<filt_q15>,<mask_hex>,<fb_state>,<p_bw>,<p_emg>,<p_pli>,<p_ma>,<imu_mg>,<optic_raw>
    """
    text = line.strip()
    if not text.startswith("ECG,"):
        return None
    parts = text.split(",")
    if len(parts) < 12:
        return None
    try:
        seq = int(parts[1])
        raw_q15 = int(parts[2])
        filt_q15 = int(parts[3])
        raw_mask_byte = int(parts[4], 16) if parts[4].lower().startswith("0x") else int(parts[4])
        mask = raw_mask_byte & 0x3F
        lo_plus = bool(raw_mask_byte & 0x40)
        lo_minus = bool(raw_mask_byte & 0x80)
        fb_state = int(parts[5])
        return {
            "seq": seq,
            "raw_q15": raw_q15,
            "filt_q15": filt_q15,
            "raw_mv": (raw_q15 / 16384.0) * 1.5,
            "filt_mv": (filt_q15 / 16384.0) * 1.5,
            "mask": mask,
            "lo_plus": lo_plus,
            "lo_minus": lo_minus,
            "fb_state": fb_state,
            "fb_label": FEEDBACK_LABELS.get(fb_state, "Unknown"),
            "probs": {
                "BW": float(parts[6]),
                "EMG": float(parts[7]),
                "PLI": float(parts[8]),
                "MA": float(parts[9]),
            },
            "imu_rms_mg": float(parts[10]),
            "optic_raw": int(parts[11]),
        }
    except (ValueError, IndexError):
        return None


def parse_telemetry_batch_line(line: str) -> List[Dict[str, Any]]:
    """
    Parse packed multi-sample telemetry from GPX10 CRTPRO (30-60 Hz plot smoothness over 9600 baud):
      ECGB,<seq>,<mask_hex>,<fb_state>,<bw>,<emg>,<pli>,<ma>,<imu_mg>,<r0>:<f0>;<r1>:<f1>;...
    """
    text = line.strip()
    if not text.startswith("ECGB,"):
        return []
    parts = text.split(",", 9)
    if len(parts) < 10:
        return []
    try:
        base_seq = int(parts[1])
        raw_mask_byte = int(parts[2], 16) if parts[2].lower().startswith("0x") else int(parts[2])
        mask = raw_mask_byte & 0x3F
        lo_plus = bool(raw_mask_byte & 0x40)
        lo_minus = bool(raw_mask_byte & 0x80)
        fb_state = int(parts[3])
        probs = {
            "BW": float(parts[4]),
            "EMG": float(parts[5]),
            "PLI": float(parts[6]),
            "MA": float(parts[7]),
        }
        imu_mg = float(parts[8])
        out: List[Dict[str, Any]] = []
        for idx, pair in enumerate(parts[9].split(";")):
            if ":" not in pair:
                continue
            r_hex, f_hex = pair.split(":", 1)
            raw_q15 = int(r_hex, 16) - 32768
            filt_q15 = int(f_hex, 16) - 32768
            out.append({
                "seq": base_seq + idx * 2,
                "raw_q15": raw_q15,
                "filt_q15": filt_q15,
                "raw_mv": (raw_q15 / 16384.0) * 1.5,
                "filt_mv": (filt_q15 / 16384.0) * 1.5,
                "mask": mask,
                "lo_plus": lo_plus,
                "lo_minus": lo_minus,
                "fb_state": fb_state,
                "fb_label": FEEDBACK_LABELS.get(fb_state, "Unknown"),
                "probs": probs,
                "imu_rms_mg": imu_mg,
                "optic_raw": 0,
            })
        return out
    except (ValueError, IndexError):
        return []


def parse_telemetry_bin_packet(frame: bytes) -> List[Dict[str, Any]]:
    """
    Parse compact 81-byte GPX10 binary batch packet (128.0 Hz unbroken telemetry @ 9600 baud):
      [0..1]  0xAA 0x55
      [2]     0xB1 (packet type)
      [3]     count (e.g. 16)
      [4..7]  base_seq (uint32 LE)
      [8]     mask (uint8)
      [9]     fb_state (uint8)
      [10..13] bw, emg, pli, ma (uint8 0..255)
      [14..15] imu_dmg (int16 LE, 0.1 mg)
      [16..]  count * (raw_q15 int16 LE, filt_q15 int16 LE)
      [-1]    xor checksum of bytes [2:-1]
    """
    if len(frame) < 21 or frame[0] != 0xAA or frame[1] != 0x55 or frame[2] != 0xB1:
        return []
    cnt = int(frame[3])
    expected_len = 17 + cnt * 4
    if cnt <= 0 or cnt > 32 or len(frame) != expected_len:
        return []
    crc = 0
    for b in frame[2:-1]:
        crc ^= b
    if crc != frame[-1]:
        return []
    base_seq, raw_mask_byte, fb_state, bw_u8, emg_u8, pli_u8, ma_u8, imu_dmg = struct.unpack_from(
        "<IBBBBBBh", frame, 4
    )
    mask = int(raw_mask_byte) & 0x3F
    lo_plus = bool(raw_mask_byte & 0x40)
    lo_minus = bool(raw_mask_byte & 0x80)
    probs = {
        "BW": round(bw_u8 / 255.0, 3),
        "EMG": round(emg_u8 / 255.0, 3),
        "PLI": round(pli_u8 / 255.0, 3),
        "MA": round(ma_u8 / 255.0, 3),
    }
    imu_mg = round(imu_dmg / 10.0, 1)
    out: List[Dict[str, Any]] = []
    for i in range(cnt):
        raw_q15, filt_q15 = struct.unpack_from("<hh", frame, 16 + i * 4)
        out.append({
            "seq": base_seq + i,
            "raw_q15": raw_q15,
            "filt_q15": filt_q15,
            "raw_mv": (raw_q15 / 16384.0) * 1.5,
            "filt_mv": (filt_q15 / 16384.0) * 1.5,
            "mask": mask,
            "lo_plus": lo_plus,
            "lo_minus": lo_minus,
            "fb_state": fb_state,
            "fb_label": FEEDBACK_LABELS.get(fb_state, "Unknown"),
            "probs": probs,
            "imu_rms_mg": imu_mg,
            "optic_raw": 0,
        })
    return out


def resolve_live_fs(snap: Dict[str, Any]) -> float:
    """Resolve effective live telemetry sample rate (prefers crystal TXFS when stream is healthy)."""
    rx_rate = float(snap.get("rx_rate_hz") or 0.0)
    boot_info = snap.get("boot_info") or {}
    tx_fs = boot_info.get("tx_fs")
    if tx_fs is not None:
        try:
            tf = float(tx_fs)
            if tf >= 8.0 and (rx_rate == 0.0 or 0.65 * tf <= rx_rate <= 1.35 * tf):
                return tf
        except (TypeError, ValueError):
            pass
    return max(rx_rate if rx_rate > 0.0 else 16.0, 4.0)


def evaluate_live_hardware_status(snap: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """
    Derive clear Board / MCU / IMU / Optic / AD8232 Sensor / Electrodes Leads health status.
    Each entry returns {"state": "ok"|"warn"|"err", "label": ..., "detail": ...}.
    """
    port = snap.get("port", "COM7")
    port_open = bool(snap.get("port_open", False))
    running = bool(snap.get("running", False))
    err = snap.get("error")
    n_samples = int(snap.get("n_samples", 0))
    rx_age = snap.get("last_rx_age_s")
    boot_info = snap.get("boot_info") or {}
    meta = snap.get("meta") or {}
    raw_q15 = np.asarray(snap.get("raw_q15", []), dtype=np.float64)
    filt = np.asarray(snap.get("filtered", []), dtype=np.float64)
    imu_arr = np.asarray(snap.get("imu", []), dtype=np.float64)

    # 1) USB-UART Board Port
    if port_open and running:
        board_status = {"state": "ok", "label": f"CONNECTED ({port})", "detail": f"{snap.get('baudrate', 9600)} baud open"}
    elif err and ("Access Denied" in str(err) or "Error 5" in str(err)):
        board_status = {"state": "err", "label": f"{port} LOCKED (Error 5)", "detail": "Close Tera Term / PuTTY / Eclipse Terminal"}
    elif err:
        board_status = {"state": "err", "label": f"{port} ERROR", "detail": str(err)[:60]}
    else:
        board_status = {"state": "err", "label": "DISCONNECTED", "detail": f"Click Connect ({port})"}

    # 2) MCU Firmware Stream
    if port_open and n_samples > 0 and (rx_age is None or rx_age <= 2.5):
        mcu_status = {"state": "ok", "label": "STREAMING", "detail": f"{n_samples} frames · {snap.get('rx_rate_hz', 16.0):.1f} Hz"}
    elif port_open and n_samples > 0 and rx_age is not None and rx_age > 2.5:
        mcu_status = {"state": "err", "label": "STALLED / HALTED", "detail": f"No frame for {rx_age:.1f}s (Check F8/SW1)"}
    elif port_open and rx_age is not None and snap.get("last_raw_line"):
        mcu_status = {"state": "warn", "label": "BOOT STAGE RX", "detail": str(snap.get("last_raw_line"))[:48]}
    elif port_open:
        rx_b = int(snap.get("rx_bytes_total", 0))
        if rx_b > 0:
            mcu_status = {"state": "warn", "label": "WAITING STREAM", "detail": f"{rx_b:,} B rx (unparsed — check baud rate)"}
        else:
            mcu_status = {"state": "warn", "label": "WAITING STREAM", "detail": "0 B rx — load v1/v4 firmware into RAM over J-Link"}
    else:
        mcu_status = {"state": "err", "label": "OFFLINE", "detail": "Waiting for serial connection"}

    # 5) Onboard U11 MC3419 / U9 MXC6655XA IMU (Optional last card: yellow warn when offline)
    imu_flag = boot_info.get("imu_ready")
    imu_diag = boot_info.get("imu_diag")
    imu_active = len(imu_arr) > 0 and (float(np.max(np.abs(imu_arr))) > 0.05)
    if imu_flag is False and not imu_active:
        diag_suffix = f" ({imu_diag})" if imu_diag else ""
        imu_status = {"state": "warn", "label": "OPTIONAL (OFFLINE)", "detail": f"IMU U9/U11 offline · Check J94{diag_suffix}"}
    elif n_samples > 0 and (imu_flag is True or imu_active):
        cur_mg = float(meta.get("imu_rms_mg", 0.0))
        imu_status = {"state": "ok", "label": "CONNECTED", "detail": f"IMU U11/U9 · {cur_mg:.1f} mg"}
    else:
        imu_status = {"state": "warn", "label": "PENDING", "detail": "Waiting for CRTPRO telemetry"}

    # 3 & 4) External AD8232 Sensor & Electrodes (Leads) — NEVER green unless live MCU stream is active
    ch6_hint = f" [{boot_info['ch6_range']}]" if boot_info.get("ch6_range") else ""
    if board_status["state"] != "ok" or mcu_status["state"] != "ok":
        wait_state = "err" if mcu_status["state"] == "err" else "warn"
        wait_lbl = "NO LIVE DATA" if mcu_status["state"] == "err" else "PENDING"
        wait_det = "Resume CRTPRO stream first" if mcu_status["state"] == "err" else "Waiting for active COM stream"
        sensor_status = {"state": wait_state, "label": wait_lbl, "detail": wait_det}
        leads_status = {"state": wait_state, "label": wait_lbl, "detail": "Requires live streaming AD8232"}
    elif len(raw_q15) < 16:
        sensor_status = {"state": "warn", "label": "PENDING", "detail": f"Need >= 16 live ADC frames{ch6_hint}"}
        leads_status = {"state": "warn", "label": "PENDING", "detail": "Waiting for ECG signal"}
    else:
        fs_live = resolve_live_fs(snap)
        n_stat = min(len(raw_q15), max(16, int(round(4.0 * fs_live))))
        n_bpm = min(len(filt), max(16, int(round(10.0 * fs_live))))
        win_q = raw_q15[-n_stat:]
        std_q = float(np.std(win_q))
        mean_abs_q = float(np.mean(np.abs(win_q)))
        sat_frac = float(np.mean(np.abs(win_q) >= 32300.0))

        if sat_frac >= 0.90 and std_q < 400.0:
            raw16 = int(np.clip(np.median(win_q) + 32768.0, 0, 65535))
            if float(np.median(win_q)) >= 0.0:
                rail_msg = f"CH6=0x{raw16:04X} (TOP RAIL) · Verify JP3/JP4 & 10K/10K divider"
            else:
                rail_msg = f"CH6=0x{raw16:04X} (LOW RAIL) · Verify JP3/JP4 & JP14 Pin2{ch6_hint}"
            sensor_status = {"state": "err", "label": "RAIL SATURATED", "detail": rail_msg}
            leads_status = {"state": "err", "label": "LEADS OFF / OPEN", "detail": "Signal pinned flat to ADC rail"}
        elif sat_frac >= 0.25:
            sensor_status = {"state": "err", "label": "RAIL CLIPPING", "detail": f"{sat_frac*100:.0f}% at ADC rails{ch6_hint} · Check divider & bias"}
            leads_status = {"state": "err", "label": "LEADS OFF / HUM", "detail": "Signal hitting rails (no clean ECG)"}
        elif std_q < 8.0:
            raw16 = int(np.clip(np.median(win_q) + 32768.0, 0, 65535))
            v_est = raw16 / 65535.0
            lo_p = bool(meta.get("lo_plus", False))
            lo_m = bool(meta.get("lo_minus", False))
            if mean_abs_q < 120.0:
                flat_msg = f"Flat near mid-rail on JP14 Pin 2{ch6_hint}"
            elif lo_p or lo_m:
                flat_msg = f"Flat {v_est:.3f}V DC (0x{raw16:04X}, std {std_q:.1f}) · AD8232 LO+={int(lo_p)} LO-={int(lo_m)} holding OUT flat"
            else:
                flat_msg = f"Flat {v_est:.3f}V DC (0x{raw16:04X}, std {std_q:.1f}){ch6_hint} · Check AD8232 OUT/pads"
            sensor_status = {"state": "err", "label": "SENSOR FLAT / NO AC", "detail": flat_msg}
            if lo_p or lo_m:
                leads_status = {"state": "err", "label": "LEADS OFF (LO+/LO-)", "detail": f"Hardware J65 detect: LO+={int(lo_p)} LO-={int(lo_m)} · Check RA/LA pads & J65 Pin 13/9"}
            else:
                leads_status = {"state": "err", "label": "NO INPUT", "detail": "Attach AD8232 OUTPUT & skin pads"}
        else:
            det_msg = f"JP14 CH6 active (std {std_q:.0f}){ch6_hint}"
            sensor_status = {"state": "ok", "label": "AD8232 CONNECTED", "detail": det_msg}
            filt_win = filt[-n_bpm:]
            # [mx8] the board pauses sampling ~1.6 s per on-board inference: never measure RR
            # across that hole - use the most recent gap-free run of >= 4 s.
            seq_arr = np.asarray(snap.get("seq", []))
            if len(seq_arr) == len(filt) and len(seq_arr) >= n_bpm:
                s_w = seq_arr[-n_bpm:]
                br = np.where(np.diff(s_w) != 1)[0]
                if len(br):
                    runs = [r for r in np.split(np.arange(len(s_w)), br + 1) if len(r) >= int(4.0 * fs_live)]
                    if runs:
                        filt_win = filt_win[runs[-1]]
            bpm, n_peaks, rr_cv = analyze_qrs_regularity(filt_win, fs=fs_live)
            emg_prob = float((meta.get("probs") or {}).get("EMG", 0.0))
            if len(filt_win) >= 4:
                f_med = float(np.median(filt_win))
                f_dev = filt_win - f_med
                f_ptp = float(np.max(filt_win) - np.min(filt_win))
                f_std = float(np.std(f_dev))
                f_crest = float(np.max(np.abs(f_dev)) / (f_std + 1e-6))
                df = np.diff(filt_win)
                d_dev = df - float(np.median(df))
                d_std = float(np.std(d_dev))
                d_crest = float(np.max(np.abs(d_dev)) / (d_std + 1e-6))
                qrs_crest = max(f_crest, d_crest)
                if fs_live >= 24.0 and len(filt_win) >= 32:
                    probe = _condition_qrs_probe(filt_win, fs_live)
                    p_ptp = float(np.max(probe) - np.min(probe))
                    if p_ptp >= 0.08:
                        p_crest = float(np.max(np.abs(probe - np.median(probe))) / (float(np.std(probe)) + 1e-6))
                        qrs_crest = max(qrs_crest, p_crest)
            else:
                f_ptp = 0.0
                f_crest = 0.0
                qrs_crest = 0.0
                df = np.array([], dtype=np.float64)

            lo_plus = bool(meta.get("lo_plus", False))
            lo_minus = bool(meta.get("lo_minus", False))
            win_sec = len(filt_win) / max(fs_live, 1e-3)
            min_beats = max(2, int(0.45 * win_sec))
            floating_chaos = (emg_prob >= 0.90) and (n_peaks < min_beats or rr_cv > 0.38 or qrs_crest < 1.95)
            long_no_rhythm = (len(filt_win) >= max(32, int(round(4.0 * fs_live)))) and (n_peaks < min_beats or rr_cv > 0.42 or bpm == 0.0)
            large_flip = (np.abs(df[1:]) > 0.20 * f_ptp) & (np.abs(df[:-1]) > 0.20 * f_ptp) if len(df) >= 4 else np.array([], dtype=bool)
            big_alternating = bool(len(large_flip) >= 4 and np.mean(((df[1:] * df[:-1]) < 0.0) & large_flip) >= 0.70 and f_crest < 2.2)
            if lo_plus or lo_minus:
                leads_status = {
                    "state": "err",
                    "label": "LEADS OFF (LO+/LO-)",
                    "detail": f"Hardware J65 detect: LO+={int(lo_plus)} LO-={int(lo_minus)} · Check pads & J65 Pin 13/9",
                }
            elif big_alternating or qrs_crest < 1.85:
                leads_status = {
                    "state": "err",
                    "label": "LEADS OFF / HUM",
                    "detail": f"Artifact/hum (crest {qrs_crest:.2f}x, ptp {f_ptp:.2f} mV) · Check pads",
                }
            elif floating_chaos or long_no_rhythm:
                leads_status = {
                    "state": "err",
                    "label": "LEADS OFF / FLOATING",
                    "detail": f"No steady heartbeat (peaks={n_peaks}, CV={rr_cv:.2f}, EMG={emg_prob:.2f}) · Attach skin pads",
                }
            elif 35.0 <= bpm <= 220.0 and rr_cv <= 0.45:
                leads_status = {"state": "ok", "label": "LEADS CONNECTED", "detail": f"QRS locked · {bpm:.0f} BPM (CV {rr_cv:.2f})"}
            elif f_ptp >= 0.08 and emg_prob < 0.85:
                leads_status = {
                    "state": "ok",
                    "label": "LEADS CONNECTED",
                    "detail": f"QRS impulses active (crest {qrs_crest:.1f}x, {f_ptp:.2f} mV)",
                }
            else:
                leads_status = {
                    "state": "err",
                    "label": "LEADS OFF / HUM",
                    "detail": f"No valid QRS ({f_ptp:.2f} mV, crest {qrs_crest:.1f}x) · Check pads",
                }

    return {
        "board": board_status,
        "mcu": mcu_status,
        "ecg_sensor": sensor_status,
        "leads": leads_status,
        "imu": imu_status,
    }


REQUIRED_HARDWARE_CARDS = ("board", "mcu", "ecg_sensor", "leads")


def are_required_hardware_cards_green(hw_status: Dict[str, Dict[str, str]]) -> bool:
    """True only when all required cards (1, 2, 4, 5 — every card except optional Card 3 IMU) are green."""
    return all(hw_status.get(k, {}).get("state") == "ok" for k in REQUIRED_HARDWARE_CARDS)


class GPX10LiveStreamClient:
    """Thread-safe serial listener storing rolling GPX10 hardware telemetry & connection diagnostics."""

    def __init__(self, port: str = "COM7", baudrate: int = 9600, max_samples: int = 2560) -> None:
        self.port = port
        self.baudrate = baudrate
        self.max_samples = max_samples
        self.running = False
        self.port_open = False
        self.error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4096)
        self.raw_buf: List[float] = []
        self.raw_q15_buf: List[int] = []
        self.filt_buf: List[float] = []
        self.seq_buf: List[int] = []
        # [mx8] measured board timing: PERF (CPU load, ADC/filter/main us) and MX8 (AI cycles/us)
        self.perf: Dict[str, Any] = {}
        self.rx_bytes_total: int = 0
        self._rx_bytes_hist: "deque[Tuple[float, int]]" = deque()
        self.imu_buf: List[float] = []
        self.latest_meta: Optional[Dict[str, Any]] = None
        self.boot_info: Dict[str, Any] = {}
        self.last_rx_ts: Optional[float] = None
        self.last_raw_line: str = ""
        self._rx_count_recent: int = 0
        self._rx_window_t0: float = time.monotonic()
        self._rx_hist: "deque[Tuple[float, int]]" = deque()
        self.rx_rate_hz: float = 0.0
        self.core_version: int = LIVE_CORE_VERSION
        self._active_ser: Any = None
        # [demo] per-packet history of AI probabilities + active filter mask, MX8 result log, mask-change events
        self.hist: "deque[Dict[str, Any]]" = deque(maxlen=7200)      # 15 min at 8 packets/s
        self.ai_hist: "deque[Dict[str, Any]]" = deque(maxlen=600)
        self.events: "deque[Dict[str, Any]]" = deque(maxlen=500)
        self._last_mask: Optional[int] = None
        self.t_start: float = time.time()
        self._rec_file: Any = None
        self.rec_path: Optional[str] = None
        self.rec_bytes: int = 0
        # [rt] board AI thresholds (THR lines) and PC -> board commands (sent right after an MX8 result,
        # when the board is not busy with an inference; re-sent until the board confirms)
        self.thr: Dict[str, Any] = {}
        self._want: Optional[Dict[str, Any]] = None
        self._want_tries: int = 0
        self.cmd_log: "deque[str]" = deque(maxlen=20)
        self.noise: Dict[str, Any] = {"on": False, "scene": 0}   # [noise-inject] board's test-noise state
        self._noise_want: Optional[bool] = None
        self.noise_events = deque(maxlen=64)          # [sync] (seq, scene) where each test-noise scene starts
        self.sync = {"L": None, "confirmed": False}   # [sync] filter sync delay reported by the board (SYNC line)
        self._sync_want: Optional[int] = None
        self._poll_lock = threading.Lock()   # [emg-db6] poll() is called by the page and the live-data server

    def start(self) -> None:
        if self.running:
            return
        self.raw_buf.clear()
        self.raw_q15_buf.clear()
        self.filt_buf.clear()
        self.imu_buf.clear()
        self.latest_meta = None
        self.boot_info = {}
        self.last_rx_ts = None
        self.last_raw_line = ""
        self.rx_rate_hz = 0.0
        self._rx_hist.clear()
        self.seq_buf.clear()
        self.perf.clear()
        self.thr = {}
        self._want_tries = 0
        self.hist.clear()
        self.ai_hist.clear()
        self.events.clear()
        self._last_mask = None
        self.t_start = time.time()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self.running = True
        self.port_open = False
        self.error = None
        self._rx_count_recent = 0
        self._rx_window_t0 = time.monotonic()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        self.port_open = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._active_ser is not None:
            try:
                self._active_ser.close()
            except Exception:
                pass
            self._active_ser = None
        time.sleep(0.05)

    @property
    def is_replay(self) -> bool:
        return self.port.startswith(REPLAY_PREFIX)

    def start_recording(self, path: str) -> None:
        """Save every byte received from the board to `path` (replayable with port 'replay:<path>')."""
        self.stop_recording()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._rec_file = open(path, "wb")
        self.rec_path = path
        self.rec_bytes = 0

    def stop_recording(self) -> Optional[str]:
        f, self._rec_file = self._rec_file, None
        if f is not None:
            f.close()
        return self.rec_path

    def _handle_ascii_line(self, txt: str) -> None:
        if txt:
            self.last_raw_line = txt
            self.last_rx_ts = time.monotonic()
        if txt.startswith("PERF,") or txt.startswith("MX8,"):
            self._parse_perf_line(txt)
            if txt.startswith("MX8,"):
                self._send_pending()
                self._send_noise()
                self._send_sync()
            return
        if txt.startswith("NOISE,"):
            try:
                parts = txt.split(",")
                _, on, scene = parts[:3]
                self.noise = {"on": on.strip() == "1", "scene": int(scene), "confirmed": True, "ts": time.time()}
                if len(parts) >= 4 and parts[3].strip().isdigit():          # scene start with its sample number
                    self.noise_events.append((int(parts[3]), int(scene)))
                if self._noise_want is not None and self.noise["on"] != self._noise_want:
                    self._send_noise()               # board disagrees (e.g. it was reset): send again
            except ValueError:
                pass
            return
        if txt.startswith("SYNC,"):
            try:
                newL = int(txt.split(",")[1])
                if newL != self.sync.get("L"):                  # timing statistics restart with the new setting
                    last = self.hist[-1]["seq"] + 16 if self.hist else 0
                    self.noise_events.clear()
                    if self.noise.get("on"):
                        self.noise_events.append((last + newL, int(self.noise.get("scene", 0))))
                self.sync = {"L": newL, "confirmed": True, "ts": time.monotonic()}
            except ValueError:
                pass
            return
        if txt.startswith("THR,"):
            self._parse_thr_line(txt)
            return
        if txt.startswith("CMD_ERR"):
            self.cmd_log.append(f"board: {txt}")
            return
        rdy = parse_ready_line(txt)
        if rdy is not None:
            merged = dict(self.boot_info)      # [emg-db6] READY repeats every 8 s, without CH6: keep earlier fields
            merged.update({k: v for k, v in rdy.items() if v is not None})
            self.boot_info = merged
            self.last_rx_ts = time.monotonic()
            return
        batch = parse_telemetry_batch_line(txt)
        if batch:
            for item in batch:
                try:
                    self._q.put_nowait(item)
                except queue.Full:
                    pass
            return
        pkt = parse_telemetry_line(txt)
        if pkt is not None:
            try:
                self._q.put_nowait(pkt)
            except queue.Full:
                pass

    # ------------------------------------------------------------------ [rt] thresholds / commands
    def set_ai_config(self, auto: bool, thr: Dict[str, float], period_s: float) -> None:
        """Desired board AI settings: auto (adaptive) or manual thresholds (0..1 per class), cadence in s."""
        self._want = {"A": int(bool(auto)), "M": [int(round(100 * float(thr[k]))) for k in CLASS_NAMES],
                      "P": int(round(float(period_s) * FS_HZ))}
        self._want_tries = 0

    def set_test_noise(self, on: bool) -> None:
        """[noise-inject] Ask the board to add (N,1) or stop (N,0) its random test noise. Sent now and re-sent
        after each AI result until the board confirms with a NOISE line."""
        self._noise_want = bool(on)
        self._send_noise()

    def set_sync_delay(self, samples: int) -> None:
        """[sync] Filter sync delay in samples (L,<n>): the board filters the sample the AI decided on."""
        self._sync_want = int(samples)
        self.sync = {"L": self.sync.get("L"), "confirmed": False}
        self._send_sync()

    def _send_sync(self) -> None:
        if self.is_replay or self._sync_want is None or self._active_ser is None:
            return
        fd = self.perf.get("fd")
        fresh = fd is not None and self.perf.get("fd_ts", 0.0) > self.sync.get("ts", 0.0) + 0.1
        wl_delay = getattr(self, "_wl_delay", None)
        if fresh and fd is not None:
            fd_i = int(fd)
            if self.sync.get("confirmed") and self.sync.get("L") is not None:
                cand = fd_i - int(self.sync["L"])
                if cand in (16, 40):
                    wl_delay = cand
                    self._wl_delay = cand
            if wl_delay is None:
                wl_delay = 16 if fd_i in (16, 80, 144, 272, 400) else 40
        wl_base = 40 if wl_delay is None else wl_delay
        board_L = (int(fd) - wl_base) if fresh else None        # PERF fd = wavelet delay (16 v4 db4 / 40 v1 db6) + sync delay
        if self.sync.get("confirmed") and self.sync.get("L") == self._sync_want and board_L in (None, self._sync_want):
            return                                           # board agrees (a reset shows up as fd = 16 or 40 here)
        try:
            self._active_ser.write(f"L,{self._sync_want}\n".encode())
        except Exception as exc:  # noqa: BLE001
            self.cmd_log.append(f"send failed: {exc}")

    def _send_noise(self) -> None:
        if self.is_replay or self._noise_want is None or self._active_ser is None:
            return
        if bool(self.noise.get("on")) == self._noise_want and self.noise.get("confirmed"):
            return                                   # the board reports its state every 2 s: a reset shows up here
        try:
            self._active_ser.write(f"N,{int(self._noise_want)}\n".encode())
        except Exception as exc:  # noqa: BLE001
            self.cmd_log.append(f"send failed: {exc}")

    def _want_met(self) -> bool:
        w, t = self._want, self.thr
        if not w or "M" not in t:
            return w is None
        return t.get("A") == w["A"] and t.get("M") == w["M"] and t.get("P") == w["P"]

    def _send_pending(self) -> None:
        if self.is_replay or self._want is None or self._active_ser is None or self._want_met():
            return
        if self._want_tries >= 6:
            return
        w = self._want
        cmds = ["T," + ",".join(str(v) for v in [w["A"]] + w["M"]), f"P,{w['P']}"]
        try:
            for c in cmds:
                self._active_ser.write((c + "\n").encode())
                time.sleep(0.03)
            self._want_tries += 1
            self.cmd_log.append(f"sent {cmds} (try {self._want_tries})")
        except Exception as exc:  # noqa: BLE001
            self.cmd_log.append(f"send failed: {exc}")

    def _parse_thr_line(self, txt: str) -> None:
        try:
            kv = {k: v for k, v in (x.split("=", 1) for x in txt.split(",")[1:] if "=" in x)}
            out: Dict[str, Any] = {"A": int(kv["A"]), "T": [int(v) for v in kv["T"].split("/")], "ts": time.time()}
            for key in ("M", "F", "D"):
                if key in kv:
                    out[key] = [int(v) for v in kv[key].split("/")]
            for key in ("P", "G"):
                if key in kv:
                    out[key] = int(kv[key])
            merged = dict(self.thr)
            merged.update(out)
            self.thr = merged
            if self._want_met() and self._want is not None and self._want_tries:
                self.cmd_log.append("board confirmed the settings")
                self._want_tries = 0
        except (KeyError, ValueError):
            pass

    def _parse_perf_line(self, txt: str) -> None:
        try:
            parts = txt.split(",")
            kv = {k: v for k, v in (x.split("=", 1) for x in parts[1:] if "=" in x)}
            now = time.monotonic()
            if parts[0] == "PERF":
                self.perf.update({
                    "load_pct": int(kv["load"]) / 10.0,
                    "adc_us": int(kv["adc"]), "adc_max_us": int(kv["adcmax"]),
                    "chain_us": int(kv["chain"]), "chain_max_us": int(kv["chainmax"]),
                    "main_us": int(kv["main"]), "perf_ts": now,
                    "n_lines": int(self.perf.get("n_lines", 0)) + 1,
                })
                if "boost" in kv:   # [rt] permille of real time the HCLK ran boosted for the MX8
                    self.perf["boost_pct"] = int(kv["boost"]) / 10.0
                if "clk" in kv:     # [emg-db6] base HCLK (kHz) and filtered-output delay (samples)
                    self.perf["clk_mhz"] = int(kv["clk"]) / 1000.0
                if "fd" in kv:
                    self.perf["fd"] = int(kv["fd"])
                    self.perf["fd_ts"] = time.monotonic()
            else:  # MX8,<count>,bw,emg,pli,mot,CYC=,US=,OK=
                self.perf.update({
                    "ai_count": int(parts[1]), "ai_cycles": int(kv["CYC"]), "ai_us": int(kv["US"]),
                    "ai_ok": kv.get("OK", "0") == "1", "ai_ts": now,
                })
                if int(kv["US"]) > 0:
                    self.perf["ai_clk_mhz"] = round(int(kv["CYC"]) / int(kv["US"]), 1)
                q = [int(v) for v in parts[2:6]]
                self.ai_hist.append({
                    "t": time.time(), "n": int(parts[1]), "us": int(kv["US"]), "ok": kv.get("OK", "0") == "1",
                    "probs": dict(zip(CLASS_NAMES, [round(v / 128.0, 3) for v in q])),
                })
                prev = self.perf.get("_ai_prev_ts")
                if prev is not None and 0.5 < now - prev < 30.0:
                    self.perf["ai_period_s"] = now - prev
                self.perf["_ai_prev_ts"] = now
        except (KeyError, ValueError):
            pass

    def _worker(self) -> None:
        ser = None
        rx_bytes = bytearray()
        bin_sync = b"\xaa\x55\xb1"
        try:
            if self.port.startswith(REPLAY_PREFIX):
                ser = ReplaySerial(self.port[len(REPLAY_PREFIX):], baudrate=self.baudrate)
            elif HAS_PYSERIAL:
                ser = serial.Serial(self.port, baudrate=self.baudrate, timeout=0.12)
            else:
                ser = Win32SerialPort(self.port, baudrate=self.baudrate, timeout_ms=120)
            self._active_ser = ser
            self.port_open = True
            while self.running:
                chunk = ser.read(256)
                if not chunk:
                    continue
                self.rx_bytes_total += len(chunk)
                rec = self._rec_file
                if rec is not None:
                    try:
                        rec.write(chunk)
                        self.rec_bytes += len(chunk)
                    except Exception:
                        pass
                rx_bytes.extend(chunk)
                while rx_bytes:
                    bin_idx = rx_bytes.find(bin_sync)
                    nl_idx = rx_bytes.find(b"\n")
                    if bin_idx == 0:
                        if len(rx_bytes) < 4:
                            break
                        cnt = int(rx_bytes[3])
                        frame_len = 17 + cnt * 4
                        if cnt <= 0 or cnt > 32:
                            del rx_bytes[:1]
                            continue
                        if len(rx_bytes) < frame_len:
                            break
                        frame = bytes(rx_bytes[:frame_len])
                        items = parse_telemetry_bin_packet(frame)
                        if items:
                            del rx_bytes[:frame_len]
                            last = items[-1]
                            self.last_raw_line = (
                                f"BIN16 seq={items[0]['seq']} mask=0x{last['mask']:02X} "
                                f"LO+={int(bool(last.get('lo_plus', False)))} LO-={int(bool(last.get('lo_minus', False)))} "
                                f"BW={last['probs']['BW']:.2f} EMG={last['probs']['EMG']:.2f} "
                                f"PLI={last['probs']['PLI']:.2f} MA={last['probs']['MA']:.2f}"
                            )
                            self.last_rx_ts = time.monotonic()
                            for item in items:
                                try:
                                    self._q.put_nowait(item)
                                except queue.Full:
                                    pass
                        else:
                            del rx_bytes[:2]
                    elif nl_idx != -1 and (bin_idx == -1 or nl_idx < bin_idx):
                        line_bytes = bytes(rx_bytes[: nl_idx + 1])
                        del rx_bytes[: nl_idx + 1]
                        self._handle_ascii_line(line_bytes.decode("utf-8", errors="ignore").strip())
                    elif bin_idx > 0:
                        prefix = bytes(rx_bytes[:bin_idx])
                        del rx_bytes[:bin_idx]
                        for part in prefix.splitlines():
                            self._handle_ascii_line(part.decode("utf-8", errors="ignore").strip())
                    else:
                        if len(rx_bytes) > 2048:
                            del rx_bytes[:-256]
                        break
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.running = False
            self.port_open = False
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            self._active_ser = None

    def poll(self) -> Dict[str, Any]:
        with self._poll_lock:
            return self._poll()

    def _poll(self) -> Dict[str, Any]:
        now = time.monotonic()
        popped = 0
        while True:
            try:
                pkt = self._q.get_nowait()
            except queue.Empty:
                break
            self.raw_buf.append(pkt["raw_mv"])
            self.raw_q15_buf.append(pkt["raw_q15"])
            self.filt_buf.append(pkt["filt_mv"])
            self.seq_buf.append(int(pkt.get("seq", 0)))
            self.imu_buf.append(pkt["imu_rms_mg"])
            self.latest_meta = pkt
            self.last_rx_ts = now
            popped += 1
            sq = int(pkt.get("seq", 0))
            if self.hist and sq < self.hist[-1]["seq"]:      # board restarted: board time starts again
                self.hist.clear()
                self.noise_events.clear()
            if sq % 16 == 0 or not self.hist:
                m = int(pkt.get("mask", 0))
                # t = board time (sample counter / 128 Hz): exact spacing, MX8 pauses show as real gaps
                self.hist.append({"t": sq / FS_HZ, "wall": time.time(), "seq": sq, "probs": dict(pkt.get("probs", {})), "mask": m,
                                  "lo": bool(pkt.get("lo_plus")) or bool(pkt.get("lo_minus")),
                                  "imu": float(pkt.get("imu_rms_mg", 0.0))})
                if m != self._last_mask:
                    self.events.append({"t": time.time(), "bt": sq / FS_HZ, "seq": sq, "from": self._last_mask, "to": m,
                                        "probs": dict(pkt.get("probs", {}))})
                    self._last_mask = m
        if popped > 0:
            self._rx_hist.append((now, popped))
        self._rx_bytes_hist.append((now, self.rx_bytes_total))
        while self._rx_bytes_hist and now - self._rx_bytes_hist[0][0] > 10.0:
            self._rx_bytes_hist.popleft()
        if len(self._rx_bytes_hist) >= 2 and self._rx_bytes_hist[-1][0] - self._rx_bytes_hist[0][0] >= 2.0:
            (t0, b0), (t1, b1) = self._rx_bytes_hist[0], self._rx_bytes_hist[-1]
            self.perf["uart_bps"] = (b1 - b0) / (t1 - t0)
        while self._rx_hist and (now - self._rx_hist[0][0]) > 4.0 and len(self._rx_hist) > 2:
            self._rx_hist.popleft()
        if len(self._rx_hist) >= 2:
            span = self._rx_hist[-1][0] - self._rx_hist[0][0]
            if span >= 0.4:
                self.rx_rate_hz = (sum(n for _, n in self._rx_hist) - self._rx_hist[0][1]) / span
        else:
            self._rx_count_recent += popped
            dt = now - self._rx_window_t0
            if dt >= 0.8 and self._rx_count_recent > 0:
                self.rx_rate_hz = self._rx_count_recent / dt
                self._rx_count_recent = 0
                self._rx_window_t0 = now
        if len(self.raw_buf) > self.max_samples:
            self.raw_buf = self.raw_buf[-self.max_samples :]
            self.raw_q15_buf = self.raw_q15_buf[-self.max_samples :]
            self.filt_buf = self.filt_buf[-self.max_samples :]
            self.seq_buf = self.seq_buf[-self.max_samples :]
            self.imu_buf = self.imu_buf[-self.max_samples :]
        # [emg-db6] the board's filtered output lags its raw input by fd samples (db6 EMG stage, constant):
        # pair filtered[i] with raw[i - fd] (arrival order = the board's processing order, across AI gaps)
        fd = int(self.perf.get("fd", 0) or self.boot_info.get("fd", 0) or 0)
        raw_a = np.array(self.raw_q15_buf, dtype=np.float64)
        filt_a = np.array(self.filt_buf, dtype=np.float64)
        seq_a = np.array(self.seq_buf, dtype=np.int64)
        if fd > 0 and len(raw_a) > fd:
            al = {"raw_q15": raw_a[:-fd], "filtered": filt_a[fd:], "seq": seq_a[:-fd]}
        elif fd > 0:
            al = {"raw_q15": raw_a[:0], "filtered": filt_a[:0], "seq": seq_a[:0]}
        else:
            al = {"raw_q15": raw_a, "filtered": filt_a, "seq": seq_a}
        fw_tag = str(self.boot_info.get("fw", "") or "").upper()
        if fw_tag in ("V1", "V4"):
            fw_model = fw_tag.lower()
        elif self.perf.get("ai_clk_mhz") is not None:
            fw_model = "v4" if (float(self.perf["ai_clk_mhz"]) <= 8.0 and float(self.perf.get("boost_pct", 0.0)) == 0.0) else "v1"
        elif fd in (16, 80, 144, 272, 400):
            fw_model = "v4"
        elif fd in (40, 104, 168, 296, 424):
            fw_model = "v1"
        else:
            fw_model = None
        return {
            "fw_model": fw_model,
            "fd": fd,
            "aligned": al,
            "raw_latest": {"raw_q15": raw_a, "seq": seq_a},
            "port": self.port,
            "baudrate": self.baudrate,
            "running": self.running,
            "port_open": self.port_open,
            "error": self.error,
            "n_samples": len(self.raw_buf),
            "raw": np.array(self.raw_buf, dtype=np.float64),
            "raw_q15": np.array(self.raw_q15_buf, dtype=np.int16),
            "filtered": np.array(self.filt_buf, dtype=np.float64),
            "seq": np.array(self.seq_buf, dtype=np.int64),
            "perf": {k: v for k, v in self.perf.items() if not k.startswith("_")},
            "imu": np.array(self.imu_buf, dtype=np.float64),
            "meta": self.latest_meta,
            "boot_info": self.boot_info,
            "last_rx_age_s": (now - self.last_rx_ts) if self.last_rx_ts is not None else None,
            "rx_rate_hz": self.rx_rate_hz,
            "rx_bytes_total": self.rx_bytes_total,
            "last_raw_line": self.last_raw_line,
            "hist": list(self.hist),
            "ai_hist": list(self.ai_hist),
            "events": list(self.events),
            "t_start": self.t_start,
            "recording": self._rec_file is not None,
            "rec_path": self.rec_path,
            "rec_bytes": self.rec_bytes,
            "replay": self.port.startswith(REPLAY_PREFIX),
            "thr": dict(self.thr),
            "thr_pending": (self._want is not None and not self._want_met()),
            "cmd_log": list(self.cmd_log),
            "noise": dict(self.noise),
            "noise_events": list(self.noise_events),
            "sync": dict(self.sync),
        }


def load_v3_eval_summary() -> Optional[Dict[str, Any]]:
    if not V3_REPORT_PATH.exists():
        return None
    return json.loads(V3_REPORT_PATH.read_text(encoding="utf-8"))


PLATFORM_COMPARISON_BASELINES: Dict[str, Dict[str, Any]] = {
    "PYNQ-Z2 FPGA (xc7z020 Vivado)": {
        "power_mw": 1666.0,
        "latency_ms": 10.31,
        "macs": "1,284,224 (v1 CNN)",
        "architecture": "Zynq-7000 PS7 ARM-A9 + PL Q1.15 Biquads",
        "source": "Verified Vivado power_report.rpt (PS7 1518 mW + Static 139 mW)",
    },
    "GPX10PRO Cranium (MX8+M4F @ 100MHz)": {
        "power_mw": 0.58,
        "latency_ms": 0.22,
        "macs": "278,720 (v3 Hybrid)",
        "architecture": "Ambient GPX10 MX8 AI Core + Cortex-M4F + Q1.15 NLMS",
        "source": "GPX10_LIVE v3 benchmark (0.38-0.99 mW active, 2.18 us MX8 + M4F DSP)",
    },
    "Wearable Edge-AI MCU (STM32L4 / nRF52840 @ 64MHz)": {
        "power_mw": 10.0,
        "latency_ms": 15.0,
        "macs": "~280K-500K INT8 (CMSIS-NN)",
        "architecture": "Arm Cortex-M4F Software CNN + BLE",
        "source": "2024-2025 wearable TinyML ECG benchmarks (5-15 mW active, 6-53 ms)",
    },
    "Commercial Wearable Patch (MAX30003 + nRF52840 BLE)": {
        "power_mw": 12.0,
        "latency_ms": 20.0,
        "macs": "No on-chip AI (Fixed DSP)",
        "architecture": "MAX30003 AFE (85 uW) + nRF52840 active MCU DSP/BLE",
        "source": "MAX30003 & nRF52840 datasheets (FIFO + MCU filtering peak)",
    },
    "Dual-Ch Wearable AFE (TI ADS1292R + MCU)": {
        "power_mw": 15.5,
        "latency_ms": 25.0,
        "macs": "No on-chip AI (Fixed DSP)",
        "architecture": "ADS1292R 24-bit AFE (~0.75 mW) + Cortex-M4F SPI DSP",
        "source": "TI ADS1292R datasheet + software IIR/Wavelet MCU",
    },
}


def compare_against_baseline(
    target_name: str,
    target_power_mw: float,
    target_latency_ms: float,
    baseline_name: str,
) -> Dict[str, Any]:
    """Compute exact power, latency, and energy-per-inference ratios vs a selected FPGA or wearable baseline."""
    base = PLATFORM_COMPARISON_BASELINES.get(
        baseline_name,
        next(iter(PLATFORM_COMPARISON_BASELINES.values())),
    )
    b_pwr = float(base["power_mw"])
    b_lat = float(base["latency_ms"])
    t_pwr = max(float(target_power_mw), 1e-4)
    t_lat = max(float(target_latency_ms), 1e-4)
    t_energy_uj = t_pwr * t_lat  # mW * ms == uJ
    b_energy_uj = b_pwr * b_lat
    return {
        "target_name": target_name,
        "baseline_name": baseline_name,
        "target_power_mw": round(t_pwr, 3),
        "baseline_power_mw": round(b_pwr, 2),
        "power_savings_x": round(b_pwr / t_pwr, 2),
        "target_latency_ms": round(t_lat, 3),
        "baseline_latency_ms": round(b_lat, 2),
        "latency_speedup_x": round(b_lat / t_lat, 2),
        "target_energy_uj": round(t_energy_uj, 3),
        "baseline_energy_uj": round(b_energy_uj, 2),
        "energy_savings_x": round(b_energy_uj / max(t_energy_uj, 1e-4), 1),
        "baseline_arch": base["architecture"],
        "baseline_macs": base["macs"],
        "source": base["source"],
    }
