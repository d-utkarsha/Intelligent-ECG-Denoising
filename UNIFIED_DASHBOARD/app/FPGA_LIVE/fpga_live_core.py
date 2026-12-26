"""
================================================================================
FPGA LIVE CORE — Real-Time XADC + AI Classification + Cascaded Filter Engine
================================================================================
Runs either on:
  - PYNQ-Z2 ARM Cortex-A9 (reading real AD8232 -> XADC -> PL Filter FIFO via MMIO)
  - PC Live Simulator (bit-accurate streaming Q1.15 x Q2.14 biquad simulator)
================================================================================
"""

from collections import deque
from pathlib import Path
import math
import re
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import pywt  # type: ignore
    HAS_PYWT = True
except ImportError:
    pywt = None  # type: ignore
    HAS_PYWT = False

# Paths
FPGA_LIVE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FPGA_LIVE_DIR.parent
WEIGHTS_V1_PATH = FPGA_LIVE_DIR / "model_weights_v1.npz"
BITSTREAM_PATH = FPGA_LIVE_DIR / "bitstream" / "ecg_live_system.bit"
FILTERS_DIR = PROJECT_ROOT / "filters"
DATASET_10S_DIR = PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s"
POWER_REPORT_PATH = FPGA_LIVE_DIR / "bitstream" / "power_report.rpt"
UTIL_REPORT_PATH = FPGA_LIVE_DIR / "bitstream" / "utilization_report.rpt"

FS_HZ = 128.0
WINDOW_SAMPLES = 384  # 3.0 seconds @ 128 Hz (matches 1D-CNN input)

CLASS_NAMES = ["BW", "EMG", "PLI", "MA"]
CLASS_FULL_NAMES = {
    "BW": "Baseline Wander (0.5 Hz)",
    "EMG": "Electromyographic (Muscle)",
    "PLI": "Power Line Interference (50 Hz)",
    "MA": "Motion Artifact (1.0 Hz)",
}
DEFAULT_THRESHOLDS = {
    "BW": 0.45,
    "EMG": 0.40,
    "PLI": 0.45,
    "MA": 0.40,
}

# AXI4-Lite Register Offsets (match FPGA_LIVE/src/axi_live_ctrl.v)
REG_X_IN = 0x00
REG_Y_OUT = 0x04
REG_CTRL = 0x08
REG_VERSION = 0x0C
REG_DC_OFFSET = 0x10
REG_FIFO_DATA_LO = 0x14
REG_FIFO_DATA_HI = 0x18
REG_FIFO_STATUS = 0x1C

EXPECTED_LIVE_VERSION = 0xEC610001
CTRL_BIT_SAMPLE_EN = 1 << 0
CTRL_BIT_EN_BW = 1 << 1
CTRL_BIT_EN_PLI = 1 << 2
CTRL_BIT_EN_MA = 1 << 3
CTRL_BIT_SOFT_RST = 1 << 4
CTRL_BIT_ARM_BUSY = 1 << 5
CTRL_BIT_ADC_MODE = 1 << 6

# Default AD8232 conversion scaling (with 1-bit PL headroom -> /2 in xadc_sampler_128hz.v):
# AD8232 sits at VREF=1.65V (midpoint of 0..3.3V) with gain ~1100 V/V.
# +/-1.65V around midpoint maps to +/-16384 in Q1.15 -> full-scale Q1.15 (+/-32768) = +/-3.0 mV.
DEFAULT_FULLSCALE_MV = 3.00
ADC_VREF_FULLSCALE_V = 3.30


def _s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def _sat16(val: int) -> int:
    if val > 32767:
        return 32767
    if val < -32768:
        return -32768
    return val


# Exact Q2.14 coefficients matching FPGA_LIVE/src/{hpf_bw,notch_pli,hpf_ma}.v
HPF_BW_SECTIONS = [
    (_s16(0x3DFB), _s16(0x840A), _s16(0x3DFB), _s16(0x82E0), _s16(0x3D2A)),
    (_s16(0x4000), _s16(0x8000), _s16(0x4000), _s16(0x813B), _s16(0x3ECF)),
]
NOTCH_PLI_SECTIONS = [
    (_s16(0x3DD5), _s16(0x5F98), _s16(0x3DD5), _s16(0x5F98), _s16(0x3BAA)),
]
HPF_MA_SECTIONS = [
    (_s16(0x3C06), _s16(0x87F4), _s16(0x3C06), _s16(0x85B3), _s16(0x3A73)),
    (_s16(0x4000), _s16(0x8000), _s16(0x4000), _s16(0x8283), _s16(0x3DA4)),
]


# ============================================================================
# 1. PURE-NUMPY 1D-CNN CLASSIFIER (Zero TensorFlow dependency)
# ============================================================================
_WEIGHTS_CACHE: Optional[Dict[str, np.ndarray]] = None


def load_v1_weights(weights_path: Path = WEIGHTS_V1_PATH) -> Dict[str, np.ndarray]:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Classifier weights not found: {weights_path}")
        data = np.load(weights_path)
        _WEIGHTS_CACHE = {k: data[k].astype(np.float32) for k in data.files}
    return _WEIGHTS_CACHE


def _conv1d_same_relu(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    L, C_in = x.shape
    K, _, C_out = kernel.shape
    pad_total = K - 1
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    x_pad = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant")
    strides = (x_pad.strides[0], x_pad.strides[0], x_pad.strides[1])
    windows = np.lib.stride_tricks.as_strided(x_pad, shape=(L, K, C_in), strides=strides)
    # Direct BLAS matrix multiply (4-6x faster & lower ARM power than np.einsum optimize=True)
    out = windows.reshape(L, K * C_in) @ kernel.reshape(K * C_in, C_out) + bias
    return np.maximum(out, 0.0)


def _maxpool1d(x: np.ndarray, pool_size: int) -> np.ndarray:
    L, C = x.shape
    L_out = L // pool_size
    return x[: L_out * pool_size].reshape(L_out, pool_size, C).max(axis=1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def predict_window_384(seg_384: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """Run v1 1D-CNN forward pass on a 384-sample (3s @ 128Hz) window."""
    if weights is None:
        weights = load_v1_weights()
    x = np.asarray(seg_384, dtype=np.float32).flatten()
    if len(x) < 384:
        padded = np.zeros(384, dtype=np.float32)
        padded[: len(x)] = x
        x = padded
    elif len(x) > 384:
        x = x[-384:]

    h = x.reshape(384, 1)
    for conv_name, pool in [("conv1", 2), ("conv2", 2), ("conv3", 2), ("conv4", 4)]:
        h = _conv1d_same_relu(h, weights[f"{conv_name}_kernel"], weights[f"{conv_name}_bias"])
        h = _maxpool1d(h, pool)
    flat = h.reshape(-1)
    d = np.maximum(flat @ weights["dense1_kernel"] + weights["dense1_bias"], 0.0)
    logits = d @ weights["output_probabilities_kernel"] + weights["output_probabilities_bias"]
    return _sigmoid(logits)


def _compute_physics_noise_probs(sig: np.ndarray, fs: float = FS_HZ) -> Dict[str, float]:
    """
    Lightweight spectral/morphological noise confidence (<0.4 ms) to fuse with 1D-CNN
    so real AD8232 signals (50 Hz mains, slow BW drift, muscle EMG, motion bursts)
    are detected reliably across varying human skin amplitudes.
    """
    n = len(sig)
    if n < 64:
        return {c: 0.0 for c in CLASS_NAMES}

    win = np.hanning(n)
    wnorm = float(np.sum(win ** 2)) + 1e-12
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    p = (np.abs(np.fft.rfft((sig - np.mean(sig)) * win)) ** 2) / wnorm

    def bpow(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.sum(p[m])) if np.any(m) else 0.0

    p_tot = float(np.sum(p)) + 1e-12
    p_bw = bpow(0.05, 0.70)
    p_ma = bpow(0.70, 2.20)
    p_qrs = bpow(5.0, 18.0) + 1e-12
    p_pli = bpow(48.5, 51.5)
    p_pli_nb = max(1e-12, 0.5 * (bpow(42.0, 47.0) + bpow(53.0, 58.0)))
    p_emg = max(0.0, bpow(22.0, 46.0) + bpow(54.0, 63.0))

    # 1. PLI (50 Hz): narrowband peak > 6 dB above neighbors and non-trivial amplitude
    pli_snr_db = 10.0 * math.log10((p_pli + 1e-12) / p_pli_nb)
    phys_pli = float(np.clip((pli_snr_db - 4.0) / 10.0, 0.0, 1.0)) if p_pli > 2e-4 else 0.0

    # 2. BW (<0.7 Hz): low-frequency drift share or slow wander amplitude
    bw_ratio = p_bw / p_tot
    phys_bw = float(np.clip(bw_ratio * 3.2, 0.0, 1.0)) if p_bw > 2e-3 else 0.0

    # 3. EMG (high-freq broadband outside 50 Hz): relative to QRS band
    emg_ratio = p_emg / (p_qrs + p_emg + 1e-12)
    phys_emg = float(np.clip((emg_ratio - 0.09) / 0.24, 0.0, 1.0)) if p_emg > 8e-4 else 0.0

    # 4. MA (1.0 Hz transient bursts / baseline jumps): 0.5s block median-drift spread
    blk = max(16, int(0.5 * fs))
    n_blk = n // blk
    if n_blk >= 3:
        blk_meds = [float(np.median(sig[i * blk : (i + 1) * blk])) for i in range(n_blk)]
        jump = float(np.max(np.abs(np.diff(blk_meds))))
    else:
        jump = 0.0
    ma_ratio = p_ma / p_tot
    phys_ma = float(np.clip(max(ma_ratio * 2.5, (jump - 0.12) / 0.45), 0.0, 1.0)) if (p_ma > 3e-3 or jump > 0.12) else 0.0

    return {"BW": phys_bw, "EMG": phys_emg, "PLI": phys_pli, "MA": phys_ma}


def classify_live_window(
    ecg_mv: np.ndarray,
    thresholds: Optional[Dict[str, float]] = None,
    auto_gain_norm: bool = True,
) -> Dict[str, Any]:
    """
    Hybrid Edge-AI Classifier: fuses the 1D-CNN (model_weights_v1.npz) with fast
    spectral/morphological physics features for high accuracy on real AD8232 signals.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    raw_sig = np.asarray(ecg_mv, dtype=np.float64).flatten()
    sig = raw_sig.astype(np.float32)

    if auto_gain_norm and len(sig) >= 64:
        # Measure AC amplitude above 1.5 Hz so slow BW drift doesn't suppress CNN scaling
        ac_qrs = _sosfiltfilt_float(QRS_BPF_SOS, raw_sig - np.median(raw_sig))
        p95_qrs = float(np.percentile(np.abs(ac_qrs), 95))
        if 0.02 < p95_qrs < 0.20:
            sig = sig * np.float32(0.35 / p95_qrs)
        elif p95_qrs > 1.2:
            sig = sig * np.float32(0.85 / p95_qrs)

    probs_arr = predict_window_384(sig)
    cnn_probs = {cls: float(probs_arr[i]) for i, cls in enumerate(CLASS_NAMES)}
    phys_probs = _compute_physics_noise_probs(raw_sig, fs=FS_HZ)

    # Fuse CNN + spectral physics: sharp 50Hz / BW / EMG signatures reinforce CNN cleanly
    probabilities = {
        "BW": round(float(max(cnn_probs["BW"], 0.90 * phys_probs["BW"])), 4),
        "PLI": round(float(max(cnn_probs["PLI"], 0.95 * phys_probs["PLI"])), 4),
        "EMG": round(float(max(cnn_probs["EMG"], phys_probs["EMG"])), 4),
        "MA": round(float(max(cnn_probs["MA"], 0.80 * phys_probs["MA"])), 4),
    }

    detected = [
        cls for cls in CLASS_NAMES
        if probabilities[cls] >= float(thresholds.get(cls, DEFAULT_THRESHOLDS[cls]))
    ]
    return {
        "probabilities": probabilities,
        "cnn_probabilities": {k: round(v, 4) for k, v in cnn_probs.items()},
        "detected": detected,
        "filter_chain": get_filter_chain_for_classes(detected),
    }


def get_filter_chain_for_classes(detected_classes: List[str]) -> List[str]:
    detected_set = set(detected_classes)
    chain: List[str] = []
    if "BW" in detected_set:
        chain.append("HPF_BW")
    if "PLI" in detected_set:
        chain.append("NOTCH_PLI")
    if "EMG" in detected_set:
        chain.append("EMG_WAVELET")
    if "MA" in detected_set:
        chain.append("HPF_MA")
    return chain


# ============================================================================
# 2. EMG WAVELET DENOISER (ARM PS)
# ============================================================================
# Precomputed 2nd-order Butterworth 5-18 Hz Bandpass SOS (@ 128 Hz) for rock-solid QRS BPM detection
QRS_BPF_SOS = np.array([
    [0.06923349328744115, 0.1384669865748823, 0.06923349328744115, 1.0, -1.0716790551159774, 0.5206078699371601],
    [1.0, -2.0, 1.0, 1.0, -1.7135453793747637, 0.7822368831900167],
], dtype=np.float64)


def _sosfilt_df2t_float(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    for row in sos:
        b0, b1, b2, a0, a1, a2 = row
        if a0 != 1.0:
            b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        v1, v2 = 0.0, 0.0
        out = np.empty_like(y)
        for i in range(len(y)):
            xi = y[i]
            yi = b0 * xi + v1
            v1 = b1 * xi - a1 * yi + v2
            v2 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y


def _sosfiltfilt_float(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    pad = min(len(x) - 1, 3 * (2 * len(sos) + 1))
    if pad > 0:
        x_pad = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    else:
        x_pad = x.copy()
    y = _sosfilt_df2t_float(sos, x_pad)
    y = _sosfilt_df2t_float(sos, y[::-1])[::-1]
    return y[pad : pad + len(x)] if pad > 0 else y


_EMG_CFG_CACHE: Optional[Tuple[np.ndarray, str, int, int]] = None


def _get_emg_config() -> Tuple[np.ndarray, str, int, int]:
    global _EMG_CFG_CACHE
    if _EMG_CFG_CACHE is None:
        hpf_path = FILTERS_DIR / "hpf" / "outputs" / "hpf_sos_coeffs.npz"
        emg_path = FILTERS_DIR / "emg" / "outputs" / "emg_config.npz"
        if hpf_path.exists() and emg_path.exists():
            sos_hpf = np.load(hpf_path, allow_pickle=True)["sos"].astype(np.float64)
            cfg = np.load(emg_path, allow_pickle=True)
            _EMG_CFG_CACHE = (sos_hpf, str(cfg["wavelet"]), int(cfg["level"]), int(cfg["qrs_window_ms"]))
        else:
            # Fallback if filters/ folder is absent
            sos_fallback = np.array([[0.96844, -1.93688, 0.96844, 1.0, -1.95507, 0.95566]], dtype=np.float64)
            _EMG_CFG_CACHE = (sos_fallback, "db6", 6, 60)
    return _EMG_CFG_CACHE


def apply_emg_wavelet_arm(ecg: np.ndarray, fs: float = FS_HZ) -> np.ndarray:
    """QRS-preserving db6 L6 soft-threshold wavelet denoiser for EMG noise."""
    x = np.asarray(ecg, dtype=np.float64).flatten()
    if len(x) < 32:
        return x.copy()

    sos_hpf, wavelet, cfg_level, qrs_window_ms = _get_emg_config()
    x_det = _sosfiltfilt_float(sos_hpf, x)

    diff = np.diff(x_det, prepend=x_det[0])
    squared = diff ** 2
    win_len = max(1, int(0.15 * fs))
    integrated = np.convolve(squared, np.ones(win_len) / win_len, mode="same")
    thresh = 0.35 * np.max(integrated) if len(integrated) > 0 else 0.0
    refractory = int(0.2 * fs)
    peaks: List[int] = []
    last_pk = -refractory
    for i in range(1, len(integrated) - 1):
        if integrated[i] > integrated[i - 1] and integrated[i] > integrated[i + 1]:
            if integrated[i] > thresh and (i - last_pk) >= refractory:
                peaks.append(i)
                last_pk = i

    half_win = int(qrs_window_ms / 1000.0 * fs)
    mask = np.zeros(len(x), dtype=bool)
    for r in peaks:
        mask[max(0, r - half_win) : min(len(x), r + half_win)] = True

    non_qrs = x.copy()
    non_qrs[mask] = 0.0

    # Reflect-pad both edges so live streaming tails have zero boundary distortion
    pad_len = min(32, max(0, len(non_qrs) - 1))
    if pad_len > 0:
        padded_sig = np.pad(non_qrs, (pad_len, pad_len), mode="reflect")
    else:
        padded_sig = non_qrs

    if not HAS_PYWT:
        k = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64) / 9.0
        denoised_pad = np.convolve(padded_sig, k, mode="same")
        denoised = denoised_pad[pad_len : pad_len + len(x)] if pad_len > 0 else denoised_pad
        result = denoised.copy()
        result[mask] = x[mask]
        return result

    max_lvl = pywt.dwt_max_level(len(padded_sig), wavelet)
    level = min(cfg_level, max(1, max_lvl))
    coeffs = pywt.wavedec(padded_sig, wavelet, level=level)
    cA, details = coeffs[0], coeffs[1:]
    sigmas = [np.median(np.abs(d)) / 0.6745 for d in details]
    thresholds = [s * np.sqrt(2.0 * np.log(max(2, len(d)))) for s, d in zip(sigmas, details)]
    thresholded = [
        (np.sign(d) * np.maximum(np.abs(d) - t, 0.0)) if t > 0.0 else d.copy()
        for d, t in zip(details, thresholds)
    ]

    denoised_pad = pywt.waverec([cA] + thresholded, wavelet)
    if pad_len > 0:
        denoised = denoised_pad[pad_len : pad_len + len(x)]
    else:
        denoised = denoised_pad[: len(x)]
    if len(denoised) < len(x):
        denoised = np.pad(denoised, (0, len(x) - len(denoised)))

    result = denoised.copy()
    result[mask] = x[mask]
    return result


# ============================================================================
# 3. CONTINUOUS STREAMING BIT-ACCURATE VERILOG FILTER SIMULATOR
# ============================================================================
class StreamingBiquadChainSim:
    """
    Bit-accurate streaming model of Verilog top_ecg_denoise (Q1.15 x Q2.14, 36-bit state).
    Unlike one-shot functions, preserves internal filter registers (v1, v2) across
    live chunks and warms bypassed stages continuously—matching FPGA RTL behavior.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.bw_state = [[0, 0] for _ in HPF_BW_SECTIONS]
        self.pli_state = [[0, 0] for _ in NOTCH_PLI_SECTIONS]
        self.ma_state = [[0, 0] for _ in HPF_MA_SECTIONS]

    @staticmethod
    def _step_sections(x_q15: int, sections: List[Tuple[int, int, int, int, int]], states: List[List[int]]) -> int:
        val = x_q15
        for idx, (b0, b1, b2, a1, a2) in enumerate(sections):
            v1, v2 = states[idx]
            y = _sat16((b0 * val + v1 + 8192) >> 14)
            v1_next = b1 * val - a1 * y + v2
            v2_next = b2 * val - a2 * y
            states[idx][0] = v1_next
            states[idx][1] = v2_next
            val = y
        return val

    def step_q15(self, x_q15: int, en_bw: bool, en_pli: bool, en_ma: bool) -> int:
        bw_out = self._step_sections(x_q15, HPF_BW_SECTIONS, self.bw_state)
        s1 = bw_out if en_bw else x_q15

        pli_out = self._step_sections(s1, NOTCH_PLI_SECTIONS, self.pli_state)
        s2 = pli_out if en_pli else s1

        ma_out = self._step_sections(s2, HPF_MA_SECTIONS, self.ma_state)
        return ma_out if en_ma else s2


# ============================================================================
# 4. REAL-TIME NO-REFERENCE SIGNAL QUALITY & BIOMEDICAL METRICS
# ============================================================================
def compute_live_metrics(noisy_mv: np.ndarray, filtered_mv: np.ndarray, fs: float = FS_HZ) -> Dict[str, Any]:
    """
    Compute live biomedical & denoising metrics without needing a ground-truth clean signal:
      - Heart Rate (BPM) & R-peak indices
      - 50 Hz PLI power & attenuation (dB)
      - Baseline Wander (<0.7 Hz) power & attenuation (dB)
      - High-frequency (>40 Hz) noise power & attenuation (dB)
      - In-band SNR proxy improvement (dB)
      - Live FFT spectrum (0..64 Hz) for plotting
    """
    x = np.asarray(noisy_mv, dtype=np.float64).flatten()
    y = np.asarray(filtered_mv, dtype=np.float64).flatten()
    n = min(len(x), len(y))
    if n < 64:
        return {
            "bpm": None,
            "r_peaks_rel": [],
            "pli_reduction_db": 0.0,
            "bw_reduction_db": 0.0,
            "hf_reduction_db": 0.0,
            "est_snr_in_db": 0.0,
            "est_snr_out_db": 0.0,
            "est_snr_gain_db": 0.0,
            "rms_in_mv": 0.0,
            "rms_out_mv": 0.0,
            "fft_freqs": [],
            "fft_in_db": [],
            "fft_out_db": [],
        }

    x = x[-n:]
    y = y[-n:]

    # Remove DC mean before FFT so 0 Hz bin doesn't smear <0.7 Hz band
    win = np.hanning(n)
    win_norm = np.sum(win ** 2) + 1e-12
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    px = (np.abs(np.fft.rfft((x - np.mean(x)) * win)) ** 2) / win_norm
    py = (np.abs(np.fft.rfft((y - np.mean(y)) * win)) ** 2) / win_norm

    def band_pow(p: np.ndarray, f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.sum(p[m])) + 1e-15

    bw_in = band_pow(px, 0.05, 0.70)
    bw_out = band_pow(py, 0.05, 0.70)
    pli_in = band_pow(px, 48.0, 52.0)
    pli_out = band_pow(py, 48.0, 52.0)
    hf_in = band_pow(px, 40.0, 64.0)
    hf_out = band_pow(py, 40.0, 64.0)

    qrs_in = band_pow(px, 2.0, 35.0)
    qrs_out = band_pow(py, 2.0, 35.0)

    noise_in = bw_in + pli_in + max(0.0, hf_in - pli_in)
    noise_out = bw_out + pli_out + max(0.0, hf_out - pli_out)

    est_snr_in = 10.0 * math.log10(qrs_in / (noise_in + 1e-15))
    est_snr_out = 10.0 * math.log10(qrs_out / (noise_out + 1e-15))

    # Rock-solid Heart Rate (BPM) & RR interval using 5-18 Hz QRS bandpass
    # (rejects both slow baseline drift and 50 Hz / EMG high-frequency fuzz)
    y_centered = y - np.median(y)
    y_qrs = _sosfiltfilt_float(QRS_BPF_SOS, y_centered)
    sq = y_qrs ** 2
    int_len = max(1, int(0.11 * fs))
    env = np.convolve(sq, np.ones(int_len) / int_len, mode="same")
    noise_floor = float(np.median(env))
    pk_thresh = max(3.0 * noise_floor, 0.35 * float(np.percentile(env, 98)), 1e-5)
    refractory = int(0.33 * fs)  # max 181 BPM
    peaks: List[int] = []
    last_pk = -refractory
    for i in range(1, len(env) - 1):
        if env[i] > env[i - 1] and env[i] >= env[i + 1]:
            if env[i] > pk_thresh and (i - last_pk) >= refractory:
                # Snap R-peak dot to local extremum on filtered ECG within +/-40ms
                w_lo = max(0, i - 5)
                w_hi = min(len(y_centered), i + 6)
                r_idx = w_lo + int(np.argmax(np.abs(y_centered[w_lo:w_hi])))
                peaks.append(r_idx)
                last_pk = i

    bpm: Optional[float] = None
    rr_ms: Optional[float] = None
    if len(peaks) >= 2:
        rr = np.diff(peaks) / fs
        valid_rr = rr[(rr >= 0.33) & (rr <= 1.8)]
        if len(valid_rr) > 0:
            med_rr = float(np.median(valid_rr))
            bpm = round(60.0 / med_rr, 1)
            rr_ms = round(med_rr * 1000.0, 0)

    fft_in_db = (10.0 * np.log10(px + 1e-12)).round(2).tolist()
    fft_out_db = (10.0 * np.log10(py + 1e-12)).round(2).tolist()

    return {
        "bpm": bpm,
        "rr_ms": rr_ms,
        "r_peaks_rel": peaks,
        "pli_reduction_db": round(10.0 * math.log10(pli_in / pli_out), 2),
        "bw_reduction_db": round(10.0 * math.log10(bw_in / bw_out), 2),
        "hf_reduction_db": round(10.0 * math.log10(hf_in / hf_out), 2),
        "est_snr_in_db": round(est_snr_in, 2),
        "est_snr_out_db": round(est_snr_out, 2),
        "est_snr_gain_db": round(est_snr_out - est_snr_in, 2),
        "rms_in_mv": round(float(np.sqrt(np.mean((x - np.mean(x)) ** 2))), 4),
        "rms_out_mv": round(float(np.sqrt(np.mean((y - np.mean(y)) ** 2))), 4),
        "ptp_out_mv": round(float(np.max(y) - np.min(y)), 3),
        "fft_freqs": np.round(freqs, 2).tolist(),
        "fft_in_db": fft_in_db,
        "fft_out_db": fft_out_db,
    }


def get_fpga_power_summary(
    power_rpt: Path = POWER_REPORT_PATH,
    util_rpt: Path = UTIL_REPORT_PATH,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "source": "Vivado 2018.2 Report (Pending Build)" if not power_rpt.exists() else "Vivado 2018.2 Post-Implementation (xc7z020)",
        "total_on_chip_power_w": None,
        "dynamic_power_w": None,
        "static_power_w": None,
        "ps7_power_w": None,
        "pl_power_w": None,
        "fclk_mhz": 20.0,
        "lut_used": None,
        "ff_used": None,
        "dsp_used": None,
        "bram_used": None,
    }
    if power_rpt.exists():
        txt = power_rpt.read_text(encoding="utf-8", errors="ignore")
        for label, key in [
            (r"Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", "total_on_chip_power_w"),
            (r"Dynamic \(W\)\s*\|\s*([0-9.]+)", "dynamic_power_w"),
            (r"Device Static \(W\)\s*\|\s*([0-9.]+)", "static_power_w"),
            (r"PS7\s*\|\s*([0-9.]+)", "ps7_power_w"),
        ]:
            m = re.search(label, txt)
            if m:
                summary[key] = float(m.group(1))
        if summary["dynamic_power_w"] is not None and summary["ps7_power_w"] is not None:
            summary["pl_power_w"] = round(max(0.0, summary["dynamic_power_w"] - summary["ps7_power_w"]), 4)
    if util_rpt.exists():
        utxt = util_rpt.read_text(encoding="utf-8", errors="ignore")
        for pat, key in [
            (r"Slice LUTs\*?\s*\|\s*(\d+)", "lut_used"),
            (r"Slice Registers\s*\|\s*(\d+)", "ff_used"),
            (r"DSPs\s*\|\s*(\d+)", "dsp_used"),
            (r"Block RAM Tile\s*\|\s*([0-9.]+)", "bram_used"),
        ]:
            m = re.search(pat, utxt)
            if m:
                summary[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    return summary


# ============================================================================
# 5. REAL PYNQ-Z2 HARDWARE LIVE DRIVER (AXI4-Lite + XADC + Hardware FIFO)
# ============================================================================
class LiveFpgaDriver:
    """Drives FPGA_LIVE/bitstream/ecg_live_system.bit on PYNQ-Z2 via MMIO."""

    def __init__(self, bitstream_path: Path = BITSTREAM_PATH) -> None:
        try:
            from pynq import MMIO, Overlay  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pynq package not available. Run on PYNQ-Z2 board or use simulation mode.") from exc

        if not bitstream_path.exists():
            raise FileNotFoundError(f"Live bitstream not found: {bitstream_path}")

        self.overlay = Overlay(str(bitstream_path))
        self.fclk0_mhz: float = 20.0
        try:
            from pynq.ps import Clocks  # type: ignore
            if abs(float(Clocks.fclk0_mhz) - 20.0) > 0.2:
                Clocks.fclk0_mhz = 20.0
                time.sleep(0.02)
            self.fclk0_mhz = round(float(Clocks.fclk0_mhz), 3)
            print(f"[FPGA-LIVE] Locked FCLK0 = {self.fclk0_mhz:.3f} MHz (128.0 Hz XADC, Low-Power)")
        except Exception:
            pass
        ip_names = [k for k in self.overlay.ip_dict.keys() if "ecg_live" in k]
        if not ip_names:
            raise RuntimeError(f"ecg_live_system IP not found in overlay: {list(self.overlay.ip_dict.keys())}")
        ip_desc = self.overlay.ip_dict[ip_names[0]]
        phys_addr = int(ip_desc["phys_addr"])
        addr_range = min(int(ip_desc.get("addr_range", 0x10000)), 0x10000)
        # Map at most 64 KB (registers only span 0x00..0x1C) so Linux mmap never fails with ENOMEM
        self.ctrl = MMIO(phys_addr, max(0x1000, addr_range))

        ver = self.ctrl.read(REG_VERSION)
        if ver != EXPECTED_LIVE_VERSION:
            raise RuntimeError(f"Unexpected live FPGA version 0x{ver:08X} (expected 0x{EXPECTED_LIVE_VERSION:08X})")

        self._en_bw = False
        self._en_pli = False
        self._en_ma = False
        self._arm_busy = True
        self._adc_mode = True
        self.dc_offset_u16 = 32768
        self.write_ctrl(en_bw=False, en_pli=False, en_ma=False, soft_rst=True, arm_busy=True, adc_mode=True)

    def write_ctrl(
        self,
        en_bw: Optional[bool] = None,
        en_pli: Optional[bool] = None,
        en_ma: Optional[bool] = None,
        soft_rst: bool = False,
        arm_busy: Optional[bool] = None,
        adc_mode: Optional[bool] = None,
    ) -> None:
        if en_bw is not None:
            self._en_bw = bool(en_bw)
        if en_pli is not None:
            self._en_pli = bool(en_pli)
        if en_ma is not None:
            self._en_ma = bool(en_ma)
        if arm_busy is not None:
            self._arm_busy = bool(arm_busy)
        if adc_mode is not None:
            self._adc_mode = bool(adc_mode)

        word = 0
        if self._en_bw:
            word |= CTRL_BIT_EN_BW
        if self._en_pli:
            word |= CTRL_BIT_EN_PLI
        if self._en_ma:
            word |= CTRL_BIT_EN_MA
        if soft_rst:
            word |= CTRL_BIT_SOFT_RST
        if self._arm_busy:
            word |= CTRL_BIT_ARM_BUSY
        if self._adc_mode:
            word |= CTRL_BIT_ADC_MODE
        self.ctrl.write(REG_CTRL, word)

    def set_dc_offset(self, dc_offset_u16: int) -> None:
        self.dc_offset_u16 = max(0, min(65535, int(dc_offset_u16)))
        self.ctrl.write(REG_DC_OFFSET, self.dc_offset_u16)

    def read_status(self) -> Dict[str, Any]:
        st_word = self.ctrl.read(REG_FIFO_STATUS)
        raw_u16 = (st_word >> 16) & 0xFFFF
        return {
            "fifo_count": st_word & 0x1FF,
            "fifo_empty": bool((st_word >> 9) & 1),
            "fifo_full": bool((st_word >> 10) & 1),
            "overflow": bool((st_word >> 11) & 1),
            "lo_plus": bool((st_word >> 12) & 1),
            "lo_minus": bool((st_word >> 13) & 1),
            "latest_raw_adc_u16": raw_u16,
            "latest_a0_volts": round((raw_u16 / 65520.0) * ADC_VREF_FULLSCALE_V, 4),
        }

    def pop_samples(self, max_items: int = 256) -> List[Dict[str, Any]]:
        st = self.read_status()
        n = min(max_items, st["fifo_count"])
        items: List[Dict[str, Any]] = []
        for _ in range(n):
            lo = self.ctrl.read(REG_FIFO_DATA_LO)
            hi = self.ctrl.read(REG_FIFO_DATA_HI)
            x_q15 = _s16(lo & 0xFFFF)
            y_q15 = _s16((lo >> 16) & 0xFFFF)
            raw_u16 = hi & 0xFFFF
            seq = (hi >> 16) & 0xFF
            flags = (hi >> 24) & 0xFF
            items.append({
                "x_q15": x_q15,
                "y_q15": y_q15,
                "raw_adc_u16": raw_u16,
                "a0_volts": (raw_u16 / 65520.0) * ADC_VREF_FULLSCALE_V,
                "seq": seq,
                "lo_plus": bool(flags & 0x01),
                "lo_minus": bool(flags & 0x02),
                "en_bw": bool(flags & 0x04),
                "en_pli": bool(flags & 0x08),
                "en_ma": bool(flags & 0x10),
            })
        return items

    def verify_pl_loopback(self, n_samples: int = 64) -> Dict[str, Any]:
        """
        Bit-exact hardware self-test using adc_mode=0 (AXI manual replay):
        Injects a known 50 Hz + 0.25 Hz test signal into the live PL biquads
        (5 cascaded biquad stages = 4 sample_en pipeline delay), reads back
        the PL FIFO, compares every aligned sample against StreamingBiquadChainSim,
        and restores live adc_mode=1.
        """
        pipe_delay = 4  # 5 cascaded biquad stages (2+1+2) => 4 inter-stage sample_en delays
        prev_bw, prev_pli, prev_ma = self._en_bw, self._en_pli, self._en_ma
        t = np.arange(n_samples) / FS_HZ
        test_x = [
            _sat16(int(round(6000 * math.sin(2 * math.pi * 1.5 * ti)
                             + 4000 * math.sin(2 * math.pi * 50.0 * ti)
                             + 3000 * math.sin(2 * math.pi * 0.25 * ti))))
            for ti in t
        ]

        sim = StreamingBiquadChainSim()
        expected_y = [sim.step_q15(xv, en_bw=True, en_pli=True, en_ma=True) for xv in test_x]

        self.write_ctrl(en_bw=True, en_pli=True, en_ma=True, soft_rst=True, arm_busy=True, adc_mode=False)
        for xv in test_x + [0] * pipe_delay:
            self.ctrl.write(REG_X_IN, int(xv) & 0xFFFF)

        popped = self.pop_samples(max_items=n_samples + pipe_delay + 16)
        hw_y = [p["y_q15"] for p in popped[pipe_delay : pipe_delay + n_samples]]

        # Restore live XADC streaming mode cleanly
        self.write_ctrl(en_bw=prev_bw, en_pli=prev_pli, en_ma=prev_ma, soft_rst=True, arm_busy=True, adc_mode=True)

        mismatches = sum(1 for a, b in zip(hw_y, expected_y) if a != b)
        return {
            "ok": (len(hw_y) == n_samples and mismatches == 0),
            "samples_tested": len(hw_y),
            "mismatches": mismatches,
            "pipeline_delay_samples": pipe_delay,
            "verdict": "BIT-EXACT MATCH WITH VERILOG RTL" if (len(hw_y) == n_samples and mismatches == 0) else "MISMATCH",
        }


# ============================================================================
# 6. LIVE SIMULATED STREAMER (For PC Verification Without Hardware Attached)
# ============================================================================
class SimulatedLiveStream:
    """
    Generates a continuous 128 Hz ECG stream (synthetic PQRST or replayed dataset .npz)
    with dynamic noise injection (BW, PLI 50Hz, EMG, MA, Lead-Off) and runs it
    through the exact bit-accurate StreamingBiquadChainSim + 1D-CNN + EMG Wavelet.
    """

    def __init__(self) -> None:
        self.biquad_sim = StreamingBiquadChainSim()
        self.sample_idx = 0
        self.noise_flags = {"BW": True, "PLI": True, "EMG": False, "MA": False}
        self.lead_off = False
        self.dataset_loop: Optional[np.ndarray] = None
        self.dataset_label: str = "Synthetic ECG + Injected Noise"
        self._noise_gen = None
        try:
            _ud = PROJECT_ROOT / "UNIFIED_DASHBOARD"
            if str(_ud) not in sys.path:
                sys.path.insert(0, str(_ud))
            from dash_utils.realistic_noise import RealisticNoiseGenerator  # type: ignore
            self._noise_gen = RealisticNoiseGenerator(fs=FS_HZ)
        except Exception:
            self._noise_gen = None
        self._load_default_clean_template()

    def _load_default_clean_template(self) -> None:
        clean_csv = PROJECT_ROOT / "filters" / "shared_data" / "16265_ECG1_clean.csv"
        if not clean_csv.exists():
            clean_csv = PROJECT_ROOT / "dataset" / "processed" / "16265_ECG1_clean.csv"
        if clean_csv.exists():
            try:
                import csv
                vals = []
                with open(clean_csv, "r", encoding="utf-8") as fh:
                    r = csv.DictReader(fh)
                    col = "ecg1_mV" if r.fieldnames and "ecg1_mV" in r.fieldnames else r.fieldnames[-1]
                    for row in r:
                        vals.append(float(row[col]))
                        if len(vals) >= 1280:
                            break
                if len(vals) >= 256:
                    arr = np.array(vals, dtype=np.float64)
                    arr = arr - np.median(arr)
                    pk = float(np.max(np.abs(arr)))
                    if pk > 1e-6:
                        arr = arr * (1.15 / pk)
                    self._clean_tpl = arr
                    return
            except Exception:
                pass
        # Synthetic fallback ECG heartbeat (72 BPM @ 128 Hz)
        t = np.arange(1280) / FS_HZ
        ecg = np.zeros_like(t)
        period = 60.0 / 72.0
        for beat_t in np.arange(0.3, t[-1], period):
            ecg += 0.12 * np.exp(-((t - (beat_t - 0.16)) / 0.035) ** 2)
            ecg -= 0.15 * np.exp(-((t - (beat_t - 0.025)) / 0.012) ** 2)
            ecg += 1.05 * np.exp(-((t - beat_t) / 0.014) ** 2)
            ecg -= 0.25 * np.exp(-((t - (beat_t + 0.028)) / 0.013) ** 2)
            ecg += 0.28 * np.exp(-((t - (beat_t + 0.22)) / 0.055) ** 2)
        self._clean_tpl = ecg

    def next_batch(self, n_samples: int, en_bw: bool, en_pli: bool, en_ma: bool) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(seed=(self.sample_idx + 12345))
        out: List[Dict[str, Any]] = []
        tpl_len = len(self._clean_tpl)

        for _ in range(n_samples):
            t = self.sample_idx / FS_HZ
            if self.lead_off:
                # Simulated electrode detach / sensor rail near 3.25V
                x_mv = 2.85 + 0.05 * rng.standard_normal()
            elif self.dataset_loop is not None:
                x_mv = float(self.dataset_loop[self.sample_idx % len(self.dataset_loop)])
            else:
                x_mv = float(self._clean_tpl[self.sample_idx % tpl_len])
                if self._noise_gen is not None:
                    x_mv += self._noise_gen.step(self.noise_flags)
                else:
                    if self.noise_flags.get("BW"):
                        x_mv += (0.28 + 0.16 * math.sin(2.0 * math.pi * 0.04 * t)) * math.sin(2.0 * math.pi * 0.21 * t)
                    if self.noise_flags.get("PLI"):
                        x_mv += 0.40 * (0.9 + 0.15 * math.sin(2.0 * math.pi * 0.13 * t)) * math.sin(2.0 * math.pi * 50.0 * t)
                    if self.noise_flags.get("EMG"):
                        env = 0.04 + 0.20 * max(0.0, math.sin(2.0 * math.pi * 0.37 * t))
                        x_mv += env * float(rng.standard_normal())
                    if self.noise_flags.get("MA"):
                        burst = math.exp(-(((t % 3.5) - 1.5) / 0.28) ** 2)
                        x_mv += burst * (0.65 * math.sin(2.0 * math.pi * 1.35 * t) + 0.15 * float(rng.standard_normal()))

            # Scale mV into Q1.15 using AD8232 fullscale (+/-3.0 mV with 1-bit PL headroom)
            x_q15 = _sat16(int(round((x_mv / DEFAULT_FULLSCALE_MV) * 32768.0)))
            y_q15 = self.biquad_sim.step_q15(x_q15, en_bw=en_bw, en_pli=en_pli, en_ma=en_ma)
            raw_u16 = max(0, min(65520, 32768 + (x_q15 * 2)))

            out.append({
                "x_q15": x_q15,
                "y_q15": y_q15,
                "raw_adc_u16": raw_u16,
                "a0_volts": round((raw_u16 / 65520.0) * ADC_VREF_FULLSCALE_V, 4),
                "seq": self.sample_idx & 0xFF,
                "lo_plus": self.lead_off,
                "lo_minus": self.lead_off,
                "en_bw": en_bw,
                "en_pli": en_pli,
                "en_ma": en_ma,
            })
            self.sample_idx += 1
        return out
