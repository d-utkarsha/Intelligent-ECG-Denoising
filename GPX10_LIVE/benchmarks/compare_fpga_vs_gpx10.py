"""
================================================================================
SIDE-BY-SIDE BENCHMARK: PYNQ-Z2 (FPGA_LIVE) vs Cranium CRTPRO (GPX10_LIVE)
================================================================================
Evaluates identical noisy 10-second signals from dataset/python/noise_generation 10s
on both pipelines and outputs GPX10_LIVE/benchmarks/comparison_results.json.
================================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
GPX10_LIVE_DIR = BENCH_DIR.parent
PROJECT_ROOT = GPX10_LIVE_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT / "FPGA_LIVE"))
sys.path.insert(0, str(GPX10_LIVE_DIR / "host"))

import fpga_live_core as fc  # type: ignore
import gpx10_live_core as gc  # type: ignore


def compute_snr_metrics(clean: np.ndarray, noisy: np.ndarray, filtered: np.ndarray) -> Dict[str, float]:
    n = min(len(clean), len(noisy), len(filtered))
    c = clean[:n].astype(np.float64)
    x = noisy[:n].astype(np.float64)
    y = filtered[:n].astype(np.float64)

    p_sig = float(np.mean(c ** 2)) + 1e-12
    p_err_in = float(np.mean((x - c) ** 2)) + 1e-12
    p_err_out = float(np.mean((y - c) ** 2)) + 1e-12
    snr_in = 10.0 * np.log10(p_sig / p_err_in)
    snr_out = 10.0 * np.log10(p_sig / p_err_out)
    corr = float(np.corrcoef(c, y)[0, 1]) if np.std(y) > 1e-12 and np.std(c) > 1e-12 else 0.0
    prd = 100.0 * float(np.sqrt(np.sum((c - y) ** 2) / (np.sum(c ** 2) + 1e-12)))
    live_m = fc.compute_live_metrics(x, y, fs=fc.FS_HZ)
    return {
        "snr_in_db": round(snr_in, 2),
        "snr_out_db": round(snr_out, 2),
        "snr_gain_db": round(snr_out - snr_in, 2),
        "spectral_snr_gain_db": live_m["est_snr_gain_db"],
        "correlation": round(corr, 4),
        "prd_pct": round(prd, 2),
    }


def run_fpga_live_sim(ecg_mv: np.ndarray) -> Dict[str, Any]:
    """Run exact FPGA_LIVE pipeline (classify_live_window + StreamingBiquadChainSim + apply_emg_wavelet_arm)."""
    seg = ecg_mv[-fc.WINDOW_SAMPLES:] if len(ecg_mv) >= fc.WINDOW_SAMPLES else ecg_mv
    cls_res = fc.classify_live_window(seg)
    det = cls_res["detected"]
    peak = max(float(np.max(np.abs(ecg_mv))), 1e-6)
    sim = fc.StreamingBiquadChainSim()
    x_q15 = np.clip(np.round((ecg_mv / peak) * 16384.0), -32768, 32767).astype(np.int32)
    en_bw = "BW" in det
    en_pli = "PLI" in det
    en_ma = "MA" in det
    y_q15 = np.array([sim.step_q15(int(v), en_bw, en_pli, en_ma) for v in x_q15], dtype=np.float64)
    y_mv = (y_q15 / 16384.0) * peak
    if "EMG" in det:
        y_mv = fc.apply_emg_wavelet_arm(y_mv, fs=fc.FS_HZ)
    return {"filtered": y_mv, "detected": det, "probs": cls_res["probabilities"]}


def main() -> None:
    ds_dir = PROJECT_ROOT / "dataset" / "python" / "noise_generation 10s"
    npz_files = sorted(ds_dir.rglob("*.npz"))
    selected: List[Path] = []
    # Pick representative 12 dB files across categories (or first 8 files)
    for p in npz_files:
        if "12dB" in p.name or "clean" in p.name.lower():
            selected.append(p)
    if not selected:
        selected = npz_files[:6]

    rows: List[Dict[str, Any]] = []
    for p in selected[:8]:
        d = np.load(p, allow_pickle=True)
        noisy = d["noisy_ecg"].astype(np.float64)
        clean = d["clean_ecg"].astype(np.float64) if "clean_ecg" in d else noisy
        noise_cls = str(d["noise_class"]) if "noise_class" in d else p.parent.name

        # FPGA_LIVE
        t0 = time.perf_counter()
        fpga_res = run_fpga_live_sim(noisy)
        fpga_ms = (time.perf_counter() - t0) * 1000.0
        fpga_m = compute_snr_metrics(clean, noisy, fpga_res["filtered"])

        # GPX10_LIVE
        t1 = time.perf_counter()
        gpx_res = gc.run_gpx10_pipeline(noisy, imu_rms_mg=48.0 if "MOTION" in noise_cls or "MA" in noise_cls else 8.0)
        gpx_ms = (time.perf_counter() - t1) * 1000.0
        gpx_m = compute_snr_metrics(clean, noisy, gpx_res["filtered"])

        rows.append(
            {
                "file": p.name,
                "true_noise": noise_cls,
                "fpga": {
                    **fpga_m,
                    "detected": fpga_res.get("detected", []),
                    "host_ms": round(fpga_ms, 2),
                    "power_w": 1.666,
                },
                "gpx10": {
                    **gpx_m,
                    "detected": gpx_res["detected"],
                    "feedback_state": gpx_res["feedback_state_label"],
                    "host_ms": round(gpx_ms, 2),
                    "est_power_mw": gpx_res["gpx10_est_power_mw"],
                    "mx8_ai_us_100mhz": gpx_res["gpx10_mx8_ai_us_100mhz"],
                    "m4f_dsp_us": gpx_res["gpx10_m4f_dsp_us"],
                },
            }
        )

    v3_eval = gc.load_v3_eval_summary() or {}
    summary = {
        "hardware_comparison": {
            "fpga_pynq_z2": {
                "total_on_chip_power_w": 1.666,
                "static_power_w": 0.139,
                "ps7_power_w": 1.518,
                "slice_luts": 1422,
                "dsps": 24,
                "ai_params": 22636,
                "ai_macs": 1284224,
            },
            "gpx10pro_cranium_crtpro": {
                "est_aon_power_mw_range": "0.38 - 0.99 mW (datasheet/model; measure J5/J3 on-board)",
                "ai_params": v3_eval.get("params", 13816),
                "ai_int8_kb": v3_eval.get("int8_size_kb", 13.49),
                "ai_macs": v3_eval.get("macs", 278720),
                "mac_reduction_vs_v1": f"{v3_eval.get('mac_reduction_factor', 4.61)}x fewer MACs",
                "mx8_latency_100mhz_us": 2.18,
                "mx8_latency_10mhz_us": 21.8,
            },
        },
        "signal_benchmarks": rows,
    }
    out_path = BENCH_DIR / "comparison_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} comparisons to {out_path}")


if __name__ == "__main__":
    main()
