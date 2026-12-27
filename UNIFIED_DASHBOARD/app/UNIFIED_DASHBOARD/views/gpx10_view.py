"""GPX10 Pro (Cranium CRTPRO) demo page.

Architecture shown left to right, exactly as the board runs it:
  raw ECG from the board's ADC (top scope)
    -> MX8 AI core classifies the last 3 s (v1 CNN: BW / EMG / PLI / MOTION)
    -> only the filters for the detected noises are switched on (cascade panel, right)
    -> filtered ECG as computed on the board (bottom scope)
Everything on this page comes from the board's telemetry (or a recording of it); nothing is re-filtered on the PC.
Previous versions of this page: gpx10_view.py.pre_rt (before real-time / thresholds), .pre_demo
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DASHBOARD_DIR.parent
GPX10_HOST_DIR = PROJECT_ROOT / "GPX10_LIVE" / "host"
RECORDINGS_DIR = PROJECT_ROOT / "GPX10_LIVE" / "recordings"
CHAIN_COEFFS_H = PROJECT_ROOT / "GPX10_LIVE" / "firmware_mx8" / "inc" / "ecg_chain_coeffs.h"
BENCH_JSON = PROJECT_ROOT / "GPX10_LIVE" / "benchmarks" / "comparison_results.json"

for p in (str(DASHBOARD_DIR), str(GPX10_HOST_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gpx10_live_core as gc  # type: ignore  # noqa: E402
from dash_utils import demo_common as dc  # type: ignore  # noqa: E402
from dash_utils.ui_theme import render_connection_health_strip  # type: ignore  # noqa: E402
from dash_utils import live_scope  # type: ignore  # noqa: E402
from dash_utils import live_compare  # type: ignore  # noqa: E402
from dash_utils import v4_classifier as v4c  # type: ignore  # noqa: E402

_V4_CAND = [PROJECT_ROOT / "GPX10_LIVE" / "ai" / "ecg_noise_classifier_gpx10_v4_mlp_weights.npz"]
if len(PROJECT_ROOT.parents) >= 2:
    _V4_CAND.append(PROJECT_ROOT.parents[1] / "GPX10_LIVE" / "ai" / "ecg_noise_classifier_gpx10_v4_mlp_weights.npz")
_V4_PATH = next((p for p in _V4_CAND if p.exists()), None)
_V4_W = v4c.load_v4_mlp_weights(_V4_PATH) if _V4_PATH is not None else None

# On-board MX8 classifier: models/ecg_noise_classifier_gpx10.h5 (v1), calibrated thresholds (packet key MA = MOTION)
MX8_THRESHOLDS = {"BW": 0.43, "EMG": 0.66, "PLI": 0.15, "MA": 0.17}
WINDOW_OPTIONS = [2, 3, 5, 10, 20, 30]                 # scope window, seconds
AI_PERIOD_OPTIONS = {"1 s": 1.0, "2 s": 2.0, "3 s": 3.0, "6 s": 6.0}   # MX8 cadence (board command P)

# Power model: duty-cycle estimate from the board's live telemetry. The datasheet gives no current figures, so the
# coefficients are typical values for an ultra-low-power Cortex-M4F class SoC (editable on the page); the AD8232
# figure is from its datasheet (170 uA typ at 3.3 V). Entered J5/J3 multimeter values replace the estimate.
POWER_MODEL_DEFAULT = {"static_mw": 0.10, "mw_per_mhz": 0.045, "adc_mw": 0.05, "afe_mw": 0.56}
BAUD_OPTIONS = [9600, 19200, 38400, 57600, 115200]
FIRMWARE_BAUD = 9600
OTHER_PORT = "Other (type it)…"

# filter-cascade rows (name, colour) used by the timeline and the report
STAGE_ROWS = [
    ("BW: HPF 0.5 Hz", dc.NOISE_COLOR["BW"]),
    ("MOTION: HPF 0.67 Hz", dc.NOISE_COLOR["MA"]),
    ("MOTION: IMU NLMS", "#F87171"),
    ("PLI: notch 50 Hz", dc.NOISE_COLOR["PLI"]),
    ("EMG: db6 wavelet", dc.NOISE_COLOR["EMG"]),
]


def _mask_active(mask: int) -> Dict[str, bool]:
    return {
        "BW: HPF 0.5 Hz": bool(mask & gc.FILTER_BIT_BW),
        "MOTION: HPF 0.67 Hz": bool(mask & gc.FILTER_BIT_MA),
        "MOTION: IMU NLMS": bool(mask & gc.FILTER_BIT_IMU_NLMS),
        "PLI: notch 50 Hz": bool(mask & (gc.FILTER_BIT_PLI | gc.FILTER_BIT_PLI_WIDE)),
        "EMG: db6 wavelet": bool(mask & gc.FILTER_BIT_EMG),
    }


def _mask_detected(mask: int) -> List[str]:
    out = []
    if mask & gc.FILTER_BIT_BW:
        out.append("BW")
    if mask & gc.FILTER_BIT_EMG:
        out.append("EMG")
    if mask & (gc.FILTER_BIT_PLI | gc.FILTER_BIT_PLI_WIDE):
        out.append("PLI")
    if mask & gc.FILTER_BIT_MA:
        out.append("MA")
    return out


def _stages(mask: int, probs: Dict[str, float]) -> List[Dict[str, Any]]:
    wide = bool(mask & gc.FILTER_BIT_PLI_WIDE)
    return [
        {"name": "ADC offset removal", "spec": "1st-order DC blocker, 0.05 Hz (keeps baseline wander)", "always": True},
        {"name": "Baseline wander filter", "spec": "High-pass 0.5 Hz, 2nd-order IIR", "noise": "BW",
         "on": bool(mask & gc.FILTER_BIT_BW), "prob": probs.get("BW")},
        {"name": "Motion artifact filter", "spec": "High-pass 0.67 Hz, 2nd-order IIR (replaces 0.5 Hz)", "noise": "MA",
         "on": bool(mask & gc.FILTER_BIT_MA), "prob": probs.get("MA")},
        {"name": "IMU motion canceller", "spec": "1-tap NLMS vs MC3419 accelerometer (motion + IMU moving)", "noise": "MA",
         "on": bool(mask & gc.FILTER_BIT_IMU_NLMS)},
        {"name": "Power-line filter", "spec": "Notch 50 Hz, " + ("wide Q4 (closed-loop)" if wide else "Q12"), "noise": "PLI",
         "on": bool(mask & (gc.FILTER_BIT_PLI | gc.FILTER_BIT_PLI_WIDE)), "prob": probs.get("PLI")},
        {"name": "Muscle noise filter", "spec": "db6 wavelet, 2 levels, garrote shrinkage, QRS protected (312 ms window)", "noise": "EMG",
         "on": bool(mask & gc.FILTER_BIT_EMG), "prob": probs.get("EMG")},
    ]


# ------------------------------------------------------------------------------------------------
# filter signal delay of the active cascade, from the firmware's own coefficient header
# ------------------------------------------------------------------------------------------------
_COEFFS: Optional[Dict[str, np.ndarray]] = None


def _coeffs() -> Dict[str, np.ndarray]:
    global _COEFFS
    if _COEFFS is None:
        _COEFFS = {}
        try:
            txt = CHAIN_COEFFS_H.read_text(encoding="utf-8")
            for name, body in re.findall(r"static const float (ECG_\w+)\[\d+\]\[5\] = \{(.*?)\};", txt, re.S):
                rows = re.findall(r"\{([^{}]*)\}", body)
                _COEFFS[name] = np.array([[float(v.strip().rstrip("f")) for v in r.split(",")] for r in rows])
        except OSError:
            pass
    return _COEFFS


def _group_delay_ms(mask: int, f_hz: float = 10.0, fs: float = 128.0) -> float:
    from scipy import signal as sg
    c = _coeffs()
    names = []
    if mask & gc.FILTER_BIT_MA:
        names.append("ECG_HP_ALT")
    elif mask & gc.FILTER_BIT_BW:
        names.append("ECG_HP_BASE")
    if mask & gc.FILTER_BIT_PLI_WIDE:
        names.append("ECG_NOTCH_ALT")
    elif mask & gc.FILTER_BIT_PLI:
        names.append("ECG_NOTCH_BASE")
    total = 0.0
    for nm in names:
        if nm not in c:
            continue
        for b0, b1, b2, a1, a2 in c[nm]:
            _, gd = sg.group_delay(([b0, b1, b2], [1.0, a1, a2]), w=[f_hz], fs=fs)
            total += float(gd[0])
    return total / fs * 1000.0


# ------------------------------------------------------------------------------------------------
# serial client (one per process, survives browser refresh)
# ------------------------------------------------------------------------------------------------


@st.cache_resource
def _registry() -> Dict[str, Any]:
    return {"client": None}


def _client_for(port: str, baud: int) -> gc.GPX10LiveStreamClient:
    reg = _registry()
    c = reg.get("client")
    if c is None or getattr(c, "core_version", 0) < gc.LIVE_CORE_VERSION or c.port != port or c.baudrate != baud:
        if c is not None:
            c.stop()
        c = gc.GPX10LiveStreamClient(port=port, baudrate=baud, max_samples=int(max(WINDOW_OPTIONS) * 128 + 256))
        reg["client"] = c
    return c


def _power_estimate(perf: Dict[str, Any], pm: Dict[str, float]) -> Optional[Dict[str, float]]:
    """Live chip power estimate (mW) from the measured boost duty (PERF boost=) and the MX8 clock."""
    if "boost_pct" not in perf:
        return None
    duty = float(perf["boost_pct"]) / 100.0
    f_boost = float(perf.get("ai_clk_mhz") or 48.0)
    f_base = float(perf.get("clk_mhz") or 1.0)                             # 4 MHz with the db6 EMG firmware
    cpu = pm["mw_per_mhz"] * (f_base * (1.0 - duty) + f_boost * duty)     # main loop never sleeps: base clock always busy
    core = pm["static_mw"] + cpu + pm["adc_mw"]
    ai_s = perf.get("ai_us", 0) / 1e6
    return {"core_mw": core, "board_mw": core + pm["afe_mw"], "cpu_mw": cpu, "duty": duty, "f_base": f_base,
            "boost_mw": pm["mw_per_mhz"] * f_boost, "e_ai_mj": pm["mw_per_mhz"] * f_boost * ai_s}


def _perf_summary(perf: Dict[str, Any], mask: int, baud: int, p_chip_mw: Optional[float], fd: int = 0) -> Dict[str, Any]:
    tick_us = 1e6 / 128.0
    adc_ms = perf.get("adc_us", 0) / 1000.0
    main_ms = perf.get("main_us", 0) / 1000.0
    out: Dict[str, Any] = {"have_perf": "adc_us" in perf, "have_ai": "ai_us" in perf}
    out["fd_ms"] = fd * 1000.0 / 128.0                       # db6 EMG stage: whole output delayed by fd samples
    out["filter_delay_ms"] = _group_delay_ms(mask) + out["fd_ms"]
    out["clk_mhz"] = float(perf.get("clk_mhz") or 1.0)
    out["pkt_wait_ms"] = 8.5 * 1000.0 / 128.0                  # a sample waits ~half a 16-sample packet
    out["uart_ms"] = 81 * 10 * 1000.0 / max(baud, 1)          # 81-byte packet, 8N1
    out["onboard_ms"] = adc_ms + main_ms
    out["e2e_ms"] = out["onboard_ms"] + out["filter_delay_ms"] + out["pkt_wait_ms"] + out["uart_ms"]
    out.update(adc_ms=adc_ms, main_ms=main_ms, chain_ms=perf.get("chain_us", 0) / 1000.0,
               chain_max_ms=perf.get("chain_max_us", 0) / 1000.0, adc_max_ms=perf.get("adc_max_us", 0) / 1000.0,
               load_pct=float(perf.get("load_pct", 0.0)), uart_bps=float(perf.get("uart_bps", 0.0)),
               adc_duty=(perf.get("adc_us", 0) / tick_us) if perf.get("adc_us") else 0.0)
    ai_s = perf.get("ai_us", 0) / 1e6
    period = float(perf.get("ai_period_s", 0.0)) or (2.0 + ai_s)
    out.update(ai_s=ai_s, ai_cycles=perf.get("ai_cycles", 0), ai_clk_mhz=perf.get("ai_clk_mhz"), ai_period_s=period,
               ai_decision_s=3.0 + ai_s, ai_duty=(ai_s / period) if period > 0 else 0.0)
    out["p_chip_mw"] = p_chip_mw
    out["energy_ai_mj"] = (p_chip_mw * ai_s) if (p_chip_mw and ai_s) else None
    return out


def _hr_bpm(filt: np.ndarray, seq: np.ndarray, fs: float) -> Optional[float]:
    """Heart rate from the board-filtered ECG of the last 12 s. R-R intervals are taken only inside gap-free runs
    (the board pauses sampling during each AI inference), so a pause never counts as a long beat."""
    from scipy import signal as sg
    n = min(len(filt), int(12 * fs))
    if n < int(3 * fs):
        return None
    x = np.asarray(filt[-n:], dtype=np.float64)
    sq = np.asarray(seq[-n:]) if len(seq) >= n else np.arange(n)
    b, a = sg.butter(2, [5.0, 18.0], btype="bandpass", fs=fs)
    rr: List[float] = []
    cuts = [0] + [int(i) + 1 for i in np.where(np.diff(sq) != 1)[0]] + [n]
    for s0, s1 in zip(cuts, cuts[1:]):
        if s1 - s0 < int(1.2 * fs):
            continue
        seg = x[s0:s1]
        e = np.abs(sg.filtfilt(b, a, seg - np.median(seg), padlen=min(3 * max(len(a), len(b)), len(seg) - 1)))
        pk, _ = sg.find_peaks(e, height=0.45 * np.percentile(e, 99.5), distance=int(0.33 * fs))
        rr.extend((np.diff(pk) / fs).tolist())
    rr_a = np.array([r for r in rr if 0.3 < r < 2.0])
    if len(rr_a) < 3 or np.std(rr_a) / np.mean(rr_a) > 0.35:
        return None
    return 60.0 / float(np.median(rr_a))


def _about_expander() -> None:
    with st.expander(":material/info: About the signal path, filters and AI model", expanded=False):
        st.toggle("Show the AI pauses on the time axis (grey bands)", value=False, key="gpx_show_pauses",
                  help="While the MX8 AI core runs (~0.34 s per decision) the ADC cannot sample: it shares the AON "
                       "sequencer with the AI core. By default the scopes show the samples back to back, the way the "
                       "board's filters process them. Switch on to see the true time axis with the pauses.")
        st.markdown(
            "**Raw ECG** = AD8232 heart-rate monitor front end (instrumentation amplifier with its own analog band-pass, "
            "about 0.5–40 Hz on the module), sampled by the board's 12-bit SAR ADC on channel 6 at 128 Hz "
            "(4 conversions averaged). No digital filter is applied to it. The electrodes' own signal before the "
            "AD8232 is not wired to the ADC on this board, which is why the raw trace already looks clean.\n\n"
            "**Board filters** (switched by the AI, cross-faded over 32 samples): DC blocker 0.05 Hz (always) · "
            "BW: high-pass 0.5 Hz 2nd order · MOTION: high-pass 0.67 Hz 2nd order (was 1 Hz 4th order, which "
            "distorted the QRS) + IMU NLMS when the accelerometer moves > 35 mg · PLI: notch 50 Hz Q12 (wide Q4) · "
            "EMG: **db6 wavelet denoiser** (streaming: 96-sample window every 16 samples, 2 levels, non-negative garrote at "
            "the universal threshold, noise level from the median of the detail coefficients, QRS complexes protected). "
            "The board's filtered output is delayed by a constant 312 ms (40 samples) so the wavelet can see both sides of "
            "each sample; the page re-aligns it with the raw trace.\n\n"
            "**Why not 'straight from the electrodes'?** On this board the electrodes go only into the AD8232 module; its "
            "output is what reaches the ADC. The raw trace is therefore the closest possible to the electrodes (no digital "
            "processing at all). A truly unfiltered electrode signal needs a different front end wired to the ADC "
            "(e.g. an instrumentation amplifier with right-leg drive and no band-pass, such as an ADS1292/ADS1298 or AD8232's "
            "IA output tapped before its filter).")
        st.markdown(
            "**v1 — `PV/models/ecg_noise_classifier_gpx10.h5`**, compiled with gpxCLITool for the MX8 AI core "
            "(Keras 1D-CNN, input 384 samples = 3 s at 128 Hz, 4 sigmoid outputs BW / EMG / PLI / MOTION, "
            "calibrated thresholds 0.43 / 0.66 / 0.15 / 0.17). The board classifies the last 3 s every 1–6 s (selectable).\n\n"
            "The **v3** model in `GPX10_LIVE/ai` was evaluated against it on both test sets (22 Dec) and was not used:")
        st.dataframe(
            {"Model": ["v1 (on the board)", "v1 (on the board)", "v3 (GPX10_LIVE/ai)", "v3 (GPX10_LIVE/ai)"],
             "Test set": ["v1 test, 472 windows", "v3 patient-disjoint, 1680", "v1 test, 472 windows", "v3 patient-disjoint, 1680"],
             "BW acc %": [94.7, 56.3, 88.8, 50.8], "EMG acc %": [98.3, 56.2, 18.2, 44.5],
             "PLI acc %": [100.0, 57.8, 100.0, 98.3], "MOTION acc %": [94.7, 58.9, 8.9, 75.4],
             "All 4 correct %": [91.1, 9.8, 3.2, 16.1]},
            hide_index=True, width="stretch")
        st.caption("v1 on the board itself (472 windows, MX8 fixed point): BW 95.1 · EMG 98.3 · PLI 100 · MOTION 94.3 · all-4 90.9 %. "
                   "Neither model generalises to unseen patients (v3 test set), so v1 is the better choice for this demo. "
                   "Script: gpx_compile/compare_v1_v3.py")


# ------------------------------------------------------------------------------------------------
# live data for the fixed scope component (served by dash_utils.live_scope from its own thread)
# ------------------------------------------------------------------------------------------------
_LIVE: Dict[str, Any] = {"client": None, "pm": dict(POWER_MODEL_DEFAULT), "p_chip": None, "baud": FIRMWARE_BAUD,
                         "freeze": False, "last": None, "hr_t": 0.0, "hr": None, "p_ser": [], "l_ser": [], "perf_n": -1}


SYNC_OPTIONS = {"Off (lowest latency)": 0, "1 s": 128, "1.5 s": 192, "2 s": 256, "2.5 s": 320}
_NOISE_FILTER = {1: 1 | 8, 2: 2, 4: 4 | 16, 8: 8}     # test-noise bit -> filter bits that remove it (BW: 0.5 or 0.67 Hz HPF)


def _sync_timing(snap: Dict[str, Any]) -> Dict[str, Any]:
    """[sync] Measured on the board's own sample counter: when each injected noise started / stopped, when the AI
    switched its filter on / off, and the share of noisy samples that were actually filtered by the right filter.
    Filters process the sample from L samples ago (sync delay), so a sample's filter mask is the one L samples later."""
    hist, ev = snap.get("hist") or [], snap.get("noise_events") or []
    L = int((snap.get("sync") or {}).get("L") or 0)
    if len(hist) < 8 or not ev:
        return {"L": L}
    seq = np.array([h["seq"] for h in hist], dtype=np.int64)
    mask = np.array([h["mask"] for h in hist], dtype=np.int64)
    es = np.array([e[0] for e in ev], dtype=np.int64); eb = np.array([e[1] for e in ev], dtype=np.int64)
    k = np.searchsorted(es, seq, side="right") - 1
    truth = np.where(k >= 0, eb[np.clip(k, 0, None)], -1)            # -1 = before the first known scene
    sh = int(round(L / 16.0))                                          # hist holds one entry per 16-sample packet
    applied = np.concatenate([mask[sh:], np.full(sh, -1)]) if sh else mask.copy()
    ok = (truth >= 0) & (applied >= 0)
    cover, onset, offset = {}, [], []
    for b, fb in _NOISE_FILTER.items():
        sel = ok & ((truth & b) != 0)
        if sel.sum() >= 4:
            cover[{1: "BW", 2: "EMG", 4: "PLI", 8: "MA"}[b]] = round(100.0 * float(((applied[sel] & fb) != 0).mean()))
    for j in range(len(es)):                                           # per scene change: AI reaction time
        s0, s1 = es[j], (es[j + 1] if j + 1 < len(es) else None)
        new = int(eb[j]) & ~(int(eb[j - 1]) if j else 0)
        gone = (int(eb[j - 1]) if j else 0) & ~int(eb[j])
        for b in (1, 2, 4, 8):
            fb = _NOISE_FILTER[b]
            win = (seq >= s0) & ((seq < s1) if s1 is not None else True)
            if new & b:
                hit = np.nonzero(win & ((mask & fb) != 0))[0]
                if len(hit): onset.append((seq[hit[0]] - s0) / 128.0)
            if gone & b:
                off = np.nonzero(win & ((mask & fb) == 0))[0]
                if len(off): offset.append((seq[off[0]] - s0) / 128.0)
    return {"L": L, "cover": cover,
            "onset_s": round(float(np.median(onset)), 2) if onset else None, "n_on": len(onset),
            "offset_s": round(float(np.median(offset)), 2) if offset else None, "n_off": len(offset)}


def _live_payload(q: Dict[str, str]) -> Dict[str, Any]:
    import time as _t
    if _LIVE.get("freeze") and _LIVE.get("last"):
        return dict(_LIVE["last"], status="Frozen: switch off 'Freeze' to continue", live=False)
    client = _LIVE.get("client")
    if client is None:
        return {"live": False, "status": "not connected"}
    win = max(2, min(30, int(q.get("w", "5"))))
    snap = client.poll()
    fd_now = int(snap.get("fd") or 40)     # board output delay in samples (db6 window + filter sync delay)
    n_show = int(win * 128) + 256 + fd_now  # window + display lag + margin, so the left edge is always filled
    rl = snap.get("raw_latest") or {"raw_q15": snap["raw_q15"], "seq": snap["seq"]}
    al = snap.get("aligned") or {"raw_q15": snap["raw_q15"], "filtered": snap["filtered"], "seq": snap["seq"]}
    rseq_all = np.asarray(rl["seq"]).astype(np.int64)
    raw, rseq = np.asarray(rl["raw_q15"])[-n_show:], rseq_all[-n_show:]
    filt = np.asarray(al["filtered"], dtype=np.float64) / 1.5 * 16384.0
    fseq = np.asarray(al["seq"]).astype(np.int64)
    show_pauses = bool(_LIVE.get("show_pauses"))
    if not show_pauses and len(rseq_all) > 1:
        # Join the samples across the AI pauses, exactly as the board's filters see them: x = sample count, not slot
        lost = np.concatenate([[0], np.cumsum(np.clip(np.diff(rseq_all) - 1, 0, None))])
        comp_all = rseq_all - lost
        rseq = comp_all[-n_show:]
        fseq_x = comp_all[np.clip(np.searchsorted(rseq_all, fseq), 0, len(rseq_all) - 1)]
    else:
        fseq_x = fseq
    meta = snap.get("meta") or {}
    mask = int(meta.get("mask", 0))
    lo = bool(meta.get("lo_plus")) or bool(meta.get("lo_minus"))
    now = _t.monotonic()
    if now - _LIVE["hr_t"] > 1.0:                          # heart rate once a second
        _LIVE["hr_t"] = now
        _LIVE["hr"] = (_hr_bpm(filt, fseq, 128.0) if (len(filt) > 3 * 128 and len(fseq) == len(filt) and not lo) else None)
    perf_raw = snap.get("perf") or {}
    perf = _perf_summary(perf_raw, mask, int(_LIVE["baud"]), _LIVE["p_chip"], int(snap.get("fd", 0)))
    pw = _power_estimate(perf_raw, _LIVE["pm"])
    p_chip = _LIVE["p_chip"]
    p_show = p_chip if p_chip else (pw["core_mw"] if pw else None)
    pn = int(perf_raw.get("n_lines", 0) or 0) or len(snap.get("ai_hist") or [])
    if perf["have_perf"] and (pn != _LIVE["perf_n"] or not _LIVE["p_ser"]):    # one point per new board report
        _LIVE["perf_n"] = pn
        if p_show:
            _LIVE["p_ser"] = (_LIVE["p_ser"] + [round(p_show, 4)])[-60:]
        _LIVE["l_ser"] = (_LIVE["l_ser"] + [round(perf["e2e_ms"], 1)])[-60:]
    detected = _mask_detected(mask)
    out = {
        "live": bool(client.running),
        "raw_seq": rseq.astype(int).tolist(), "raw": raw.astype(int).tolist(),
        "filt_seq": fseq_x[-n_show:].astype(int).tolist(), "filt": np.round(filt[-n_show:]).astype(int).tolist(),
        # [sync] both scopes lag by the board's output delay, so raw noise, AI label and filtered result line up
        "delay_s": 0.6 + max(0, fd_now - 40) / 128.0 + (0.25 if fd_now > 40 else 0.0), "show_pauses": show_pauses,
        "bpm": _LIVE["hr"],
        "bpm_note": "leads off" if lo else ("R peaks in the filtered ECG (last 12 s)" if _LIVE["hr"] else "finding R peaks…"),
        "power": ({"mw": p_show, "series": _LIVE["p_ser"],
                   "note": (f"measured J5 + J3" if p_chip else
                            f"chip est. · CPU {pw['f_base']:g} MHz · MX8 48 MHz {pw['duty'] * 100:.1f} % of time · +AD8232 {pw['board_mw']:.2f} mW")}
                  if p_show else None),
        "latency": ({"ms": perf["e2e_ms"], "series": _LIVE["l_ser"],
                     "note": f"board {perf['onboard_ms']:.1f} ms + filter delay {perf['filter_delay_ms']:.0f} ms + "
                             f"packet/UART {perf['pkt_wait_ms'] + perf['uart_ms']:.0f} ms"} if perf["have_perf"] else None),
        "filt_note": (("filters on: " + ", ".join(dc.NOISE_SHORT[d] for d in detected)) if detected
                      else "no noise detected → all noise filters bypassed")
                     + (f" · aligned with raw (board output lags {perf['fd_ms']:.0f} ms)" if perf["fd_ms"] else ""),
        "status": (f"{snap['n_samples']} samples · " + ("grey bands = sampling paused while the MX8 AI core runs" if show_pauses else
                   "samples shown back to back across the 0.34 s AI pauses, as the board's filters process them")
                   + (f" · error: {snap['error']}" if snap.get("error") else "")),
    }
    thr_b = snap.get("thr") or {}
    gap_n, per_n = int(thr_b.get("G", 0)), int(thr_b.get("P", 0))
    out["ours"] = {
        "power_mw": p_show, "board_mw": (pw["board_mw"] if (pw and not p_chip) else None), "power_measured": bool(p_chip),
        "latency_ms": perf["e2e_ms"] if perf["have_perf"] else None,
        "onboard_ms": perf["onboard_ms"] if perf["have_perf"] else None,
        "ai_ms": perf["ai_s"] * 1000.0 if perf["have_ai"] else None,
        "ai_period_s": perf["ai_period_s"] if perf["have_ai"] else None,
        "cpu_pct": perf["load_pct"] if perf["have_perf"] else None, "clk_mhz": perf["clk_mhz"],
        "kept_pct": (100.0 * per_n / (per_n + gap_n)) if per_n else None,
        "bpm": _LIVE["hr"], "fs": 128,
    }
    out["noise"] = snap.get("noise") or {}
    out["probs"] = {k: round(float(v), 3) for k, v in (meta.get("probs") or {}).items()}
    out["mask"] = mask
    out["timing"] = _sync_timing(snap)
    _LIVE["timing"] = out["timing"]
    _LIVE["last"] = out
    return out


def _ours_payload(q: Dict[str, str]) -> Dict[str, Any]:
    """Comparison window feed: only our live metrics, taken from the scopes' latest payload (no extra board poll)."""
    last = _LIVE.get("last")
    if not last or "ours" not in last:
        last = _live_payload({"w": "2"})
    return {"ours": last.get("ours"), "live": last.get("live")}


# ------------------------------------------------------------------------------------------------
# page
# ------------------------------------------------------------------------------------------------


def render_gpx10_view() -> None:
    cfg = dc.load_settings()
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    with st.container(border=True):
        m1, m2 = st.columns([1.3, 2.7], vertical_alignment="center")
        with m1:
            mode = st.segmented_control("Source", ["Live board", "Replay a recording"], default="Live board",
                                        key="gpx_src", width="stretch") or "Live board"
        with m2:
            st.caption("Raw ECG from the board → MX8 AI classifies the noise → only the matching filters switch on "
                       "→ filtered ECG. All values come from the board's own telemetry.")

        c = st.columns([1.6, 0.9, 0.75, 0.75, 0.9, 0.9, 0.8], vertical_alignment="bottom")
        if mode == "Live board":
            ports = gc.describe_serial_ports()
            labels = [f"{d['device']} — {d['desc']}" + ("  ✓ GPX10 board" if d["board"] else "") for d in ports] + [OTHER_PORT]
            devs = [d["device"] for d in ports] + [OTHER_PORT]
            # remembered port if it exists on this PC, else the detected CP210x board port, else the first port
            cands = [cfg.get("gpx_port"), os.environ.get("GPX10_PORT"), gc.guess_board_port()]
            want = next((p for p in cands if p and p in devs), None)
            idx = devs.index(want) if want else (0 if ports else devs.index(OTHER_PORT))
            with c[0]:
                sel = st.selectbox("COM port", labels, index=idx, key="gpx_port_sel",
                                   help="The GPX10 board appears as 'Silicon Labs CP210x USB to UART Bridge'. "
                                        "On another laptop pick that entry; the choice is remembered.")
                port = devs[labels.index(sel)]
                if port == OTHER_PORT:
                    port = st.text_input("Port name", value=cfg.get("gpx_port") or "COM3", key="gpx_port_txt").strip()
            with c[1]:
                b_def = int(cfg.get("gpx_baud", FIRMWARE_BAUD))
                baud = st.selectbox("Baud rate", BAUD_OPTIONS, index=BAUD_OPTIONS.index(b_def) if b_def in BAUD_OPTIONS else 0,
                                    key="gpx_baud_sel", help=f"The demo firmware sends at {FIRMWARE_BAUD} baud. Change this only "
                                                            "for a firmware built for another rate.")
        else:
            recs = sorted(RECORDINGS_DIR.glob("*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
            with c[0]:
                if not recs:
                    st.warning("No recordings yet: connect the board and press Record.")
                    return
                rec = st.selectbox("Recording", recs, format_func=lambda p: f"{p.name}  ({p.stat().st_size // 1024} KB)",
                                   key="gpx_rec_sel")
            port, baud = gc.REPLAY_PREFIX + str(rec), FIRMWARE_BAUD
            with c[1]:
                st.caption("Plays back in real time, looping.")
        dc.save_settings(**({"gpx_port": port, "gpx_baud": int(baud)} if mode == "Live board" else {}))
        client = _client_for(port, int(baud))
        run_every = 1.0 if client.running else None
        with c[2]:
            if st.button("Connect" if mode == "Live board" else "Play", type="primary", width="stretch", key="gpx_conn"):
                client.stop()
                if mode == "Live board" and hasattr(client, "set_test_noise"):
                    client.set_test_noise(False)   # start clean (N,0): raw AD8232 ECG only until switch flipped OFF
                client.start()
                st.rerun()
        with c[3]:
            if st.button("Stop", width="stretch", key="gpx_stop"):
                client.stop_recording()
                client.stop()
                st.rerun()
        with c[4]:
            if mode == "Live board":
                rec_on = st.toggle("Record", value=client._rec_file is not None, key="gpx_rec",
                                   help="Saves the board's raw byte stream to GPX10_LIVE/recordings/ (replayable).")
                if rec_on and client._rec_file is None and client.running:
                    client.start_recording(str(RECORDINGS_DIR / f"session_{_dt.datetime.now():%Y%m%d_%H%M%S}.bin"))
                elif not rec_on and client._rec_file is not None:
                    client.stop_recording()
        with c[5]:
            win_s = float(st.select_slider("Window (s)", WINDOW_OPTIONS, value=int(cfg.get("gpx_win_s", 5))
                                           if int(cfg.get("gpx_win_s", 5)) in WINDOW_OPTIONS else 5, key="gpx_win_s"))
            dc.save_settings(gpx_win_s=int(win_s))
        with c[6]:
            st.toggle("Freeze", value=False, key="gpx_freeze", help="Hold the scopes and cards to look at a beat. "
                      "The board keeps running; switch off to continue live.")

        # ---- AI settings: live fragment so the sliders themselves glide in real time when Auto is ON ----
        @st.fragment(run_every=run_every)
        def _ai_controls() -> None:
            cfg_now = dc.load_settings() if hasattr(dc, "load_settings") else cfg
            a = st.columns([1.25, 0.8, 0.8, 0.8, 0.8, 1.0, 1.1], vertical_alignment="bottom")
            with a[0]:
                auto = st.toggle(
                    "AI picks thresholds automatically",
                    value=bool(cfg_now.get("gpx_thr_auto2", False)),
                    key="gpx_thr_auto",
                    help="On: the sliders below move automatically in real time as the board adapts thresholds "
                         "(0.18..0.72) from previous classifications. Off: you set fixed thresholds manually.",
                )
            tb_ai = (client.poll().get("thr") or {}) if client.running else {}
            prev_auto = bool(st.session_state.get("_gpx_prev_auto", auto))
            for i, k in enumerate(gc.CLASS_NAMES):
                s_key = f"gpx_thr_{k}"
                if auto and "T" in tb_ai and i < len(tb_ai["T"]):
                    st.session_state[s_key] = float(round(min(0.95, max(0.05, tb_ai["T"][i] / 100.0)), 2))
                elif (prev_auto and not auto) or (s_key not in st.session_state):
                    st.session_state[s_key] = float(cfg_now.get(s_key, MX8_THRESHOLDS[k]))
            st.session_state["_gpx_prev_auto"] = bool(auto)
            thr_ui: Dict[str, float] = {}
            for i, k in enumerate(gc.CLASS_NAMES):
                with a[1 + i]:
                    thr_ui[k] = st.slider(
                        dc.NOISE_SHORT[k] + (" (auto)" if auto else ""),
                        0.05,
                        0.95,
                        step=0.01,
                        key=f"gpx_thr_{k}",
                        disabled=auto,
                    )
            with a[5]:
                per_lbl = st.selectbox(
                    "AI runs every",
                    list(AI_PERIOD_OPTIONS),
                    index=list(AI_PERIOD_OPTIONS).index(cfg_now.get("gpx_ai_every", "2 s"))
                    if cfg_now.get("gpx_ai_every", "2 s") in AI_PERIOD_OPTIONS
                    else 1,
                    key="gpx_ai_every",
                    help="How often the AI classifies the last 3 s of ECG.",
                )
            _sw = getattr(client, "_sync_want", None) if mode == "Live board" else None
            _lbl_of = {v: k for k, v in SYNC_OPTIONS.items()}
            if _sw is not None and _sw in _lbl_of and st.session_state.get("gpx_sync") != _lbl_of[_sw]:
                st.session_state["gpx_sync"] = _lbl_of[_sw]
            with a[6]:
                st.selectbox(
                    "Filters follow the AI",
                    list(SYNC_OPTIONS),
                    index=list(SYNC_OPTIONS).index(cfg_now.get("gpx_sync", "2 s"))
                    if cfg_now.get("gpx_sync", "2 s") in SYNC_OPTIONS
                    else 3,
                    key="gpx_sync",
                    on_change=lambda: (
                        dc.save_settings(gpx_sync=st.session_state["gpx_sync"]),
                        client.set_sync_delay(SYNC_OPTIONS[st.session_state["gpx_sync"]])
                        if (mode == "Live board" and hasattr(client, "set_sync_delay"))
                        else None,
                    ),
                    help="The AI needs ~1.5-3 s of noise before it names it. With a sync delay the board filters the "
                         "samples the AI decided on (output delayed by that much), so a noise burst is filtered from its "
                         "first sample to its last. Off: lowest latency.",
                )
            thr_send = thr_ui if not auto else {k: float(cfg_now.get(f"gpx_thr_{k}", MX8_THRESHOLDS[k])) for k in gc.CLASS_NAMES}
            if not auto:
                dc.save_settings(gpx_thr_auto2=False, gpx_ai_every=per_lbl, **{f"gpx_thr_{k}": v for k, v in thr_ui.items()})
            else:
                dc.save_settings(gpx_thr_auto2=True, gpx_ai_every=per_lbl)
            if mode == "Live board" and hasattr(client, "set_sync_delay") and _sw is None:
                _saved = cfg_now.get("gpx_sync", "2 s")
                client.set_sync_delay(SYNC_OPTIONS.get(_saved, 256))
            if mode == "Live board":
                client.set_ai_config(auto, thr_send, AI_PERIOD_OPTIONS[per_lbl]) if (
                    client._want != {"A": int(auto), "M": [int(round(100 * thr_send[k])) for k in gc.CLASS_NAMES],
                                     "P": int(round(AI_PERIOD_OPTIONS[per_lbl] * 128))}
                ) else None

        _ai_controls()

        with st.expander(":material/bolt: Power estimate settings / multimeter values", expanded=False):
            st.caption("Without a meter the page estimates power from the board's live duty cycle (CPU at its base clock, 4 MHz, MX8 boost at "
                       "48 MHz for the measured share of time, ADC, AD8232 front end). Coefficients are typical values, not "
                       "datasheet figures for this chip. For a measured value remove jumper J5 (core) / J3 (IO + analog) / "
                       "J2 (board), put a multimeter in series, and enter mW = mA × V: it replaces the estimate.")
            pc = st.columns(7)
            pm = {}
            for i, (k, lab, mx) in enumerate([("static_mw", "Static (mW)", 5.0), ("mw_per_mhz", "Active mW / MHz", 1.0),
                                              ("adc_mw", "ADC (mW)", 2.0), ("afe_mw", "AD8232 (mW)", 5.0)]):
                with pc[i]:
                    pm[k] = st.number_input(lab, 0.0, mx, float(cfg.get(f"gpx_pm_{k}", POWER_MODEL_DEFAULT[k])), 0.005,
                                            format="%.3f", key=f"gpx_pm_{k}")
            with pc[4]:
                j5 = st.number_input("Core J5 (mW)", 0.0, 5000.0, float(cfg.get("gpx_j5", 0.0)), 0.01, key="gpx_j5")
            with pc[5]:
                j3 = st.number_input("IO + analog J3 (mW)", 0.0, 5000.0, float(cfg.get("gpx_j3", 0.0)), 0.01, key="gpx_j3")
            with pc[6]:
                j2 = st.number_input("Board J2 (mW)", 0.0, 20000.0, float(cfg.get("gpx_j2", 0.0)), 0.1, key="gpx_j2")
            dc.save_settings(gpx_j5=j5, gpx_j3=j3, gpx_j2=j2, **{f"gpx_pm_{k}": v for k, v in pm.items()})
        _about_expander()

    # ---- tiny test-noise switch, pinned to the bottom-left corner of the page -------------------------------------
    if mode == "Live board":
        st.html("<style>.st-key-gpx_noise_fab{position:fixed;left:10px;bottom:8px;z-index:1000;width:auto!important;"
                "opacity:.45;transform:scale(.72);transform-origin:bottom left}"
                ".st-key-gpx_noise_fab:hover{opacity:1}</style>")
        # ON (default) = pure raw AD8232 ECG shown & filtered (N,0).
        # OFF          = realistic test noise added to raw & filtered out by AI + cascade (N,1).
        if getattr(client, "_noise_want", None) is None and hasattr(client, "set_test_noise"):
            client.set_test_noise(False)                     # safe default: N,0 (raw ECG only)
        shared_clean = not bool(getattr(client, "_noise_want", False))
        if st.session_state.get("gpx_clean_sw") != shared_clean:
            st.session_state["gpx_clean_sw"] = shared_clean
        with st.container(key="gpx_noise_fab"):
            st.toggle(
                "noise",
                key="gpx_clean_sw",
                label_visibility="collapsed",
                on_change=lambda: client.set_test_noise(not bool(st.session_state.get("gpx_clean_sw"))),
                help="ON = show & filter pure raw AD8232 ECG (N,0). OFF = add realistic noise (PLI + BW/EMG/MA) & filter it (N,1).",
            )

    gpx_ai_opts = ["v1 (MX8 on-board)"] + (["v4_mlp_dsp40 (on-board / PC preview)"] if _V4_W is not None else [])
    _fw_det = client.poll().get("fw_model") if client.running else None
    if _fw_det == "v4" and len(gpx_ai_opts) > 1:
        st.session_state["gpx_ai_mode"] = gpx_ai_opts[1]
    elif _fw_det == "v1":
        st.session_state["gpx_ai_mode"] = gpx_ai_opts[0]
    elif "gpx_ai_mode" not in st.session_state:
        st.session_state["gpx_ai_mode"] = gpx_ai_opts[0]
    gpx_ai_mode = st.segmented_control(
        "AI model view (auto-synced to board firmware)",
        options=gpx_ai_opts,
        key="gpx_ai_mode",
        help="Automatically switches to v4 or v1 based on the running GPX10 firmware telemetry (you can also preview manually when idle).",
    ) or gpx_ai_opts[0]

    p_chip = (j5 + j3) if (j5 + j3) > 0 else None
    # settings the live-data server (another thread) needs; updated on every page run
    _LIVE.update(client=client, pm=dict(pm), p_chip=p_chip, baud=int(baud), freeze=bool(st.session_state.get("gpx_freeze")),
                 show_pauses=bool(st.session_state.get("gpx_show_pauses", False)))
    port_http = live_scope.register("gpx", _live_payload)
    live_scope.register("gpx_ours", _ours_payload)

    # ---- live hardware status strip + automatic AI model detection (1x/s) --------
    @st.fragment(run_every=run_every)
    def _hw_strip() -> None:
        s_top = client.poll()
        render_connection_health_strip(gc.evaluate_live_hardware_status(s_top))
        fw_live = s_top.get("fw_model")
        if fw_live == "v4":
            st.caption("Board firmware detected: **v4_mlp_dsp40** (pure-C Cortex-M4F, `db4` 125 ms delay, 0 dropped samples) — AI model view synced to **v4**.")
        elif fw_live == "v1":
            st.caption("Board firmware detected: **v1** (48 MHz MX8 AI core, `db6` 312.5 ms delay) — AI model view synced to **v1**.")

    _hw_strip()

    # ---- top bar (BPM · power · latency) + both ECG scopes: one fixed component that pulls data 4x/s itself,
    #      so the scopes scroll smoothly and are never re-drawn by Streamlit -------------------------------------
    st.iframe(live_scope.scope_html(port_http, "gpx", win_s), height=668)

    # ---- live comparison window: pick a device, our numbers update every second (no page reloads) ---------------
    with st.expander(":material/compare_arrows: Live comparison with other ECG technology (choose a device)", expanded=True):
        st.iframe(live_compare.compare_html(port_http, "gpx_ours"), height=760)

    @st.fragment(run_every=run_every)
    def _live() -> None:
        snap = client.poll()
        if not client.running and snap["n_samples"] == 0:
            st.info(("Click **Connect** to stream from the board." if mode == "Live board" else "Click **Play** to replay the recording.")
                    + (f"  \nLast error: `{snap['error']}`" if snap.get("error") else ""))
            return
        hw = gc.evaluate_live_hardware_status(snap)
        if snap["error"]:
            st.error(f"Serial error on `{client.port}`: {snap['error']}. Close any other program using the port "
                     "(serial monitor, another dashboard), press Stop, then Connect.")
        if snap["n_samples"] < 32:
            st.caption(f"Waiting for data… last received: `{snap.get('last_raw_line') or 'nothing yet'}`")
            return

        fs = gc.resolve_live_fs(snap)
        al = snap.get("aligned") or {}
        raw_q = np.asarray(al.get("raw_q15", snap["raw_q15"]), dtype=np.float64)
        filt_q = np.asarray(al.get("filtered", snap["filtered"]), dtype=np.float64) / 1.5 * 16384.0     # back to ADC counts
        seq = np.asarray(al.get("seq", snap["seq"]))
        seq = seq if len(seq) == len(raw_q) else None
        meta = snap["meta"] or {}
        mask = int(meta.get("mask", 0))
        probs = dict(meta.get("probs", {}))
        lo = bool(meta.get("lo_plus")) or bool(meta.get("lo_minus"))
        detected = _mask_detected(mask)
        perf = _perf_summary(snap.get("perf") or {}, mask, int(client.baudrate), p_chip, int(snap.get("fd", 0)))
        hist = [{"t": h["t"], "probs": h["probs"], "active": _mask_active(h["mask"])} for h in snap["hist"]]
        ai_hist = snap.get("ai_hist") or []
        hr = _hr_bpm(filt_q, seq if seq is not None else np.arange(len(filt_q)), fs) if not lo else None
        fw_model = snap.get("fw_model")
        is_v4_fw = (fw_model == "v4") or bool(perf.get("have_ai") and (perf.get("ai_clk_mhz") or 48.0) <= 8.0 and (snap.get("perf") or {}).get("boost_pct", 1.0) == 0.0)
        if fw_model in ("v1", "v4"):
            want_opt = gpx_ai_opts[1] if (fw_model == "v4" and len(gpx_ai_opts) > 1) else gpx_ai_opts[0]
            if st.session_state.get("gpx_ai_mode") != want_opt:
                st.session_state["gpx_ai_mode"] = want_opt
                st.rerun()
        fw_tag = "board v4 C-M4F" if is_v4_fw else "board v1 MX8"
        if gpx_ai_mode.startswith("v4") and _V4_W is not None and len(raw_q) >= 384 and not lo and not is_v4_fw:
            p4 = v4c.predict_v4_mlp(raw_q[-384:], _V4_W)
            t4 = _V4_W["thresholds"]
            d4 = [c for i, c in enumerate(["BW", "EMG", "PLI", "MA"]) if p4[i] >= t4[i]]
            with st.container(border=True):
                st.markdown(
                    "**v4_mlp_dsp40 shadow check (PC preview, 4,736 MACs — 271× fewer than v1)** · "
                    f"v4 detects: **{', '.join(d4) or 'clean'}** | "
                    f"BW={p4[0]:.2f} EMG={p4[1]:.2f} PLI={p4[2]:.2f} MA={p4[3]:.2f} "
                    f"*({fw_tag}: {', '.join(detected) or 'clean'})*"
                )
        if lo:
            st.warning("Leads off (LO+/LO- high): the AD8232 sees no body signal, so the AI and filters run on noise. "
                       "Attach RA / LA / RL pads to see a real ECG.", icon=":material/warning:")
        if snap.get("replay"):
            st.caption(f"Replaying `{Path(client.port[len(gc.REPLAY_PREFIX):]).name}` (recorded board data).")

        thr_b = snap.get("thr") or {}
        thr_now = ({k: v / 100.0 for k, v in zip(gc.CLASS_NAMES, thr_b["T"])} if "T" in thr_b else dict(MX8_THRESHOLDS))
        pw = _power_estimate(snap.get("perf") or {}, pm)
        p_show = p_chip if p_chip else (pw["core_mw"] if pw else None)
        gap = int(thr_b.get("G", 0)); per = int(thr_b.get("P", 0))
        kept = (100.0 * per / (per + gap)) if per else None
        mode_txt = ("auto (learned)" if thr_b.get("A") else "manual") if thr_b else "calibrated defaults"

        # ---- AI decision + cascade, activity timeline -----------------------------------------------
        left, right = st.columns([1.0, 1.35])
        with left:
            with st.container(border=True):
                head = ("AI: " + ", ".join(dc.NOISE_NAME[d] for d in detected)) if detected else "AI: clean signal"
                st.markdown(f"**② {head}**")
                st.plotly_chart(dc.plot_prob_bars(probs, thr_now), width="stretch", key="gpx_bars", config={"displayModeBar": False})
                pend = "  · sending new settings…" if snap.get("thr_pending") and not snap.get("replay") else ""
                st.caption("Board is using: **" + " · ".join(f"{dc.NOISE_SHORT[k]} {thr_now[k]:.2f}" for k in gc.CLASS_NAMES)
                           + f"** ({mode_txt}){pend}")
                if ai_hist:
                    age = max(0.0, _dt.datetime.now().timestamp() - ai_hist[-1]["t"])
                    st.caption(f"MX8 result #{ai_hist[-1]['n']} · {age:.0f} s ago · dotted line = threshold")
                tm = _LIVE.get("timing") or {}
                if tm.get("cover"):
                    st.caption("Timing (test noise, board sample clock): AI switched the filter on "
                               + (f"**{tm['onset_s']:.1f} s** after a noise started" if tm.get("onset_s") is not None else "–")
                               + (f", off {tm['offset_s']:.1f} s after it stopped" if tm.get("offset_s") is not None else "")
                               + f" · filter sync delay {tm['L'] / 128:.1f} s · noisy samples filtered by the right filter: "
                               + ", ".join(f"{dc.NOISE_SHORT.get(k, k)} {v}%" for k, v in tm["cover"].items()))
                else:
                    st.caption("Before the first MX8 result the board uses its spectral (Goertzel) estimate.")
        with right:
            with st.container(border=True):
                dc.render_cascade(_stages(mask, probs), "Raw ECG (ADC ch6, 128 Hz)", "Filtered ECG → UART")
        with st.container(border=True):
            st.markdown("**Noise and filter activity over time**")
            st.plotly_chart(dc.plot_activity_timeline(hist, thr_now, STAGE_ROWS, window_s=120.0),
                            width="stretch", key="gpx_tl", config={"displayModeBar": False})

        # ---- comparison ----------------------------------------------------------------------------
        measured = _measured_rows(perf, p_chip, pw)
        with st.expander(":material/analytics: Signal quality vs other denoising methods (benchmark, 12 dB noise)", expanded=False):
            _render_signal_benchmarks()

        # ---- details: measured performance --------------------------------------------------------------
        with st.expander(":material/speed: Detailed performance (measured on the board)", expanded=False):
            if not perf["have_perf"]:
                st.caption("Waiting for the first PERF line (sent every 2 s).")
            else:
                k = st.columns(3)
                k[0].metric("CPU busy", f"{perf['load_pct']:.0f} %", f"of each 7.8 ms sample tick @ {perf['clk_mhz']:g} MHz",
                            delta_color="off", border=True)
                k[1].metric("AI decision", f"every {perf['ai_period_s']:.1f} s" if perf["have_ai"] else "waiting…",
                            f"inference {perf['ai_s'] * 1000:.0f} ms @ {perf['ai_clk_mhz'] or '?'} MHz" if perf["have_ai"] else "",
                            delta_color="off", border=True)
                k[2].metric("ECG samples kept", f"{kept:.0f} %" if kept else "—",
                            f"{gap} samples paused per AI run" if per else "", delta_color="off", border=True,
                            help="The ADC shares the always-on sequencer with the MX8 AI core, so sampling pauses while it runs.")
                d1, d2, d3 = st.columns(3)
                d1.markdown("**Latency**\n"
                            f"- ADC sample: **{perf['adc_ms']:.2f} ms** (max {perf['adc_max_ms']:.2f})\n"
                            f"- Filter cascade: **{perf['chain_ms']:.2f} ms**/sample (max {perf['chain_max_ms']:.1f}, once per 16 samples for the wavelet)\n"
                            f"- All on-board work: **{perf['main_ms']:.2f} ms**/sample\n"
                            f"- Filter signal delay: **{perf['filter_delay_ms']:.0f} ms** (db6 window {perf['fd_ms']:.0f} ms + IIR at 10 Hz)\n"
                            f"- Packet wait + UART @ {client.baudrate}: **{perf['pkt_wait_ms'] + perf['uart_ms']:.0f} ms**")
                d2.markdown("**AI (MX8 core)**\n" + (
                    f"- Inference: **{perf['ai_s'] * 1000:.0f} ms** ({perf['ai_cycles'] / 1e6:.2f} M cycles @ {perf['ai_clk_mhz']} MHz)\n"
                    f"- Decision latency: **{perf['ai_decision_s']:.1f} s** (3 s window + inference)\n"
                    f"- New decision every **{perf['ai_period_s']:.1f} s**\n"
                    + (f"- Thresholds ({mode_txt}): " + " · ".join(f"{dc.NOISE_SHORT[k]} {thr_now[k]:.2f}" for k in gc.CLASS_NAMES) + "\n")
                    + (("- Learned normal level: " + " · ".join(f"{dc.NOISE_SHORT[k]} {f / 100:.2f}±{d / 100:.2f}"
                        for k, f, d in zip(gc.CLASS_NAMES, thr_b["F"], thr_b.get("D", [0] * 4)))) if "F" in thr_b else "")
                    if perf["have_ai"] else "- waiting for the first result"))
                life = (675.0 / p_show) if p_show else None
                d3.markdown("**Power**\n" + (
                    f"- Chip: **{p_show:.2f} mW** ({'measured' if p_chip else 'estimated'})\n" if p_show else "- Chip: waiting\n")
                    + (f"- MX8 inference energy: **{pw['e_ai_mj']:.3f} mJ** (est.)\n- MX8 share of time: **{pw['duty'] * 100:.1f} %**\n" if pw else "")
                    + (f"- CR2032 coin cell (225 mAh × 3 V): **{life:.0f} h**\n" if life else "")
                    + (f"- Whole board (J2): **{j2:.1f} mW**\n" if j2 else "")
                    + f"- UART: **{perf['uart_bps']:.0f} B/s** of {client.baudrate / 10:.0f} B/s")
            log = snap.get("cmd_log") or []
            if log:
                st.caption("Board commands: " + " · ".join(log[-3:]))

        kpis = [
            ("Heart rate", f"{hr:.0f} bpm" if hr else "—", "R peaks in the board-filtered ECG"),
            ("AI inference (MX8)", f"{perf['ai_s'] * 1000:.0f} ms" if perf["have_ai"] else "—", "DWT cycle counter on the board"),
            ("AI decision interval", f"{perf['ai_period_s']:.1f} s" if perf["have_ai"] else "—", "time between MX8 results"),
            ("AI thresholds", mode_txt + ": " + " / ".join(f"{thr_now[k]:.2f}" for k in gc.CLASS_NAMES), "BW / EMG / PLI / MOTION"),
            ("Sensor → screen latency", f"{perf['e2e_ms']:.0f} ms" if perf["have_perf"] else "—", "measured on-board + filter delay + UART"),
            ("CPU busy", f"{perf['load_pct']:.0f} %" if perf["have_perf"] else "—", f"measured on the board @ {perf['clk_mhz']:g} MHz"),
            ("Chip power", (f"{p_show:.2f} mW" if p_show else "—"), "multimeter J5 + J3" if p_chip else "estimate from live duty cycle"),
            ("ECG samples kept", f"{kept:.0f} %" if kept else "—", "sampling pauses during each AI inference"),
            ("Leads", "OFF" if lo else "connected", "AD8232 LO+/LO- pins"),
            ("Test noise injected", "yes" if (snap.get("noise") or {}).get("on") else "no",
             "board-generated test noise added before the AI and filters"),
        ]
        events = [{"t": e["t"], "probs": e["probs"], "what": _event_text(e)} for e in snap.get("events", [])]

        def _make() -> Dict[str, Any]:
            return dc.build_report("GPX10 Pro (Cranium CRTPRO)", fs, raw_q, filt_q, seq, hist,
                                   thr_now, STAGE_ROWS, kpis, detected, _stages(mask, probs), events,
                                   [dict({"Measured here": "yes"}, **r) for r in measured]
                                   + [dict(r, **{"Measured here": "no (reference)"}) for r in dc.REFERENCE_ROWS],
                                   scale=1.0, units="ADC counts")

        with st.container(border=True):
            st.markdown("**:material/description: Diagnostic report** — signals, AI decisions, filter changes, metrics and comparison")
            dc.render_report_buttons("gpx_report", _make)

    _live()


def _event_text(e: Dict[str, Any]) -> str:
    a, b = _mask_active(e["from"] or 0), _mask_active(e["to"])
    on = [k for k in b if b[k] and not a[k]]
    off = [k for k in b if a[k] and not b[k]]
    if e["from"] is None:
        return "start: " + (", ".join(k for k in b if b[k]) or "all noise filters off")
    return "; ".join(x for x in (("ON " + ", ".join(on)) if on else "", ("OFF " + ", ".join(off)) if off else "") if x) or "no change"


def _measured_rows(perf: Dict[str, Any], p_chip: Optional[float], pw: Optional[Dict[str, float]] = None) -> List[Dict[str, str]]:
    pwr = (f"{p_chip:.2f} mW (J5+J3, measured)" if p_chip else
           (f"≈{pw['core_mw']:.2f} mW chip, ≈{pw['board_mw']:.2f} mW with AD8232 (live estimate)" if pw else "waiting for PERF"))
    return [
        {"Platform": "GPX10 Pro — this board (MX8 AI core + Cortex-M4F)",
         "AI on device": "Yes: v1 CNN on the MX8 core (1.28 M MACs), thresholds manual or self-learning",
         "Inference time": f"{perf['ai_s'] * 1000:.0f} ms @ {perf['ai_clk_mhz']} MHz, every {perf['ai_period_s']:.1f} s" if perf["have_ai"] else "waiting",
         "Signal latency": f"{perf['e2e_ms']:.0f} ms sensor→screen ({perf['onboard_ms']:.1f} ms on-board)" if perf["have_perf"] else "waiting",
         "Power (active)": pwr,
         "Adaptive filtering": "Yes: only the filters for detected noises are on",
         "Source": "measured live on this board (DWT cycle counter, PERF/MX8/THR telemetry)"},
        {"Platform": "PYNQ-Z2 FPGA (Zynq-7020) — this project's FPGA build",
         "Measured here": "project (FPGA page / report)",
         "AI on device": "Yes: CNN in Python on the ARM Cortex-A9", "Inference time": "AI + loop 22.97 ms (live run)",
         "Signal latency": "PL filter 5 biquads per sample (µs)", "Power (active)": "1666 mW on-chip (Vivado power report)",
         "Adaptive filtering": "Yes: PL filter stages enabled by the AI",
         "Source": "FPGA_LIVE/bitstream/power_report.rpt; technical report §9"},
    ]


def _render_signal_benchmarks() -> None:
    """Offline benchmark of both cascades on the same noisy records (GPX10_LIVE/benchmarks/comparison_results.json)."""
    try:
        d = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.caption("Benchmark file not found: GPX10_LIVE/benchmarks/comparison_results.json")
        return
    rows = []
    for r in d.get("signal_benchmarks", []):
        name = r["file"].replace("16265_ECG1_", "").replace("_12dB.npz", "").replace("MIXED_", "").replace("_", " + ")
        g, f = r.get("gpx10", {}), r.get("fpga", {})
        rows.append({"Noise added (12 dB)": name,
                     "GPX10 SNR gain dB": g.get("snr_gain_db"), "FPGA SNR gain dB": f.get("snr_gain_db"),
                     "GPX10 correlation": g.get("correlation"), "FPGA correlation": f.get("correlation"),
                     "GPX10 PRD %": g.get("prd_pct"), "FPGA PRD %": f.get("prd_pct")})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        mg = np.mean([r["GPX10 SNR gain dB"] for r in rows]); mf = np.mean([r["FPGA SNR gain dB"] for r in rows])
        pg = np.mean([r["GPX10 PRD %"] for r in rows]); pf = np.mean([r["FPGA PRD %"] for r in rows])
        st.caption(f"Mean over {len(rows)} records (MIT-BIH NSR 16265 + synthetic noise at 12 dB): SNR gain GPX10 {mg:+.1f} dB vs "
                   f"FPGA {mf:+.1f} dB · PRD GPX10 {pg:.1f} % vs FPGA {pf:.1f} % (lower = less distortion). Higher correlation = "
                   "closer to the clean ECG. Offline run of each platform's cascade (benchmarks/compare_fpga_vs_gpx10.py), "
                   "not a live measurement. Typical published targets for wearable ECG denoising: PRD < 10–20 %, correlation > 0.95.")
