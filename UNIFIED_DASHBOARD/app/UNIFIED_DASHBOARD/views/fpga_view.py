"""PYNQ-Z2 FPGA demo page: same layout as the GPX10 page.

  raw ECG from the PYNQ-Z2 XADC (top)  ->  CNN classifier on the ARM Cortex-A9  ->  only the PL filter
  stages (and the ARM EMG wavelet) for the detected noises are enabled (cascade, right)  ->  filtered ECG (bottom)

Data come from FPGA_LIVE/arm_live_server.py: on the board (Live) or the same server's simulator started
inside this dashboard (no board needed). Previous version of this page: fpga_view.py.pre_demo
Bugs fixed 22 Dec: the old page polled /api/state on port 5000 (server has /snapshot on 5050) and read
field names the server never sent, so Live mode could not show data.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DASHBOARD_DIR.parent
FPGA_LIVE_DIR = PROJECT_ROOT / "FPGA_LIVE"

for p in (str(DASHBOARD_DIR), str(FPGA_LIVE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fpga_live_core as fc  # type: ignore  # noqa: E402
from dash_utils import demo_common as dc  # type: ignore  # noqa: E402
from dash_utils.fpga_stream import DEFAULT_PYNQ_URL, FPGALiveStreamClient  # type: ignore  # noqa: E402

SIM_PORT = 5051
SIM_URL = f"http://127.0.0.1:{SIM_PORT}"

STAGE_ROWS = [
    ("BW: PL HPF 0.5 Hz", dc.NOISE_COLOR["BW"]),
    ("PLI: PL notch 50 Hz", dc.NOISE_COLOR["PLI"]),
    ("MOTION: PL HPF 1 Hz", dc.NOISE_COLOR["MA"]),
    ("EMG: ARM db6 wavelet", dc.NOISE_COLOR["EMG"]),
]


def _active(en: Dict[str, bool]) -> Dict[str, bool]:
    return {"BW: PL HPF 0.5 Hz": bool(en.get("BW")), "PLI: PL notch 50 Hz": bool(en.get("PLI")),
            "MOTION: PL HPF 1 Hz": bool(en.get("MA")), "EMG: ARM db6 wavelet": bool(en.get("EMG"))}


def _stages(en: Dict[str, bool], probs: Dict[str, float]) -> List[Dict[str, Any]]:
    return [
        {"name": "XADC 128 Hz + DC offset", "spec": "256× oversampled XADC, REG_DC_OFFSET midpoint removal (PL)", "always": True},
        {"name": "Baseline wander filter", "spec": "PL: high-pass 0.5 Hz, 4th-order DF2T Q1.15", "noise": "BW",
         "on": bool(en.get("BW")), "prob": probs.get("BW")},
        {"name": "Power-line filter", "spec": "PL: notch 50 Hz, Q35", "noise": "PLI", "on": bool(en.get("PLI")), "prob": probs.get("PLI")},
        {"name": "Motion artifact filter", "spec": "PL: high-pass 1.0 Hz, 4th-order DF2T Q1.15", "noise": "MA",
         "on": bool(en.get("MA")), "prob": probs.get("MA")},
        {"name": "Muscle noise filter", "spec": "ARM: db6 level-6 wavelet, QRS-masked", "noise": "EMG",
         "on": bool(en.get("EMG")), "prob": probs.get("EMG")},
    ]


@st.cache_resource
def _registry() -> Dict[str, Any]:
    return {"client": None, "sim": False}


def _client_for(url: str) -> FPGALiveStreamClient:
    reg = _registry()
    c = reg.get("client")
    if c is None or c.base_url != url.rstrip("/"):
        if c is not None:
            c.stop()
        c = FPGALiveStreamClient(base_url=url, poll_interval_s=0.5)
        reg["client"] = c
    return c


def _ensure_simulator() -> None:
    """Run FPGA_LIVE/arm_live_server.py's simulation engine inside this process (once)."""
    reg = _registry()
    if reg.get("sim"):
        return
    import arm_live_server as srv  # type: ignore
    srv.start_background_server(host="127.0.0.1", port=SIM_PORT, use_hw=False)
    reg["sim"] = True


def _event_text(e: Dict[str, Any]) -> str:
    a, b = _active(e["from"] or {}), _active(e["to"])
    on = [k for k in b if b[k] and not a[k]]
    off = [k for k in b if a[k] and not b[k]]
    if e["from"] is None:
        return "start: " + (", ".join(k for k in b if b[k]) or "all noise filters off")
    return "; ".join(x for x in (("ON " + ", ".join(on)) if on else "", ("OFF " + ", ".join(off)) if off else "") if x) or "no change"


def render_fpga_view() -> None:
    cfg = dc.load_settings()
    power = fc.get_fpga_power_summary()
    total_w = float(power.get("total_on_chip_power_w") or 1.666)
    ps7_w = float(power.get("ps7_power_w") or 1.518)
    pl_w = power.get("pl_power_w")
    luts, dsps = power.get("lut_used") or 1422, power.get("dsp_used") or 24

    with st.container(border=True):
        m1, m2, m3 = st.columns([1.25, 1.35, 1.75], vertical_alignment="center")
        with m1:
            mode = st.segmented_control("Source", ["Live PYNQ-Z2 board", "Simulator on this PC"], default="Live PYNQ-Z2 board",
                                        key="fpga_src", width="stretch") or "Live PYNQ-Z2 board"
        with m2:
            fpga_model = st.segmented_control(
                "AI model",
                options=["v1 (tested)", "v4_mlp_dsp40"],
                default="v1 (tested)",
                key="fpga_ai_model",
                width="stretch",
                help="v1 = tested default. v4_mlp_dsp40 = 271x fewer MACs, PC-evaluated (untested on hardware yet).",
            ) or "v1 (tested)"
        with m3:
            st.caption("XADC 128 Hz → AI classifier (v1 or v4 preview) → AI-gated PL filters + ARM wavelet → filtered ECG.")
        c = st.columns([2.0, 0.75, 0.75, 0.9, 0.8], vertical_alignment="bottom")
        if mode == "Live PYNQ-Z2 board":
            with c[0]:
                url = st.text_input("Board server URL", value=cfg.get("fpga_url", DEFAULT_PYNQ_URL), key="fpga_url",
                                    help="PYNQ-Z2 default: http://192.168.2.99:5050 (start arm_live_server.py on the board first; "
                                         "set this laptop's Ethernet to 192.168.2.1 / 255.255.255.0).").strip()
            dc.save_settings(fpga_url=url)
        else:
            url = SIM_URL
            with c[0]:
                st.caption("Runs FPGA_LIVE/arm_live_server.py in simulation mode inside this dashboard "
                           "(bit-accurate PL filter model + the same CNN). Inject noises below.")
        client = _client_for(url)
        with c[1]:
            if st.button("Connect" if mode.startswith("Live") else "Start", type="primary", width="stretch", key="fpga_conn"):
                if not mode.startswith("Live"):
                    _ensure_simulator()
                client.stop()
                client.start()
                st.rerun()
        with c[2]:
            if st.button("Stop", width="stretch", key="fpga_stop"):
                client.stop()
                st.rerun()
        with c[3]:
            win_s = float(st.select_slider("Window (s)", [2, 3, 5, 10, 20, 30], value=5, key="fpga_win_s",
                                           help="Seconds shown; limited by how much the board server sends."))
        with c[4]:
            st.toggle("Auto-refresh", value=True, key="fpga_tick")

        want_model = "v4_mlp_dsp40" if fpga_model.startswith("v4") else "v1"
        if client.running:
            cur_cfg = client.poll().get("config") or {}
            if cur_cfg.get("ai_model") != want_model:
                client.post("/control", {"ai_model": want_model})

        if not mode.startswith("Live"):
            st.caption("Simulator uses thorough 50 Hz PLI + randomly varying practical BW drift, bursty EMG, and non-stationary MA.")
            nc = st.columns(5, vertical_alignment="bottom")
            sim_cfg = (client.poll().get("config") or {}) if client.running else {}
            cur = sim_cfg.get("sim_noise") or {"BW": True, "PLI": True, "EMG": False, "MA": False}
            want = {}
            for i, k in enumerate(["BW", "PLI", "EMG", "MA"]):
                with nc[i]:
                    want[k] = st.toggle(f"Inject {dc.NOISE_SHORT[k]}", value=bool(cur.get(k)), key=f"fpga_inj_{k}")
            with nc[4]:
                lead_off = st.toggle("Leads off", value=bool(sim_cfg.get("sim_lead_off")), key="fpga_inj_lo")
            if client.running and (want != {k: bool(cur.get(k)) for k in want} or lead_off != bool(sim_cfg.get("sim_lead_off"))):
                client.post("/control", {"sim_noise": want, "sim_lead_off": lead_off})

        with st.expander(":material/bolt: Measured power (optional)", expanded=False):
            st.caption("On-chip power comes from the Vivado power report of this bitstream. To show the measured board power, "
                       "put a USB power meter in the PYNQ-Z2's 5 V supply and enter it here.")
            p_board = st.number_input("PYNQ-Z2 board power (mW, measured)", 0.0, 20000.0, float(cfg.get("fpga_pboard", 0.0)), 10.0,
                                      key="fpga_pboard")
            dc.save_settings(fpga_pboard=p_board)

    run_every = 1.0 if (client.running and st.session_state.get("fpga_tick", True)) else None

    @st.fragment(run_every=run_every)
    def _live() -> None:
        snap = client.poll()
        if not client.running:
            st.info("Click **Connect** to stream from the PYNQ-Z2." if mode.startswith("Live")
                    else "Click **Start** to run the FPGA simulator on this PC.")
            return
        if not snap["connected"]:
            st.warning(f"Waiting for the server at `{snap['base_url']}` ({snap['error'] or 'no reply yet'}). "
                       "On the board run: `sudo python3 arm_live_server.py --port 5050`.")
            return
        if snap["n_samples"] < 16:
            st.caption("Connected, buffering samples…")
            return

        fs = snap["fs"]
        raw, filt, seq = snap["raw"], snap["filtered"], snap["seq"]
        probs, en = snap["probs"], snap["active_enables"]
        thr = snap["thresholds"] or dict(fc.DEFAULT_THRESHOLDS)
        detected = [k for k in dc.CLASSES if en.get(k)]
        m, perf, status = snap["metrics"], snap["perf"], snap["status"]
        hist = [{"t": h["t"], "probs": h["probs"], "active": _active(h["en"])} for h in snap["hist"]]
        if status.get("fault_reason") and status.get("fault_reason") != "OK":
            st.warning(f"Sensor: {status['fault_reason']}", icon=":material/warning:")

        cls_ms = float(snap.get("classify_ms") or perf.get("classify_ms") or 0.0)
        proc_ms = float(perf.get("total_proc_ms") or 0.0)
        hdl_us = perf.get("hdl_latency_us")
        p_chip_mw = total_w * 1000.0
        kp = st.columns(7)
        kp[0].metric("Heart rate", f"{m.get('bpm'):.0f} bpm" if m.get("bpm") else "—", border=True)
        where = "ARM A9" if mode.startswith("Live") else "PC simulator"
        kp[1].metric(f"AI inference ({where})", f"{cls_ms:.1f} ms" if cls_ms else "—", "CNN + spectral check, Python",
                     delta_color="off", border=True)
        kp[2].metric("AI decision", "every 0.75 s", "3 s window", delta_color="off", border=True)
        kp[3].metric("Processing per window", f"{proc_ms:.1f} ms" if proc_ms else "—",
                     f"PL filters {hdl_us} µs" if hdl_us is not None else "", delta_color="off", border=True)
        kp[4].metric("Network round trip", f"{snap['rtt_med_ms']:.0f} ms", "board → laptop (HTTP)", delta_color="off", border=True)
        kp[5].metric("Sample rate", f"{snap['measured_fs_hz'] or fs:.1f} Hz", f"{luts} LUT · {dsps} DSP", delta_color="off", border=True)
        kp[6].metric("Power", f"{p_board:.0f} mW (board, measured)" if p_board else f"{p_chip_mw:.0f} mW",
                     f"Vivado on-chip est. · PL {pl_w * 1000:.0f} mW" if pl_w is not None else "Vivado on-chip estimate",
                     delta_color="off", border=True)

        left, right = st.columns([2.35, 1.0])
        with left:
            with st.container(border=True):
                st.plotly_chart(dc.plot_scope(raw, fs, seq, win_s, title="① Raw ECG — XADC input", color="#4B5563",
                                              center=False, scale=1.0, units="mV", note="unfiltered"),
                                width="stretch", key="fpga_raw")
                st.plotly_chart(dc.plot_scope(filt, fs, seq, win_s, title="③ Filtered ECG — PL cascade + ARM wavelet",
                                              color="#9D174D", center=True, scale=1.0, units="mV",
                                              note=("filters on: " + ", ".join(dc.NOISE_SHORT[d] for d in detected)) if detected
                                              else "no noise detected → all noise filters bypassed"),
                                width="stretch", key="fpga_filt")
        with right:
            with st.container(border=True):
                head = ("AI: " + ", ".join(dc.NOISE_NAME[d] for d in detected)) if detected else "AI: clean signal"
                st.markdown(f"**② {head}**")
                st.plotly_chart(dc.plot_prob_bars(probs, thr), width="stretch", key="fpga_bars", config={"displayModeBar": False})
                st.caption(f"{fpga_model} (pure NumPy) on the ARM Cortex-A9 · dotted = threshold")
                dc.render_cascade(_stages(en, probs), "Raw ECG (XADC, 128 Hz)", "Filtered ECG → Ethernet")

        with st.container(border=True):
            st.markdown("**Noise and filter activity over time**")
            st.plotly_chart(dc.plot_activity_timeline(hist, thr, STAGE_ROWS, window_s=120.0), width="stretch", key="fpga_tl", config={"displayModeBar": False})

        kpis = [
            ("Heart rate", f"{m.get('bpm'):.0f} bpm" if m.get("bpm") else "—", "server metrics"),
            (f"AI inference ({where})", f"{cls_ms:.1f} ms" if cls_ms else "—", "timed by the server"),
            ("AI decision interval", "0.75 s", "server setting"),
            ("Processing per window", f"{proc_ms:.1f} ms" if proc_ms else "—", "AI + ARM wavelet + PL stages"),
            ("Network round trip", f"{snap['rtt_med_ms']:.0f} ms", "HTTP /snapshot, median"),
            ("Sample rate", f"{snap['measured_fs_hz'] or fs:.1f} Hz", "measured by the server"),
            ("On-chip power", f"{p_chip_mw:.0f} mW", "Vivado power report (PS7 " + f"{ps7_w * 1000:.0f} mW)"),
            ("Board power", f"{p_board:.0f} mW" if p_board else "not measured", "USB power meter (entered)"),
            ("Est. SNR gain", f"{float(m.get('est_snr_gain_db', 0.0)):+.1f} dB" if m else "—", "server metrics"),
            ("Source", "simulator" if not mode.startswith("Live") else snap["base_url"], ""),
        ]
        measured = [{
            "Platform": "PYNQ-Z2 FPGA (Zynq-7020) — " + ("this board" if mode.startswith("Live") else "simulator on this PC"),
            "Measured here": "yes" if mode.startswith("Live") else "simulated",
            "AI on device": "Yes: CNN in Python on the ARM Cortex-A9",
            "Inference time": f"{cls_ms:.1f} ms" if cls_ms else "—",
            "Signal latency": f"PL filters {hdl_us} µs/sample; network {snap['rtt_med_ms']:.0f} ms",
            "Power (active)": (f"{p_board:.0f} mW board (measured); " if p_board else "") + f"{p_chip_mw:.0f} mW on-chip (Vivado)",
            "Adaptive filtering": "Yes: PL stages enabled by the AI",
            "Source": "arm_live_server.py telemetry + Vivado power_report.rpt"},
            {"Platform": "GPX10 Pro (MX8 AI core + Cortex-M4F) — this project's GPX10 build", "Measured here": "project (GPX10 page)",
             "AI on device": "Yes: v1 CNN on the MX8 core", "Inference time": "392 ms @ 32 MHz (22 Dec)",
             "Signal latency": "~160 ms sensor→screen at 9600 baud", "Power (active)": "measure J5/J3 on the GPX10 page",
             "Adaptive filtering": "Yes: only flagged-noise filters on", "Source": "GPX10 board telemetry, 22 Dec"}]
        events = [{"t": e["t"], "probs": e["probs"], "what": _event_text(e)} for e in snap["events"]]

        def _make() -> Dict[str, Any]:
            return dc.build_report("PYNQ-Z2 FPGA" + ("" if mode.startswith("Live") else " (simulator)"), fs, raw, filt, seq, hist,
                                   thr, STAGE_ROWS, kpis, detected, _stages(en, probs), events,
                                   [dict({"Measured here": "yes"}, **r) for r in measured]
                                   + [dict(r, **{"Measured here": "no (reference)"}) for r in dc.REFERENCE_ROWS],
                                   scale=1.0, units="mV")

        with st.container(border=True):
            st.markdown("**:material/description: Diagnostic report**")
            dc.render_report_buttons("fpga_report", _make)
        with st.container(border=True):
            st.markdown("**:material/compare_arrows: Compared with other ECG technologies**")
            dc.render_comparison(measured, key="fpga_cmp")

    _live()
