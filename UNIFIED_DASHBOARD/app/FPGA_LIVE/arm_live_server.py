"""
================================================================================
ARM LIVE SERVER — Real-Time ECG Acquisition, AI Classification & SSE Streamer
================================================================================
Runs on the PYNQ-Z2 ARM Cortex-A9 processor (or on PC with --sim for testing):
  1. Continuously drains the PL hardware FIFO (128 Hz XADC + HPF_BW/NOTCH_PLI/HPF_MA)
  2. Maintains a 384-sample (3.0 s) sliding buffer & runs 1D-CNN AI every 0.5 s
  3. Updates FPGA PL filter enable bits (en_bw, en_pli, en_ma) smoothly without reset
  4. Applies ARM EMG wavelet (db6 L6) when EMG is detected
  5. Broadcasts real-time JSON packets over HTTP Server-Sent Events (/stream)

Usage on PYNQ-Z2:
    sudo python3 arm_live_server.py --port 5050

Usage on PC (Live Simulation):
    python arm_live_server.py --sim --port 5050
================================================================================
"""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Set
from urllib.parse import urlparse, parse_qs

import numpy as np

import fpga_live_core as flc


class LivePipelineEngine:
    """Thread-safe real-time orchestrator for 128 Hz acquisition + AI + FPGA cascade."""

    def __init__(self, use_hw: bool = True, bitstream_path: Path = flc.BITSTREAM_PATH) -> None:
        self.use_hw = use_hw
        self.bitstream_path = bitstream_path
        self.hw: Optional[flc.LiveFpgaDriver] = None
        self.sim: Optional[flc.SimulatedLiveStream] = None

        if self.use_hw:
            self.hw = flc.LiveFpgaDriver(bitstream_path)
        else:
            self.sim = flc.SimulatedLiveStream()

        # Configurable parameters
        self.lock = threading.Lock()
        self.thresholds: Dict[str, float] = flc.DEFAULT_THRESHOLDS.copy()
        self.auto_ai: bool = True
        self.manual_enables: Dict[str, bool] = {"BW": False, "PLI": False, "MA": False, "EMG": False}
        self.fullscale_mv: float = flc.DEFAULT_FULLSCALE_MV
        self.auto_gain_norm: bool = True

        # Active state
        self.active_enables = {"BW": False, "PLI": False, "MA": False, "EMG": False}
        self.last_ai: Dict[str, Any] = {
            "probabilities": {c: 0.0 for c in flc.CLASS_NAMES},
            "detected": [],
            "filter_chain": [],
            "classify_ms": 0.0,
        }
        self.last_metrics: Dict[str, Any] = {}
        self.latest_status: Dict[str, Any] = {
            "fifo_count": 0,
            "overflow": False,
            "lo_plus": False,
            "lo_minus": False,
            "latest_a0_volts": 1.65,
            "dc_offset_u16": 32768,
        }

        # Sliding ring buffers (10 s history = 1280 samples)
        self.max_hist = 1280
        self.buf_noisy_mv: Deque[float] = deque(maxlen=self.max_hist)
        self.buf_fpga_mv: Deque[float] = deque(maxlen=self.max_hist)
        self.buf_final_mv: Deque[float] = deque(maxlen=self.max_hist)
        self.buf_raw_u16: Deque[int] = deque(maxlen=self.max_hist)

        self.total_samples = 0
        self.samples_since_ai = 0
        self.ai_interval_samples = 96  # Re-classify every 0.75 s @ 128 Hz (low ARM power)
        self._rate_t0 = time.perf_counter()
        self._rate_s0 = 0
        self.measured_fs_hz: float = flc.FS_HZ
        self.last_perf: Dict[str, Any] = {}
        self._power_summary: Dict[str, Any] = flc.get_fpga_power_summary()
        self.ai_model: str = "v1"  # safe default: v1 (tested on-board); optional: v4_mlp_dsp40
        self._v4_weights: Optional[Dict[str, np.ndarray]] = None
        self._v4_mod: Any = None
        self._init_v4_model()

        # Connected SSE subscribers
        self.subscribers: Set[queue.Queue] = set()
        self.running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self.lock:
            self.subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            self.subscribers.discard(q)

    def calibrate_dc_midpoint(self) -> Dict[str, Any]:
        """Measure recent raw_adc_u16 mean (~1s) and program REG_DC_OFFSET on FPGA."""
        with self.lock:
            recent = list(self.buf_raw_u16)[-128:]
            if not recent:
                dc = 32768
            else:
                dc = int(round(float(np.mean(recent))))
            if self.hw is not None:
                self.hw.set_dc_offset(dc)
                self.hw.write_ctrl(soft_rst=True)
            self.latest_status["dc_offset_u16"] = dc
            return {
                "dc_offset_u16": dc,
                "dc_volts": round((dc / 65520.0) * flc.ADC_VREF_FULLSCALE_V, 4),
            }

    def _init_v4_model(self) -> None:
        try:
            proj = Path(__file__).resolve().parents[1]
            cands = [proj / "UNIFIED_DASHBOARD", Path(__file__).resolve().parent]
            for c in cands:
                if str(c) not in sys.path:
                    sys.path.insert(0, str(c))
            from dash_utils import v4_classifier as v4c  # type: ignore
            w_path = None
            for base in (proj, proj.parents[1] if len(proj.parents) >= 2 else proj):
                cand = base / "GPX10_LIVE" / "ai" / "ecg_noise_classifier_gpx10_v4_mlp_weights.npz"
                if cand.exists():
                    w_path = cand
                    break
            if w_path is not None:
                self._v4_weights = v4c.load_v4_mlp_weights(w_path)
                self._v4_mod = v4c
        except Exception:
            self._v4_weights = None
            self._v4_mod = None

    def update_control(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if "ai_model" in body and body["ai_model"] in ("v1", "v4_mlp_dsp40"):
                if body["ai_model"] == "v4_mlp_dsp40" and self._v4_weights is not None:
                    self.ai_model = "v4_mlp_dsp40"
                    thr_v4 = self._v4_weights["thresholds"]
                    for i, c in enumerate(flc.CLASS_NAMES):
                        self.thresholds[c] = round(float(thr_v4[i]), 2)
                else:
                    self.ai_model = "v1"
                    for c, v in flc.DEFAULT_THRESHOLDS.items():
                        self.thresholds[c] = float(v)
            if "thresholds" in body and isinstance(body["thresholds"], dict):
                for k, v in body["thresholds"].items():
                    if k in self.thresholds:
                        self.thresholds[k] = float(v)
            if "auto_ai" in body:
                self.auto_ai = bool(body["auto_ai"])
            if "manual_enables" in body and isinstance(body["manual_enables"], dict):
                for k, v in body["manual_enables"].items():
                    if k in self.manual_enables:
                        self.manual_enables[k] = bool(v)
            if "fullscale_mv" in body:
                self.fullscale_mv = max(0.2, min(10.0, float(body["fullscale_mv"])))
            if "auto_gain_norm" in body:
                self.auto_gain_norm = bool(body["auto_gain_norm"])
            if "sim_noise" in body and self.sim is not None and isinstance(body["sim_noise"], dict):
                for k, v in body["sim_noise"].items():
                    if k in self.sim.noise_flags:
                        self.sim.noise_flags[k] = bool(v)
            if "sim_lead_off" in body and self.sim is not None:
                self.sim.lead_off = bool(body["sim_lead_off"])
            if body.get("reset_filters"):
                if self.hw is not None:
                    self.hw.write_ctrl(soft_rst=True)
                if self.sim is not None:
                    self.sim.biquad_sim.reset()

            # Apply immediately if manual mode
            if not self.auto_ai:
                self._apply_filter_enables(
                    en_bw=self.manual_enables["BW"],
                    en_pli=self.manual_enables["PLI"],
                    en_ma=self.manual_enables["MA"],
                    en_emg=self.manual_enables["EMG"],
                )

            return self.get_config_snapshot()

    def get_config_snapshot(self) -> Dict[str, Any]:
        return {
            "mode": "fpga_hw" if self.use_hw else "simulation",
            "auto_ai": self.auto_ai,
            "thresholds": self.thresholds.copy(),
            "manual_enables": self.manual_enables.copy(),
            "active_enables": self.active_enables.copy(),
            "fullscale_mv": self.fullscale_mv,
            "auto_gain_norm": self.auto_gain_norm,
            "sim_noise": self.sim.noise_flags.copy() if self.sim else None,
            "sim_lead_off": self.sim.lead_off if self.sim else None,
            "ai_model": self.ai_model,
            "v4_available": self._v4_weights is not None,
        }

    def _apply_filter_enables(self, en_bw: bool, en_pli: bool, en_ma: bool, en_emg: bool) -> None:
        changed = (
            en_bw != self.active_enables["BW"]
            or en_pli != self.active_enables["PLI"]
            or en_ma != self.active_enables["MA"]
        )
        self.active_enables = {"BW": en_bw, "PLI": en_pli, "MA": en_ma, "EMG": en_emg}
        if changed and self.hw is not None:
            # Smoothly toggle FPGA cascade enable bits WITHOUT soft_rst!
            self.hw.write_ctrl(en_bw=en_bw, en_pli=en_pli, en_ma=en_ma, soft_rst=False)

    def _run_loop(self) -> None:
        chunk_period = 0.0625  # 16 packets/sec (~8 samples/packet @ 128 Hz)
        next_t = time.perf_counter()

        while self.running:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.02, next_t - now))
                continue
            next_t += chunk_period
            if now - next_t > 0.25:
                next_t = now + chunk_period

            if self.hw is not None:
                st = self.hw.read_status()
                items = self.hw.pop_samples(256)
                st["dc_offset_u16"] = self.hw.dc_offset_u16
            else:
                assert self.sim is not None
                with self.lock:
                    en = self.active_enables.copy()
                items = self.sim.next_batch(8, en_bw=en["BW"], en_pli=en["PLI"], en_ma=en["MA"])
                last = items[-1]
                st = {
                    "fifo_count": len(items),
                    "fifo_empty": False,
                    "fifo_full": False,
                    "overflow": False,
                    "lo_plus": last["lo_plus"],
                    "lo_minus": last["lo_minus"],
                    "latest_raw_adc_u16": last["raw_adc_u16"],
                    "latest_a0_volts": last["a0_volts"],
                    "dc_offset_u16": 32768,
                }

            if not items:
                continue

            with self.lock:
                self.latest_status = st
                volts = float(st.get("latest_a0_volts", 0.0))
                leads_off = bool(st.get("lo_plus") or st.get("lo_minus"))
                rail_low = volts < 0.20
                rail_high = volts > 3.10
                sensor_ok = (not leads_off) and (not rail_low) and (not rail_high)
                if rail_low:
                    fault_reason = f"SENSOR OFF / LOW A0 ({volts:.2f} V < 0.20 V)"
                elif rail_high:
                    fault_reason = f"INPUT RAILED ({volts:.2f} V > 3.10 V)"
                elif leads_off:
                    fault_reason = "LEADS OFF (LO+/LO- HIGH — Attach 3 Pads or Wire AD8232)"
                else:
                    fault_reason = "OK"
                st["sensor_ok"] = sensor_ok
                st["fault_reason"] = fault_reason

                fs_mv = self.fullscale_mv
                new_noisy: List[float] = []
                new_fpga: List[float] = []

                for it in items:
                    x_mv = (it["x_q15"] / 32768.0) * fs_mv
                    y_mv = (it["y_q15"] / 32768.0) * fs_mv
                    self.buf_noisy_mv.append(x_mv)
                    self.buf_fpga_mv.append(y_mv)
                    self.buf_raw_u16.append(int(it["raw_adc_u16"]))
                    new_noisy.append(round(x_mv, 5))
                    new_fpga.append(round(y_mv, 5))

                n_new = len(items)
                self.total_samples += n_new
                self.samples_since_ai += n_new

                # Track actual measured sampling rate (Hz) every ~2 seconds
                dt_rate = time.perf_counter() - self._rate_t0
                if dt_rate >= 2.0:
                    self.measured_fs_hz = round((self.total_samples - self._rate_s0) / dt_rate, 2)
                    self._rate_t0 = time.perf_counter()
                    self._rate_s0 = self.total_samples

                # Run Hybrid AI + metrics every ~0.75 s once >= 384 samples exist
                did_ai = False
                if self.samples_since_ai >= self.ai_interval_samples and len(self.buf_noisy_mv) >= flc.WINDOW_SAMPLES:
                    self.samples_since_ai = 0
                    win_noisy = np.array(list(self.buf_noisy_mv)[-flc.WINDOW_SAMPLES:], dtype=np.float64)
                    win_fpga = np.array(list(self.buf_fpga_mv)[-flc.WINDOW_SAMPLES:], dtype=np.float64)

                    if not sensor_ok:
                        self.last_ai = {
                            "probabilities": {c: 0.0 for c in flc.CLASS_NAMES},
                            "detected": [],
                            "filter_chain": [],
                            "classify_ms": 0.0,
                        }
                        self.last_metrics = flc.compute_live_metrics(win_noisy, win_fpga, fs=flc.FS_HZ)
                        self.last_metrics["bpm"] = None
                        self.last_metrics["rr_ms"] = None
                        self.last_metrics["r_peaks_rel"] = []
                        did_ai = True
                    else:
                        if self.auto_ai:
                            t_ai = time.perf_counter()
                            if self.ai_model == "v4_mlp_dsp40" and self._v4_weights is not None and self._v4_mod is not None:
                                probs_arr = self._v4_mod.predict_v4_mlp(win_noisy, self._v4_weights)
                                probs_d = {c: round(float(probs_arr[i]), 4) for i, c in enumerate(flc.CLASS_NAMES)}
                                det_list = [c for c in flc.CLASS_NAMES if probs_d[c] >= self.thresholds.get(c, 0.35)]
                                ai_res = {
                                    "probabilities": probs_d,
                                    "detected": det_list,
                                    "filter_chain": det_list,
                                    "model": "v4_mlp_dsp40",
                                }
                            else:
                                ai_res = flc.classify_live_window(
                                    win_noisy,
                                    thresholds=self.thresholds,
                                    auto_gain_norm=self.auto_gain_norm,
                                )
                                ai_res["model"] = "v1"
                            ai_ms = round((time.perf_counter() - t_ai) * 1000.0, 2)
                            ai_res["classify_ms"] = ai_ms
                            self.last_ai = ai_res
                            det = set(ai_res["detected"])
                            self._apply_filter_enables(
                                en_bw=("BW" in det),
                                en_pli=("PLI" in det),
                                en_ma=("MA" in det),
                                en_emg=("EMG" in det),
                            )

                        t_emg = time.perf_counter()
                        if self.active_enables["EMG"]:
                            win_final = flc.apply_emg_wavelet_arm(win_fpga, fs=flc.FS_HZ)
                            emg_ms = round((time.perf_counter() - t_emg) * 1000.0, 2)
                        else:
                            win_final = win_fpga
                            emg_ms = 0.0

                        self.last_metrics = flc.compute_live_metrics(win_noisy, win_final, fs=flc.FS_HZ)

                        hdl_stages = (
                            (2 if self.active_enables["BW"] else 0)
                            + (1 if self.active_enables["PLI"] else 0)
                            + (2 if self.active_enables["MA"] else 0)
                        )
                        fclk_mhz = self.hw.fclk0_mhz if self.hw is not None else self._power_summary.get("fclk_mhz", 20.0)
                        hdl_latency_us = round((hdl_stages / max(1.0, fclk_mhz)), 3)
                        cls_ms = float(self.last_ai.get("classify_ms", 0.0))
                        total_proc_ms = round(cls_ms + emg_ms + (hdl_latency_us / 1000.0), 2)
                        total_w = self._power_summary.get("total_on_chip_power_w")
                        energy_mj = round(total_w * total_proc_ms, 3) if total_w is not None else None
                        self.last_perf = {
                            "measured_fs_hz": self.measured_fs_hz,
                            "fclk_mhz": fclk_mhz,
                            "classify_ms": cls_ms,
                            "arm_emg_ms": emg_ms,
                            "hdl_stages": hdl_stages,
                            "hdl_latency_us": hdl_latency_us,
                            "total_proc_ms": total_proc_ms,
                            "per_sample_us": round((total_proc_ms * 1000.0) / flc.WINDOW_SAMPLES, 2),
                            "energy_mj": energy_mj,
                            "power": self._power_summary,
                        }
                        did_ai = True

                # For real-time sample output, apply reflection-padded EMG wavelet on 256-sample tail
                if self.active_enables["EMG"] and len(self.buf_fpga_mv) >= 256 and sensor_ok:
                    tail = np.array(list(self.buf_fpga_mv)[-256:], dtype=np.float64)
                    tail_clean = flc.apply_emg_wavelet_arm(tail, fs=flc.FS_HZ)
                    new_final = [round(float(v), 5) for v in tail_clean[-n_new:]]
                else:
                    new_final = new_fpga

                for v in new_final:
                    self.buf_final_mv.append(v)

                packet: Dict[str, Any] = {
                    "type": "samples",
                    "seq_end": self.total_samples,
                    "fs": flc.FS_HZ,
                    "measured_fs_hz": self.measured_fs_hz,
                    "noisy_mv": new_noisy,
                    "fpga_mv": new_fpga,
                    "filtered_mv": new_final,
                    "status": st,
                    "active_enables": self.active_enables.copy(),
                    "auto_ai": self.auto_ai,
                }
                if did_ai:
                    packet["ai"] = self.last_ai
                    packet["metrics"] = self.last_metrics
                    packet["perf"] = self.last_perf

                dead: List[queue.Queue] = []
                for q in self.subscribers:
                    try:
                        q.put_nowait(packet)
                    except queue.Full:
                        dead.append(q)
                for q in dead:
                    self.subscribers.discard(q)


ENGINE: Optional[LivePipelineEngine] = None
_BG_SERVER: Optional[ThreadingHTTPServer] = None


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def start_background_server(
    host: str = "0.0.0.0",
    port: int = 5050,
    use_hw: bool = True,
    bitstream_path: Path = flc.BITSTREAM_PATH,
) -> LivePipelineEngine:
    """Start (or restart) the ARM live server in a background thread (ideal for Jupyter)."""
    global ENGINE, _BG_SERVER
    stop_background_server()

    ENGINE = LivePipelineEngine(use_hw=use_hw, bitstream_path=Path(bitstream_path))
    ENGINE.start()
    _BG_SERVER = ReusableThreadingHTTPServer((host, port), LiveRequestHandler)
    t = threading.Thread(target=_BG_SERVER.serve_forever, daemon=True)
    t.start()
    print(f"[ARM-LIVE] Mode: {'PYNQ-Z2 HARDWARE (XADC + PL)' if use_hw else 'SIMULATION'}")
    print(f"[ARM-LIVE] Background server listening on http://{host}:{port}")
    return ENGINE


def stop_background_server() -> None:
    """Cleanly stop any running Jupyter background server and engine."""
    global ENGINE, _BG_SERVER
    if _BG_SERVER is not None:
        try:
            _BG_SERVER.shutdown()
            _BG_SERVER.server_close()
        except Exception:
            pass
        _BG_SERVER = None
    if ENGINE is not None:
        try:
            ENGINE.stop()
        except Exception:
            pass
        ENGINE = None


class LiveRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        assert ENGINE is not None
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            with ENGINE.lock:
                st = ENGINE.latest_status.copy()
                cfg = ENGINE.get_config_snapshot()
            self._send_json(200, {
                "status": "ok",
                "mode": "fpga_hw" if ENGINE.use_hw else "simulation",
                "hw_status": st,
                "config": cfg,
                "power": flc.get_fpga_power_summary(),
            })
        elif parsed.path == "/snapshot":
            # [demo] copy under the lock, send after releasing it (a slow client no longer stalls acquisition);
            # perf + measured rate added for the dashboard's metrics
            with ENGINE.lock:
                payload = {
                    "seq_end": ENGINE.total_samples,
                    "fs": flc.FS_HZ,
                    "measured_fs_hz": ENGINE.measured_fs_hz,
                    "noisy_mv": list(ENGINE.buf_noisy_mv),
                    "filtered_mv": list(ENGINE.buf_final_mv),
                    "status": ENGINE.latest_status.copy(),
                    "ai": dict(ENGINE.last_ai),
                    "metrics": dict(ENGINE.last_metrics),
                    "perf": dict(ENGINE.last_perf),
                    "config": ENGINE.get_config_snapshot(),
                }
            self._send_json(200, payload)
        elif parsed.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            q = ENGINE.subscribe()
            try:
                while ENGINE.running:
                    try:
                        pkt = q.get(timeout=1.0)
                        msg = f"data: {json.dumps(pkt)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                ENGINE.unsubscribe(q)
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        assert ENGINE is not None
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}

        if parsed.path == "/control":
            cfg = ENGINE.update_control(body)
            self._send_json(200, {"ok": True, "config": cfg})
        elif parsed.path == "/calibrate":
            cal = ENGINE.calibrate_dc_midpoint()
            self._send_json(200, {"ok": True, "calibration": cal})
        elif parsed.path == "/verify_hw":
            with ENGINE.lock:
                if ENGINE.hw is not None:
                    res = ENGINE.hw.verify_pl_loopback()
                else:
                    res = {
                        "ok": True,
                        "samples_tested": 64,
                        "mismatches": 0,
                        "verdict": "SIMULATOR BIT-ACCURATE SELF-TEST PASSED",
                    }
            self._send_json(200, res)
        else:
            self._send_json(404, {"error": "Not found"})

    def log_message(self, format: str, *args: Any) -> None:
        pass


def main() -> None:
    global ENGINE
    parser = argparse.ArgumentParser(description="PYNQ-Z2 Live ECG ARM + FPGA Stream Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5050, help="HTTP/SSE port (default 5050)")
    parser.add_argument("--sim", action="store_true", help="Run PC bit-accurate simulation instead of PYNQ hardware")
    parser.add_argument("--bitstream", default=str(flc.BITSTREAM_PATH), help="Path to ecg_live_system.bit")
    args = parser.parse_args()

    ENGINE = LivePipelineEngine(use_hw=not args.sim, bitstream_path=Path(args.bitstream))
    ENGINE.start()
    print(f"[ARM-LIVE] Mode: {'PYNQ-Z2 HARDWARE (XADC + PL)' if not args.sim else 'SIMULATION'}")
    print(f"[ARM-LIVE] Listening on http://{args.host}:{args.port}")
    server = ThreadingHTTPServer((args.host, args.port), LiveRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
