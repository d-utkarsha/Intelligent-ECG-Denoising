"""Verification suite for FPGA_LIVE real-time acquisition, AI, and filter pipeline."""

import math
from pathlib import Path
import sys
import time
import numpy as np

FPGA_LIVE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FPGA_LIVE_DIR))
sys.path.insert(0, str(FPGA_LIVE_DIR.parent / "FPGA_HOST"))

import fpga_live_core as flc
import fpga_core as fc_host
from arm_live_server import LivePipelineEngine


def test_streaming_biquad_matches_host_simulator():
    """Verify StreamingBiquadChainSim produces bit-identical output to FPGA_HOST simulator."""
    rng = np.random.default_rng(7)
    x_q15 = rng.integers(-12000, 12000, size=384, dtype=np.int16)

    # Host one-shot simulator
    buf = [int(v) for v in x_q15]
    for sec in fc_host.HPF_BW_SECTIONS:
        buf = fc_host._run_biquad_sim(buf, sec)
    for sec in fc_host.NOTCH_PLI_SECTIONS:
        buf = fc_host._run_biquad_sim(buf, sec)
    for sec in fc_host.HPF_MA_SECTIONS:
        buf = fc_host._run_biquad_sim(buf, sec)

    # Streaming simulator
    sim = flc.StreamingBiquadChainSim()
    stream_out = [sim.step_q15(int(v), en_bw=True, en_pli=True, en_ma=True) for v in x_q15]

    assert stream_out == buf


def test_ai_detects_bw_and_pli_and_filters_reduce_noise():
    """Verify 1D-CNN detects injected BW + 50 Hz PLI and filters attenuate both."""
    stream = flc.SimulatedLiveStream()
    stream.noise_flags = {"BW": True, "PLI": True, "EMG": False, "MA": False}

    # Generate 1024 samples (8 seconds @ 128 Hz) so 0.5 Hz HPF settles cleanly
    batch = stream.next_batch(1024, en_bw=True, en_pli=True, en_ma=False)
    noisy_mv = np.array([(b["x_q15"] / 32768.0) * flc.DEFAULT_FULLSCALE_MV for b in batch])
    filt_mv = np.array([(b["y_q15"] / 32768.0) * flc.DEFAULT_FULLSCALE_MV for b in batch])

    # Classify last 384 samples
    ai = flc.classify_live_window(noisy_mv[-384:])
    assert "BW" in ai["detected"], f"Expected BW detected, got {ai}"
    assert "PLI" in ai["detected"], f"Expected PLI detected, got {ai}"
    assert "HPF_BW" in ai["filter_chain"]
    assert "NOTCH_PLI" in ai["filter_chain"]

    # Check live no-reference metrics on steady-state last 384 samples
    metrics = flc.compute_live_metrics(noisy_mv[-384:], filt_mv[-384:], fs=flc.FS_HZ)
    assert metrics["pli_reduction_db"] > 15.0, f"Expected strong 50 Hz attenuation, got {metrics['pli_reduction_db']}"
    assert metrics["bw_reduction_db"] > 10.0, f"Expected strong BW attenuation, got {metrics['bw_reduction_db']}"
    assert metrics["bpm"] is not None and 50.0 <= metrics["bpm"] <= 105.0, f"Unexpected BPM: {metrics['bpm']}"

    # Verify Hybrid AI detects low-amplitude 50Hz PLI even under large BW drift
    t = np.arange(384) / flc.FS_HZ
    low_pli_sig = 0.50 * np.sin(2 * np.pi * 0.3 * t) + 0.12 * np.sin(2 * np.pi * 50.0 * t)
    ai_low = flc.classify_live_window(low_pli_sig)
    assert "PLI" in ai_low["detected"], f"Hybrid AI missed 0.12mV 50Hz PLI: {ai_low}"
    assert "BW" in ai_low["detected"], f"Hybrid AI missed 0.50mV BW: {ai_low}"


def test_live_pipeline_engine_streaming_and_controls():
    """Verify LivePipelineEngine runs 128 Hz loop, emits SSE packets, calibrates & toggles modes."""
    eng = LivePipelineEngine(use_hw=False)
    q = eng.subscribe()
    eng.start()
    try:
        packets = []
        deadline = time.time() + 4.0
        while time.time() < deadline and len(packets) < 20:
            try:
                packets.append(q.get(timeout=0.5))
            except Exception:
                pass
            if any("ai" in p for p in packets) and len(packets) >= 12:
                break

        assert len(packets) >= 5
        cal = eng.calibrate_dc_midpoint()
        assert 0 <= cal["dc_offset_u16"] <= 65535

        cfg = eng.update_control({
            "auto_ai": False,
            "manual_enables": {"BW": True, "PLI": False, "MA": True, "EMG": False},
        })
        assert cfg["auto_ai"] is False
        assert cfg["active_enables"]["BW"] is True
        assert cfg["active_enables"]["MA"] is True

        # Verify sensor-off / lead-off suppresses fake ECG BPM & flags sensor_ok=False
        eng.update_control({"auto_ai": True, "sim_lead_off": True})
        time.sleep(0.8)
        with eng.lock:
            assert eng.latest_status["sensor_ok"] is False
            assert eng.latest_status["fault_reason"] != "OK"
            if eng.last_metrics:
                assert eng.last_metrics.get("bpm") is None
    finally:
        eng.stop()
        eng.unsubscribe(q)
