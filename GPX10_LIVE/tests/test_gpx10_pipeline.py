"""Comprehensive verification suite for GPX10 v3 AI model, Q1.15 zero-phase filters, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
GPX10_LIVE_DIR = TESTS_DIR.parent
DATASET_10S = GPX10_LIVE_DIR.parent / "dataset" / "python" / "noise_generation 10s"
sys.path.insert(0, str(GPX10_LIVE_DIR / "host"))

import gpx10_live_core as gc  # type: ignore


def _snr_corr_prd(clean: np.ndarray, noisy: np.ndarray, filtered: np.ndarray) -> tuple[float, float, float]:
    n = min(len(clean), len(noisy), len(filtered))
    c, x, y = clean[:n], noisy[:n], filtered[:n]
    p_sig = float(np.mean(c ** 2)) + 1e-12
    snr_in = 10.0 * np.log10(p_sig / (float(np.mean((x - c) ** 2)) + 1e-12))
    snr_out = 10.0 * np.log10(p_sig / (float(np.mean((y - c) ** 2)) + 1e-12))
    corr = float(np.corrcoef(c, y)[0, 1])
    prd = 100.0 * float(np.sqrt(np.sum((c - y) ** 2) / (np.sum(c ** 2) + 1e-12)))
    return float(snr_out - snr_in), corr, prd


def test_v3_weights_and_eval_report_metrics() -> None:
    report_path = GPX10_LIVE_DIR / "ai" / "v3_eval_report.json"
    assert report_path.exists()
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["v3_test_metrics"]["macro_f1"] > rep["v1_test_metrics"]["macro_f1"]
    assert rep["v3_test_metrics"]["per_class"]["PLI"]["roc_auc"] >= 0.99
    assert rep["v3_test_metrics"]["per_class"]["MA"]["roc_auc"] >= 0.78
    probs = gc.predict_v3_window_384(np.random.default_rng(7).normal(0, 1, 384).astype(np.float32))
    assert probs.shape == (4,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_clean_ecg_triggers_zero_cycle_bypass() -> None:
    sample_npz = list(DATASET_10S.rglob("*BW_12dB.npz"))[0]
    clean = np.load(sample_npz)["clean_ecg"].astype(np.float64)
    res = gc.run_gpx10_pipeline(clean, imu_rms_mg=5.0)
    assert res["bypassed"] is True
    assert res["filter_mask"] == 0
    assert res["gpx10_m4f_dsp_us"] == 0.0
    assert np.allclose(res["filtered"], res["raw"], atol=5e-4)


def test_pli_50hz_filter_accuracy_and_feedback() -> None:
    sample_npz = list(DATASET_10S.rglob("*BW_12dB.npz"))[0]
    clean = np.load(sample_npz)["clean_ecg"].astype(np.float64)
    t = np.arange(len(clean), dtype=np.float64) / gc.FS_HZ
    noisy = clean + 0.65 * np.sin(2.0 * np.pi * 50.0 * t)
    res = gc.run_gpx10_pipeline(noisy, imu_rms_mg=4.0, zero_phase=True)
    assert "PLI" in res["detected"]
    assert res["post_fft_probs"]["PLI"] < 0.15
    gain_db, corr, prd = _snr_corr_prd(clean, noisy, res["filtered"])
    assert gain_db > 8.0
    assert corr > 0.98
    assert prd < 15.0


def test_bw_filter_accuracy_zerophase() -> None:
    bw_npz = list(DATASET_10S.rglob("*16265_ECG1_BW_12dB.npz"))[0]
    d = np.load(bw_npz)
    clean, noisy = d["clean_ecg"].astype(np.float64), d["noisy_ecg"].astype(np.float64)
    res = gc.run_gpx10_pipeline(noisy, imu_rms_mg=5.0, zero_phase=True)
    assert "BW" in res["detected"]
    gain_db, corr, prd = _snr_corr_prd(clean, noisy, res["filtered"])
    assert gain_db > 5.0
    assert corr > 0.99
    assert prd < 15.0


def test_ma_and_emg_filter_accuracy_zerophase() -> None:
    emg_npz = list(DATASET_10S.rglob("*16265_ECG1_EMG_12dB.npz"))[0]
    d_emg = np.load(emg_npz)
    res_emg = gc.run_gpx10_pipeline(d_emg["noisy_ecg"].astype(np.float64), imu_rms_mg=5.0, zero_phase=True)
    assert "EMG" in res_emg["detected"]
    gain_emg, corr_emg, _ = _snr_corr_prd(
        d_emg["clean_ecg"].astype(np.float64), d_emg["noisy_ecg"].astype(np.float64), res_emg["filtered"]
    )
    assert gain_emg > 2.5
    assert corr_emg > 0.98

    mot_npz = list(DATASET_10S.rglob("*16265_ECG1_MIXED_BW_MOTION_12dB.npz"))[0]
    d_mot = np.load(mot_npz)
    res_mot = gc.run_gpx10_pipeline(d_mot["noisy_ecg"].astype(np.float64), imu_rms_mg=55.0, zero_phase=True)
    assert "MA" in res_mot["detected"]
    gain_mot, corr_mot, _ = _snr_corr_prd(
        d_mot["clean_ecg"].astype(np.float64), d_mot["noisy_ecg"].astype(np.float64), res_mot["filtered"]
    )
    assert gain_mot > 6.0
    assert corr_mot > 0.99


def test_imu_coupled_motion_gate() -> None:
    sample_npz = list(DATASET_10S.rglob("*BW_12dB.npz"))[0]
    clean = np.load(sample_npz)["clean_ecg"].astype(np.float64)
    t = np.arange(len(clean), dtype=np.float64) / gc.FS_HZ
    motion = 0.7 * np.sin(2.0 * np.pi * 1.1 * t)
    noisy = clean + motion
    res = gc.run_gpx10_pipeline(noisy, imu_rms_mg=95.0, imu_waveform=motion * 1000.0)
    assert (res["filter_mask"] & gc.FILTER_BIT_IMU_NLMS) != 0
    assert res["feedback_state_id"] == 3


def test_telemetry_csv_parser() -> None:
    pkt = gc.parse_telemetry_line("ECG,42,16384,8192,0x05,1,0.412,0.105,0.920,0.080,12.5,41234\r\n")
    assert pkt is not None
    assert pkt["seq"] == 42
    assert pkt["mask"] == 0x05
    assert pkt["fb_state"] == 1
    assert abs(pkt["probs"]["PLI"] - 0.92) < 1e-3
    assert pkt["optic_raw"] == 41234
    assert gc.parse_telemetry_line("INFO: invalid") is None
    rdy = gc.parse_ready_line("CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FS=128,IMU=1\r\n")
    assert rdy is not None and rdy["imu_ready"] is True

    batch = gc.parse_telemetry_batch_line("ECGB,64,0x04,1,0.02,0.05,0.75,0.01,4.0,8000:8000;9000:8200")
    assert len(batch) == 2
    assert batch[0]["raw_q15"] == 0 and batch[1]["raw_q15"] == 0x9000 - 32768
    assert abs(batch[1]["probs"]["PLI"] - 0.75) < 1e-2


def test_live_connection_health_diagnostics() -> None:
    # 1) Locked Error 5 state
    s_err = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": False,
        "running": False,
        "error": "Cannot open serial port COM7 (Win32 Error 5: Access Denied)",
        "n_samples": 0,
    })
    assert s_err["board"]["state"] == "err"
    assert "LOCKED" in s_err["board"]["label"]

    # 2) Flat unplugged AD8232 sensor + IMU offline
    s_unplugged = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 64,
        "raw_q15": np.zeros(64, dtype=np.int16),
        "filtered": np.zeros(64, dtype=np.float64),
        "imu": np.zeros(64, dtype=np.float64),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 32000, "imu_rms_mg": 0.0},
    })
    assert s_unplugged["board"]["state"] == "ok"
    assert s_unplugged["imu"]["state"] == "warn"
    assert s_unplugged["ecg_sensor"]["state"] == "err"
    assert s_unplugged["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(s_unplugged)

    # 2b) Full-rail clipping wave (e.g. 50Hz aliased sawtooth) must trigger RAIL CLIPPING & block gate
    saw = (np.sin(np.linspace(0, 16 * np.pi, 64)) * 38000.0).clip(-32768, 32767).astype(np.int16)
    s_clip = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 64,
        "raw_q15": saw,
        "filtered": saw / 16384.0 * 1.5,
        "imu": np.zeros(64, dtype=np.float64),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 0, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 5.6,
    })
    assert s_clip["ecg_sensor"]["state"] == "err"
    assert s_clip["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(s_clip)

    # 2c) Pure uniform 50Hz-like sine hum below rail clip (crest ~1.41) must STILL fail Card 5 (LEADS OFF / HUM)
    t_s = np.linspace(0.0, 6.0, 48)
    sine_hum = np.sin(2.0 * np.pi * 1.3 * t_s)
    s_sine = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 48,
        "raw_q15": (sine_hum * 6000.0).astype(np.int16),
        "filtered": sine_hum * 0.8,
        "imu": np.zeros(48),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 0, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 5.0,
    })
    assert s_sine["ecg_sensor"]["state"] == "ok"
    assert s_sine["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(s_sine)

    # 2d) Stalled MCU (last_rx_age_s > 2.5) must NEVER allow Card 3/4 (AD8232/Leads) to stay green on stale buffer
    t_b = np.linspace(0.0, 8.0, 192)
    ecg_bw = 0.6 * np.sin(2.0 * np.pi * 0.35 * t_b)
    for bt in np.arange(0.6, 7.6, 0.85):
        ecg_bw += 1.2 * np.exp(-0.5 * ((t_b - bt) / 0.05) ** 2)
    q15_bw = np.clip(ecg_bw * 5000.0 + 10000.0, -32000, 32000).astype(np.int16)
    s_stalled = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 192,
        "raw_q15": q15_bw,
        "filtered": ecg_bw,
        "imu": np.zeros(192),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 0, "imu_rms_mg": 0.0},
        "last_rx_age_s": 81.2,
        "rx_rate_hz": 24.0,
    })
    assert s_stalled["mcu"]["state"] == "err"
    assert s_stalled["ecg_sensor"]["state"] == "err"
    assert s_stalled["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(s_stalled)

    # 2e) Unplugged AD8232 floating static (EMG=1.0, chaotic large glitches +/-2 mV) must FAIL Card 4
    rng = np.random.default_rng(7)
    t_f = np.linspace(0.0, 8.0, 64)
    chaos = np.zeros_like(t_f)
    chaos[[2, 9, 21, 38, 55]] = [2.1, -2.2, 1.8, -2.0, 1.6]
    chaos += rng.normal(0.0, 0.25, size=len(t_f))
    s_float = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 64,
        "raw_q15": np.clip(chaos * 8000.0, -30000, 30000).astype(np.int16),
        "filtered": chaos,
        "imu": np.zeros(64),
        "boot_info": {"imu_ready": False},
        "meta": {"probs": {"BW": 0.01, "EMG": 1.0, "PLI": 0.0, "MA": 0.01}, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 8.0,
    })
    assert s_float["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(s_float)

    # 2f) 50% near-rail alternating artifact (-2.23/-3.00 mV) must fail BOTH Card 3 & Card 4
    alt_q15 = np.tile(np.array([-24400, -32768], dtype=np.int16), 24)
    s_alt = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 48,
        "raw_q15": alt_q15,
        "filtered": alt_q15 / 16384.0 * 1.5,
        "imu": np.zeros(48),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 0, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 4.0,
    })
    assert s_alt["ecg_sensor"]["state"] == "err"
    assert s_alt["leads"]["state"] == "err"

    # 2g) Real ECG with strong 0.35 Hz baseline drift (actively streaming @ 24 Hz ECGB) passes Card 3 & 4 green while IMU is last
    s_ecg_bw = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 192,
        "raw_q15": q15_bw,
        "filtered": ecg_bw,
        "imu": np.zeros(192),
        "boot_info": {"imu_ready": False},
        "meta": {"optic_raw": 0, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 24.0,
    })
    assert list(s_ecg_bw.keys())[-1] == "imu"
    assert s_ecg_bw["ecg_sensor"]["state"] == "ok"
    assert s_ecg_bw["leads"]["state"] == "ok"
    assert gc.are_required_hardware_cards_green(s_ecg_bw)

    # 3) Active AD8232 + valid QRS beats (electrodes attached)
    sample_npz = list(DATASET_10S.rglob("*BW_12dB.npz"))[0]
    clean = np.load(sample_npz)["clean_ecg"][:384].astype(np.float64)
    q15 = np.clip(clean * 8000.0, -25000, 25000).astype(np.int16)
    s_live = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": 384,
        "raw_q15": q15,
        "filtered": clean,
        "imu": np.full(384, 8.5),
        "boot_info": {"imu_ready": True},
        "meta": {"optic_raw": 34500, "imu_rms_mg": 8.5},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 128.0,
    })
    assert s_live["ecg_sensor"]["state"] == "ok"
    assert s_live["leads"]["state"] == "ok"
    assert s_live["imu"]["state"] == "ok"
    assert gc.are_required_hardware_cards_green(s_live)

    # Gate must STILL pass green when Card 3 (IMU) is yellow 'warn'
    s_no_imu = dict(s_live)
    s_no_imu["imu"] = {"state": "warn", "label": "OPTIONAL (OFFLINE)", "detail": "Check J94"}
    assert gc.are_required_hardware_cards_green(s_no_imu)


def test_wearable_and_fpga_comparator():
    assert len(gc.PLATFORM_COMPARISON_BASELINES) >= 5
    for base_name in gc.PLATFORM_COMPARISON_BASELINES:
        res = gc.compare_against_baseline("GPX10PRO", 0.58, 0.22, base_name)
        assert res["baseline_name"] == base_name
        assert res["target_energy_uj"] > 0.0
        assert res["baseline_energy_uj"] > 0.0
    vs_fpga = gc.compare_against_baseline("GPX10PRO", 0.58, 0.22, "PYNQ-Z2 FPGA (xc7z020 Vivado)")
    assert vs_fpga["power_savings_x"] > 1000.0
    assert vs_fpga["latency_speedup_x"] > 10.0
    vs_wear = gc.compare_against_baseline("GPX10PRO", 0.58, 0.22, "Wearable Edge-AI MCU (STM32L4 / nRF52840 @ 64MHz)")
    assert vs_wear["power_savings_x"] > 10.0
    assert vs_wear["energy_savings_x"] > 500.0


def test_low_rate_live_bpm_estimation():
    # Simulate 75 BPM (0.8 s RR) sampled at 5.5 Hz over 12 s
    fs = 5.5
    t = np.arange(0, 12.0, 1.0 / fs)
    sig = np.zeros_like(t)
    for beat_t in np.arange(0.5, 11.5, 0.8):
        sig += np.exp(-0.5 * ((t - beat_t) / 0.08) ** 2)
    bpm = gc.estimate_heart_rate_bpm(sig, fs=fs)
    assert 60.0 <= bpm <= 90.0

    q15 = np.clip(sig * 8000.0 + 4000.0, -32000, 32000).astype(np.int16)
    hw = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": len(sig),
        "raw_q15": q15,
        "filtered": sig,
        "imu": np.zeros_like(sig),
        "boot_info": {"imu_ready": True},
        "meta": {"imu_rms_mg": 5.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 5.5,
    })
    assert hw["ecg_sensor"]["state"] == "ok"
    assert hw["leads"]["state"] == "ok"
    assert gc.are_required_hardware_cards_green(hw)


def test_wfdb_500hz_pli_resampling_and_bpm():
    # Simulate 500 Hz WFDB record (like ECG-ID rec_2.dat) at 75 BPM + heavy 50 Hz mains
    fs = 500.0
    t = np.arange(0, 6.0, 1.0 / fs)
    ecg_500 = np.zeros_like(t)
    for bt in np.arange(0.4, 5.8, 0.8):
        ecg_500 += 1.0 * np.exp(-0.5 * ((t - bt) / 0.018) ** 2)
    pli_500 = 0.25 * np.sin(2.0 * np.pi * 50.0 * t)
    noisy_500 = ecg_500 + pli_500

    res = gc.run_gpx10_pipeline(noisy_500, fs=fs, zero_phase=True)
    assert len(res["filtered"]) == len(noisy_500)
    assert "PLI" in res["detected"]
    assert res["post_fft_probs"]["PLI"] < 0.25
    assert 65.0 <= res["bpm"] <= 85.0
    err_rms = float(np.sqrt(np.mean((res["filtered"][500:-500] - ecg_500[500:-500]) ** 2)))
    assert err_rms < 0.08


def test_txfs_crystal_rate_and_chest_ecg_with_emg_and_bump():
    rdy = gc.parse_ready_line("CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FS=128,TXFS=32,IMU=0,DIAG=0x000046,CH6=0x6800..0x9800/G1\r\n")
    assert rdy is not None and rdy["tx_fs"] == 32
    assert gc.resolve_live_fs({"rx_rate_hz": 29.5, "boot_info": rdy}) == 32.0

    # Genuine 32 Hz chest ECG (75 BPM) + moderate EMG noise + one baseline motion bump
    fs = 32.0
    t = np.arange(0, 10.0, 1.0 / fs)
    rng = np.random.default_rng(11)
    ecg = np.zeros_like(t)
    for bt in np.arange(0.5, 9.6, 0.8):
        ecg += 1.4 * np.exp(-0.5 * ((t - bt) / 0.03) ** 2)
    ecg += 0.35 * np.sin(2.0 * np.pi * 0.35 * t) + rng.normal(0.0, 0.06, size=len(t))
    ecg[120] += 1.5  # single transient bump

    q15 = np.clip(ecg * 8000.0 + 4000.0, -32000, 32000).astype(np.int16)
    hw = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": len(ecg),
        "raw_q15": q15,
        "filtered": ecg,
        "imu": np.zeros_like(ecg),
        "boot_info": rdy,
        "meta": {"probs": {"BW": 0.15, "EMG": 0.95, "PLI": 0.02, "MA": 0.05}, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.1,
        "rx_rate_hz": 31.8,
    })
    assert hw["ecg_sensor"]["state"] == "ok"
    assert hw["leads"]["state"] == "ok"
    assert gc.are_required_hardware_cards_green(hw)


def test_binary_128hz_packet_and_50hz_chest_ecg():
    import struct

    cnt = 16
    raw_vals = [(-1200 + i * 250) for i in range(cnt)]
    filt_vals = [(-900 + i * 180) for i in range(cnt)]
    buf = bytearray(struct.pack("<BBBBIBBBBBBh", 0xAA, 0x55, 0xB1, cnt, 256, 0x05, 1, 26, 51, 204, 13, 85))
    for r, f in zip(raw_vals, filt_vals):
        buf.extend(struct.pack("<hh", r, f))
    crc = 0
    for b in buf[2:]:
        crc ^= b
    buf.append(crc)

    pkts = gc.parse_telemetry_bin_packet(bytes(buf))
    assert len(pkts) == cnt
    assert pkts[0]["seq"] == 256 and pkts[-1]["seq"] == 271
    assert pkts[0]["mask"] == 0x05 and pkts[0]["fb_state"] == 1
    assert abs(pkts[0]["probs"]["PLI"] - round(204 / 255.0, 3)) < 1e-3
    assert abs(pkts[0]["imu_rms_mg"] - 8.5) < 1e-2
    assert pkts[5]["raw_q15"] == raw_vals[5] and pkts[5]["filt_q15"] == filt_vals[5]

    bad = bytearray(buf)
    bad[-1] ^= 0xFF
    assert gc.parse_telemetry_bin_packet(bytes(bad)) == []

    # 128 Hz chest ECG with heavy 50 Hz mains + baseline drift must stay Card 4 green steadily
    fs = 128.0
    t = np.arange(0, 8.0, 1.0 / fs)
    ecg = np.zeros_like(t)
    for bt in np.arange(0.5, 7.6, 0.85):
        ecg += 1.2 * np.exp(-0.5 * ((t - bt) / 0.025) ** 2)
    ecg_noisy = ecg + 0.45 * np.sin(2.0 * np.pi * 50.0 * t) + 0.40 * np.sin(2.0 * np.pi * 0.3 * t)
    q15 = np.clip(ecg_noisy * 7000.0 + 5000.0, -32000, 32000).astype(np.int16)
    hw_128 = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": len(ecg_noisy),
        "raw_q15": q15,
        "filtered": ecg_noisy,
        "imu": np.zeros_like(ecg_noisy),
        "boot_info": {"fs": 128, "tx_fs": 128, "imu_ready": False},
        "meta": {"probs": {"BW": 0.4, "EMG": 0.2, "PLI": 0.9, "MA": 0.1}, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.05,
        "rx_rate_hz": 127.4,
    })
    assert hw_128["ecg_sensor"]["state"] == "ok"
    assert hw_128["leads"]["state"] == "ok"
    assert gc.are_required_hardware_cards_green(hw_128)


def test_card3_rejects_flat_nonzero_dc_bias() -> None:
    """Flat DC at nonzero ADC bias (e.g. 0xB44A..0xB44C, std <= 1) must fail Card 3."""
    flat_q15 = np.tile(np.array([13386, 13387, 13388, 13387], dtype=np.int16), 32)
    hw_flat = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": len(flat_q15),
        "raw_q15": flat_q15,
        "filtered": flat_q15 / 16384.0 * 1.5,
        "imu": np.zeros(len(flat_q15), dtype=np.float64),
        "boot_info": {"fs": 128, "tx_fs": 128, "imu_ready": False},
        "meta": {"probs": {"BW": 0.0, "EMG": 0.0, "PLI": 0.0, "MA": 0.0}, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.05,
        "rx_rate_hz": 128.0,
    })
    assert hw_flat["ecg_sensor"]["state"] == "err"
    assert hw_flat["leads"]["state"] == "err"
    assert not gc.are_required_hardware_cards_green(hw_flat)


def test_arduino_viewer_parser_and_health() -> None:
    """Verify standalone Arduino AD8232 parser and health diagnostics."""
    ard_dir = str(Path(__file__).resolve().parents[2] / "ARDUINO_AD8232_TEST")
    if ard_dir not in sys.path:
        sys.path.insert(0, ard_dir)
    import ad8232_pc_viewer as av  # type: ignore

    parsed = av.parse_arduino_line("ECG_ARD,1024,338,1652,0,0")
    assert parsed == (338, 1652.0, 0, 0)

    # Lead-off condition
    st_lo, _ = av.evaluate_sensor_health([1650.0] * 128, [1] * 128, [0] * 128)
    assert "LEADS OFF" in st_lo

    # Flat DC condition
    st_flat, _ = av.evaluate_sensor_health([1650.0] * 128, [0] * 128, [0] * 128)
    assert "FLAT" in st_flat

    # Healthy ~70 BPM waveform around 1650 mV
    t = np.arange(0, 4.0, 1.0 / 128.0)
    ecg_mv = 1650.0 + sum(800.0 * np.exp(-0.5 * ((t - bt) / 0.025) ** 2) for bt in np.arange(0.4, 3.8, 0.85))
    st_ok, _ = av.evaluate_sensor_health(ecg_mv.tolist(), [0] * len(t), [0] * len(t))
    assert st_ok == "PASS: VALID ECG!"


def test_hardware_lead_off_gpio_bits() -> None:
    """Verify BIN16 LO+ (bit6) / LO- (bit7) bits decode cleanly & trip Card 4 immediately."""
    import struct
    cnt = 16
    raw_vals = [100 + i * 50 for i in range(cnt)]
    filt_vals = [100 + i * 50 for i in range(cnt)]
    # 0xC5 = filter_mask 0x05 | LO+ (0x40) | LO- (0x80)
    buf = bytearray(struct.pack("<BBBBIBBBBBBh", 0xAA, 0x55, 0xB1, cnt, 512, 0xC5, 1, 20, 30, 40, 10, 0))
    for r, f in zip(raw_vals, filt_vals):
        buf.extend(struct.pack("<hh", r, f))
    crc = 0
    for b in buf[2:]:
        crc ^= b
    buf.append(crc)

    pkts = gc.parse_telemetry_bin_packet(bytes(buf))
    assert len(pkts) == cnt
    assert pkts[0]["mask"] == 0x05
    assert pkts[0]["lo_plus"] is True
    assert pkts[0]["lo_minus"] is True

    fs = 128.0
    t = np.arange(0, 4.0, 1.0 / fs)
    ecg = sum(1.2 * np.exp(-0.5 * ((t - bt) / 0.025) ** 2) for bt in np.arange(0.4, 3.8, 0.85))
    q15 = np.clip(ecg * 7000.0 + 4000.0, -32000, 32000).astype(np.int16)
    hw_lo = gc.evaluate_live_hardware_status({
        "port": "COM7",
        "port_open": True,
        "running": True,
        "error": None,
        "n_samples": len(ecg),
        "raw_q15": q15,
        "filtered": ecg,
        "imu": np.zeros_like(ecg),
        "boot_info": {"fs": 128, "tx_fs": 128, "imu_ready": False},
        "meta": {"probs": {"BW": 0.1, "EMG": 0.1, "PLI": 0.1, "MA": 0.1}, "lo_plus": True, "lo_minus": False, "imu_rms_mg": 0.0},
        "last_rx_age_s": 0.05,
        "rx_rate_hz": 128.0,
    })
    assert hw_lo["ecg_sensor"]["state"] == "ok"
    assert hw_lo["leads"]["state"] == "err"
    assert "LO+/LO-" in hw_lo["leads"]["label"]
    assert not gc.are_required_hardware_cards_green(hw_lo)


def test_flat_noise_floor_no_false_alerts() -> None:
    """Microscopic LSB jitter (<0.008 mV ptp) must not trigger fake AI noise or BPM."""
    rng = np.random.default_rng(42)
    tiny_noise = rng.normal(0.0, 0.0002, size=384)
    res = gc.run_gpx10_pipeline(tiny_noise, fs=128.0)
    assert res["bypassed"] is True
    assert res["detected"] == []
    assert res["bpm"] == 0.0
    assert max(res["probs"].values()) == 0.0



