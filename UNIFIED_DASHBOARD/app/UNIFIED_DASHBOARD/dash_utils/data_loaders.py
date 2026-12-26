"""Shared horizontal top-docked signal loader wrapping ecg_filter_lab_ai/utils/io.py."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DASHBOARD_DIR.parent
ECG_LAB_DIR = PROJECT_ROOT / "ecg_filter_lab_ai"
AI_FILTERS_SRC = PROJECT_ROOT / "AI+Filters" / "src"
FPGA_LIVE_DIR = PROJECT_ROOT / "FPGA_LIVE"
GPX10_HOST_DIR = PROJECT_ROOT / "GPX10_LIVE" / "host"

for p in (str(PROJECT_ROOT), str(ECG_LAB_DIR), str(AI_FILTERS_SRC), str(FPGA_LIVE_DIR), str(GPX10_HOST_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from utils.io import create_mixed_signal, list_available_signals, load_signal_file  # type: ignore  # noqa: E402
    DATASET_LAB_AVAILABLE = True
except ImportError:  # ecg_filter_lab_ai/ not present in this copy -> GPX10 / FPGA live modes still work
    DATASET_LAB_AVAILABLE = False

    def list_available_signals(*_a, **_k):  # type: ignore
        return []

    def load_signal_file(*_a, **_k):  # type: ignore
        return None

    def create_mixed_signal(*_a, **_k):  # type: ignore
        return None


@st.cache_data(ttl=60, max_entries=4)
def get_cached_signals() -> List[Dict[str, Any]]:
    return list_available_signals(PROJECT_ROOT)


def normalize_noise_label(raw_name: str) -> str:
    if raw_name in ("BW", "BASELINE_WANDER"):
        return "BASELINE_WANDER"
    if raw_name in ("MA", "MOTION_ARTIFACT"):
        return "MOTION_ARTIFACT"
    return raw_name


def render_top_signal_picker(key_prefix: str) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """
    Aligned horizontal signal loader for the top control bar (no left sidebar).
    Supports Browse Project Data (Single Noise, Mixed Noise, AI Auto-Detect) & Upload File.
    """
    r1_c1, r1_c2 = st.columns([1.0, 2.0], vertical_alignment="bottom")
    with r1_c1:
        load_method = st.segmented_control(
            "Input source",
            options=["Browse Project Data", "Upload File"],
            default="Browse Project Data",
            key=f"{key_prefix}_load_method",
            width="stretch",
        )
        if load_method is None:
            load_method = "Browse Project Data"

    if load_method == "Browse Project Data":
        available_files = get_cached_signals()
        if not available_files:
            st.warning("No signal files found in project dataset directories.")
            return None, None

        main_noise_types = ["BASELINE_WANDER", "PLI", "EMG", "MOTION_ARTIFACT"]
        noise_snr_map: Dict[str, set] = {nt: set() for nt in main_noise_types}
        for f in available_files:
            n_norm = normalize_noise_label(str(f.get("noise_class", "UNKNOWN")))
            snr = f.get("snr_db")
            if n_norm in noise_snr_map and snr is not None:
                noise_snr_map[n_norm].add(snr)

        noise_types = [nt for nt in main_noise_types if noise_snr_map[nt]]
        noise_display = {
            "BASELINE_WANDER": "BW — Baseline Wander",
            "PLI": "PLI — Power Line (50 Hz)",
            "EMG": "EMG — Muscle Noise",
            "MOTION_ARTIFACT": "MA — Motion Artifact",
        }

        with r1_c2:
            mode_tab = st.segmented_control(
                "Signal category",
                options=["Single Noise", "Mixed Noise", "AI Auto-Detect"],
                default="Single Noise",
                key=f"{key_prefix}_sig_mode",
                width="stretch",
            )
            if mode_tab is None:
                mode_tab = "Single Noise"

        if mode_tab == "Single Noise":
            c_n, c_s, c_info, c_btn = st.columns([1.8, 0.9, 1.5, 0.9], vertical_alignment="bottom")
            with c_n:
                selected_noise = st.selectbox(
                    "Noise type",
                    options=noise_types,
                    format_func=lambda x: noise_display.get(x, x),
                    key=f"{key_prefix}_single_noise",
                )
            snrs = sorted(noise_snr_map.get(selected_noise, []), reverse=True)
            with c_s:
                selected_snr = st.selectbox("SNR (dB)", options=snrs, key=f"{key_prefix}_single_snr")
            matches = [
                f for f in available_files
                if normalize_noise_label(str(f.get("noise_class"))) == selected_noise and f.get("snr_db") == selected_snr
            ]
            with c_info:
                if matches:
                    fi = matches[0]
                    st.caption(f"{fi['name']} · {fi['n_samples']} pts @ {fi['sampling_rate']:.0f} Hz")
            with c_btn:
                if matches and st.button("Load signal", type="primary", key=f"{key_prefix}_btn_single", width="stretch"):
                    return load_signal_file(matches[0]["path"]), None

        elif mode_tab == "Mixed Noise":
            c_num, c_btn = st.columns([3.2, 1.0], vertical_alignment="bottom")
            with c_num:
                num_comp = int(st.segmented_control("Noise components", [1, 2, 3, 4], default=2, key=f"{key_prefix}_mix_num") or 2)
            mix_cols = st.columns(num_comp, vertical_alignment="bottom")
            mixed_cfg: List[Dict[str, Any]] = []
            for i in range(num_comp):
                with mix_cols[i]:
                    cn = st.selectbox(
                        f"Component {i + 1}",
                        options=noise_types,
                        format_func=lambda x: noise_display.get(x, x).split(" — ")[0],
                        index=min(i, len(noise_types) - 1),
                        key=f"{key_prefix}_mix_n_{i}",
                    )
                    csnrs = sorted(noise_snr_map.get(cn, []), reverse=True)
                    csnr = st.selectbox(f"SNR {i + 1} (dB)", options=csnrs, key=f"{key_prefix}_mix_s_{i}")
                    mixed_cfg.append({"noise": cn, "snr": csnr})
            with c_btn:
                if st.button("Load mixed", type="primary", key=f"{key_prefix}_btn_mixed", width="stretch"):
                    sig = create_mixed_signal(mixed_cfg, available_files, PROJECT_ROOT)
                    if sig is None:
                        st.error("Failed to create mixed signal.")
                        return None, None
                    return sig, mixed_cfg

        else:
            c_f, c_btn = st.columns([3.8, 1.0], vertical_alignment="bottom")
            options = []
            fmap: Dict[str, Dict[str, Any]] = {}
            for f in available_files:
                snr_str = f"{f.get('snr_db')} dB" if f.get("snr_db") is not None else "N/A"
                lbl = f"{f['name']} | {f.get('noise_class', 'UNK')} | {snr_str}"
                options.append(lbl)
                fmap[lbl] = f
            with c_f:
                sel = st.selectbox("Select any signal for AI auto-detection", options=options, key=f"{key_prefix}_auto_sel")
            fi = fmap[sel]
            with c_btn:
                if st.button("Load signal", type="primary", key=f"{key_prefix}_btn_auto", width="stretch"):
                    return load_signal_file(fi["path"]), None

    else:
        c_up, c_btn = st.columns([3.8, 1.0], vertical_alignment="bottom")
        with c_up:
            uploaded = st.file_uploader(
                "Upload ECG file (.npz, .csv, or .dat + .hea pair)",
                type=["npz", "csv", "dat", "hea"],
                accept_multiple_files=True,
                key=f"{key_prefix}_uploader",
            )
        if uploaded:
            dat_f = next((f for f in uploaded if f.name.lower().endswith(".dat")), None)
            hea_f = next((f for f in uploaded if f.name.lower().endswith(".hea")), None)
            single_f = next((f for f in uploaded if not f.name.lower().endswith((".dat", ".hea"))), None)
            with c_btn:
                if dat_f is not None and hea_f is not None:
                    if st.button("Load WFDB", type="primary", key=f"{key_prefix}_btn_wfdb", width="stretch"):
                        with tempfile.TemporaryDirectory() as td:
                            dp = Path(td) / dat_f.name
                            hp = Path(td) / hea_f.name
                            dp.write_bytes(dat_f.getvalue())
                            hp.write_bytes(hea_f.getvalue())
                            return load_signal_file(str(dp)), None
                elif dat_f is not None:
                    st.warning("Need both .dat & .hea")
                elif single_f is not None:
                    if st.button("Load file", type="primary", key=f"{key_prefix}_btn_up", width="stretch"):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(single_f.name).suffix) as tmp:
                            tmp.write(single_f.getvalue())
                            tpath = tmp.name
                        return load_signal_file(tpath), None

    return None, None
