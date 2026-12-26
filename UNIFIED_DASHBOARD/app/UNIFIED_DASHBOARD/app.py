"""
================================================================================
UNIFIED INTELLIGENT ECG DENOISING LAB (Dataset | FPGA PYNQ-Z2 | GPX10 CRTPRO)
================================================================================
Full-width top-docked layout (no left sidebar) for maximum waveform clarity.
Run:
    streamlit run UNIFIED_DASHBOARD/app.py
================================================================================
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Any, Dict

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
GPX10_HOST_DIR = PROJECT_ROOT / "GPX10_LIVE" / "host"

for p in (str(DASHBOARD_DIR), str(GPX10_HOST_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sync_hot_modules(mod_names: tuple[str, ...]) -> None:
    """Reload local modules automatically whenever their .py mtime changes on disk."""
    cache = sys.modules.setdefault("_ecg_studio_mtimes", {})  # type: ignore[assignment]
    for name in mod_names:
        if name not in sys.modules:
            try:
                importlib.import_module(name)
            except ImportError:  # optional module (e.g. Dataset Lab deps missing in this copy)
                continue
        mod = sys.modules.get(name)
        src = getattr(mod, "__file__", None)
        if mod is not None and src:
            mtime = Path(src).stat().st_mtime
            if cache.get(name) != mtime:  # type: ignore[union-attr]
                if name in cache:  # type: ignore[operator]
                    importlib.reload(mod)
                cache[name] = mtime  # type: ignore[index]


_sync_hot_modules((
    "gpx10_live_core",
    "dash_utils.ui_theme",
    "dash_utils.charts",
    "dash_utils.data_loaders",
    "dash_utils.fpga_stream",
    "dash_utils.demo_common",
    "views.dataset_view",
    "views.fpga_view",
    "views.gpx10_view",
))

from dash_utils.ui_theme import apply_dynamic_theme  # noqa: E402


def _render(module: str, func: str, what: str) -> None:
    """Import a page only when it is shown, so a GPX10-only or FPGA-only copy needs only its own files."""
    try:
        fn = getattr(importlib.import_module(module), func)
    except ImportError as err:
        st.warning(f"{what} is not available in this copy (missing module: {err}).")
        return
    fn()


st.set_page_config(
    page_title="Intelligent ECG Denoising Studio",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "ds_signal": None,
        "ds_mixed_cfg": None,
        "ds_filtered": None,
        "ds_ai": None,
        "ds_chain": None,
        "ds_steps": None,
        "ds_metrics": None,
        "ds_has_run": False,
        "ds_win_start": 0.0,
        "ds_thresholds": {"BW": 0.40, "EMG": 0.25, "PLI": 0.40, "MA": 0.30},
        "fpga_signal": None,
        "gpx_signal": None,
        "gpx_stream_client": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()

# ECG_PLATFORM=GPX10 or FPGA (set by the portable demo folders) shows only that board; default: all modes
_ONLY = os.environ.get("ECG_PLATFORM", "").strip().upper()
_MODES = {"GPX10": ["GPX10 (Cranium CRTPRO)"], "FPGA": ["FPGA (PYNQ-Z2)"], "DATASET": ["Dataset Lab"]}.get(
    _ONLY, ["Dataset Lab", "FPGA (PYNQ-Z2)", "GPX10 (Cranium CRTPRO)"])

# Top Navigation Bar (clean alignment, zero sidebar, dynamic platform theme)
with st.container(border=True):
    h_left, h_right = st.columns([1.25, 1.75], vertical_alignment="center")
    with h_left:
        st.markdown("### :material/monitor_heart: Intelligent ECG Studio")
        st.caption({"GPX10": "Ambient GPX10 Pro · AI-gated ECG denoising on the MX8 AI core",
                    "FPGA": "PYNQ-Z2 FPGA · AI-gated ECG denoising in programmable logic"}.get(
            _ONLY, "Dataset Lab (Blue)  ·  PYNQ-Z2 FPGA (Pink)  ·  Ambient GPX10PRO CRTPRO (Green)"))
    with h_right:
        selected_platform = st.segmented_control(
            "Select workspace mode",
            options=_MODES,
            default=_MODES[-1],
            key="main_platform_mode",
            label_visibility="collapsed",
            width="stretch",
        )
        if selected_platform is None:
            selected_platform = _MODES[-1]

apply_dynamic_theme(selected_platform)

if selected_platform == "Dataset Lab":
    _render("views.dataset_view", "render_dataset_view", "Dataset Lab")
elif selected_platform == "FPGA (PYNQ-Z2)":
    _render("views.fpga_view", "render_fpga_view", "The FPGA page")
else:
    _render("views.gpx10_view", "render_gpx10_view", "The GPX10 page")
