"""Clean, colorful Plotly visualization helpers for UNIFIED_DASHBOARD."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLOR_RAW = "#DC2626"      # Crimson
COLOR_FILT = "#2563EB"     # Royal Blue
COLOR_CLEAN = "#16A34A"    # Emerald Green
COLOR_IMU = "#D97706"      # Amber
COLOR_AI = "#7C3AED"       # Violet


CHART_VERSION = 4

def plot_dual_waveforms(
    t: np.ndarray,
    raw: np.ndarray,
    filtered: Optional[np.ndarray],
    clean: Optional[np.ndarray] = None,
    overlay: bool = False,
    title_top: str = "Raw Input ECG",
    title_bot: str = "Denoised ECG Output",
    filt_color: str = COLOR_FILT,
    min_y_span: Optional[float] = None,
) -> go.Figure:
    """Plot colorful stacked (or overlaid) ECG signals harmonized to active platform color."""
    if overlay:
        fig = go.Figure()
        if clean is not None:
            fig.add_trace(go.Scatter(x=t, y=clean, name="Clean Ref", line=dict(color="#0D9488", width=1.6, dash="dash")))
        fig.add_trace(go.Scatter(x=t, y=raw, name="Raw Noisy ECG", line=dict(color=COLOR_RAW, width=1.4), opacity=0.72))
        if filtered is not None:
            fig.add_trace(go.Scatter(x=t, y=filtered, name="Filtered ECG", line=dict(color=filt_color, width=2.4)))
        fig.update_layout(
            height=430,
            template="plotly_white",
            margin=dict(l=48, r=20, t=36, b=36),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
            xaxis_title="Time (s)",
            yaxis_title="Amplitude (mV)",
            uirevision="ecg_live_const",
        )
        return fig

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(title_top, title_bot),
    )
    if clean is not None:
        fig.add_trace(go.Scatter(x=t, y=clean, name="Clean Ref", line=dict(color="#0D9488", width=1.3, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=raw, name="Raw Noisy ECG", line=dict(color=COLOR_RAW, width=1.6)), row=1, col=1)

    if filtered is not None:
        if clean is not None:
            fig.add_trace(go.Scatter(x=t, y=clean, name="Clean Ref (bot)", showlegend=False, line=dict(color="#0D9488", width=1.3, dash="dot")), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=filtered, name="Filtered ECG", line=dict(color=filt_color, width=2.2)), row=2, col=1)

    fig.update_layout(
        height=500,
        template="plotly_white",
        margin=dict(l=48, r=20, t=40, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0.0),
        uirevision="ecg_live_const",
    )
    fig.update_yaxes(title_text="mV", row=1, col=1)
    fig.update_yaxes(title_text="mV", row=2, col=1)
    if min_y_span is not None and min_y_span > 0.0:
        if len(raw) > 0 and float(np.max(raw) - np.min(raw)) < min_y_span:
            med_r = float(np.median(raw))
            fig.update_yaxes(range=[med_r - 0.5 * min_y_span, med_r + 0.5 * min_y_span], row=1, col=1)
        if filtered is not None and len(filtered) > 0 and float(np.max(filtered) - np.min(filtered)) < min_y_span:
            med_f = float(np.median(filtered))
            fig.update_yaxes(range=[med_f - 0.5 * min_y_span, med_f + 0.5 * min_y_span], row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    return fig


def plot_imu_motion_trace(t: np.ndarray, imu_mg: np.ndarray) -> go.Figure:
    """Plot synchronized onboard IMU dynamic acceleration (mg) with motion threshold line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=imu_mg,
            name="IMU Motion RMS (mg)",
            fill="tozeroy",
            fillcolor="rgba(217, 119, 6, 0.14)",
            line=dict(color=COLOR_IMU, width=1.8),
        )
    )
    fig.add_hline(y=35.0, line_dash="dash", line_color="#DC2626", annotation_text="Motion Trigger (35 mg)")
    fig.update_layout(
        height=200,
        template="plotly_white",
        margin=dict(l=48, r=20, t=28, b=32),
        xaxis_title="Time (s)",
        yaxis_title="Accel RMS (mg)",
        uirevision="imu_live_const",
    )
    return fig


def plot_noise_confidence_bars(
    probs: Dict[str, float],
    thresholds: Dict[str, float],
) -> go.Figure:
    """Semantic confidence bars: Crimson Red when detected, Emerald Green when clean."""
    classes = ["BW", "EMG", "PLI", "MA"]
    vals = [float(probs.get(c, 0.0)) for c in classes]
    thrs = [float(thresholds.get(c, 0.35)) for c in classes]
    colors = [
        COLOR_RAW if v >= t else COLOR_CLEAN
        for v, t in zip(vals, thrs)
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=classes,
            x=vals,
            orientation="h",
            marker_color=colors,
            text=[f"{'ALERT' if v >= t else 'CLEAN'} {v:.2f}" for v, t in zip(vals, thrs)],
            textposition="outside",
            cliponaxis=False,
            name="Confidence",
        )
    )
    fig.update_layout(
        height=220,
        template="plotly_white",
        margin=dict(l=40, r=24, t=16, b=28),
        xaxis=dict(range=[0.0, 1.35], title="Probability"),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
        uirevision="bars_live_const",
    )
    return fig


def plot_power_comparison_bar(gpx10_mw: float, fpga_w: float = 1.666) -> go.Figure:
    """Visual log-scale / dual metric bar comparing PYNQ-Z2 (1,666 mW) vs GPX10PRO (<1 mW)."""
    fpga_mw = fpga_w * 1000.0
    fig = go.Figure(
        data=[
            go.Bar(
                x=["PYNQ-Z2 FPGA (Vivado)", "GPX10PRO Cranium (AON Model)"],
                y=[fpga_mw, gpx10_mw],
                marker_color=["#DB2777", "#059669"],
                text=[f"{fpga_mw:.0f} mW (1.666 W)", f"{gpx10_mw:.2f} mW"],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        height=240,
        template="plotly_white",
        margin=dict(l=48, r=20, t=24, b=32),
        yaxis=dict(type="log", title="On-Chip Power (mW, log scale)"),
    )
    return fig


# ---------------------------------------------------------------------------------------------
# [mx8] ECG-monitor style live strip: ECG-paper grid, real time axis from packet seq (on-board
# inference pauses drawn as breaks, not stitched), optional display-only zero-phase smoothing,
# R-peak markers + heart rate, raw ADC in a small panel underneath.
# ---------------------------------------------------------------------------------------------
ECG_PAPER_BG = "#FFF8F8"
ECG_GRID_MINOR = "#FBE1E4"
ECG_GRID_MAJOR = "#F2A9B3"
ECG_TRACE = "#0B1F33"

_DISPLAY_FILTERS = {
    "Clean (0.5–25 Hz)": ("raw", 25.0),
    "Diagnostic (0.5–40 Hz)": ("raw", 40.0),
    "Board output (as filtered on GPX10)": ("board", None),
}
_V_TO_MV = 1000.0


def _nice_step(x: float) -> float:
    if not np.isfinite(x) or x <= 0.0:
        return 0.1
    e = 10.0 ** np.floor(np.log10(x))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * e >= x:
            return float(m * e)
    return float(10.0 * e)


def _segments(seq: Optional[np.ndarray], n: int) -> List[np.ndarray]:
    if seq is None or len(seq) != n or n == 0:
        return [np.arange(n)]
    br = np.where(np.diff(np.asarray(seq, dtype=np.int64)) != 1)[0]
    return np.split(np.arange(n), br + 1)


def ecg_display_filter(v: np.ndarray, fs: float, fc: Optional[float]) -> np.ndarray:
    """Zero-phase ECG cleaning for display (no time shift, so the beat shape is not distorted).

    1. baseline removal with two median filters (0.2 s then 0.6 s): removes wander without the
       dip after each R wave that a causal high-pass filter creates;
    2. zero-phase notches at 50 Hz (mains) and 27.5 Hz (the board's interference line);
    3. zero-phase 4th-order Butterworth low-pass at fc.
    """
    from scipy import signal as _sig
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    if n < 8:
        return v - (float(np.median(v)) if n else 0.0)
    pad = min(n - 1, int(1.5 * fs))
    vp = np.pad(v, pad, mode="reflect")
    k1 = int(0.2 * fs) | 1
    k2 = int(0.6 * fs) | 1
    if n >= k2:
        vp = vp - _sig.medfilt(_sig.medfilt(vp, k1), k2)
    else:
        vp = vp - float(np.median(vp))
    if fc is not None and n > 24:
        for f0 in (50.0, 27.5):
            if f0 < 0.48 * fs:
                bn, an = _sig.iirnotch(f0, 8.0, fs)
                vp = _sig.filtfilt(bn, an, vp)
        sos = _sig.butter(4, min(fc, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
        vp = _sig.sosfiltfilt(sos, vp)
    return vp[pad:pad + n]


def _ecg_paper_axes(fig: go.Figure, y: np.ndarray, x_span: float, y_title: str) -> None:
    lo, hi = (float(np.percentile(y, 0.3)), float(np.percentile(y, 99.7))) if len(y) else (-1.0, 1.0)
    span = max(hi - lo, 1e-9)
    minor_y = _nice_step(span / 12.0)
    major_y = 5.0 * minor_y
    y0 = np.floor((lo - 0.12 * span) / major_y) * major_y
    y1 = np.ceil((hi + 0.18 * span) / major_y) * major_y
    grid = dict(showgrid=True, gridcolor=ECG_GRID_MAJOR, gridwidth=1.0,
                minor=dict(showgrid=True, gridcolor=ECG_GRID_MINOR, gridwidth=0.6),
                zeroline=False, showline=False, ticks="")
    # ECG paper at 25 mm/s: big box 0.2 s, small box 0.04 s; label whole seconds only
    tv = np.round(np.arange(0.0, x_span + 1e-6, 0.2), 3)
    fig.update_xaxes(range=[0.0, x_span], tickmode="array", tickvals=tv,
                     ticktext=[f"{v:.0f}" if abs(v - round(v)) < 1e-6 else "" for v in tv],
                     minor_dtick=0.04, title_text="time (s)", **grid)
    fig.update_yaxes(range=[y0, y1], dtick=major_y, minor_dtick=minor_y, title_text=y_title, **grid)


def _windowed(seq: Optional[np.ndarray], n: int, fs: float, window_s: float):
    """Time axis (s) from seq, the gap-free segments, and the index set inside the last window_s."""
    segs = _segments(seq, n)
    if seq is not None and len(seq) == n and n > 0:
        tt = (np.asarray(seq, dtype=np.float64) - float(seq[0])) / fs
    else:
        tt = np.arange(n) / fs
    t_end = float(tt[-1]) if n else 0.0
    t0 = max(0.0, t_end - window_s)
    return tt - t0, segs, t0


def _line_with_gaps(tt: np.ndarray, y: np.ndarray, segs: List[np.ndarray]):
    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    pauses = []
    for k, s in enumerate(segs):
        if not len(s):
            continue
        if k > 0 and xs:
            xs.append(None); ys.append(None)
            pauses.append((float(tt[segs[k - 1][-1]]), float(tt[s[0]])))
        xs.extend(tt[s].tolist()); ys.extend(y[s].tolist())
    return xs, ys, pauses


def plot_ecg_monitor(
    ecg_board: np.ndarray,
    raw: np.ndarray,
    fs: float,
    seq: Optional[np.ndarray] = None,
    display_filter: str = "Clean (0.5–25 Hz)",
    window_s: float = 5.0,
    title: str = "Live ECG",
    show_peaks: bool = True,
) -> go.Figure:
    """ECG strip on ECG paper. Filters the whole buffer per gap-free segment, then shows the last window_s."""
    from scipy import signal as _sig

    src, fc = _DISPLAY_FILTERS.get(display_filter, ("raw", 25.0))
    base = np.asarray(raw if src == "raw" else ecg_board, dtype=np.float64) * _V_TO_MV
    n = len(base)
    tt, segs, _ = _windowed(seq, n, fs, window_s)
    y = np.zeros(n)
    for s in segs:
        if len(s):
            y[s] = ecg_display_filter(base[s], fs, fc) if src == "raw" else base[s] - float(np.median(base[s]))

    vis = tt >= -1e-9
    segs_v = [s[vis[s]] for s in segs if len(s[vis[s]])]
    xs, ys, pauses = _line_with_gaps(tt, y, segs_v)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="ECG",
                             line=dict(color=ECG_TRACE, width=1.8),
                             hovertemplate="%{x:.2f} s<br>%{y:.1f} mV<extra></extra>"))
    hr_txt = ""
    if show_peaks and n > int(2 * fs):
        yv = y[vis]
        pol = 1.0 if abs(np.percentile(yv, 99.7)) >= abs(np.percentile(yv, 0.3)) else -1.0
        span = float(np.ptp(yv)) or 1.0
        pk_all: List[int] = []
        rr: List[float] = []
        for s in segs:
            if len(s) < int(1.0 * fs):
                continue
            pk, _ = _sig.find_peaks(pol * y[s], height=0.45 * float(np.percentile(pol * y[s], 99.5)),
                                    distance=int(0.30 * fs), prominence=0.35 * span)
            idx = s[pk]
            rr.extend(np.diff(tt[idx]).tolist())
            pk_all.extend([i for i in idx if vis[i]])
        if pk_all:
            idx = np.array(pk_all)
            fig.add_trace(go.Scatter(x=tt[idx], y=y[idx] + pol * 0.08 * span, mode="markers", name="R peak",
                                     marker=dict(symbol="triangle-down" if pol > 0 else "triangle-up", size=8, color="#DC2626"),
                                     hoverinfo="skip"))
        rr = [r for r in rr if 0.3 <= r <= 2.0]
        if rr:
            hr_txt = f"♥ {60.0 / float(np.median(rr)):.0f} bpm"
    for a, b in pauses:
        fig.add_vrect(x0=a, x1=b, fillcolor="#E5E7EB", opacity=0.6, line_width=0, layer="below")
    _ecg_paper_axes(fig, y[vis] if vis.any() else y, window_s, "mV (sensor out)")
    fig.update_layout(
        height=360, template="plotly_white", plot_bgcolor=ECG_PAPER_BG,
        margin=dict(l=56, r=16, t=44, b=40), showlegend=False,
        title=dict(text=f"<b>{title}</b>" + (f"   <span style='color:#DC2626'>{hr_txt}</span>" if hr_txt else ""),
                   x=0.0, xanchor="left", font=dict(size=15)),
        uirevision="ecg_monitor_const",
    )
    return fig


def plot_raw_monitor(
    raw: np.ndarray,
    fs: float,
    seq: Optional[np.ndarray] = None,
    window_s: float = 5.0,
    title: str = "Raw ECG · straight from the ADC (no filtering)",
) -> go.Figure:
    """Raw ADC samples exactly as received (no filtering, no offset removal), same ECG-paper style."""
    r = np.asarray(raw, dtype=np.float64) * _V_TO_MV
    n = len(r)
    tt, segs, _ = _windowed(seq, n, fs, window_s)
    vis = tt >= -1e-9
    segs_v = [s[vis[s]] for s in segs if len(s[vis[s]])]
    xs, ys, pauses = _line_with_gaps(tt, r, segs_v)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Raw ADC",
                             line=dict(color="#6B7280", width=1.2),
                             hovertemplate="%{x:.2f} s<br>%{y:.1f} mV<extra></extra>"))
    for a, b in pauses:
        fig.add_vrect(x0=a, x1=b, fillcolor="#E5E7EB", opacity=0.6, line_width=0, layer="below")
    _ecg_paper_axes(fig, r[vis] if vis.any() else r, window_s, "mV (ADC input)")
    fig.update_layout(
        height=300, template="plotly_white", plot_bgcolor=ECG_PAPER_BG,
        margin=dict(l=56, r=16, t=44, b=40), showlegend=False,
        title=dict(text=f"<b>{title}</b>", x=0.0, xanchor="left", font=dict(size=15)),
        uirevision="raw_monitor_const",
    )
    return fig
