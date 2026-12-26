"""Shared building blocks of the GPX10 and FPGA demo pages.

Layout both pages use (the system architecture, left to right):
    raw ECG from the board (top scope)  ->  AI noise classifier  ->  only the filters for the detected
    noises are switched on (cascade panel, right)  ->  filtered ECG (bottom scope)
plus: live metrics row, noise/filter activity timeline, diagnostic report (HTML + PNG), and a comparison
with other ECG platforms at the bottom.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dash_utils.charts import (  # type: ignore
    ECG_PAPER_BG,
    _ecg_paper_axes,
    _line_with_gaps,
    _windowed,
)

DEMO_VERSION = 1
DASHBOARD_DIR = Path(__file__).resolve().parents[1]
SETTINGS_PATH = DASHBOARD_DIR / "demo_settings.json"
REPORTS_DIR = DASHBOARD_DIR.parent / "reports"

CLASSES = ["BW", "EMG", "PLI", "MA"]
NOISE_NAME = {"BW": "Baseline wander", "EMG": "Muscle noise (EMG)", "PLI": "Power-line 50 Hz", "MA": "Motion artifact"}
NOISE_SHORT = {"BW": "BW", "EMG": "EMG", "PLI": "PLI", "MA": "MOTION"}
NOISE_COLOR = {"BW": "#2563EB", "EMG": "#D97706", "PLI": "#7C3AED", "MA": "#DC2626"}
V_TO_MV = 1000.0

# ---------------------------------------------------------------------------------------------
# settings (port, baud, URL, power entries) persist next to the dashboard, so another laptop
# keeps its own COM port once chosen
# ---------------------------------------------------------------------------------------------


def load_settings() -> Dict[str, Any]:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(**kv: Any) -> None:
    cur = load_settings()
    changed = False
    for k, v in kv.items():
        if cur.get(k) != v:
            cur[k] = v
            changed = True
    if changed:
        try:
            SETTINGS_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------
# scopes
# ---------------------------------------------------------------------------------------------


def plot_scope(
    y: np.ndarray,
    fs: float,
    seq: Optional[np.ndarray] = None,
    window_s: float = 5.0,
    title: str = "",
    color: str = "#0B1F33",
    center: bool = True,
    height: int = 290,
    units: str = "mV",
    scale: float = V_TO_MV,
    note: str = "",
) -> go.Figure:
    """ECG-paper scope of the last window_s seconds. center=True removes each gap-free segment's
    median (display offset only, the samples are not filtered). Grey bands = gaps in the stream."""
    v = np.asarray(y, dtype=np.float64) * scale
    n = len(v)
    tt, segs, _ = _windowed(seq, n, fs, window_s)
    if center:
        for s in segs:
            if len(s):
                v[s] = v[s] - float(np.median(v[s]))
    vis = tt >= -1e-9
    segs_v = [s[vis[s]] for s in segs if len(s[vis[s]])]
    xs, ys, pauses = _line_with_gaps(tt, v, segs_v)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1.5),
                             hovertemplate="%{x:.2f} s<br>%{y:.2f} " + units + "<extra></extra>"))
    for a, b in pauses:
        fig.add_vrect(x0=a, x1=b, fillcolor="#E5E7EB", opacity=0.6, line_width=0, layer="below")
    _ecg_paper_axes(fig, v[vis] if vis.any() else v, window_s, units)
    t_txt = f"<b>{title}</b>" + (f"   <span style='color:#6B7280;font-size:12px'>{note}</span>" if note else "")
    fig.update_layout(height=height, template="plotly_white", plot_bgcolor=ECG_PAPER_BG,
                      margin=dict(l=56, r=12, t=40, b=36), showlegend=False,
                      title=dict(text=t_txt, x=0.0, xanchor="left", font=dict(size=14)),
                      uirevision=f"scope_{title}")
    return fig


# ---------------------------------------------------------------------------------------------
# AI + filter cascade panel
# ---------------------------------------------------------------------------------------------

_CASCADE_CSS = """
<style>
.cas {font-family: Inter, Segoe UI, sans-serif; font-size: 13px;}
.cas .io {background:#F3F4F6;border-radius:8px;padding:6px 10px;margin:2px 0;color:#374151;font-weight:600;text-align:center}
.cas .arrow {text-align:center;color:#9CA3AF;line-height:12px;font-size:12px}
.cas .st {border-radius:9px;padding:7px 10px;margin:2px 0;border:2px solid #E5E7EB;background:#FAFAFA;color:#9CA3AF}
.cas .st .h {display:flex;justify-content:space-between;align-items:center;font-weight:700}
.cas .st .d {font-size:11.5px;margin-top:2px}
.cas .st.on {background:#ECFDF5;border-color:#10B981;color:#065F46;box-shadow:0 0 0 3px rgba(16,185,129,.15)}
.cas .st.always {background:#F8FAFC;border-color:#CBD5E1;color:#334155}
.cas .badge {font-size:10.5px;padding:1px 7px;border-radius:999px;background:#E5E7EB;color:#6B7280;font-weight:700}
.cas .st.on .badge {background:#10B981;color:white}
.cas .st.always .badge {background:#64748B;color:white}
.cas .dot {display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:middle}
</style>
"""


def render_cascade(stages: List[Dict[str, Any]], src_label: str = "Raw ECG (ADC)", out_label: str = "Filtered ECG") -> None:
    """stages: [{name, spec, noise (class key or ''), on (bool), always (bool), prob (float|None)}]"""
    parts = [_CASCADE_CSS, "<div class='cas'>", f"<div class='io'>{html.escape(src_label)}</div>"]
    for s in stages:
        cls = "always" if s.get("always") else ("on" if s.get("on") else "")
        badge = "ALWAYS" if s.get("always") else ("ON" if s.get("on") else "OFF · bypassed")
        nz = s.get("noise", "")
        dot = f"<span class='dot' style='background:{NOISE_COLOR.get(nz, '#94A3B8')}'></span>" if nz else ""
        prob = s.get("prob")
        ptxt = f" · AI {prob:.2f}" if isinstance(prob, (int, float)) else ""
        parts.append("<div class='arrow'>&#9660;</div>")
        parts.append(f"<div class='st {cls}'><div class='h'><span>{dot}{html.escape(s['name'])}</span>"
                     f"<span class='badge'>{badge}</span></div>"
                     f"<div class='d'>{html.escape(s.get('spec', ''))}{html.escape(ptxt)}</div></div>")
    parts.append("<div class='arrow'>&#9660;</div>")
    parts.append(f"<div class='io'>{html.escape(out_label)}</div></div>")
    st.html("".join(parts))


def plot_prob_bars(probs: Dict[str, float], thr: Dict[str, float], height: int = 210) -> go.Figure:
    ks = CLASSES
    vals = [float(probs.get(k, 0.0)) for k in ks]
    cols = [NOISE_COLOR[k] if v >= thr.get(k, 0.5) else "#CBD5E1" for k, v in zip(ks, vals)]
    fig = go.Figure(go.Bar(x=vals, y=[NOISE_SHORT[k] for k in ks], orientation="h", marker_color=cols,
                           text=[f"{v:.2f}" for v in vals], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    for i, k in enumerate(ks):
        t = thr.get(k)
        if t is not None:
            fig.add_shape(type="line", x0=t, x1=t, y0=i - 0.42, y1=i + 0.42, line=dict(color="#111827", width=2, dash="dot"))
    fig.update_layout(height=height, margin=dict(l=8, r=30, t=8, b=24), template="plotly_white", showlegend=False,
                      xaxis=dict(range=[0, 1.08], title=None, tickvals=[0, 0.25, 0.5, 0.75, 1.0]),
                      yaxis=dict(autorange="reversed"), uirevision="prob_bars")
    return fig


# ---------------------------------------------------------------------------------------------
# noise / filter activity over time
# ---------------------------------------------------------------------------------------------


def plot_activity_timeline(
    hist: Sequence[Dict[str, Any]],
    thresholds: Dict[str, float],
    stage_rows: List[tuple],
    window_s: float = 120.0,
    height: int = 330,
) -> go.Figure:
    """hist items: {t (epoch s), probs {cls: p}, active {row_name: bool}}; stage_rows: [(row_name, color)]"""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.16,
                        subplot_titles=("AI noise probability (dotted = decision threshold)", "Filters switched on"))
    if hist:
        t_end = float(hist[-1]["t"])
        h = [x for x in hist if x["t"] >= t_end - window_s]
        tt = np.array([x["t"] - t_end for x in h])
        for k in CLASSES:
            fig.add_trace(go.Scatter(x=tt, y=[float(x["probs"].get(k, 0.0)) for x in h], mode="lines",
                                     line=dict(color=NOISE_COLOR[k], width=2, shape="hv"), name=NOISE_SHORT[k],
                                     hovertemplate=NOISE_SHORT[k] + " %{y:.2f} at %{x:.1f} s<extra></extra>"), row=1, col=1)
            if k in thresholds:
                fig.add_trace(go.Scatter(x=[-window_s, 0], y=[thresholds[k]] * 2, mode="lines", showlegend=False,
                                         line=dict(color=NOISE_COLOR[k], width=1, dash="dot"), hoverinfo="skip"), row=1, col=1)
        for i, (name, color) in enumerate(stage_rows):
            on = np.array([1.0 if x["active"].get(name) else np.nan for x in h])
            fig.add_trace(go.Scatter(x=tt, y=np.where(np.isnan(on), np.nan, i), mode="lines", showlegend=False,
                                     line=dict(color=color, width=12), connectgaps=False,
                                     hovertemplate=name + " ON at %{x:.1f} s<extra></extra>"), row=2, col=1)
    fig.update_yaxes(range=[-0.02, 1.05], row=1, col=1, title_text="p")
    fig.update_yaxes(range=[-0.6, max(len(stage_rows), 1) - 0.4], row=2, col=1, tickmode="array",
                     tickvals=list(range(len(stage_rows))), ticktext=[n for n, _ in stage_rows])
    fig.update_xaxes(range=[-window_s, 0.5], row=2, col=1, title_text="seconds before now")
    fig.update_layout(height=height, template="plotly_white", margin=dict(l=8, r=8, t=56, b=36),
                      legend=dict(orientation="h", y=1.2, x=1.0, xanchor="right", yanchor="bottom"), uirevision="activity")
    fig.update_annotations(x=0.0, xanchor="left", font_size=13)
    return fig


# ---------------------------------------------------------------------------------------------
# comparison with other platforms / technologies
# ---------------------------------------------------------------------------------------------

REFERENCE_ROWS: List[Dict[str, str]] = [
    {"Platform": "Wearable MCU running TinyML (STM32L4 / nRF52840, Cortex-M4F @ 64 MHz)",
     "AI on device": "Yes (CMSIS-NN INT8 CNN)", "Inference time": "6–53 ms", "Power (active)": "5–15 mW",
     "Adaptive filtering": "Possible in software", "Source": "Reference figures in GPX10_LIVE benchmark table (wearable TinyML ECG reports)"},
    {"Platform": "Commercial ECG patch (MAX30003 AFE + nRF52840 BLE)",
     "AI on device": "No (fixed DSP)", "Inference time": "—", "Power (active)": "≈12 mW (AFE 85 µW + MCU/BLE)",
     "Adaptive filtering": "No: fixed filters always on", "Source": "MAX30003 / nRF52840 datasheets (project benchmark table)"},
    {"Platform": "Dual-channel AFE (TI ADS1292R + Cortex-M4F)",
     "AI on device": "No (fixed DSP)", "Inference time": "—", "Power (active)": "≈15.5 mW (AFE ≈0.75 mW + MCU)",
     "Adaptive filtering": "No: fixed IIR / wavelet", "Source": "TI ADS1292R datasheet (project benchmark table)"},
    {"Platform": "Offline deep denoiser (U-Net / DeepCEDNet class) on GPU/PC",
     "AI on device": "No (needs GPU / high-watt CPU)", "Inference time": "offline / batch", "Power (active)": "watts",
     "Adaptive filtering": "Learned end-to-end; may smooth pathological waves", "Source": "Technical report §7 (Intelligent_ECG_Denoising_Technical_Report.pdf)"},
    {"Platform": "Conventional fixed digital filters (any MCU)",
     "AI on device": "No", "Inference time": "—", "Power (active)": "low",
     "Adaptive filtering": "No: always attenuates, distorts clean beats", "Source": "Technical report §7"},
]


_CMP_COLS = ["Platform", "Measured here", "AI on device", "Inference time", "Signal latency", "Power (active)",
             "Adaptive filtering", "Source"]


def render_comparison(measured_rows: List[Dict[str, str]], key: str) -> List[Dict[str, str]]:
    """Measured rows (this hardware) first, then the reference rows, as a wrapped table. Returns all rows."""
    rows = [dict({"Measured here": "yes"}, **r) for r in measured_rows] + \
           [dict(r, **{"Measured here": "no (reference)"}) for r in REFERENCE_ROWS]
    th = "".join(f"<th>{html.escape(c)}</th>" for c in _CMP_COLS)
    trs = []
    for r in rows:
        mine = not str(r.get("Measured here", "")).startswith("no")
        tds = "".join(f"<td>{html.escape(str(r.get(c) or '—'))}</td>" for c in _CMP_COLS)
        trs.append(f"<tr class='{'me' if mine else ''}'>{tds}</tr>")
    st.html("<style>.cmp{border-collapse:collapse;width:100%;font-size:12.5px;font-family:Inter,Segoe UI,sans-serif}"
            ".cmp th{background:#F3F4F6;text-align:left;padding:6px 8px;border-bottom:2px solid #E5E7EB}"
            ".cmp td{padding:6px 8px;border-bottom:1px solid #E5E7EB;vertical-align:top}"
            ".cmp tr.me td{background:#ECFDF5;font-weight:600}.cmp td:first-child{min-width:210px}</style>"
            f"<table class='cmp'><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>")
    st.caption("Highlighted rows were measured on this project's hardware. The other rows are published / datasheet figures "
               "collected in the project's reports, shown for context and not re-measured here.")
    return rows


# ---------------------------------------------------------------------------------------------
# diagnostic report (PNG + self-contained HTML)
# ---------------------------------------------------------------------------------------------


def _report_png(platform: str, fs: float, raw: np.ndarray, filt: np.ndarray, seq: Optional[np.ndarray],
                hist: Sequence[Dict[str, Any]], thresholds: Dict[str, float], stage_rows: List[tuple],
                kpis: List[tuple], window_s: float, scale: float = V_TO_MV, units: str = "mV") -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _seg_plot(ax, y, color, title):
        n = len(y)
        tt, segs, _ = _windowed(seq, n, fs, window_s)
        y = np.asarray(y, dtype=np.float64) * scale
        for s in segs:
            s = s[tt[s] >= 0]
            if len(s):
                ax.plot(tt[s], y[s] - np.median(y[s]), color=color, lw=0.9)
        ax.set_xlim(0, window_s)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_facecolor("#FFF8F8")
        ax.grid(True, color="#F2A9B3", lw=0.5)
        ax.set_ylabel(units)

    fig = plt.figure(figsize=(13, 10.5), dpi=110)
    gs = fig.add_gridspec(5, 1, height_ratios=[0.55, 1.2, 1.2, 1.1, 0.55], hspace=0.55)
    ax0 = fig.add_subplot(gs[0]); ax0.axis("off")
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ax0.text(0, 1.0, f"ECG diagnostic report — {platform}", fontsize=15, fontweight="bold", va="top")
    ax0.text(0, 0.45, f"Generated {stamp}", fontsize=9, color="#555", va="top")
    kp = "   ·   ".join(f"{k}: {v}" for k, v, *_ in kpis[:8])
    ax0.text(0, 0.05, kp, fontsize=8.5, va="top", wrap=True)
    _seg_plot(fig.add_subplot(gs[1]), raw, "#4B5563", f"Raw ECG from the board (last {window_s:.0f} s, offset removed for display)")
    _seg_plot(fig.add_subplot(gs[2]), filt, "#0B1F33", "Filtered ECG (output of the AI-selected filter cascade)")
    ax3 = fig.add_subplot(gs[3])
    if hist:
        t_end = hist[-1]["t"]
        h = [x for x in hist if x["t"] >= t_end - 300]
        tt = np.array([x["t"] - t_end for x in h])
        for k in CLASSES:
            ax3.step(tt, [x["probs"].get(k, 0.0) for x in h], where="post", color=NOISE_COLOR[k], lw=1.4, label=NOISE_SHORT[k])
            if k in thresholds:
                ax3.axhline(thresholds[k], color=NOISE_COLOR[k], lw=0.7, ls=":")
        ax3.legend(ncol=4, fontsize=8, loc="upper left")
    ax3.set_ylim(-0.02, 1.05); ax3.set_title("AI noise probability over time (dotted = threshold)", loc="left", fontsize=10, fontweight="bold")
    ax3.set_xlabel("seconds before report"); ax3.grid(True, alpha=0.3)
    ax4 = fig.add_subplot(gs[4], sharex=ax3)
    if hist:
        for i, (name, color) in enumerate(stage_rows):
            on = np.array([1 if x["active"].get(name) else 0 for x in h])
            ax4.fill_between(tt, i - 0.35, i + 0.35, where=on > 0, step="post", color=color, alpha=0.9)
    ax4.set_yticks(range(len(stage_rows))); ax4.set_yticklabels([n for n, _ in stage_rows], fontsize=8)
    ax4.set_ylim(-0.6, len(stage_rows) - 0.4); ax4.set_title("Filters switched on", loc="left", fontsize=10, fontweight="bold")
    ax4.grid(True, axis="x", alpha=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_report(
    platform: str,
    fs: float,
    raw: np.ndarray,
    filt: np.ndarray,
    seq: Optional[np.ndarray],
    hist: Sequence[Dict[str, Any]],
    thresholds: Dict[str, float],
    stage_rows: List[tuple],
    kpis: List[tuple],
    detected: List[str],
    stages: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    comparison_rows: List[Dict[str, str]],
    extra_sections: Optional[List[tuple]] = None,
    window_s: float = 10.0,
    scale: float = V_TO_MV,
    units: str = "mV",
) -> Dict[str, Any]:
    """Returns {"png": bytes, "html": bytes, "stem": str, "saved": [paths]} and saves both under ecg/reports/."""
    png = _report_png(platform, fs, raw, filt, seq, hist, thresholds, stage_rows, kpis, window_s, scale, units)
    stamp = _dt.datetime.now()
    b64 = base64.b64encode(png).decode("ascii")

    def table(rows: List[List[str]], head: List[str]) -> str:
        th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
        tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"

    kpi_tbl = table([[k, v, (rest[0] if rest else "")] for k, v, *rest in kpis], ["Metric", "Value", "How it is obtained"])
    stg_tbl = table([[s["name"], s.get("spec", ""), "always" if s.get("always") else ("ON" if s.get("on") else "off (bypassed)")]
                     for s in stages], ["Stage", "Filter", "State at report time"])
    ev_rows = [[_dt.datetime.fromtimestamp(e["t"]).strftime("%H:%M:%S"), e.get("what", ""),
                ", ".join(f"{NOISE_SHORT.get(k, k)} {v:.2f}" for k, v in (e.get("probs") or {}).items())] for e in events[-60:]]
    ev_tbl = table(ev_rows, ["Time", "Filter change", "AI probabilities"]) if ev_rows else "<p>No filter changes recorded.</p>"
    cmp_cols = ["Platform", "Measured here", "AI on device", "Inference time", "Signal latency", "Power (active)", "Adaptive filtering", "Source"]
    cmp_tbl = table([[r.get(c, "—") for c in cmp_cols] for r in comparison_rows], cmp_cols)
    extra = "".join(f"<h2>{html.escape(t)}</h2>{body}" for t, body in (extra_sections or []))
    det_txt = ", ".join(NOISE_NAME[d] for d in detected) if detected else "none (clean signal: all noise filters bypassed)"
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ECG diagnostic report — {html.escape(platform)}</title>
<style>body{{font-family:Segoe UI,Inter,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#111827;padding:0 16px}}
h1{{font-size:24px;margin-bottom:2px}} h2{{font-size:17px;margin-top:26px;border-bottom:2px solid #E5E7EB;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border:1px solid #E5E7EB;padding:5px 8px;text-align:left;vertical-align:top}}
th{{background:#F9FAFB}} .muted{{color:#6B7280;font-size:13px}} img{{width:100%;border:1px solid #E5E7EB;border-radius:6px}}
.pill{{display:inline-block;background:#ECFDF5;color:#065F46;border-radius:999px;padding:2px 10px;font-weight:600}}</style></head><body>
<h1>ECG diagnostic report — {html.escape(platform)}</h1>
<div class="muted">Generated {stamp:%Y-%m-%d %H:%M:%S} by the Intelligent ECG Studio dashboard</div>
<h2>Summary</h2><p>Noise detected by the AI at report time: <span class="pill">{html.escape(det_txt)}</span></p>
{kpi_tbl}
<h2>Signals and AI activity</h2><img src="data:image/png;base64,{b64}" alt="Raw and filtered ECG, AI probabilities and filter activity">
<h2>Filter cascade at report time</h2>{stg_tbl}
<h2>Filter changes (most recent last)</h2>{ev_tbl}
{extra}
<h2>Comparison with other ECG platforms</h2>{cmp_tbl}
<p class="muted">Rows marked 'yes' were measured on this hardware; the rest are reference figures from datasheets and the project's reports.</p>
</body></html>"""
    stem = f"ECG_report_{platform.split()[0]}_{stamp:%Y%m%d_%H%M%S}"
    saved: List[str] = []
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / f"{stem}.png").write_bytes(png)
        (REPORTS_DIR / f"{stem}.html").write_text(doc, encoding="utf-8")
        saved = [str(REPORTS_DIR / f"{stem}.png"), str(REPORTS_DIR / f"{stem}.html")]
    except OSError:
        pass
    return {"png": png, "html": doc.encode("utf-8"), "stem": stem, "saved": saved}


def render_report_buttons(state_key: str, make: Any) -> None:
    """'Generate report' button; afterwards download buttons for the HTML and PNG. make() -> build_report(...) dict."""
    c1, c2, c3, c4 = st.columns([1.1, 1.0, 1.0, 2.2], vertical_alignment="center")
    with c1:
        if st.button("Generate diagnostic report", icon=":material/description:", key=f"{state_key}_gen", width="stretch"):
            with st.spinner("Building report..."):
                st.session_state[state_key] = make()
    rep = st.session_state.get(state_key)
    if rep:
        with c2:
            st.download_button("Download HTML", rep["html"], file_name=f"{rep['stem']}.html", mime="text/html",
                               icon=":material/download:", key=f"{state_key}_dlh", width="stretch")
        with c3:
            st.download_button("Download PNG", rep["png"], file_name=f"{rep['stem']}.png", mime="image/png",
                               icon=":material/image:", key=f"{state_key}_dlp", width="stretch")
        with c4:
            st.caption(("Also saved to: " + rep["saved"][0].rsplit("\\", 1)[0]) if rep.get("saved") else "")
