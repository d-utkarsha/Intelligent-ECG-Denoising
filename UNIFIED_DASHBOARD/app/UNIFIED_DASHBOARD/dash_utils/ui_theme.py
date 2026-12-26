"""Dynamic platform theming (Blue Dataset / Pink FPGA / Emerald GPX10), red alert cards & hardware LED strip."""

from __future__ import annotations

from typing import Dict, List
import streamlit as st

UI_THEME_VERSION = 4

PLATFORM_THEMES: Dict[str, Dict[str, str]] = {
    "Dataset Lab": {
        "name": "Dataset Lab",
        "primary": "#2563EB",
        "primary_hover": "#1D4ED8",
        "bg": "#EFF6FF",
        "bg_mid": "#F8FAFF",
        "card_bg": "rgba(255, 255, 255, 0.95)",
        "card_tint": "#DBEAFE",
        "border": "#93C5FD",
        "filt_color": "#2563EB",
        "pill_bg": "#DBEAFE",
        "pill_fg": "#1E40AF",
        "shimmer_b": "#38BDF8",
    },
    "FPGA (PYNQ-Z2)": {
        "name": "FPGA (PYNQ-Z2)",
        "primary": "#DB2777",
        "primary_hover": "#BE185D",
        "bg": "#FCE7F3",
        "bg_mid": "#FFF1F7",
        "card_bg": "rgba(255, 249, 252, 0.96)",
        "card_tint": "#FBCFE8",
        "border": "#F472B6",
        "filt_color": "#DB2777",
        "pill_bg": "#FCE7F3",
        "pill_fg": "#9D174D",
        "shimmer_b": "#FB7185",
    },
    "GPX10 (Cranium CRTPRO)": {
        "name": "GPX10 (Cranium CRTPRO)",
        "primary": "#047857",
        "primary_hover": "#065F46",
        "bg": "#D1FAE5",
        "bg_mid": "#ECFDF5",
        "card_bg": "rgba(240, 253, 247, 0.96)",
        "card_tint": "#A7F3D0",
        "border": "#34D399",
        "filt_color": "#047857",
        "pill_bg": "#A7F3D0",
        "pill_fg": "#064E3B",
        "shimmer_b": "#10B981",
    },
}


def get_theme(mode: str) -> Dict[str, str]:
    return PLATFORM_THEMES.get(mode, PLATFORM_THEMES["GPX10 (Cranium CRTPRO)"])


def apply_dynamic_theme(mode: str) -> Dict[str, str]:
    """Inject rich per-mode theme palette, smooth transitions, and keyframe animations."""
    t = get_theme(mode)
    st.html(
        f"""
        <style>
          [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
            display: none !important;
          }}
          .stApp {{
            background: linear-gradient(160deg, {t['bg']} 0%, {t['bg_mid']} 52%, {t['bg']} 100%) !important;
            transition: background 0.55s cubic-bezier(0.22, 1, 0.36, 1);
          }}
          div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: {t['card_bg']};
            border: 1.5px solid {t['border']} !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            transition: background 0.3s ease, border-color 0.3s ease, box-shadow 0.25s ease;
          }}
          div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07);
          }}
          div[data-testid="stMetric"] {{
            transition: background 0.25s ease, border-color 0.25s ease;
          }}
          button[kind="primary"] {{
            background-color: {t['primary']} !important;
            border-color: {t['primary']} !important;
            transition: transform 0.16s ease, background-color 0.25s ease, box-shadow 0.25s ease !important;
          }}
          button[kind="primary"]:hover {{
            background-color: {t['primary_hover']} !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(0,0,0,0.14);
          }}
          div[data-testid="stMetricValue"] {{
            font-size: 1.32rem;
            font-weight: 700;
            color: {t['pill_fg']};
            transition: color 0.3s ease;
          }}
          @keyframes cardSlideFade {{
            from {{ opacity: 0; transform: translateY(10px) scale(0.992); }}
            to   {{ opacity: 1; transform: translateY(0) scale(1); }}
          }}
          @keyframes pulseBeacon {{
            0%   {{ transform: scale(0.92); box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.65); }}
            70%  {{ transform: scale(1.12); box-shadow: 0 0 0 10px rgba(220, 38, 38, 0); }}
            100% {{ transform: scale(0.92); box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }}
          }}
          @keyframes pulseSafe {{
            0%   {{ transform: scale(0.94); box-shadow: 0 0 0 0 rgba(5, 150, 105, 0.55); }}
            70%  {{ transform: scale(1.10); box-shadow: 0 0 0 9px rgba(5, 150, 105, 0); }}
            100% {{ transform: scale(0.94); box-shadow: 0 0 0 0 rgba(5, 150, 105, 0); }}
          }}
          @keyframes alertBorderGlow {{
            0%, 100% {{ box-shadow: 0 4px 18px rgba(220, 38, 38, 0.16); }}
            50%      {{ box-shadow: 0 8px 26px rgba(220, 38, 38, 0.32); }}
          }}
          @keyframes flowShimmer {{
            0%   {{ background-position: 0% 50%; }}
            100% {{ background-position: 200% 50%; }}
          }}
          @keyframes ledHeartbeat {{
            0%, 49%   {{ opacity: 1; box-shadow: 0 0 12px #10B981; background: #10B981; }}
            50%, 100% {{ opacity: 0.35; box-shadow: none; background: #6EE7B7; }}
          }}
          .ecg-status-banner {{
            display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
            padding: 10px 14px; border-radius: 10px; margin: 4px 0 8px;
            font-size: 0.9rem; font-weight: 600;
            transition: all 0.3s ease;
          }}
          .ecg-status-banner.alert {{
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
            border: 1.5px solid #EF4444;
            color: #991B1B;
          }}
          .ecg-status-banner.clean {{
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border: 1.5px solid #10B981;
            color: #065F46;
          }}
          .dot-alert {{
            display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            background: #DC2626; margin-right: 8px; animation: pulseBeacon 1.4s infinite;
          }}
          .dot-clean {{
            display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            background: #059669; margin-right: 8px; animation: pulseSafe 1.8s infinite;
          }}
          .pipeline-bar {{
            height: 5px; width: 100%; border-radius: 999px; margin: 4px 0 8px;
            background: linear-gradient(90deg, {t['primary']}, {t['shimmer_b']}, {t['primary']});
            background-size: 200% 100%;
            animation: flowShimmer 2.4s linear infinite;
          }}
          .pipeline-bar.alert-flow {{
            background: linear-gradient(90deg, #DC2626, #F97316, #EF4444, #DC2626);
            background-size: 200% 100%;
          }}
          .noise-chip-row {{
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 6px 0;
          }}
          @media (max-width: 800px) {{
            .noise-chip-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}
          .noise-chip {{
            border-radius: 10px; padding: 9px 11px; border: 1.5px solid #E2E8F0;
            transition: background 0.25s ease, border-color 0.25s ease;
          }}
          .noise-chip:hover {{ transform: translateY(-2px); box-shadow: 0 6px 14px rgba(0,0,0,0.08); }}
          .noise-chip.det {{
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
            border-color: #EF4444;
            color: #991B1B;
            box-shadow: 0 3px 12px rgba(220, 38, 38, 0.14);
          }}
          .noise-chip.det .lbl, .noise-chip.det .val, .noise-chip.det .tag {{ color: #B91C1C; }}
          .noise-chip.ok {{
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border-color: #34D399;
            color: #065F46;
          }}
          .noise-chip.ok .lbl, .noise-chip.ok .val, .noise-chip.ok .tag {{ color: #047857; }}
          .noise-chip .lbl {{ font-size: 0.78rem; font-weight: 700; text-transform: uppercase; }}
          .noise-chip .val {{ font-size: 1.28rem; font-weight: 800; margin: 2px 0; }}
          .noise-chip .tag {{ font-size: 0.75rem; font-weight: 700; }}
          .hw-led-strip {{
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 6px 0 8px;
          }}
          @media (max-width: 800px) {{
            .hw-led-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}
          .hw-led-item {{
            display: flex; align-items: center; gap: 10px; padding: 8px 12px;
            border-radius: 9px; border: 1.5px solid #CBD5E1; background: #F8FAFC;
            transition: all 0.3s ease;
          }}
          .hw-led-item.led-on-red {{
            background: #FEF2F2; border-color: #EF4444; color: #991B1B;
            box-shadow: 0 3px 12px rgba(239, 68, 68, 0.16);
          }}
          .hw-led-item.led-on-hb {{
            background: #ECFDF5; border-color: #10B981; color: #065F46;
          }}
          .hw-led-item.led-off {{
            background: #F8FAFC; border-color: #CBD5E1; color: #64748B; opacity: 0.78;
          }}
          .led-bulb {{ width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; }}
          .led-bulb.hb {{ animation: ledHeartbeat 1.0s infinite; }}
          .led-bulb.red-on {{ background: #EF4444; box-shadow: 0 0 10px #EF4444; animation: pulseBeacon 1.4s infinite; }}
          .led-bulb.off {{ background: #94A3B8; }}
          .led-title {{ font-size: 0.78rem; font-weight: 800; line-height: 1.1; }}
          .led-sub {{ font-size: 0.72rem; font-weight: 600; opacity: 0.88; }}
          .hw-conn-grid {{
            display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 9px; margin: 6px 0 10px;
          }}
          @media (max-width: 1100px) {{
            .hw-conn-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
          }}
          @media (max-width: 650px) {{
            .hw-conn-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}
          .conn-card {{
            border-radius: 10px; padding: 8px 10px; border: 1.5px solid #CBD5E1;
            transition: background 0.25s ease, border-color 0.25s ease;
          }}
          .conn-card.ok {{ background: linear-gradient(135deg, #ECFDF5, #D1FAE5); border-color: #10B981; color: #065F46; }}
          .conn-card.warn {{ background: linear-gradient(135deg, #FFFBEB, #FEF3C7); border-color: #F59E0B; color: #92400E; }}
          .conn-card.err {{ background: linear-gradient(135deg, #FEF2F2, #FEE2E2); border-color: #EF4444; color: #991B1B; }}
          .conn-card .c-name {{ font-size: 0.71rem; font-weight: 800; text-transform: uppercase; opacity: 0.85; }}
          .conn-card .c-lbl {{ font-size: 0.86rem; font-weight: 800; margin: 3px 0 2px; display: flex; align-items: center; gap: 6px; }}
          .conn-card .c-det {{ font-size: 0.72rem; font-weight: 600; opacity: 0.90; line-height: 1.25; }}
          .conn-dot {{ width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; display: inline-block; }}
          .conn-dot.ok {{ background: #059669; animation: pulseSafe 1.8s infinite; }}
          .conn-dot.warn {{ background: #D97706; }}
          .conn-dot.err {{ background: #DC2626; animation: pulseBeacon 1.4s infinite; }}
        </style>
        """
    )
    return t


def render_detection_card_styles(card_keys: List[str], detected: List[str]) -> None:
    """Turn entire keyed Streamlit cards + all text red when noise is detected, or green when clean."""
    if not card_keys:
        return
    is_alert = len(detected) > 0
    bg = "linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%)" if is_alert else "linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%)"
    border = "#EF4444" if is_alert else "#10B981"
    fg = "#991B1B" if is_alert else "#065F46"
    fg_strong = "#DC2626" if is_alert else "#047857"
    glow = ""

    rules = []
    for k in card_keys:
        sel = f".st-key-{k} div[data-testid='stVerticalBlockBorderWrapper'], .st-key-{k}"
        rules.append(
            f"""
            {sel} {{
              background: {bg} !important;
              border-color: {border} !important;
              border-width: 1.8px !important;
              color: {fg} !important;
              transition: background 0.35s ease, border-color 0.35s ease, color 0.3s ease !important;
              {glow}
            }}
            .st-key-{k} h1, .st-key-{k} h2, .st-key-{k} h3, .st-key-{k} p,
            .st-key-{k} span, .st-key-{k} label, .st-key-{k} strong,
            .st-key-{k} [data-testid="stMarkdownContainer"],
            .st-key-{k} [data-testid="stMetricLabel"],
            .st-key-{k} [data-testid="stCaptionContainer"] {{
              color: {fg} !important;
              transition: color 0.3s ease !important;
            }}
            .st-key-{k} [data-testid="stMetricValue"] {{
              color: {fg_strong} !important;
              transition: color 0.3s ease !important;
            }}
            """
        )
    st.html(f"<style>{''.join(rules)}</style>")


def render_animated_pipeline_banner(
    title: str,
    subtitle: str,
    detected: List[str],
    cascade_text: str,
) -> None:
    """Render an animated crimson alert (noise detected) or emerald bypass (clean) banner."""
    is_alert = len(detected) > 0
    cls = "alert" if is_alert else "clean"
    dot_cls = "dot-alert" if is_alert else "dot-clean"
    bar_cls = "pipeline-bar alert-flow" if is_alert else "pipeline-bar"
    st.html(
        f"""
        <div class="{bar_cls}"></div>
        <div class="ecg-status-banner {cls}">
          <div><span class="{dot_cls}"></span><strong>{title}</strong> — {subtitle}</div>
          <div>{cascade_text}</div>
        </div>
        """
    )


def render_semantic_noise_chips(
    probs: Dict[str, float],
    thresholds: Dict[str, float],
    detected: List[str],
    cols: int = 4,
) -> None:
    """Render 4 semantic noise cards: Crimson Red text & fill when detected, Emerald Green when clean."""
    names = {
        "BW": "BW (0.5 Hz Drift)",
        "EMG": "EMG (Muscle)",
        "PLI": "PLI (50 Hz Mains)",
        "MA": "MA (Motion)",
    }
    cards_html = []
    for cls in ("BW", "EMG", "PLI", "MA"):
        p = float(probs.get(cls, 0.0))
        thr = float(thresholds.get(cls, 0.35))
        is_det = (cls in detected) or (p >= thr)
        state_cls = "det" if is_det else "ok"
        tag = f"ALERT (>= {thr:.2f})" if is_det else f"CLEAN (< {thr:.2f})"
        cards_html.append(
            f"""
            <div class="noise-chip {state_cls}">
              <div class="lbl">{names[cls]}</div>
              <div class="val">{p:.3f}</div>
              <div class="tag">{tag}</div>
            </div>
            """
        )
    grid_style = f'style="grid-template-columns: repeat({cols}, minmax(0, 1fr));"' if cols != 4 else ""
    st.html(f'<div class="noise-chip-row" {grid_style}>{"".join(cards_html)}</div>')


def render_hardware_led_strip(board_kind: str, detected: List[str], nlms_active: bool = False, sensor_rx_active: bool = False) -> None:
    """Render matching LD0–LD3 hardware LED indicators for PYNQ-Z2 FPGA & GPX10 Cranium CRTPRO."""
    is_gpx = board_kind.upper().startswith("GPX")
    ld0_pin = "ARM_GPIO_0" if is_gpx else "PYNQ LD0"
    ld1_pin = "DS4 / GPIO_1" if is_gpx else "PYNQ LD1"
    ld2_pin = "DS3 / GPIO_2" if is_gpx else "PYNQ LD2"
    ld3_pin = "DS2 / GPIO_3" if is_gpx else "PYNQ LD3"

    bw_on = "BW" in detected
    pli_on = ("PLI" in detected) or (is_gpx and sensor_rx_active)
    ma_on = ("MA" in detected) or nlms_active
    ld2_title = "LD2 — Sensor RX Blink" if (is_gpx and sensor_rx_active) else "LD2 — PLI 50 Hz Notch"
    ld2_sub = f"{ld2_pin} · {'BLINKING' if sensor_rx_active else 'IDLE'}" if (is_gpx and sensor_rx_active) else f"{ld2_pin} · {'ACTIVE' if pli_on else 'IDLE'}"

    leds = [
        ("LD0 — 1 Hz Heartbeat", f"{ld0_pin} · RUNNING", "led-on-hb", "hb"),
        ("LD1 — BW Filter", f"{ld1_pin} · {'ACTIVE' if bw_on else 'IDLE'}", "led-on-red" if bw_on else "led-off", "red-on" if bw_on else "off"),
        (ld2_title, ld2_sub, "led-on-hb" if (is_gpx and sensor_rx_active) else ("led-on-red" if pli_on else "led-off"), "hb" if (is_gpx and sensor_rx_active) else ("red-on" if pli_on else "off")),
        ("LD3 — MA / NLMS", f"{ld3_pin} · {'ACTIVE' if ma_on else 'IDLE'}", "led-on-red" if ma_on else "led-off", "red-on" if ma_on else "off"),
    ]
    items = [
        f"""
        <div class="hw-led-item {item_cls}">
          <span class="led-bulb {bulb_cls}"></span>
          <div>
            <div class="led-title">{title}</div>
            <div class="led-sub">{sub}</div>
          </div>
        </div>
        """
        for title, sub, item_cls, bulb_cls in leds
    ]
    st.html(f'<div class="hw-led-strip">{"".join(items)}</div>')


def render_connection_health_strip(hw_status: Dict[str, Dict[str, str]]) -> None:
    """Render 5 animated connection status cards: Board, MCU, AD8232 Sensor, ECG Leads, and Onboard IMU (last)."""
    order = [
        ("board", "1. Board USB-UART"),
        ("mcu", "2. CRTPRO Firmware"),
        ("ecg_sensor", "3. AD8232 Sensor (JP14)"),
        ("leads", "4. ECG Leads (RA/LA/RL)"),
        ("imu", "5. Onboard IMU (U9/U11)"),
    ]
    cards = []
    for key, title in order:
        info = hw_status.get(key, {"state": "warn", "label": "PENDING", "detail": ""})
        st_cls = info.get("state", "warn")
        lbl = info.get("label", "PENDING")
        det = info.get("detail", "")
        cards.append(
            f"""
            <div class="conn-card {st_cls}">
              <div class="c-name">{title}</div>
              <div class="c-lbl"><span class="conn-dot {st_cls}"></span><span>{lbl}</span></div>
              <div class="c-det">{det}</div>
            </div>
            """
        )
    st.html(f'<div class="hw-conn-grid">{"".join(cards)}</div>')


def render_platform_comparator(
    target_name: str,
    target_power_mw: float,
    target_latency_ms: float,
    baselines: Dict[str, Dict[str, Any]],
    compare_fn: Any,
    key_prefix: str,
    exclude_key: str = "",
) -> None:
    """Render a compact, flicker-free platform comparator against wearable ECG & FPGA baselines."""
    options = [k for k in baselines.keys() if k != exclude_key]
    if not options:
        return
    with st.container(border=True):
        c_sel, _ = st.columns([2.2, 2.0], vertical_alignment="center")
        with c_sel:
            sel = st.selectbox(
                f"Compare {target_name} vs Baseline",
                options=options,
                index=0,
                key=f"{key_prefix}_cmp_baseline",
            )
        cmp = compare_fn(target_name, target_power_mw, target_latency_ms, sel)
        pwr_txt = (
            f"{cmp['power_savings_x']:.1f}x lower"
            if cmp["power_savings_x"] >= 1.0
            else f"{cmp['target_power_mw'] / max(cmp['baseline_power_mw'], 1e-4):.1f}x higher"
        )
        lat_txt = (
            f"{cmp['latency_speedup_x']:.1f}x faster"
            if cmp["latency_speedup_x"] >= 1.0
            else f"{cmp['target_latency_ms'] / max(cmp['baseline_latency_ms'], 1e-4):.1f}x slower"
        )
        en_txt = (
            f"{cmp['energy_savings_x']:.1f}x lower"
            if cmp["energy_savings_x"] >= 1.0
            else f"{cmp['target_energy_uj'] / max(cmp['baseline_energy_uj'], 1e-4):.1f}x higher"
        )
        with st.container(horizontal=True):
            st.metric("Power Ratio", pwr_txt, f"{cmp['target_power_mw']:.2f} vs {cmp['baseline_power_mw']:.1f} mW", border=True)
            st.metric("Latency Ratio", lat_txt, f"{cmp['target_latency_ms']:.2f} vs {cmp['baseline_latency_ms']:.1f} ms", border=True)
            st.metric("Energy / Window", f"{cmp['target_energy_uj']:.2f} uJ", f"{en_txt} vs {cmp['baseline_energy_uj']:.1f} uJ", border=True)
            st.metric("Baseline Compute", cmp["baseline_macs"], sel.split("(")[0].strip(), border=True)
        st.caption(f"{cmp['baseline_arch']} — {cmp['source']}")
