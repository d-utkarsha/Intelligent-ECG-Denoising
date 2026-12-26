"""Generate detailed, beginner-friendly, executive PDF reports modeled directly after
Intelligent_ECG_Denoising_Technical_Report.pdf (clean white layout, 2-column cards,
5-stage vertical flow diagram, plain-English equations, glossary, pill badges,
running page footers, and all relevant hardware photos + benchmark figures).

Outputs:
  1. Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf  (Master ~10-12 page report)
  2. GPX10_LIVE/GPX10_Engineering_Report.pdf
  3. GPX10_LIVE/GPX10_Complete_Setup_and_Circuit_Guide.pdf
  4. FPGA_LIVE/FPGA_Engineering_Report.pdf
  5. FPGA_LIVE/FPGA_Complete_Setup_and_Circuit_Guide.pdf
  6. UNIFIED_DASHBOARD/Dataset_and_Dashboard_Report.pdf
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
if not CHROME.exists():
    CHROME = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def f_uri(rel_path: str) -> str:
    return (ROOT / rel_path).resolve().as_uri()


def df_to_html(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{c.replace('_', ' ')}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = "".join(f"<td>{v}</td>" for v in r.values)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def make_css(accent: str, accent_dark: str, accent_bg: str, footer_label: str) -> str:
    return f"""
@page {{
  size: A4;
  margin: 15mm 14mm 17mm 14mm;
  @bottom-left {{
    content: "{footer_label}";
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.4pt;
    color: #64748B;
    border-top: 0.7pt solid #CBD5E1;
    padding-top: 4pt;
    white-space: nowrap;
  }}
  @bottom-right {{
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.4pt;
    color: #64748B;
    border-top: 0.7pt solid #CBD5E1;
    padding-top: 4pt;
    white-space: nowrap;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  font-family: "Segoe UI", Inter, Arial, sans-serif;
  color: #1E293B;
  font-size: 9.2pt;
  line-height: 1.5;
  margin: 0;
  background: #FFFFFF;
}}
.doc-title {{ font-size: 21.5pt; font-weight: 800; color: #0F172A; margin: 0 0 3px 0; letter-spacing: -0.3px; }}
.doc-sub {{ font-size: 10.2pt; color: #475569; margin: 0 0 8px 0; }}
.title-rule {{ height: 2.2px; background: linear-gradient(90deg, {accent} 0%, #CBD5E1 100%); margin: 0 0 13px 0; border-radius: 2px; }}
.meta-strip {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
.pill {{
  display: inline-block;
  font-size: 7.6pt;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  background: {accent_bg};
  color: {accent_dark};
  border: 1px solid #CBD5E1;
}}
.pill.dark {{ background: #0F172A; color: #FFFFFF; border-color: #0F172A; }}
.pill.teal {{ background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }}
.pill.pink {{ background: #FDF2F8; color: #9D174D; border-color: #FBCFE8; }}
.pill.blue {{ background: #EFF6FF; color: #1E40AF; border-color: #BFDBFE; }}
.pill.amber {{ background: #FFFBEB; color: #92400E; border-color: #FDE68A; }}
h2 {{
  font-size: 12.2pt;
  font-weight: 800;
  color: #0F172A;
  text-transform: uppercase;
  letter-spacing: 0.35px;
  border-bottom: 1.8px solid {accent};
  padding-bottom: 3px;
  margin: 16px 0 8px 0;
  page-break-after: avoid;
}}
h3 {{ font-size: 10pt; font-weight: 700; color: {accent_dark}; margin: 10px 0 4px 0; page-break-after: avoid; }}
p {{ margin: 0 0 7px 0; text-align: justify; }}
ul, ol {{ margin: 3px 0 8px 18px; padding: 0; }}
li {{ margin-bottom: 3px; }}
.grid2 {{ display: flex; gap: 11px; margin: 8px 0 10px 0; align-items: stretch; }}
.grid2 > .card, .grid2 > div {{ flex: 1; }}
.card {{
  border: 1px solid #CBD5E1;
  border-top: 3px solid {accent};
  border-radius: 6px;
  padding: 10px 12px;
  background: #FFFFFF;
  page-break-inside: avoid;
}}
.card.soft {{ background: #F8FAFC; border-top-color: #475569; }}
.card.amber {{ background: #FFFBEB; border-color: #FDE68A; border-top-color: #D97706; }}
.card.full {{ margin: 8px 0 10px 0; background: {accent_bg}; border-top-color: {accent_dark}; }}
.card-kicker {{ font-size: 7.4pt; font-weight: 800; letter-spacing: 0.9px; text-transform: uppercase; color: {accent_dark}; margin-bottom: 3px; }}
.card-title {{ font-size: 10.1pt; font-weight: 700; color: #0F172A; margin-bottom: 5px; }}
.kpi-row {{ display: flex; gap: 8px; margin: 10px 0 12px 0; }}
.kpi {{
  flex: 1;
  border: 1px solid #E2E8F0;
  border-left: 4px solid {accent};
  border-radius: 6px;
  padding: 8px 10px;
  background: #F8FAFC;
}}
.kpi .val {{ font-size: 14.5pt; font-weight: 800; color: #0F172A; line-height: 1.1; }}
.kpi .lbl {{ font-size: 7.5pt; color: #475569; margin-top: 2px; }}
.stage-wrap {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 10px 12px; background: #F8FAFC; margin: 8px 0 12px 0; page-break-inside: avoid; }}
.stage-end {{ background: #0F172A; color: #FFFFFF; text-align: center; border-radius: 6px; padding: 6px 10px; font-size: 8.6pt; font-weight: 700; }}
.stage-arrow {{ text-align: center; color: #475569; font-size: 11pt; line-height: 1.05; margin: 2px 0; }}
.stage-row {{ display: flex; align-items: stretch; gap: 8px; }}
.st-badge {{ width: 82px; background: {accent}; color: #FFFFFF; border-radius: 6px; padding: 7px 6px; text-align: center; font-size: 7.6pt; font-weight: 700; display: flex; flex-direction: column; justify-content: center; }}
.st-body {{ flex: 1; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 6px 10px; font-size: 8.3pt; }}
.st-body strong {{ color: #0F172A; font-size: 8.8pt; }}
.st-gain {{ width: 142px; background: {accent_bg}; border: 1px solid #99F6E4; border-radius: 6px; padding: 6px 7px; font-size: 7.4pt; color: {accent_dark}; font-weight: 700; text-align: center; display: flex; flex-direction: column; justify-content: center; }}
.loop-bar {{ background: #FFFBEB; border: 1px solid #FCD34D; border-radius: 6px; padding: 6px 10px; font-size: 8pt; color: #78350F; text-align: center; margin-top: 4px; }}
.eq-box {{
  background: #F1F5F9;
  border: 1px solid #E2E8F0;
  border-left: 3.5px solid {accent};
  border-radius: 5px;
  padding: 7px 11px;
  margin: 7px 0;
  page-break-inside: avoid;
}}
.eq-math {{ font-family: "Cambria Math", Georgia, serif; font-size: 9.8pt; color: #0F172A; margin-bottom: 2px; }}
.eq-plain {{ font-size: 8pt; color: #475569; }}
table {{ width: 100%; border-collapse: collapse; margin: 7px 0 11px 0; font-size: 7.9pt; page-break-inside: avoid; }}
th {{ background: #0F172A; color: #FFFFFF; padding: 5px 6px; text-align: left; font-weight: 600; }}
td {{ border-bottom: 1px solid #E2E8F0; padding: 4.5px 6px; vertical-align: top; }}
tr:nth-child(even) td {{ background: #F8FAFC; }}
.photo-card {{ border: 1px solid #CBD5E1; border-radius: 7px; overflow: hidden; background: #FFFFFF; page-break-inside: avoid; }}
.photo-head {{ background: #0F172A; color: #FFFFFF; padding: 5px 10px; font-size: 8.2pt; font-weight: 700; display: flex; justify-content: space-between; }}
.photo-card img {{ width: 100%; display: block; object-fit: contain; background: #F8FAFC; }}
.photo-cap {{ padding: 7px 9px; font-size: 7.9pt; color: #334155; border-top: 1px solid #E2E8F0; }}
figure {{ margin: 8px 0 11px 0; text-align: center; page-break-inside: avoid; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid #CBD5E1; border-radius: 6px; }}
figcaption {{ font-size: 7.8pt; color: #475569; margin-top: 3px; font-style: italic; }}
code {{ font-family: Consolas, "Courier New", monospace; font-size: 8.1pt; background: #F1F5F9; padding: 1px 4px; border-radius: 3px; color: #0F172A; }}
.pb {{ page-break-before: always; }}
.svg-box {{ text-align: center; margin: 8px 0; page-break-inside: avoid; }}
.svg-box svg {{ max-width: 100%; height: auto; }}
.qa td:first-child {{ width: 11%; font-weight: 800; color: {accent_dark}; }}
.concl {{ background: #0F172A; color: #FFFFFF; border-radius: 8px; padding: 12px 15px; margin-top: 10px; page-break-inside: avoid; }}
.concl .k {{ font-size: 7.6pt; font-weight: 800; letter-spacing: 1px; color: #6EE7B7; text-transform: uppercase; margin-bottom: 4px; }}
.concl p {{ color: #E2E8F0; margin: 0; font-size: 8.9pt; }}
"""


SVG_GPX_CIRCUIT = """
<svg viewBox="0 0 800 220" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <rect x="12" y="28" width="145" height="162" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.8"/>
  <text x="84" y="50" text-anchor="middle" font-size="11" font-weight="700" fill="#1E3A8A">AD8232 Module</text>
  <text x="84" y="66" text-anchor="middle" font-size="8.5" fill="#475569">3.3 V Supply (170 uA typ)</text>
  <text x="148" y="92" text-anchor="end" font-size="9" font-weight="600" fill="#0F172A">3.3V</text>
  <text x="148" y="114" text-anchor="end" font-size="9" font-weight="600" fill="#0F172A">GND</text>
  <text x="148" y="136" text-anchor="end" font-size="9" font-weight="600" fill="#059669">OUTPUT</text>
  <text x="148" y="158" text-anchor="end" font-size="9" font-weight="600" fill="#D97706">LO+</text>
  <text x="148" y="180" text-anchor="end" font-size="9" font-weight="600" fill="#D97706">LO-</text>
  <line x1="157" y1="88" x2="495" y2="88" stroke="#DC2626" stroke-width="1.8"/>
  <line x1="157" y1="110" x2="495" y2="110" stroke="#0F172A" stroke-width="1.8"/>
  <line x1="157" y1="132" x2="255" y2="132" stroke="#059669" stroke-width="2"/>
  <rect x="255" y="123" width="54" height="18" fill="#ECFDF5" stroke="#059669" stroke-width="1.5"/>
  <text x="282" y="136" text-anchor="middle" font-size="8.2" font-weight="700" fill="#065F46">R1 10k</text>
  <line x1="309" y1="132" x2="495" y2="132" stroke="#059669" stroke-width="2"/>
  <circle cx="348" cy="132" r="3" fill="#059669"/>
  <line x1="348" y1="132" x2="348" y2="152" stroke="#059669" stroke-width="1.6"/>
  <rect x="333" y="152" width="30" height="36" fill="#ECFDF5" stroke="#059669" stroke-width="1.5"/>
  <text x="348" y="173" text-anchor="middle" font-size="7.5" font-weight="700" fill="#065F46">R2 10k</text>
  <line x1="348" y1="188" x2="348" y2="202" stroke="#0F172A" stroke-width="1.6"/>
  <line x1="336" y1="202" x2="360" y2="202" stroke="#0F172A" stroke-width="1.8"/>
  <text x="366" y="205" font-size="8" fill="#334155">GND (0.5x divider -> 1.65 V max)</text>
  <line x1="157" y1="154" x2="395" y2="154" stroke="#D97706" stroke-width="1.6"/>
  <rect x="395" y="146" width="44" height="16" fill="#FFFBEB" stroke="#D97706" stroke-width="1.4"/>
  <text x="417" y="157" text-anchor="middle" font-size="7.8" fill="#92400E">10k</text>
  <line x1="439" y1="154" x2="495" y2="154" stroke="#D97706" stroke-width="1.6"/>
  <line x1="157" y1="176" x2="395" y2="176" stroke="#D97706" stroke-width="1.6"/>
  <rect x="395" y="168" width="44" height="16" fill="#FFFBEB" stroke="#D97706" stroke-width="1.4"/>
  <text x="417" y="179" text-anchor="middle" font-size="7.8" fill="#92400E">10k</text>
  <line x1="439" y1="176" x2="495" y2="176" stroke="#D97706" stroke-width="1.6"/>
  <rect x="495" y="28" width="290" height="162" rx="8" fill="#F0FDF4" stroke="#059669" stroke-width="1.8"/>
  <text x="640" y="50" text-anchor="middle" font-size="11" font-weight="700" fill="#064E3B">Ambient GPX10PRO (Cranium CRTPRO)</text>
  <text x="640" y="66" text-anchor="middle" font-size="8.5" fill="#047857">J5=Core Rail  |  J3=IO/Analog Rail  |  J2=Whole Board</text>
  <text x="506" y="92" font-size="9" font-weight="600" fill="#DC2626">3.3V Rail (J94 / Header)</text>
  <text x="506" y="114" font-size="9" font-weight="600" fill="#0F172A">Common GND</text>
  <text x="506" y="136" font-size="9" font-weight="600" fill="#059669">JP14 Pin 2 -> U25 Mux X6 (SAR CH6)</text>
  <text x="506" y="158" font-size="9" font-weight="600" fill="#D97706">J65 Pin 13 (ARM_GPIO_7)</text>
  <text x="506" y="180" font-size="9" font-weight="600" fill="#D97706">J65 Pin 9  (ARM_GPIO_5)</text>
  <text x="640" y="16" text-anchor="middle" font-size="8.8" fill="#475569">USB-UART (CP210x, 9600 baud) + SEGGER J-Link JTAG</text>
  <text x="84" y="16" text-anchor="middle" font-size="8.8" fill="#475569">RA / LA / RL Gel Pads</text>
</svg>
"""

SVG_FPGA_CIRCUIT = """
<svg viewBox="0 0 800 205" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
  <rect x="14" y="26" width="150" height="150" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.8"/>
  <text x="89" y="50" text-anchor="middle" font-size="11" font-weight="700" fill="#1E3A8A">AD8232 Module</text>
  <text x="154" y="80" text-anchor="end" font-size="9" font-weight="600" fill="#DC2626">3.3V</text>
  <text x="154" y="102" text-anchor="end" font-size="9" font-weight="600" fill="#0F172A">GND</text>
  <text x="154" y="124" text-anchor="end" font-size="9" font-weight="600" fill="#DB2777">OUTPUT</text>
  <text x="154" y="146" text-anchor="end" font-size="9" font-weight="600" fill="#D97706">LO+ / LO-</text>
  <line x1="164" y1="76" x2="472" y2="76" stroke="#DC2626" stroke-width="1.8"/>
  <line x1="164" y1="98" x2="472" y2="98" stroke="#0F172A" stroke-width="1.8"/>
  <line x1="164" y1="120" x2="245" y2="120" stroke="#DB2777" stroke-width="2"/>
  <rect x="245" y="111" width="58" height="18" fill="#FDF2F8" stroke="#DB2777" stroke-width="1.5"/>
  <text x="274" y="124" text-anchor="middle" font-size="8.2" font-weight="700" fill="#9D174D">R1 22k</text>
  <line x1="303" y1="120" x2="472" y2="120" stroke="#DB2777" stroke-width="2"/>
  <circle cx="348" cy="120" r="3" fill="#DB2777"/>
  <line x1="348" y1="120" x2="348" y2="140" stroke="#DB2777" stroke-width="1.6"/>
  <rect x="332" y="140" width="32" height="34" fill="#FDF2F8" stroke="#DB2777" stroke-width="1.5"/>
  <text x="348" y="160" text-anchor="middle" font-size="7.5" font-weight="700" fill="#9D174D">R2 10k</text>
  <line x1="348" y1="174" x2="348" y2="188" stroke="#0F172A" stroke-width="1.6"/>
  <line x1="336" y1="188" x2="360" y2="188" stroke="#0F172A" stroke-width="1.8"/>
  <text x="366" y="191" font-size="8" fill="#334155">GND (3.3V scaled ~1.03 V XADC safe!)</text>
  <line x1="164" y1="142" x2="472" y2="142" stroke="#D97706" stroke-width="1.5" stroke-dasharray="4,2"/>
  <rect x="472" y="26" width="314" height="150" rx="8" fill="#FDF2F8" stroke="#DB2777" stroke-width="1.8"/>
  <text x="629" y="48" text-anchor="middle" font-size="11" font-weight="700" fill="#831843">Digilent PYNQ-Z2 (Zynq-7020)</text>
  <text x="484" y="80" font-size="9" font-weight="600" fill="#DC2626">Arduino Shield 3V3 Pin</text>
  <text x="484" y="102" font-size="9" font-weight="600" fill="#0F172A">Arduino Shield GND</text>
  <text x="484" y="124" font-size="9" font-weight="600" fill="#DB2777">Arduino A0 (XADC VAUXP1 / VAUXN1)</text>
  <text x="484" y="146" font-size="9" font-weight="600" fill="#D97706">Optional GPIO LO+ / LO- (AR2 / AR3)</text>
  <text x="484" y="166" font-size="8.2" fill="#475569">Ethernet 192.168.2.99:5050  |  1,422 LUTs · 993 FFs · 24 DSPs</text>
</svg>
"""


def render_pdf(html: str, out_pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "doc.html"
        ud = Path(td) / "profile"
        ud.mkdir()
        hp.write_text(html, encoding="utf-8")
        cmd = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            "--no-pdf-header-footer",
            f"--user-data-dir={ud}",
            f"--print-to-pdf={out_pdf}",
            hp.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    print(f"PDF OK: {out_pdf.relative_to(ROOT)} ({out_pdf.stat().st_size // 1024} KB)")


def wrap_doc(title: str, css: str, body: str) -> str:
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{title}</title><style>{css}</style></head><body>{body}</body></html>"""


FIVE_STAGE_FLOW = """
<div class="stage-wrap">
  <div class="stage-end">INPUT &nbsp;·&nbsp; 3-Lead Disposable Gel Electrodes (RA, LA, RL) → AD8232 Analog Front-End (3.3 V, ~1100× Gain, 0.5–40 Hz)</div>
  <div class="stage-arrow">↓</div>
  <div class="stage-row">
    <div class="st-badge">STAGE 1<br>Acquire &amp;<br>Protect</div>
    <div class="st-body"><strong>Safe Voltage Scaling &amp; 128 Hz Sampling</strong><br>
      Resistor divider scales 0–3.3 V ECG to ADC-safe swing (<code>10k/10k</code> → 1.65 V on GPX10PRO SAR CH6; <code>22k/10k</code> → 1.03 V on PYNQ-Z2 XADC). <code>LO+</code> / <code>LO−</code> pins warn immediately if a pad falls off the skin.</div>
    <div class="st-gain">HARDWARE SAFETY<br>128 Hz Real-Time<br>Lead-Off Lock</div>
  </div>
  <div class="stage-arrow">↓</div>
  <div class="stage-row">
    <div class="st-badge">STAGE 2<br>Normalize &amp;<br>Features</div>
    <div class="st-body"><strong>Sliding 3-Second Window (384 samples) + 40 Physics Features</strong><br>
      Each window is zero-mean/unit-std normalized (so big and small hearts look identical). For <code>v4_mlp_dsp40</code>, we extract 13 FFT band ratios, PLI sharpness, spectral shape, robust derivatives, 6 sub-window burst ratios, and 6 <code>db4</code> wavelet ratios.</div>
    <div class="st-gain">PATIENT-INVARIANT<br>Works on Unseen<br>Human Hearts</div>
  </div>
  <div class="stage-arrow">↓</div>
  <div class="stage-row">
    <div class="st-badge">STAGE 3<br>Edge-AI<br>Classify</div>
    <div class="st-body"><strong>Detect Exactly Which Noise(s) Are Present</strong><br>
      Board firmware currently executes <strong>v1 CNN</strong> on the GPX10 MX8 AI core (3/3 self-test pass). Our new <strong>v4_mlp_dsp40</strong> (only 4,736 MACs — <strong>271× lighter</strong>!) boosts unseen Macro-F1 from 0.148 → 0.725 with <strong>zero MX8 sampling pause</strong>.</div>
    <div class="st-gain">FLAGSHIP AI<br>271× Fewer MACs<br>0.79–0.81 AUC</div>
  </div>
  <div class="stage-arrow">↓</div>
  <div class="stage-row">
    <div class="st-badge">STAGE 4<br>AI-Gated<br>Filter Bank</div>
    <div class="st-body"><strong>Turn ON Only the Needed Filters — Bypass When Clean!</strong><br>
      If clean → <strong>DC blocker only (1 MAC/sample)</strong>. If BW → 0.5 Hz 2nd-order HPF. If MA → 0.67 Hz 2nd-order HPF (replaces BW, never stacked!). If PLI → 50 Hz notch (Q12 / wide Q4). If EMG → QRS-protected streaming <code>db4</code> (125 ms) or <code>db6</code> (312.5 ms) wavelet.</div>
    <div class="st-gain">FLAGSHIP DSP<br>23.1 MACs/smp<br>2.5× Lower Delay</div>
  </div>
  <div class="stage-arrow">↓</div>
  <div class="stage-row">
    <div class="st-badge">STAGE 5<br>Monitor &amp;<br>Verify</div>
    <div class="st-body"><strong>Live Telemetry, Clinical Metrics &amp; Proof Recording</strong><br>
      UART (9600 baud) or HTTP (<code>:5050</code>) streams Raw vs Filtered ECG to the Streamlit Studio. Live display shows Heart Rate (BPM), SNR/Spec-SNR, PRD%, R-Peak F1, active filter LEDs, v1/v4 shadow comparison, and downloadable reports.</div>
    <div class="st-gain">CLINICAL OUTPUT<br>0.946 R-Peak F1<br>Zero-Flicker UI</div>
  </div>
  <div class="loop-bar"><strong>Closed-Loop Safety Check:</strong> Post-filter residual 50 Hz energy is checked continuously; if hum remains &gt;4× above neighboring frequencies, the notch automatically widens from Q12 → Q4.</div>
  <div class="stage-arrow">↓</div>
  <div class="stage-end">OUTPUT &nbsp;·&nbsp; Clean Diagnostic P-QRS-T ECG · Accurate Heart Rate · Recorded Proof &amp; Paper-Ready Tables</div>
</div>
"""


def build_all() -> None:
    css_gpx = make_css("#059669", "#065F46", "#ECFDF5", "Intelligent ECG Denoising — GPX10PRO & Edge-AI Architecture")
    css_fpga = make_css("#DB2777", "#9D174D", "#FDF2F8", "Intelligent ECG Denoising — PYNQ-Z2 FPGA Hardware Benchmark")
    css_dash = make_css("#0284C7", "#0369A1", "#EFF6FF", "Intelligent ECG Denoising — Unified Studio & Dataset Lab")

    ai_df = pd.read_csv(ROOT / "benchmarks" / "paper_ai_comparison.csv")
    den_df = pd.read_csv(ROOT / "benchmarks" / "paper_denoising_summary.csv")
    den_disp = den_df[["Mode", "Cascade", "Mean_MACs", "Mean_Delay_ms", "Mean_Spec_SNR_Gain_dB", "Mean_Corr", "Mean_PRD_pct", "Mean_RPeak_F1_Out", "Mean_HR_Err_Out_BPM"]]

    # =========================================================================
    # 1. MASTER ROOT REPORT — Modeled directly on Technical Report style!
    # =========================================================================
    master_body = f"""
    <div class="doc-title">Intelligent ECG Denoising</div>
    <div class="doc-sub">Complete Beginner-to-Research Technical Report — Focused on Ambient GPX10PRO (Cranium CRTPRO) with PYNQ-Z2 FPGA Benchmark</div>
    <div class="title-rule"></div>
    <div class="meta-strip">
      <span class="pill dark">Master Report · Dec 2026</span>
      <span class="pill teal">Primary Target: GPX10PRO CRTPRO</span>
      <span class="pill pink">Benchmark: PYNQ-Z2 (Zynq-7020)</span>
      <span class="pill blue">Dataset: MIT-BIH NSRDB + NSTDB (18 Patients)</span>
      <span class="pill amber">Author: D. Utkarsha</span>
    </div>

    <h2>1. Problem &amp; Solution (In Plain English)</h2>
    <p>An <strong>Electrocardiogram (ECG)</strong> records the tiny electrical signals (about 1 millivolt — 1,500× weaker than an AA battery!) created every time your heart beats. Those gentle waves (called <strong>P, Q, R, S, and T</strong>) tell doctors whether a heart is healthy. Because the signal is so weak, everyday life easily buries it in four kinds of noise: slow breathing sway (<strong>BW</strong>), wall-outlet hum (<strong>PLI, 50 Hz</strong>), muscle tension (<strong>EMG</strong>), and sudden body movement (<strong>MA</strong>).</p>

    <div class="grid2">
      <div class="card">
        <div class="card-kicker">The Problem Today</div>
        <div class="card-title">Why Conventional ECG Filters Fall Short</div>
        <ul>
          <li><strong>Fixed Filters Hurt Clean Beats:</strong> A permanently-ON filter treats a sleeping patient the same as someone jogging — blunting sharp R-peaks and distorting diagnostic ST segments.</li>
          <li><strong>Deep AI Models Drain Batteries:</strong> Large neural networks (like U-Net) need megabytes of memory, GPUs, or cloud servers, and risk inventing fake heartbeat shapes.</li>
          <li><strong>Old Single-Patient Models Fail on New People:</strong> Our earlier <code>v1</code> CNN scored 90.9% on its own test split, yet dropped to <strong>0.1485 Macro-F1</strong> on completely unseen patients.</li>
        </ul>
      </div>
      <div class="card">
        <div class="card-kicker">Our Solution</div>
        <div class="card-title">AI-Gated Adaptive Denoising on Ultra-Low-Power Silicon</div>
        <ul>
          <li><strong>Think Before Filtering:</strong> A tiny AI classifier inspects every 3-second ECG window and switches ON <em>only</em> the filters matching the detected noise — bypassing cleanly when quiet.</li>
          <li><strong>271× Lighter, Smarter AI (<code>v4_mlp_dsp40</code>):</strong> Combining 40 physics-based spectral, wavelet, and burst features cuts compute from 1.28 M → <strong>4,736 MACs</strong> while jumping unseen F1 to <strong>0.7248</strong> (<strong>0.7409</strong> with fusion).</li>
          <li><strong>Optimized Low-Latency Cascade:</strong> Mutually exclusive 2nd-order HPFs + short-window <code>db4</code> wavelet shrink EMG delay from 312.5 ms → <strong>125 ms</strong> and cut filter MACs by <strong>40.6%</strong>.</li>
        </ul>
      </div>
    </div>

    <div class="grid2">
      <div class="card soft">
        <div class="card-kicker">Who It Helps</div>
        <div class="card-title">Wearables, Students, Clinicians &amp; Silicon Teams</div>
        <p style="margin:0;">Designed for battery-powered cardiac patches, bedside monitors, biomedical engineering reviews, and research papers proving that tiny edge-AI can beat blind fixed filtering without cloud dependence.</p>
      </div>
      <div class="card soft">
        <div class="card-kicker">Scope &amp; Active Stack</div>
        <div class="card-title">Two Real Hardware Platforms + Unified Studio</div>
        <p style="margin:0;">Built around <strong>Ambient GPX10PRO</strong> (live MX8 AI core + AD8232), <strong>PYNQ-Z2 FPGA</strong> (real-time RTL comparison), and our <strong>Unified Streamlit Studio</strong> covering 18 MIT-BIH patients.</p>
      </div>
    </div>

    <div class="card full">
      <div class="card-kicker">Core Engineering Philosophy</div>
      <p style="margin:0;"><strong>Let lightweight AI act as the smart switch, and let simple, exact math do the heavy lifting.</strong> Separating <em>what noise is present</em> from <em>how to remove it cleanly</em> keeps power near sub-milliwatt levels, preserves true heart shapes (R-Peak F1 = 0.946), and gives reviewers full transparency into every decision.</p>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="val">271.2×</div><div class="lbl">Fewer AI MACs (v4 vs v1)</div></div>
      <div class="kpi"><div class="val">0.808</div><div class="lbl">Best Unseen Macro-AUC</div></div>
      <div class="kpi"><div class="val">23.05</div><div class="lbl">Optimized MACs / sample</div></div>
      <div class="kpi"><div class="val">125 ms</div><div class="lbl">db4 EMG Delay (2.5× faster)</div></div>
      <div class="kpi"><div class="val">0.946</div><div class="lbl">Clinical R-Peak F1</div></div>
    </div>

    <h2 class="pb">2. How It Works — End-to-End 5-Stage Flow</h2>
    <p>Even if you have never worked with ECGs or microchips before, follow the arrows from top to bottom below: raw heartbeat electricity enters at the top, gets digitized safely, gets inspected by AI, passes <em>only</em> through the needed cleanup filters, and arrives clean on your screen.</p>
    {FIVE_STAGE_FLOW}

    <h2>3. Beginner's Glossary (Every Term Explained Simply)</h2>
    <table><thead><tr><th>Term</th><th>Plain-English Meaning</th></tr></thead><tbody>
      <tr><td><strong>ECG / P-QRS-T</strong></td><td>A graph of the heart's electrical beat. <strong>P</strong> = upper chambers squeeze; <strong>QRS</strong> (tall sharp spike) = main ventricles pump blood; <strong>T</strong> = heart resets.</td></tr>
      <tr><td><strong>BW / PLI / EMG / MA</strong></td><td>The 4 noises: <strong>BW</strong> (slow breathing sway &lt;0.5 Hz), <strong>PLI</strong> (50 Hz wall-socket hum), <strong>EMG</strong> (muscle fuzz), <strong>MA</strong> (body/cable bump spikes).</td></tr>
      <tr><td><strong>MAC (Multiply-Accumulate)</strong></td><td>One math step (<code>a × b + c</code>). Fewer MACs = less chip work = lower battery drain and faster response!</td></tr>
      <tr><td><strong>Causal vs Zero-Phase</strong></td><td><strong>Causal</strong> filters work live in real time (they can only see past samples, causing slight wave shift). <strong>Zero-phase</strong> runs forward + backward offline (zero shift, great for fair accuracy comparisons).</td></tr>
      <tr><td><strong>SNR &amp; Spectral SNR</strong></td><td>Signal-to-Noise Ratio in dB (higher is cleaner; +10 dB = 10× less noise power). <strong>Spectral SNR</strong> compares frequency strength so real-time phase shift doesn't unfairly penalize a filter.</td></tr>
      <tr><td><strong>PRD% &amp; RMSE</strong></td><td>Error against the known clean ECG (<strong>lower is better</strong>). PRD &lt; 25% generally means good morphology fidelity.</td></tr>
      <tr><td><strong>F1-Score &amp; ROC-AUC</strong></td><td>AI accuracy scores from 0 to 1 (higher is better). <strong>Macro-F1</strong> balances precision &amp; recall across all 4 noises equally; <strong>AUC</strong> measures how cleanly the AI separates noisy vs clean regardless of threshold.</td></tr>
      <tr><td><strong>R-Peak F1 &amp; HR Error</strong></td><td>Clinical check: after cleaning, can a standard detector still find every heartbeat spike (R-peak) and calculate BPM accurately?</td></tr>
      <tr><td><strong>Patient-Disjoint Split</strong></td><td>The AI is trained on 12 people, tuned on 3 people, and tested on <strong>3 completely new people</strong> it never saw — proving it doesn't just memorize one patient!</td></tr>
      <tr><td><strong>Wavelet (db4 / db6)</strong></td><td>A math zoom lens that splits ECG into slow smooth waves (heart shape) and fast tiny ripples (muscle fuzz), shrinking only the fuzz while protecting sharp QRS spikes.</td></tr>
      <tr><td><strong>Board <code>N,1</code> Command</strong></td><td>A UART text flag sent to the GPX10 demo firmware: <code>N,1</code> turns ON built-in fake test noise for demos; <code>N,0</code> turns it OFF so only real skin-electrode ECG is measured.</td></tr>
    </tbody></table>

    <h2 class="pb">4. Complete 5W1H Project Defense (Viva &amp; Review Cheat Sheet)</h2>
    <table class="qa"><tbody>
      <tr><td>WHAT</td><td>An end-to-end, closed-loop Edge-AI ECG denoising system built on <strong>Ambient GPX10PRO</strong>, benchmarked against <strong>PYNQ-Z2 FPGA</strong>, conventional fixed filters, and a 1D U-Net baseline, controlled through a live Streamlit Studio.</td></tr>
      <tr><td>WHY</td><td>Real patients produce changing noise. Always-on filters hurt clean beats and burn power; cloud/GPU denoisers fail wearable battery limits. Gating simple filters with ultra-lightweight AI solves both problems at once.</td></tr>
      <tr><td>WHEN</td><td>Samples arrive every <strong>7.8125 ms</strong> (128 Hz). Every <strong>1–6 s</strong> (configurable), the AI evaluates the latest 3-second (384-sample) window and smoothly updates the active filter switches.</td></tr>
      <tr><td>WHERE</td><td>Electrode signals are captured on the body via 3 gel pads + AD8232 AFE → processed on GPX10PRO (wearable target) or PYNQ-Z2 (bench comparison) → streamed to a Windows laptop over USB-UART or Ethernet.</td></tr>
      <tr><td>HOW</td><td>Each window is normalized and classified by either <code>v1 CNN</code> (currently on the compiled MX8 binary) or <code>v4_mlp_dsp40</code> (new 4,736-MAC model exported to C header). Only matching filters run; clean windows bypass straight through the DC blocker.</td></tr>
      <tr><td>HOW WELL</td><td><code>v4_mlp_dsp40</code> hits <strong>0.7248 Macro-F1 / 0.7902 AUC</strong> (<strong>271× fewer MACs</strong>); <code>v4_fuse</code> hits <strong>0.7409 F1 / 0.8084 AUC</strong>. <code>Optimized_v4_db4</code> cuts filter MACs by <strong>40.6%</strong>, EMG delay by <strong>2.5×</strong>, and delivers <strong>0.946 R-Peak F1</strong>!</td></tr>
    </tbody></table>

    <h2>5. Equations &amp; How Every Formula Works</h2>
    <div class="eq-box">
      <div class="eq-math"><strong>(1) Per-Window Z-Score:</strong> &nbsp; z[n] = clip( (x[n] − μ<sub>x</sub>) / (σ<sub>x</sub> + 10<sup>−6</sup>), −8, +8 )</div>
      <div class="eq-plain"><strong>Why:</strong> Removes amplitude differences between electrodes and patients so the AI looks at signal <em>shape and noise texture</em>, not raw voltage gain.</div>
    </div>
    <div class="eq-box">
      <div class="eq-math"><strong>(2) Direct Form II Transposed Biquad (5 MACs/sample):</strong> &nbsp; y[n] = b<sub>0</sub>x[n] + w<sub>1</sub>[n−1]; &nbsp; w<sub>1</sub>[n] = b<sub>1</sub>x[n] − a<sub>1</sub>y[n] + w<sub>2</sub>[n−1]; &nbsp; w<sub>2</sub>[n] = b<sub>2</sub>x[n] − a<sub>2</sub>y[n]</div>
      <div class="eq-plain"><strong>Why:</strong> Standard digital building block for our 0.5 Hz BW HPF, 0.67 Hz MA HPF, and 50 Hz PLI notch. Needs only 2 delay memory slots and 5 multiplications per sample!</div>
    </div>
    <div class="eq-box">
      <div class="eq-math"><strong>(3) Non-Negative Garrote Wavelet Shrinkage (db4 N=32, H=8):</strong> &nbsp; ĝ(d) = d − τ²/d &nbsp;if |d| &gt; τ, else 0; &nbsp; τ = σ̂ √(2 ln N), &nbsp; σ̂ = median(|d|) / 0.6745</div>
      <div class="eq-plain"><strong>Why:</strong> Removes small muscle-noise wavelet ripples cleanly while leaving large QRS coefficients almost untouched (less shrinking bias than soft thresholding!).</div>
    </div>
    <div class="eq-box">
      <div class="eq-math"><strong>(4) v4_mlp_dsp40 Classifier (4,836 params, 4,736 MACs):</strong> &nbsp; p̂ = σ( W<sub>3</sub> · ReLU( W<sub>2</sub> · ReLU( W<sub>1</sub> · f̂ + b<sub>1</sub> ) + b<sub>2</sub> ) + b<sub>3</sub> )</div>
      <div class="eq-plain"><strong>Plain English:</strong> Takes 40 physics numbers (FFT band ratios, PLI sharpness, derivative noise floor, 6 sub-window burst ratios, 6 <code>db4</code> wavelet ratios), runs 3 tiny matrix layers, and outputs 4 probabilities (BW, EMG, PLI, MA) between 0 and 1.</div>
    </div>
    <div class="eq-box">
      <div class="eq-math"><strong>(5) Mutually Exclusive Filter Routing:</strong> &nbsp; use_MA = m<sub>MA</sub>; &nbsp; use_BW = m<sub>BW</sub> ∧ ¬m<sub>MA</sub>; &nbsp; Bypass = ¬(use_BW ∨ use_MA ∨ m<sub>PLI</sub> ∨ m<sub>EMG</sub>)</div>
      <div class="eq-plain"><strong>Why:</strong> If Motion (0.67 Hz HPF) is already ON, it automatically removes slower breathing wander (&lt;0.5 Hz) too — so we skip the BW filter and save 5 MACs/sample!</div>
    </div>
    <div class="eq-box">
      <div class="eq-math"><strong>(6) Quality &amp; Clinical Metrics:</strong> &nbsp; SNR = 10 log<sub>10</sub>(‖c‖² / ‖y−c‖²); &nbsp; PRD% = 100·‖y−c‖/‖c‖; &nbsp; F1 = 2·P·R / (P+R)</div>
      <div class="eq-plain"><strong>Where:</strong> <code>c</code> = clean reference ECG, <code>y</code> = filtered ECG, <code>P</code> = Precision (few false beats), <code>R</code> = Recall (few missed beats) within ±100 ms of each true R-peak.</div>
    </div>

    <h2>6. AI Noise Classifier Comparison (Unseen Patients, n = 1,680 Windows)</h2>
    <p>Every model below was tested strictly on <strong>3 unseen patients (19093, 19140, 19830)</strong> never used during training or threshold tuning. Notice how physics-informed features completely transform cross-patient generalization while collapsing compute cost by over two orders of magnitude!</p>
    {df_to_html(ai_df)}
    <div class="grid2">
      <div><figure><img src="{f_uri('benchmarks/figures/fig1_ai_model_comparison.png')}"><figcaption>Figure 1: Patient-disjoint F1/AUC/Exact-All-4 (left) and MACs on a log scale (right).</figcaption></figure></div>
      <div><figure><img src="{f_uri('benchmarks/figures/fig4_per_class_ai_heatmap.png')}"><figcaption>Figure 2: Per-class ROC-AUC and F1-Score heatmap across all 4 models.</figcaption></figure></div>
    </div>

    <h2 class="pb">7. Denoising Quality, Compute &amp; Clinical R-Peak Results (48 Runs)</h2>
    <p>We evaluated 3 unseen patients × 8 noise scenarios (<code>BW</code>, <code>EMG</code>, <code>PLI</code>, <code>MA</code>, <code>BW+PLI</code>, <code>BW+EMG</code>, <code>BW+MA</code>, <code>ALL_4</code>) × 2 SNRs (<code>6 dB</code> and <code>12 dB</code>) in both <strong>causal real-time mode</strong> and <strong>zero-phase offline mode</strong>. Noisy input baseline: <code>R-Peak F1 = 0.937</code>, <code>HR Error = 1.22 BPM</code>.</p>
    {df_to_html(den_disp)}
    <figure><img src="{f_uri('benchmarks/figures/fig2_denoising_and_rpeak_benchmark.png')}" style="max-height:210px;"><figcaption>Figure 3: Spectral SNR gain (phase-invariant), mean MACs/sample (power proxy), and clinical R-peak F1 across all four cascades.</figcaption></figure>
    <p><strong>What this proves:</strong> <code>Optimized_v4_db4</code> delivers virtually identical denoising quality to the heavier <code>GPX10_db6</code> cascade (<code>+10.27 dB</code> Spectral SNR, <code>0.974</code> correlation, <code>20.6%</code> PRD) while using <strong>40.6% fewer MACs/sample</strong>, cutting EMG latency by <strong>2.5×</strong> (<code>125 ms</code> vs <code>312.5 ms</code>), and achieving the <strong>best zero-phase R-Peak F1 (0.946)</strong>. Meanwhile, the FPGA's aggressive 4th-order Q2.14 HPFs distort low-frequency QRS shape (causal F1 = 0.701, HR error = 12.65 BPM).</p>

    <h2 class="pb">8. Realistic Noise Stress-Testing Gallery</h2>
    <p>Instead of unrealistically clean single-frequency test tones, our updated simulator (<code>dash_utils/realistic_noise.py</code>) applies <strong>thorough, persistent 50 Hz PLI</strong> plus <strong>randomly varying practical BW wander, bursty muscle EMG, and intermittent non-stationary motion steps</strong>:</p>
    <figure><img src="{f_uri('benchmarks/figures/fig3_realistic_noise_gallery.png')}" style="max-height:430px;"><figcaption>Figure 4: Realistic 128 Hz ECG noise injection gallery (dashed grey = clean template, solid = noisy signal fed to AI &amp; filters).</figcaption></figure>

    <h2 class="pb">9. GPX10PRO Hardware Circuit, Pin Locator &amp; Real Telemetry Proof</h2>
    <p>The GPX10PRO (Cranium CRTPRO) is our primary wearable silicon target. Below are the verified resistor-divider protection schematic, the actual board pin-locator wiring reference, and a real decoded human ECG recording captured straight from the board over USB-UART:</p>
    <div class="svg-box">{SVG_GPX_CIRCUIT}</div>
    <div class="grid2">
      <div class="photo-card">
        <div class="photo-head"><span>1. Resistor-Divider Protection</span><span>AD8232 → JP14</span></div>
        <img src="{f_uri('GPX10_LIVE/ad8232_to_gpx10_resistor_circuit.png')}" style="max-height:210px;">
        <div class="photo-cap"><strong>Why resistors are mandatory:</strong> Halves AD8232's 3.3 V output to protect the GPX10PRO SAR ADC input, and current-limits LO+/LO− digital pins.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>2. Cranium CRTPRO Pin Locator</span><span>JP14 · J65 · J5/J3</span></div>
        <img src="{f_uri('GPX10_LIVE/crtpro_pin_locator_and_wiring.png')}" style="max-height:210px;">
        <div class="photo-cap"><strong>Verified headers:</strong> JP14 Pin 2 (ADC CH6), J65 Pins 9/13 (LO−/LO+), J5 (core rail current jumper), J3 (IO/analog rail jumper), and JTAG header for J-Link.</div>
      </div>
    </div>
    <figure><img src="{f_uri('benchmarks/figures/fig5_real_gpx10_hardware_recording.png')}"><figcaption>Figure 5: Real GPX10PRO hardware recording decoded from <code>demo_2026-12-20_leads_on_C.bin</code> (top: raw ADC input; bottom: on-board filtered ECG).</figcaption></figure>

    <h2 class="pb">10. PYNQ-Z2 FPGA Reference Setup &amp; Power Positioning</h2>
    <p>The Digilent PYNQ-Z2 (Zynq-7020) acts as our live bench-scale reference platform — proving deterministic RTL filtering while quantifying the enormous power advantage of moving to dedicated wearable AI silicon like GPX10PRO.</p>
    <div class="grid2">
      <div class="photo-card">
        <div class="photo-head"><span>1. Full Lab Testbench</span><span>3-Lead + AD8232</span></div>
        <img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001541.jpg')}" style="max-height:205px;">
        <div class="photo-cap">Battery-isolated AD8232 feeding PYNQ-Z2 XADC via resistor scaling for safe real-time ECG testing.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>2. PYNQ-Z2 Wiring Close-Up</span><span>xc7z020 + XADC</span></div>
        <img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001547.jpg')}" style="max-height:205px;">
        <div class="photo-cap">On-chip status LEDs confirm 128 Hz sampling, active PL filter gating, and ARM streaming over Ethernet.</div>
      </div>
    </div>
    <figure><img src="{f_uri('benchmarks/figures/fig6_power_comparison_log.png')}"><figcaption>Figure 6: Log-scale power comparison: GPX10PRO (~0.60 mW chip est. / ~1.16 mW with AD8232) vs TinyML MCUs (~5–15 mW) vs PYNQ-Z2 FPGA (1,666 mW Vivado est.).</figcaption></figure>

    <h2>11. Competitive Comparison &amp; Research Paper Roadmap</h2>
    <table><thead><tr><th>Capability</th><th>Fixed Filters</th><th>Offline U-Net</th><th>PYNQ-Z2 FPGA</th><th>GPX10PRO + v4 (Ours)</th></tr></thead><tbody>
      <tr><td><strong>Noise Adaptability</strong></td><td>None (static)</td><td>Black-box learned</td><td>AI-gated (PL)</td><td><strong>AI-gated + closed-loop Q</strong></td></tr>
      <tr><td><strong>Clean-Beat Bypass</strong></td><td>No (always distorts)</td><td>No</td><td>Yes (registers)</td><td><strong>Yes (1 MAC/sample DC only)</strong></td></tr>
      <tr><td><strong>Unseen Macro-F1 / AUC</strong></td><td>N/A</td><td>Poor (-19 to -1 dB)*</td><td>0.149 (v1) / 0.725 (v4)</td><td><strong>0.725 (v4) / 0.741 (fuse)</strong></td></tr>
      <tr><td><strong>Compute / Power</strong></td><td>33 MACs/smp</td><td>Millions of MACs</td><td>1,666 mW (SoC)</td><td><strong>~0.6 mW chip est. (4.7k AI MACs)</strong></td></tr>
      <tr><td><strong>EMG Wavelet Delay</strong></td><td>35 ms LP (blunts R)</td><td>Full-window batch</td><td>23 ms + ARM WT</td><td><strong>125 ms (db4, QRS protected)</strong></td></tr>
      <tr><td><strong>Clinical R-Peak F1</strong></td><td>0.882 (causal)</td><td>Distorts morphology</td><td>0.701 (causal)</td><td><strong>0.925 causal / 0.946 zero-phase</strong></td></tr>
    </tbody></table>
    <p style="font-size:7.6pt;color:#64748B;">*From saved baseline table <code>benchmarks/baseline_unet_classic_eval.csv</code> on MIT-BIH 16265.</p>

    <div class="card amber">
      <div class="card-kicker" style="color:#92400E;">Honest Checklist Before Final IEEE / Journal Submission</div>
      <ol style="margin-bottom:0;">
        <li><strong>Flash <code>v4_mlp_dsp40</code> onto GPX10PRO:</strong> Once the main <code>GPX10_LIVE/firmware_mx8</code> C source is added to this workspace, compile <code>gpx10_v4_mlp_weights.h</code> so the board runs the exact 271×-lighter model shown in our paper tables (and upgrade the board's built-in <code>N,1</code> test-noise generator too).</li>
        <li><strong>Log Real Bench Power:</strong> Measure GPX10 jumper rails (<strong>J5</strong> core + <strong>J3</strong> IO/analog) with a multimeter and PYNQ-Z2 5 V USB power with an inline meter to replace estimates.</li>
        <li><strong>State AD8232 Caveat Clearly:</strong> Mention that AD8232 hardware already band-passes ~0.5–40 Hz before the ADC.</li>
        <li><strong>Keep Test-Noise OFF for Subject Data:</strong> Verify the GPX10 dashboard's bottom-right switch is set to real-electrode-only (no amber warning banner) for every human capture.</li>
      </ol>
    </div>

    <div class="concl">
      <div class="k">12. Conclusion — Why This Project Matters</div>
      <p>This work demonstrates that wearable cardiac monitoring does <strong>not</strong> have to choose between blind always-on filters that distort heartbeats and power-hungry cloud AI. By combining a <strong>4,736-MAC physics-informed AI switch</strong> (271× lighter than v1 CNN, 0.725–0.741 unseen Macro-F1) with a <strong>mutually exclusive 2nd-order IIR + QRS-protected db4 wavelet cascade</strong> (23.05 MACs/sample, 125 ms delay, 0.946 R-Peak F1), our architecture bridges live FPGA proof, real GPX10PRO silicon execution, and rigorous patient-disjoint research validation — ready for college review, GitHub release, and final journal polish.</p>
    </div>
    """
    render_pdf(wrap_doc("Intelligent ECG Denoising — Complete Report (GPX10-Focused)", css_gpx, master_body), ROOT / "Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf")

    # =========================================================================
    # 2. GPX10 ENGINEERING REPORT
    # =========================================================================
    gpx_rep = f"""
    <div class="doc-title">GPX10PRO Engineering Report</div>
    <div class="doc-sub">Wearable Silicon Implementation, AI Classifier Evolution (v1 → v3 → v4), Optimized Cascade &amp; Real Telemetry Proof</div>
    <div class="title-rule"></div>
    <div class="meta-strip">
      <span class="pill teal">Ambient GPX10PRO (CRTPRO)</span>
      <span class="pill dark">MX8 Core + Cortex-M4F</span>
      <span class="pill blue">v4_mlp_dsp40: 4,736 MACs</span>
      <span class="pill amber">Status: v1 On-Board · v4 Shadow Check</span>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="val">264 ms</div><div class="lbl">v1 MX8 Inference (@48 MHz)</div></div>
      <div class="kpi"><div class="val">271.2×</div><div class="lbl">MAC Reduction (v4 vs v1)</div></div>
      <div class="kpi"><div class="val">~0.60 mW</div><div class="lbl">Chip Power (duty-cycle est.)</div></div>
      <div class="kpi"><div class="val">125 ms</div><div class="lbl">db4 EMG Delay (2.5× faster)</div></div>
    </div>
    <h2>1. Plain-English Overview (5W1H)</h2>
    <table class="qa"><tbody>
      <tr><td>WHAT</td><td>Our primary wearable ECG denoiser running on the ultra-low-power Ambient Scientific GPX10PRO board with an AD8232 3-lead heart sensor.</td></tr>
      <tr><td>WHY</td><td>To prove real-time AI noise detection works on a sub-milliwatt chip instead of a 1.6 W FPGA or power-hungry cloud server.</td></tr>
      <tr><td>WHEN</td><td>Captures ECG at 128 Hz (1 sample every 7.8 ms). Current board firmware classifies every 1–6 s; future v4 C firmware classifies with zero sampling pauses!</td></tr>
      <tr><td>HOW</td><td><code>v1 CNN</code> runs today on the MX8 AI core (3/3 self-test windows pass). In parallel, our dashboard offers a live <code>v4_mlp_dsp40</code> PC shadow check on incoming raw ECG packets so you can test v4 safely before flashing.</td></tr>
    </tbody></table>
    <h2>2. Hardware-vs-Research AI Model Comparison (Unseen Patients)</h2>
    {df_to_html(ai_df)}
    <div class="grid2">
      <div><figure><img src="{f_uri('benchmarks/figures/fig1_ai_model_comparison.png')}"><figcaption>Figure 1: Accuracy vs MACs log-scale comparison.</figcaption></figure></div>
      <div><figure><img src="{f_uri('benchmarks/figures/fig4_per_class_ai_heatmap.png')}"><figcaption>Figure 2: Per-class AUC &amp; F1 heatmap.</figcaption></figure></div>
    </div>
    <h2 class="pb">3. Equations, Real Recording &amp; Power Positioning</h2>
    <div class="eq-box"><div class="eq-math">y[n] = b<sub>0</sub>x[n] + w<sub>1</sub>[n−1], &nbsp; ĝ(d) = d − τ²/d (|d| &gt; τ), &nbsp; p̂ = σ(W<sub>3</sub>·ReLU(W<sub>2</sub>·ReLU(W<sub>1</sub>·f̂ + b<sub>1</sub>) + b<sub>2</sub>) + b<sub>3</sub>)</div><div class="eq-plain">Exact DF2T biquad, non-negative garrote wavelet shrinkage, and 4,736-MAC v4 MLP running on 40 DSP/wavelet/burst features.</div></div>
    <figure><img src="{f_uri('benchmarks/figures/fig5_real_gpx10_hardware_recording.png')}"><figcaption>Figure 3: Real decoded GPX10PRO hardware ECG recording (<code>demo_2026-12-20_leads_on_C.bin</code>).</figcaption></figure>
    <figure><img src="{f_uri('benchmarks/figures/fig6_power_comparison_log.png')}"><figcaption>Figure 4: Power comparison vs PYNQ-Z2 FPGA and commercial AFEs/MCUs.</figcaption></figure>
    <div class="card amber">
      <div class="card-kicker" style="color:#92400E;">What Is the Board's <code>N,1</code> Flag?</div>
      <p style="margin:0;">When the dashboard sends <code>N,1</code> over USB-UART, the pre-compiled firmware (<code>gpx10_ecg_demo.elf</code>) adds synthetic test noise inside the chip for easy demoing. Sending <code>N,0</code> turns it OFF (real electrode ECG only). Because the <code>PV/ecg/GPX10_LIVE/firmware_mx8</code> C source isn't in this folder yet, we keep a bright amber warning banner on screen whenever <code>N,1</code> is ON; once that source folder arrives, we can also upgrade its noise generator and flash <code>v4_mlp_dsp40</code> directly!</p>
    </div>
    """
    render_pdf(wrap_doc("GPX10PRO Engineering Report", css_gpx, gpx_rep), ROOT / "GPX10_LIVE" / "GPX10_Engineering_Report.pdf")

    # =========================================================================
    # 3. GPX10 COMPLETE SETUP & CIRCUIT GUIDE
    # =========================================================================
    gpx_guide = f"""
    <div class="doc-title">GPX10PRO Setup &amp; Circuit Guide</div>
    <div class="doc-sub">Beginner-Friendly Wiring Schematic, Resistor Protection, Jumper Map, J-Link Loader &amp; Troubleshooting</div>
    <div class="title-rule"></div>
    <h2>1. Safety-First Circuit Diagram (AD8232 → GPX10PRO)</h2>
    <p>Always connect the AD8232 heart-rate module through the simple resistor network below. The two <strong>10 kΩ resistors</strong> act as a voltage divider (cutting 3.3 V in half to 1.65 V) so the GPX10PRO's analog-to-digital pin is never overloaded, while series 10 kΩ resistors protect the lead-off digital pins.</p>
    <div class="svg-box">{SVG_GPX_CIRCUIT}</div>
    <div class="grid2">
      <div class="photo-card"><div class="photo-head"><span>Circuit Photo / Diagram</span><span>10k/10k Divider</span></div><img src="{f_uri('GPX10_LIVE/ad8232_to_gpx10_resistor_circuit.png')}" style="max-height:200px;"><div class="photo-cap">Verified AD8232-to-GPX10PRO resistor network.</div></div>
      <div class="photo-card"><div class="photo-head"><span>Board Pin Locator</span><span>CRTPRO Headers</span></div><img src="{f_uri('GPX10_LIVE/crtpro_pin_locator_and_wiring.png')}" style="max-height:200px;"><div class="photo-cap">Header locations: JP14, J65, J5, J3, J2, and JTAG.</div></div>
    </div>
    <h2>2. Exact Pin-by-Pin Wiring Table</h2>
    <table><thead><tr><th>Signal</th><th>AD8232 Pin</th><th>Resistor Network</th><th>GPX10PRO Pin</th><th>Beginner Explanation</th></tr></thead><tbody>
      <tr><td>Power</td><td>3.3V</td><td>Direct wire</td><td>3.3 V rail (J94)</td><td>Powers the AD8232 chip (~0.56 mW).</td></tr>
      <tr><td>Ground</td><td>GND</td><td>Direct wire</td><td>CRTPRO GND</td><td>Shared 0 V reference for clean readings.</td></tr>
      <tr><td>ECG Signal</td><td>OUTPUT</td><td>10 kΩ series + 10 kΩ to GND</td><td>JP14 Pin 2 (SAR CH6)</td><td>Analog heartbeat voltage sampled 128×/sec.</td></tr>
      <tr><td>Lead-Off +</td><td>LO+</td><td>10 kΩ series</td><td>J65 Pin 13 (GPIO 7)</td><td>Tells software if right pad detached.</td></tr>
      <tr><td>Lead-Off −</td><td>LO−</td><td>10 kΩ series</td><td>J65 Pin 9 (GPIO 5)</td><td>Tells software if left pad detached.</td></tr>
    </tbody></table>
    <h2>3. Step-by-Step Bring-Up (From Zero to Live Heartbeat)</h2>
    <ol>
      <li><strong>Install once:</strong> Python 3.12+, SEGGER <em>J-Link Software &amp; Documentation Pack</em>, and double-click <code>UNIFIED_DASHBOARD\\1_Install_Python_Packages.bat</code> (installs <code>pyserial</code> for COM ports).</li>
      <li><strong>Connect hardware:</strong> Stick 3 gel pads on clean dry skin (RA right chest/wrist, LA left chest/wrist, RL lower right side). Plug J-Link JTAG ribbon + USB, and plug CRTPRO USB-UART (note the COMx number in Device Manager).</li>
      <li><strong>Load firmware into RAM:</strong> Double-click <code>scripts\\Load_GPX10_Firmware.bat</code>. Wait for <code>AI self-test: PASS (3/3)</code> and <code>CRTPRO_READY</code>. (Nothing is written to flash; simply re-run after a power cycle.)</li>
      <li><strong>Start the dashboard:</strong> Double-click <code>scripts\\Open_ECG_Studio.bat</code> → choose <strong>GPX10 (Cranium CRTPRO)</strong> → pick COMx @ 9600 baud → click <strong>Connect</strong>.</li>
      <li><strong>Before recording real human ECG:</strong> Flip the bottom-right <em>test-noise switch</em> to <strong>ON (real electrode signal only)</strong> and make sure the amber warning banner disappears!</li>
      <li><strong>Optional power measurement:</strong> Remove jumper <strong>J5</strong> (core) or <strong>J3</strong> (IO/analog) and put a multimeter in mA mode in series; enter <code>mW = mA × V</code> inside <em>Power estimate settings</em>.</li>
    </ol>
    """
    render_pdf(wrap_doc("GPX10PRO Complete Setup & Circuit Guide", css_gpx, gpx_guide), ROOT / "GPX10_LIVE" / "GPX10_Complete_Setup_and_Circuit_Guide.pdf")

    # =========================================================================
    # 4. FPGA ENGINEERING REPORT
    # =========================================================================
    fpga_rep = f"""
    <div class="doc-title">PYNQ-Z2 FPGA Engineering Report</div>
    <div class="doc-sub">Real-Time Programmable-Logic Reference Architecture, Fixed-Point Trade-offs &amp; GPX10PRO Comparison</div>
    <div class="title-rule"></div>
    <div class="meta-strip">
      <span class="pill pink">Digilent PYNQ-Z2 (xc7z020)</span>
      <span class="pill dark">1,422 LUTs · 993 FFs · 24 DSP48E1</span>
      <span class="pill blue">v1 (default) / v4_mlp_dsp40 toggle</span>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="val">1.666 W</div><div class="lbl">Total Zynq Power (Vivado est.)</div></div>
      <div class="kpi"><div class="val">7 mW</div><div class="lbl">Custom PL Dynamic Logic</div></div>
      <div class="kpi"><div class="val">2.67%</div><div class="lbl">Slice LUTs Used</div></div>
      <div class="kpi"><div class="val">0.701</div><div class="lbl">Causal R-Peak F1 (4th-ord HPF)</div></div>
    </div>
    <h2>1. Why We Built the FPGA Prototype First</h2>
    <p>Before scaling to tiny wearable silicon (GPX10PRO), the PYNQ-Z2 FPGA let us verify real-time, sample-by-sample digital filtering in hardware with exact timing and live HTTP streaming. The live dashboard link was also upgraded to poll <code>/snapshot</code> on port <code>5050</code> (fixing a legacy port/endpoint mismatch), add a <strong>v1 vs v4_mlp_dsp40</strong> AI selector, and use our realistic noise simulator when hardware isn't plugged in.</p>
    <h2>2. Unseen-Patient Quantitative Comparison (48 Runs)</h2>
    {df_to_html(den_disp)}
    <figure><img src="{f_uri('benchmarks/figures/fig2_denoising_and_rpeak_benchmark.png')}"><figcaption>Figure 1: Spectral SNR gain, compute cost, and clinical R-peak F1 across all four cascades.</figcaption></figure>
    <div class="card amber"><div class="card-kicker" style="color:#92400E;">Honest Lesson Learned</div><p style="margin:0;">While the PL filter fabric uses only ~7 mW dynamically, the Zynq PS7 ARM + DDR subsystem totals <strong>1.666 W</strong> (Vivado <em>Low confidence</em>, no SAIF). Moreover, its aggressive 4th-order Q2.14 HPFs introduce phase shift and quantization noise on unseen patients (R-peak F1 drops 0.937 → 0.701). Our <code>Optimized_v4_db4</code> 2nd-order cascade solves both problems cleanly!</p></div>
    <h2 class="pb">3. Physical Prototype Showcase</h2>
    <div class="grid2">
      <div class="photo-card"><div class="photo-head"><span>1. Full Testbench</span><span>Battery-Isolated</span></div><img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001541.jpg')}" style="max-height:220px;"><div class="photo-cap">3-lead AD8232 feeding PYNQ-Z2 XADC safely from a portable USB bank.</div></div>
      <div class="photo-card"><div class="photo-head"><span>2. Close-Up Wiring</span><span>xc7z020 + A0</span></div><img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001547.jpg')}" style="max-height:220px;"><div class="photo-cap">Green status LEDs confirm active PL filter gating and live 128 Hz capture.</div></div>
    </div>
    <figure><img src="{f_uri('FPGA_LIVE/images/IMG_20261210_002207.jpg')}" style="max-height:270px;"><figcaption>Figure 2: Photograph of real-time PYNQ-Z2 human ECG capture running on the live telemetry web UI.</figcaption></figure>
    """
    render_pdf(wrap_doc("PYNQ-Z2 FPGA Engineering Report", css_fpga, fpga_rep), ROOT / "FPGA_LIVE" / "FPGA_Engineering_Report.pdf")

    # =========================================================================
    # 5. FPGA COMPLETE SETUP & CIRCUIT GUIDE
    # =========================================================================
    fpga_guide = f"""
    <div class="doc-title">PYNQ-Z2 Setup &amp; Circuit Guide</div>
    <div class="doc-sub">XADC 1.0 V Safety Divider, Bitstream Deployment, Ethernet Configuration &amp; Live v1/v4 Selector</div>
    <div class="title-rule"></div>
    <h2>1. Mandatory XADC Voltage-Divider Circuit (AD8232 → A0)</h2>
    <p><strong>Warning:</strong> The PYNQ-Z2 XADC analog input (<code>A0</code>) accepts at most <strong>0–1.0 V</strong>! Connecting the 3.3 V AD8232 output directly can damage the chip. Always use a <strong>22 kΩ + 10 kΩ divider</strong> (ratio 0.3125), scaling 3.3 V safely down to ~1.03 V max (0.515 V midpoint).</p>
    <div class="svg-box">{SVG_FPGA_CIRCUIT}</div>
    <div class="grid2">
      <div class="photo-card"><div class="photo-head"><span>Board Setup</span><span>PYNQ-Z2</span></div><img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001541.jpg')}" style="max-height:200px;"><div class="photo-cap">Physical setup with isolated 5 V USB power bank.</div></div>
      <div class="photo-card"><div class="photo-head"><span>Pin Close-Up</span><span>Arduino Header</span></div><img src="{f_uri('FPGA_LIVE/images/IMG_20261210_001547.jpg')}" style="max-height:200px;"><div class="photo-cap">A0 analog input, 3V3/GND, and LO+/LO− GPIO jumpers.</div></div>
    </div>
    <h2>2. Step-by-Step Deployment &amp; Run Guide</h2>
    <ol>
      <li><strong>Set laptop Ethernet:</strong> Static IPv4 <code>192.168.2.1</code>, subnet <code>255.255.255.0</code>. Connect Ethernet cable directly to PYNQ-Z2.</li>
      <li><strong>Deploy files (first time only):</strong> Run <code>scripts\\Deploy_FPGA_to_PYNQ.bat</code> (SSH password: <code>xilinx</code>) to copy the bitstream, <code>arm_live_server.py</code>, and core libraries to <code>/home/xilinx/ecg_live/</code>.</li>
      <li><strong>Start server on board:</strong> SSH to <code>xilinx@192.168.2.99</code> and run <code>sudo python3 /home/xilinx/ecg_live/arm_live_server.py --port 5050</code>.</li>
      <li><strong>Launch dashboard:</strong> Run <code>scripts\\Open_ECG_Studio.bat</code> → choose <strong>FPGA (PYNQ-Z2)</strong> → pick <strong>Live PYNQ-Z2 board</strong> or <strong>Simulator on this PC</strong>.</li>
      <li><strong>Test v1 vs v4:</strong> Switch the <em>AI model</em> toggle between <code>v1 (tested)</code> and <code>v4_mlp_dsp40</code> anytime while running.</li>
    </ol>
    <h2>3. Vivado Routed Hardware Footprint</h2>
    <table><thead><tr><th>Resource</th><th>Used</th><th>Available</th><th>Utilization / Power</th></tr></thead><tbody>
      <tr><td>Slice LUTs</td><td>1,422</td><td>53,200</td><td>2.67%</td></tr>
      <tr><td>Slice Registers (FFs)</td><td>993</td><td>106,400</td><td>0.93%</td></tr>
      <tr><td>DSP48E1 Slices</td><td>24</td><td>220</td><td>10.91%</td></tr>
      <tr><td>Total On-Chip Power</td><td>—</td><td>—</td><td>1.666 W (1.518 W PS7 + 0.139 W static + ~0.009 W PL)</td></tr>
    </tbody></table>
    """
    render_pdf(wrap_doc("PYNQ-Z2 Setup & Circuit Guide", css_fpga, fpga_guide), ROOT / "FPGA_LIVE" / "FPGA_Complete_Setup_and_Circuit_Guide.pdf")

    # =========================================================================
    # 6. UNIFIED DASHBOARD & DATASET LAB REPORT
    # =========================================================================
    dash_rep = f"""
    <div class="doc-title">Unified ECG Studio &amp; Dataset Lab</div>
    <div class="doc-sub">Software Architecture, Multi-Patient Selection, Realistic Noise Generator &amp; Automated Verification Report</div>
    <div class="title-rule"></div>
    <div class="meta-strip">
      <span class="pill blue">Streamlit 1.67.0 + Plotly</span>
      <span class="pill dark">18 MIT-BIH Patients + NSTDB</span>
      <span class="pill teal">4 AI Models · 4 Filter Cascades</span>
      <span class="pill amber">Verified: 8/8 Ready · 0 Warnings</span>
    </div>
    <h2>1. What the Studio Does (Beginner's Walkthrough)</h2>
    <p>Instead of juggling separate Python scripts, <code>scripts\\Open_ECG_Studio.bat</code> opens one unified web dashboard at <code>http://localhost:8501</code> with three modes at the top right:</p>
    <ul>
      <li><strong>Dataset Lab (Blue):</strong> Runs right on your PC with zero hardware! Pick <code>Prebuilt (16265)</code>, any of the <strong>18 MIT-BIH NSRDB patients</strong> (sorted with unseen Test records first), or <strong>upload your own</strong> <code>.npz</code> / <code>.csv</code> / WFDB <code>.dat+.hea</code> file. Compare <code>v4_mlp</code>, <code>v4_fuse</code>, <code>v3</code>, and <code>v1</code> side-by-side against all 4 cascades.</li>
      <li><strong>FPGA (PYNQ-Z2, Pink):</strong> Streams live XADC ECG over HTTP (<code>:5050</code>) or runs the bit-accurate PC simulator with <strong>thorough 50 Hz PLI + random practical BW/EMG/MA</strong> and a live <code>v1</code> / <code>v4_mlp_dsp40</code> switch.</li>
      <li><strong>GPX10 (CRTPRO, Green):</strong> Streams live USB-UART ECG or replays saved real recordings (<code>demo_2026-12-20_leads_on_A/B/C.bin</code>), displays live BPM/power/latency, warns if synthetic <code>N,1</code> noise is ON, and includes a live <code>v4_mlp_dsp40</code> shadow check!</li>
    </ul>
    <figure><img src="{f_uri('benchmarks/figures/fig3_realistic_noise_gallery.png')}"><figcaption>Figure 1: Realistic 128 Hz noise injection gallery (thorough 50 Hz PLI + random respiratory BW, bursty EMG, intermittent MA).</figcaption></figure>
    <h2 class="pb">2. Performance &amp; Verification Highlights</h2>
    <ul>
      <li><strong>Zero-stall caching:</strong> Bounded <code>@st.cache_data(max_entries=...)</code> across loaders, AI inference, and batch benchmarks; heavy expanders guarded by <code>on_change="rerun"</code> + <code>.open</code> so collapsed panels cost zero CPU.</li>
      <li><strong>Zero deprecation warnings:</strong> Replaced legacy <code>st.components.v1.html</code> with native <code>st.iframe</code> for Streamlit 1.67+ compatibility.</li>
      <li><strong>Automated Agent API check:</strong> Headless HTTP test confirmed all 8 interactive states (GPX10, Dataset Lab Prebuilt/NSRDB/v4_mlp/v4_fuse/Zero-phase/Expanders, FPGA) return <code>status=ready</code>, <code>0</code> exceptions, <code>0</code> console warnings.</li>
    </ul>
    {df_to_html(ai_df)}
    <div class="concl"><div class="k">Reproducibility Commands</div><p>Run <code>python GPX10_LIVE/ai/train_gpx10_v4.py</code> to retrain v4 models on GPU, <code>python benchmarks/run_paper_benchmark.py</code> to regenerate all CSV tables + C weights header, and <code>python benchmarks/build_all_pdfs.py</code> to rebuild every PDF report.</p></div>
    """
    render_pdf(wrap_doc("Unified ECG Studio & Dataset Lab Report", css_dash, dash_rep), ROOT / "UNIFIED_DASHBOARD" / "Dataset_and_Dashboard_Report.pdf")


if __name__ == "__main__":
    build_all()
