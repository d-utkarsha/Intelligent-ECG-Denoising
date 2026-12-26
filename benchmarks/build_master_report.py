"""Build the flagship professional master report PDF:
Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf

Clean white executive design, humanized & concise prose, focused on wearable
on-chip technology (Ambient Scientific GPX10PRO primary, PYNQ-Z2 FPGA benchmark,
MIT-BIH NSRDB+NSTDB active validation stack). Zero references to unused modules
or academic templates. Includes cropped photos & high-res extracted video frames.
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


CSS = """
@page {
  size: A4;
  margin: 14mm 14mm 16mm 14mm;
  @bottom-left {
    content: "Intelligent Low-Power ECG Denoising  |  GPX10PRO Wearable Edge-AI Technical Report";
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.3pt;
    color: #64748B;
    border-top: 0.7pt solid #CBD5E1;
    padding-top: 4pt;
    white-space: nowrap;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.3pt;
    color: #64748B;
    border-top: 0.7pt solid #CBD5E1;
    padding-top: 4pt;
    white-space: nowrap;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", Inter, Arial, sans-serif;
  color: #1E293B;
  font-size: 8.95pt;
  line-height: 1.48;
  margin: 0;
  background: #FFFFFF;
}
.doc-title { font-size: 22pt; font-weight: 800; color: #0F172A; margin: 0 0 3px 0; letter-spacing: -0.35px; line-height: 1.15; }
.doc-sub { font-size: 10pt; color: #475569; margin: 0 0 9px 0; }
.title-rule { height: 2.5px; background: linear-gradient(90deg, #059669 0%, #0284C7 55%, #CBD5E1 100%); margin: 0 0 11px 0; border-radius: 2px; }
.meta-strip { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
.pill {
  display: inline-block; font-size: 7.4pt; font-weight: 700;
  padding: 2.5px 9px; border-radius: 999px; border: 1px solid #CBD5E1;
}
.pill.dark { background: #0F172A; color: #FFFFFF; border-color: #0F172A; }
.pill.teal { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.pill.pink { background: #FDF2F8; color: #9D174D; border-color: #FBCFE8; }
.pill.blue { background: #EFF6FF; color: #1E40AF; border-color: #BFDBFE; }
.pill.amber { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }

h2 {
  font-size: 11.8pt; font-weight: 800; color: #0F172A;
  text-transform: uppercase; letter-spacing: 0.3px;
  border-bottom: 1.8px solid #059669; padding-bottom: 3px;
  margin: 14px 0 8px 0; page-break-after: avoid;
}
h3 { font-size: 9.7pt; font-weight: 700; color: #065F46; margin: 9px 0 4px 0; page-break-after: avoid; }
p { margin: 0 0 6.5px 0; text-align: justify; }
ul, ol { margin: 3px 0 7px 17px; padding: 0; }
li { margin-bottom: 2.6px; }

.grid2 { display: flex; gap: 10px; margin: 7px 0 9px 0; align-items: stretch; }
.grid2 > div { flex: 1; }
.grid3 { display: flex; gap: 8px; margin: 7px 0 9px 0; align-items: stretch; }
.grid3 > div { flex: 1; }

.card {
  border: 1px solid #CBD5E1; border-top: 3px solid #059669;
  border-radius: 6px; padding: 9px 11px; background: #FFFFFF;
  page-break-inside: avoid;
}
.card.soft { background: #F8FAFC; border-top-color: #475569; }
.card.pink { border-top-color: #DB2777; }
.card.blue { border-top-color: #0284C7; }
.card.amber { background: #FFFBEB; border-color: #FDE68A; border-top-color: #D97706; }
.card.hero { background: #ECFDF5; border-color: #A7F3D0; border-top-color: #065F46; margin: 8px 0; }
.ck { font-size: 7.1pt; font-weight: 800; letter-spacing: 0.85px; text-transform: uppercase; color: #065F46; margin-bottom: 2px; }
.card.pink .ck { color: #9D174D; }
.card.blue .ck { color: #1E40AF; }
.card.amber .ck { color: #92400E; }
.ct { font-size: 9.7pt; font-weight: 700; color: #0F172A; margin-bottom: 4px; }

.kpi-row { display: flex; gap: 8px; margin: 9px 0 11px 0; }
.kpi {
  flex: 1; border: 1px solid #E2E8F0; border-left: 4px solid #059669;
  border-radius: 6px; padding: 7px 9px; background: #F8FAFC;
}
.kpi.pink { border-left-color: #DB2777; }
.kpi.blue { border-left-color: #0284C7; }
.kpi .val { font-size: 14pt; font-weight: 800; color: #0F172A; line-height: 1.1; }
.kpi .lbl { font-size: 7.3pt; color: #475569; margin-top: 2px; }

.stage-wrap { border: 1px solid #CBD5E1; border-radius: 8px; padding: 9px 11px; background: #F8FAFC; margin: 7px 0 10px 0; page-break-inside: avoid; }
.stage-end { background: #0F172A; color: #FFFFFF; text-align: center; border-radius: 6px; padding: 5.5px 9px; font-size: 8.3pt; font-weight: 700; }
.stage-arrow { text-align: center; color: #475569; font-size: 10.5pt; line-height: 1.0; margin: 2px 0; }
.stage-row { display: flex; align-items: stretch; gap: 8px; }
.st-badge { width: 84px; background: #059669; color: #FFFFFF; border-radius: 6px; padding: 6px 5px; text-align: center; font-size: 7.4pt; font-weight: 700; display: flex; flex-direction: column; justify-content: center; }
.st-body { flex: 1; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 5.5px 9px; font-size: 8.1pt; }
.st-body strong { color: #0F172A; font-size: 8.5pt; }
.st-gain { width: 138px; background: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 6px; padding: 5px 6px; font-size: 7.2pt; color: #065F46; font-weight: 700; text-align: center; display: flex; flex-direction: column; justify-content: center; }
.loop-bar { background: #FFFBEB; border: 1px solid #FCD34D; border-radius: 6px; padding: 5.5px 9px; font-size: 7.9pt; color: #78350F; text-align: center; margin-top: 3px; }

.eq-box {
  background: #F1F5F9; border: 1px solid #E2E8F0; border-left: 3.5px solid #059669;
  border-radius: 5px; padding: 6px 10px; margin: 5.5px 0; page-break-inside: avoid;
}
.eq-math { font-family: "Cambria Math", Georgia, serif; font-size: 9.4pt; color: #0F172A; margin-bottom: 1.5px; }
.eq-plain { font-size: 7.7pt; color: #475569; }

table { width: 100%; border-collapse: collapse; margin: 6px 0 9px 0; font-size: 7.65pt; page-break-inside: avoid; }
th { background: #0F172A; color: #FFFFFF; padding: 4.5px 5.5px; text-align: left; font-weight: 600; }
td { border-bottom: 1px solid #E2E8F0; padding: 4px 5.5px; vertical-align: top; }
tr:nth-child(even) td { background: #F8FAFC; }
.qa td:first-child { width: 10%; font-weight: 800; color: #065F46; }

.photo-card { border: 1px solid #CBD5E1; border-radius: 7px; overflow: hidden; background: #FFFFFF; page-break-inside: avoid; }
.photo-head { background: #0F172A; color: #FFFFFF; padding: 4.5px 9px; font-size: 7.8pt; font-weight: 700; display: flex; justify-content: space-between; }
.photo-card img { width: 100%; display: block; object-fit: cover; background: #F8FAFC; }
.photo-card img.contain { object-fit: contain; }
.photo-cap { padding: 5.5px 8px; font-size: 7.5pt; color: #334155; border-top: 1px solid #E2E8F0; line-height: 1.38; }

figure { margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; border: 1px solid #CBD5E1; border-radius: 6px; }
figcaption { font-size: 7.6pt; color: #475569; margin-top: 3px; font-style: italic; }

.uniq-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 7px 0; }
.uniq {
  border: 1px solid #A7F3D0; background: #F0FDF4; border-radius: 6px;
  padding: 7px 10px; font-size: 8.15pt; page-break-inside: avoid;
}
.uniq b { color: #064E3B; font-size: 8.6pt; display: block; margin-bottom: 2px; }

code { font-family: Consolas, "Courier New", monospace; font-size: 7.8pt; background: #F1F5F9; padding: 1px 3.5px; border-radius: 3px; color: #0F172A; }
.pb { page-break-before: always; }
.concl { background: #0F172A; color: #FFFFFF; border-radius: 8px; padding: 12px 15px; margin-top: 10px; page-break-inside: avoid; }
.concl .k { font-size: 7.5pt; font-weight: 800; letter-spacing: 1px; color: #6EE7B7; text-transform: uppercase; margin-bottom: 4px; }
.concl p { color: #E2E8F0; margin: 0 0 5px 0; font-size: 8.7pt; }
"""


def build() -> None:
    ai_df = pd.read_csv(ROOT / "benchmarks" / "paper_ai_comparison.csv")
    den_df = pd.read_csv(ROOT / "benchmarks" / "paper_denoising_summary.csv")
    den_disp = den_df[[
        "Mode", "Cascade", "Mean_MACs", "Mean_Delay_ms", "Mean_Spec_SNR_Gain_dB",
        "Mean_Corr", "Mean_PRD_pct", "Mean_RPeak_F1_Out", "Mean_HR_Err_Out_BPM",
    ]]

    body = f"""
    <!-- ============================= PAGE 1 ============================= -->
    <div class="doc-title">Intelligent Low-Power ECG Denoising</div>
    <div class="doc-sub">Wearable On-Chip Edge-AI Noise Classification &amp; Adaptive Filtering — GPX10PRO Primary Architecture with PYNQ-Z2 FPGA Validation</div>
    <div class="title-rule"></div>
    <div class="meta-strip">
      <span class="pill dark">Complete Technical Report · Dec 2026</span>
      <span class="pill teal">Primary Wearable Target: Ambient GPX10PRO</span>
      <span class="pill pink">Hardware Benchmark: PYNQ-Z2 FPGA</span>
      <span class="pill blue">Validation: MIT-BIH NSRDB + NSTDB (18 Patients)</span>
      <span class="pill amber">Author: D. Utkarsha</span>
    </div>

    <h2>1. Problem &amp; Solution — Built for Real Wearables</h2>
    <p>An <strong>Electrocardiogram (ECG)</strong> captures the heart's electrical rhythm — tiny pulses around <strong>1 millivolt</strong>. In everyday life, a wearable chest patch or strap never sits inside a quiet hospital room. Breathing drifts the baseline (<strong>BW</strong>), wall outlets leak 50 Hz hum (<strong>PLI</strong>), moving muscles add sharp fuzz (<strong>EMG</strong>), and loose clothes or walking trigger sudden spikes (<strong>MA</strong>). Doctors need clean <strong>P, Q, R, S, and T waves</strong> to spot arrhythmias — yet battery-powered wearables must run for days without heating up or sending raw data constantly to the cloud.</p>

    <div class="grid2">
      <div class="card">
        <div class="ck">The Problem Today</div>
        <div class="ct">Why Existing Wearable Approaches Compromise</div>
        <ul>
          <li><strong>Always-On Filters Distort Clean Beats:</strong> Static band-pass or low-pass filters stay switched ON even when you sit still — softening sharp R-peaks and bending subtle ST segments.</li>
          <li><strong>Cloud AI Drains Radio Power:</strong> Streaming raw ECG continuously to a phone or cloud burns wireless battery and fails completely when offline.</li>
          <li><strong>Heavy On-Device Models Break Tiny Chips:</strong> Standard deep networks need megawatts to watts, too big for coin-cell patches. Worse, models tuned on a single patient fail on new people.</li>
        </ul>
      </div>
      <div class="card">
        <div class="ck">Our Solution</div>
        <div class="ct">On-Chip AI-Gated Adaptive Denoising</div>
        <ul>
          <li><strong>Smart Gate, Clean Bypass:</strong> A tiny on-chip AI checks each 3-second ECG window and activates <em>only</em> the filter(s) needed for that exact noise. Clean beats pass straight through untouched.</li>
          <li><strong>Zero-Cloud On-Chip Execution:</strong> Runs directly on <strong>Ambient Scientific GPX10PRO</strong> (wearable silicon with analog compute-in-memory), verified first on a <strong>PYNQ-Z2 FPGA</strong> lab prototype.</li>
          <li><strong>Patient-Generalized Tiny AI (<code>v4_mlp_dsp40</code>):</strong> Cuts compute <strong>271×</strong> vs <code>v1 CNN</code> while jumping unseen-patient Macro-F1 from <strong>0.149 → 0.725</strong> (<strong>0.741</strong> fused).</li>
        </ul>
      </div>
    </div>

    <div class="card hero">
      <div class="ck">Core Philosophy</div>
      <p style="margin:0;"><strong>Keep the AI tiny, smart, and explainable — and keep the signal filtering mathematically pure.</strong> Instead of asking a giant black-box neural network to redraw your heartbeat, our AI simply decides <em>which noise is present</em>, while proven, ultra-low-power digital filters remove only that noise. The result is real-time speed, preserved heart shape, and wearable battery life.</p>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="val">271.2×</div><div class="lbl">AI Compute Saved (v4 vs v1)</div></div>
      <div class="kpi"><div class="val">~0.60 mW</div><div class="lbl">GPX10 Chip Est. (+0.56 mW AFE)</div></div>
      <div class="kpi blue"><div class="val">23.05</div><div class="lbl">Filter MACs / sample (-40.6%)</div></div>
      <div class="kpi"><div class="val">125 ms</div><div class="lbl">db4 EMG Delay (2.5× faster)</div></div>
      <div class="kpi pink"><div class="val">0.946</div><div class="lbl">R-Peak F1 (Zero-Phase)</div></div>
    </div>

    <h3>Who Benefits?</h3>
    <div class="grid3">
      <div class="card soft"><div class="ck">Patients &amp; Consumers</div><p style="margin:0;font-size:8pt;">Lighter, cooler, longer-lasting ECG patches and smart straps that keep working accurately during sleep, walking, or exercise.</p></div>
      <div class="card soft"><div class="ck">Clinicians</div><p style="margin:0;font-size:8pt;">Cleaner waveforms with intact P-QRS-T morphology, fewer false arrhythmia alerts, and transparent filter-activation logs.</p></div>
      <div class="card soft"><div class="ck">Edge-Silicon Teams</div><p style="margin:0;font-size:8pt;">A proven dual-platform blueprint linking rapid FPGA hardware verification directly to sub-milliwatt wearable AI silicon.</p></div>
    </div>

    <!-- ============================= PAGE 2 ============================= -->
    <h2 class="pb">2. How It Works — End-to-End 5-Stage System Flow</h2>
    <p>Every heartbeat follows the same clean, deterministic path — from skin electrodes through hardware protection, feature extraction, on-chip AI classification, selective adaptive filtering, and live monitoring. There is no cloud round-trip and no hidden black-box waveform synthesis.</p>

    <div class="stage-wrap">
      <div class="stage-end">INPUT &nbsp;·&nbsp; 3-Lead Skin Gel Electrodes (RA, LA, RL) → AD8232 Analog Front-End (3.3 V, 170 µA, ~0.5–40 Hz)</div>
      <div class="stage-arrow">↓</div>
      <div class="stage-row">
        <div class="st-badge">STAGE 1<br>Acquire &amp;<br>Protect</div>
        <div class="st-body"><strong>Safe Voltage Conditioning &amp; 128 Hz Digitization</strong><br>
          GPX10PRO uses a <strong>single external 10 kΩ series resistor</strong> paired with its on-board <code>R704 (10 kΩ)</code> and <code>C143 (10 µF)</code> for 0.5× AC coupling into SAR ADC CH6. PYNQ-Z2 uses a <code>22 kΩ / 10 kΩ</code> divider into XADC <code>A0</code> (≤1.0 V safe). Dedicated <code>LO+</code> / <code>LO−</code> pins pause filtering immediately whenever a pad detaches.</div>
        <div class="st-gain">ON-CHIP SAFETY<br>128 Hz Exact Tick<br>Lead-Off Lock</div>
      </div>
      <div class="stage-arrow">↓</div>
      <div class="stage-row">
        <div class="st-badge">STAGE 2<br>Segment &amp;<br>Normalize</div>
        <div class="st-body"><strong>3-Second Sliding Window (384 Samples) + Physics Features</strong><br>
          Each window is zero-mean, unit-std normalized so different bodies and electrode gains look consistent. For <code>v4_mlp_dsp40</code>, we compute <strong>40 compact features</strong>: 13 FFT band ratios, PLI sharpness, spectral shape, robust derivatives, 6 sub-window burst ratios, and 6 two-level <code>db4</code> wavelet ratios.</div>
        <div class="st-gain">PATIENT-INVARIANT<br>Works on Unseen<br>Individuals</div>
      </div>
      <div class="stage-arrow">↓</div>
      <div class="stage-row">
        <div class="st-badge">STAGE 3<br>On-Chip<br>AI Gate</div>
        <div class="st-body"><strong>Multi-Label Noise Classification (BW · EMG · PLI · MA)</strong><br>
          Identifies <em>single or mixed</em> noises simultaneously using 4 independent sigmoid outputs. Currently <code>v1 CNN</code> runs live on GPX10PRO's <strong>MX8 AI core</strong> (3/3 self-test match). Our upgraded <code>v4_mlp_dsp40</code> (only <strong>4,736 MACs</strong>) is verified via shadow preview and exported as a ready C header for zero-pause MCU execution.</div>
        <div class="st-gain">FLAGSHIP AI<br>271× Fewer MACs<br>0.79–0.81 AUC</div>
      </div>
      <div class="stage-arrow">↓</div>
      <div class="stage-row">
        <div class="st-badge">STAGE 4<br>Adaptive<br>Filter Bank</div>
        <div class="st-body"><strong>Mutually Exclusive, QRS-Protected Signal Cleanup</strong><br>
          <strong>Clean:</strong> DC blocker only (<strong>1 MAC/smp</strong>). <strong>BW:</strong> 0.50 Hz 2nd-order Butterworth HPF (5 MACs). <strong>MA:</strong> 0.67 Hz 2nd-order HPF (<em>replaces BW</em> — saves 5 MACs!). <strong>PLI:</strong> 50 Hz notch Q12 (5 MACs). <strong>EMG:</strong> QRS-protected streaming <code>db4</code> (N=32, <strong>125 ms</strong>) or <code>db6</code> (N=96, 312.5 ms) garrote wavelet denoiser.</div>
        <div class="st-gain">ZERO-BYPASS DSP<br>23.1 MACs/sample<br>2.5× Lower Delay</div>
      </div>
      <div class="stage-arrow">↓</div>
      <div class="stage-row">
        <div class="st-badge">STAGE 5<br>Stream &amp;<br>Verify</div>
        <div class="st-body"><strong>Real-Time Wearable Telemetry &amp; Clinical Metrics</strong><br>
          Packets stream over USB-UART / BLE (GPX10PRO, 9600 baud) or Ethernet HTTP (PYNQ-Z2, <code>:5050</code>) to the Unified Studio. The UI plots Raw vs Filtered ECG with zero flicker, active filter LEDs, Heart Rate (BPM), Spectral SNR, PRD%, R-Peak F1, and live device-power comparisons.</div>
        <div class="st-gain">CLINICAL PROOF<br>0.946 R-Peak F1<br>Zero-Flicker UI</div>
      </div>
      <div class="loop-bar"><strong>Closed-Loop Self-Tuning:</strong> Post-filter 50 Hz residual energy is monitored continuously. If mains hum stays &gt;4× above neighboring bins after filtering, the controller widens the notch automatically from <strong>Q12 → Q4</strong> and applies clean-streak hysteresis so switches never chatter.</div>
      <div class="stage-arrow">↓</div>
      <div class="stage-end">OUTPUT &nbsp;·&nbsp; Clean P-QRS-T Waveform · Reliable BPM · Low-Power Event Log · Publication-Ready CSVs</div>
    </div>

    <h2 class="pb">3. Working Summary Explained (Active Stack Only)</h2>
    <p>Every component listed below is actively used, tested, and linked in the running system — nothing extra or experimental:</p>
    <table><thead><tr><th>Active Module</th><th>Location</th><th>What It Actually Does</th></tr></thead><tbody>
      <tr><td><strong>GPX10PRO Demo Firmware</strong></td><td><code>UNIFIED_DASHBOARD/firmware/gpx10_ecg_demo.elf</code></td><td>Loads into CRTPRO RAM via J-Link; runs 128 Hz SAR ADC capture, MX8 <code>v1</code> CNN inference (264 ms @ 48 MHz), adaptive filter cascade, self-test (3/3 pass), and UART packets.</td></tr>
      <tr><td><strong>GPX10 Host &amp; Replay Engine</strong></td><td><code>UNIFIED_DASHBOARD/app/GPX10_LIVE/host/</code></td><td>Decodes binary 16-sample packets, replays real <code>.bin</code> captures, parses live <code>PERF/MX8/THR</code> telemetry, and warns clearly if synthetic test noise (<code>N,1</code>) is enabled.</td></tr>
      <tr><td><strong>v4 TinyML Classifier &amp; C Header</strong></td><td><code>GPX10_LIVE/ai/</code> &amp; <code>firmware/inc/gpx10_v4_mlp_weights.h</code></td><td>Trains and exports <code>v4_mlp_dsp40</code> (4,836 params, 4,736 MACs) and <code>v4_fuse_dsp40_v3</code> (0.741 F1) on strictly patient-disjoint MIT-BIH data; ready for Cortex-M4F C integration.</td></tr>
      <tr><td><strong>Optimized v4 Filter Cascade</strong></td><td><code>dash_utils/optimized_cascade.py</code></td><td>Implements zero-filter clean bypass, mutually exclusive 2nd-order Butterworth HPFs (0.50/0.67 Hz), adaptive Q12/Q4 notch, and QRS-protected <code>db4</code> (N=32, H=8, 125 ms) wavelet.</td></tr>
      <tr><td><strong>PYNQ-Z2 RTL + ARM Server</strong></td><td><code>UNIFIED_DASHBOARD/app/FPGA_LIVE/</code></td><td>Zynq-7020 bitstream (<code>ecg_live_system.bit</code>) + <code>arm_live_server.py</code> (port <code>5050</code>) with live <code>v1</code> / <code>v4_mlp_dsp40</code> toggle and realistic noise simulator (<code>realistic_noise.py</code>).</td></tr>
      <tr><td><strong>Unified Streamlit Studio</strong></td><td><code>UNIFIED_DASHBOARD/app/UNIFIED_DASHBOARD/</code></td><td>Single browser dashboard (<code>scripts/Open_ECG_Studio.bat</code>) integrating <strong>Dataset Lab</strong> (18 patients + uploads), <strong>FPGA Live</strong>, and <strong>GPX10 Live</strong> with shadow v4 checking.</td></tr>
      <tr><td><strong>Benchmark &amp; Proof Suite</strong></td><td><code>benchmarks/</code> &amp; <code>Recordings/</code></td><td>Reproduces every AI table, 48-run unseen-patient denoising table, R-peak F1/HR MAE, 300-DPI figures, cropped photos, video frames, and PDF reports.</td></tr>
    </tbody></table>

    <h2>4. Uniqueness &amp; Key Innovations (On-Chip Processing First)</h2>
    <p>What sets this project apart from ordinary academic ECG filters or generic smartwatch apps? Every choice is engineered specifically for <strong>autonomous, on-chip wearable operation</strong>:</p>
    <div class="uniq-grid">
      <div class="uniq"><b>1. True On-Chip Processing (Zero Cloud)</b>Both noise detection and waveform cleanup run 100% inside the silicon chip (GPX10PRO MX8/Cortex-M4F or PYNQ-Z2 PL/ARM). Raw physiological data never has to leave the wearable body node — maximizing privacy, reliability, and battery life.</div>
      <div class="uniq"><b>2. Zero-Filter Clean Bypass</b>When the AI sees clean ECG, all heavy filters power down/bypass — leaving only a 1-MAC/sample DC tracker. Most ECG pipelines waste energy distorting already-clean heartbeats 24/7.</div>
      <div class="uniq"><b>3. Mutually Exclusive HPF Gating</b>Because a 0.67 Hz Motion HPF already removes slower 0.50 Hz Breathing Wander, the controller automatically suppresses the redundant BW stage — saving 5 MACs/sample and cutting cumulative phase lag.</div>
      <div class="uniq"><b>4. Closed-Loop Residual Adaptation</b>Instead of blindly trusting a single AI prediction, the controller checks remaining 50 Hz energy <em>after</em> the notch. If hum persists (&gt;4× neighbor), it widens Q12 → Q4 automatically.</div>
      <div class="uniq"><b>5. Physics + TinyML = 271× Less Compute</b>Pairing 40 domain-specific spectral, burst, and <code>db4</code> wavelet features with a 4,836-param MLP beats pure 1D-CNNs on unseen patients (<strong>0.725 vs 0.149 F1</strong>) at <strong>4,736 MACs</strong> — fitting comfortably in 4.7 KB INT8 SRAM.</div>
      <div class="uniq"><b>6. QRS-Protected Low-Latency Wavelet</b>A slope detector shields every R-peak spike from wavelet shrinkage so clinically critical QRS amplitude stays crisp, while cutting algorithmic delay <strong>2.5×</strong> (125 ms vs 312.5 ms).</div>
    </div>

    <h2 class="pb">5. Ambient Scientific GPX10PRO — Why, Where, When, What &amp; How</h2>
    <p>Grounded directly in the official <strong>GPX10Pro Datasheet</strong> and <strong>Product Brief</strong> (Ambient Scientific), GPX10PRO is not a repurposed smartwatch CPU — it is a purpose-built wearable AI SoC using Ambient's proprietary <strong>DigAn®</strong> compute-in-memory technology (analog MACs embedded directly inside SRAM):</p>

    <div class="kpi-row">
      <div class="kpi"><div class="val">10× MX8</div><div class="lbl">DigAn® AI Cores (Custom ISA)</div></div>
      <div class="kpi"><div class="val">&lt;80 µW</div><div class="lbl">Always-On AI Domain (brief)</div></div>
      <div class="kpi blue"><div class="val">2,560</div><div class="lbl">Max MACs / clock cycle (10 cores)</div></div>
      <div class="kpi"><div class="val">2 MB</div><div class="lbl">Unified L1 + 120 KB L0 Cache</div></div>
      <div class="kpi pink"><div class="val">256-pt</div><div class="lbl">Hardware Always-On FFT Engine</div></div>
    </div>

    <table class="qa"><tbody>
      <tr><td>WHAT</td><td>An ultra-low-power multi-core AI application processor combining <strong>10 programmable MX8 AI cores</strong> (DigAn® SRAM-embedded analog MACs), an <strong>ARM Cortex-M4F</strong> control CPU, an <strong>Always-On AmbiLogic</strong> block (with built-in 256-pt FFT, Square, Shift, and Log), a custom ultra-low-power <strong>SAR Sensor ADC</strong> (8-channel muxed), and <strong>AES-128</strong> hardware security.</td></tr>
      <tr><td>WHY</td><td>Ordinary microcontrollers waste energy fetching neural weights from memory back and forth on every math step (the von Neumann bottleneck). GPX10PRO's <strong>dual power domains</strong> let the heavy master block sleep completely while the Always-On domain runs continuous inference down to <strong>~80–100 µW</strong> — enabling multi-year coin-cell or multi-week rechargeable wearable patches.</td></tr>
      <tr><td>WHERE</td><td>Inside compact body-worn medical devices: adhesive single-lead ECG patches, smart chest straps, Holter replacements, remote cardiac triage nodes, and sports physiology wearables where heat, weight, and battery size dominate design.</td></tr>
      <tr><td>WHEN</td><td>Continuously during 24/7 ambulatory monitoring: SAR ADC captures ECG every <strong>7.8125 ms</strong> (128 Hz), while the AI core wakes briefly every 1–6 s (or runs continuously via M4F once <code>v4_mlp_dsp40</code> is flashed) and powers right back down.</td></tr>
      <tr><td>HOW</td><td>Analog ECG from AD8232 enters <strong>JP14 Pin 2 → U25 8:1 Mux (X6) → SAR ADC CH6</strong> (12-bit, 4× averaged, <code>10 kΩ</code> inline + on-board <code>R704/C143</code>). Cortex-M4F orchestrates I2C IMU (<code>MC3419</code>), lead-off GPIOs (<code>J65 Pins 9/13</code>), status LEDs (<code>DS4/DS3/DS2</code>), adaptive DSP filtering, and UART/BLE packets, while MX8 executes on-chip CNN inference (3/3 self-test windows verified!).</td></tr>
    </tbody></table>

    <!-- ============================= PAGE 4 ============================= -->
    <h2 class="pb">6. Theoretical Foundations &amp; Patent / Novelty Landscape</h2>
    <p>Every block in our system rests on well-established signal-processing theory — combined in a practical, low-power wearable architecture with clear intellectual-property potential:</p>

    <div class="grid2">
      <div class="card blue">
        <div class="ck">Core Theories Applied</div>
        <ul>
          <li><strong>Nyquist-Shannon Sampling (128 Hz):</strong> Captures frequencies up to 64 Hz — covering P/QRS/T (0.5–40 Hz) plus 50 Hz mains cleanly with low memory cost.</li>
          <li><strong>Direct Form II Transposed (DF2T) Biquads:</strong> Canonical 2-pole/2-zero IIR realization minimizing state registers and fixed-point rounding noise (only 5 MACs/sample).</li>
          <li><strong>Butterworth Phase Trade-Off:</strong> Maximally flat passband, but causal 4th-order HPFs bend low-frequency phase strongly — explaining why 2nd-order HPFs preserve QRS shape far better!</li>
          <li><strong>Universal Donoho-Johnstone DWT Shrinkage:</strong> Estimates noise σ from finest wavelet median (<code>MAD/0.6745</code>); <strong>non-negative garrote</strong> reduces large-spike shrinking bias vs soft thresholding.</li>
          <li><strong>Physics-Informed Feature Representation:</strong> Log band-power ratios, spectral entropy, sub-window burstiness, and <code>db4</code> detail ratios remove patient-specific morphology bias for cross-subject generalization.</li>
        </ul>
      </div>
      <div class="card">
        <div class="ck">Potential Patent / Novelty Claims</div>
        <div class="ct">Novel System-Level Combinations*</div>
        <ol style="font-size:7.95pt;">
          <li><strong>Hybrid Compute-in-Memory + Zero-Bypass ECG Architecture:</strong> Using an SRAM-analog AI domain to hold a sensor-node filter cascade in 1-MAC DC-only bypass whenever ECG is clean.</li>
          <li><strong>Mutually Exclusive Hierarchical Filter Gating:</strong> Hardware/firmware arbiter enforcing <code>MA ⊃ BW</code> suppression coupled with post-filter Goertzel/FFT residual Q-factor widening (<code>Q12 ↔ Q4</code>).</li>
          <li><strong>Dual-Resolution Wavelet QRS Shield:</strong> Coupling a zero-lag slope-based QRS protection mask with short-window (<code>N=32</code>) streaming <code>db4</code> garrote shrinkage on a sub-milliwatt Wearable SoC.</li>
          <li><strong>Shadow-Validated Field Migration:</strong> Live dual-inference protocol running a lightweight DSP-MLP alongside a resident accelerator CNN for risk-free OTA model upgrades.</li>
        </ol>
        <p style="font-size:7.1pt;color:#64748B;margin:4px 0 0 0;"><em>*Disclaimer: These identify candidate technical innovations based on our implementation; a formal prior-art &amp; patentability search (USPTO / IPO / WIPO) is required before filing.</em></p>
      </div>
    </div>

    <h3>Key Equations (With Plain-English Meaning)</h3>
    <div class="eq-box"><div class="eq-math"><strong>(1) DF2T Biquad:</strong> &nbsp; y[n] = b<sub>0</sub>x[n] + w<sub>1</sub>[n−1]; &nbsp; w<sub>1</sub>[n] = b<sub>1</sub>x[n] − a<sub>1</sub>y[n] + w<sub>2</sub>[n−1]; &nbsp; w<sub>2</sub>[n] = b<sub>2</sub>x[n] − a<sub>2</sub>y[n]</div><div class="eq-plain">Implements 0.50 Hz BW HPF, 0.67 Hz MA HPF, and 50 Hz notch in just 5 multiplications and 2 memory variables per sample.</div></div>
    <div class="eq-box"><div class="eq-math"><strong>(2) Non-Negative Garrote Shrinkage:</strong> &nbsp; ĝ(d) = d − τ²/d &nbsp;(|d| &gt; τ), &nbsp; 0 otherwise; &nbsp; τ = σ̂ √(2 ln N), &nbsp; σ̂ = median(|d|)/0.6745</div><div class="eq-plain">Erases small muscle-fuzz wavelet ripples cleanly while leaving tall heartbeat spikes intact.</div></div>
    <div class="eq-box"><div class="eq-math"><strong>(3) v4_mlp_dsp40 Forward Pass:</strong> &nbsp; p̂ = σ(W<sub>3</sub> · ReLU(W<sub>2</sub> · ReLU(W<sub>1</sub> · z(f) + b<sub>1</sub>) + b<sub>2</sub>) + b<sub>3</sub>) &nbsp; (40 → 64 → 32 → 4; 4,736 MACs)</div><div class="eq-plain">Turns 40 physics numbers (FFT bands, PLI sharpness, derivatives, 6 burst ratios, 6 <code>db4</code> wavelet ratios) into 4 noise probabilities.</div></div>
    <div class="eq-box"><div class="eq-math"><strong>(4) Clinical &amp; Signal Quality:</strong> &nbsp; SNR = 10 log<sub>10</sub>(‖c‖²/‖y−c‖²); &nbsp; PRD% = 100·‖y−c‖/‖c‖; &nbsp; R-Peak F1 = 2PR/(P+R) (±100 ms)</div><div class="eq-plain">Measures both waveform cleanliness (SNR, Spectral SNR, PRD) and real clinical utility (can a detector still find every heartbeat accurately?).</div></div>

    <h2 class="pb">7. Wearable Competitive Comparison</h2>
    <p>How does our GPX10PRO approach compare honestly against today's commercial wearables, ECG front-end chips, TinyML MCUs, and our own PYNQ-Z2 FPGA prototype? <em>(Reference chip/wearable figures are published manufacturer specs; GPX10PRO power is a duty-cycle estimate until J5/J3 multimeter logging is complete.)</em></p>
    <table><thead><tr><th>Platform / Product</th><th>Category</th><th>Power (Covers)</th><th>On-Chip AI?</th><th>Adaptive Noise Filtering?</th><th>Cloud Needed?</th></tr></thead><tbody>
      <tr><td><strong>MAX30003</strong> (Analog Dev.)</td><td>ECG AFE Chip</td><td>0.085 mW (AFE only)</td><td>No (R-R only)</td><td>No (fixed analog/IIR)</td><td>Host MCU</td></tr>
      <tr><td><strong>AD8232 / AD8233</strong></td><td>ECG AFE Chip</td><td>0.56 / 0.15 mW (AFE only)</td><td>No</td><td>No (fixed ~0.5–40 Hz)</td><td>Host MCU</td></tr>
      <tr><td><strong>ADS1292R / ADS1298</strong></td><td>ECG AFE Chip</td><td>0.67 / 6.0 mW (AFE only)</td><td>No</td><td>No (external DSP)</td><td>Host MCU</td></tr>
      <tr><td><strong>Polar H10</strong></td><td>Chest Strap</td><td>≈1.2 mW avg (derived)</td><td>No (HR/R-R)</td><td>Basic static filtering</td><td>Phone app</td></tr>
      <tr><td><strong>Apple Watch ECG</strong></td><td>Smartwatch</td><td>Not published (watch)</td><td>Yes (AFib rhythm)</td><td>Fixed/proprietary</td><td>On-watch/iOS</td></tr>
      <tr><td><strong>KardiaMobile 6L / Zio XT</strong></td><td>Clinical Patch</td><td>Not published</td><td>Phone / Cloud DL</td><td>Offline/proprietary</td><td><strong>Yes</strong></td></tr>
      <tr><td><strong>TinyML MCU</strong> (STM32L4)</td><td>Wearable MCU</td><td>5–15 mW (CMSIS-NN)</td><td>Yes (INT8 CNN)</td><td>Possible (higher mW)</td><td>No</td></tr>
      <tr><td><strong>PYNQ-Z2 FPGA</strong> (Ours)</td><td>Bench Prototype</td><td>1,666 mW (Zynq SoC est.)</td><td>Yes (ARM A9)</td><td>Yes (PL Q2.14 gates)</td><td>No</td></tr>
      <tr><td><strong>GPX10PRO + v4 (Ours)</strong></td><td><strong>Wearable AI SoC</strong></td><td><strong>~0.60 mW chip est. (+0.56 AFE)</strong></td><td><strong>Yes (MX8 / M4F)</strong></td><td><strong>Yes + Zero-Bypass + Q4 Loop</strong></td><td><strong>No (100% Edge)</strong></td></tr>
    </tbody></table>

    <h2>8. Implemented Prototype (PYNQ-Z2 FPGA + Electrodes) &amp; Dataset Lab</h2>
    <p>To prove real-time execution rigorously before wearable deployment, we implemented a full live bench prototype on the <strong>Digilent PYNQ-Z2 (Zynq-7020, <code>xc7z020clg400-1</code>)</strong> connected to 3-lead disposable electrodes via AD8232. The custom programmable logic (PL) samples <code>A0</code> at <strong>128 Hz</strong> (256× oversampled XADC), removes DC offset in hardware, runs gated Q2.14 DF2T biquads, and exchanges control masks and FIFO samples with the ARM Cortex-A9 over AXI-Lite — streaming live telemetry to our Streamlit Studio on port <code>5050</code>.</p>

    <div class="grid2">
      <div class="card pink">
        <div class="ck">PYNQ-Z2 Routed Hardware Footprint</div>
        <table style="margin:3px 0 0 0;"><thead><tr><th>Resource</th><th>Used</th><th>Available</th><th>Util %</th></tr></thead><tbody>
          <tr><td>Slice LUTs</td><td>1,422</td><td>53,200</td><td>2.67%</td></tr>
          <tr><td>Slice Registers (FFs)</td><td>993</td><td>106,400</td><td>0.93%</td></tr>
          <tr><td>DSP48E1 Slices</td><td>24</td><td>220</td><td>10.91%</td></tr>
          <tr><td>Total Power (Vivado*)</td><td colspan="3"><strong>1.666 W</strong> (1.518 W PS7 · 0.139 W static · ~9 mW PL)</td></tr>
        </tbody></table>
        <p style="font-size:7.1pt;color:#64748B;margin:3px 0 0 0;"><em>*Vivado 2018.2 routed report, Low confidence (no SAIF activity file).</em></p>
      </div>
      <div class="card blue">
        <div class="ck">Active Validation Dataset &amp; Split</div>
        <p style="font-size:8pt;margin:0 0 4px 0;"><strong>Sources:</strong> PhysioNet <strong>MIT-BIH NSRDB</strong> (18 human ECG records) + <strong>NSTDB</strong> real recorded noise (<code>bw</code>, <code>em</code>, <code>ma</code>) + 50 Hz sinusoidal PLI, all resampled cleanly to <strong>128 Hz</strong>.</p>
        <ul style="font-size:7.9pt;margin-bottom:0;">
          <li><strong>Train:</strong> 12 patients (5,460 windows)</li>
          <li><strong>Validation:</strong> 3 patients (1,470 windows — thresholds &amp; fusion tuned strictly here!)</li>
          <li><strong>Test (Unseen):</strong> 3 patients — <code>19093</code>, <code>19140</code>, <code>19830</code> (1,680 windows, touched <em>once</em>!)</li>
        </ul>
      </div>
    </div>

    <h2 class="pb">9. Measured Prototype Proof — AI, Denoising &amp; Real Telemetry</h2>
    <h3>9.1 AI Noise Classifiers on Strictly Unseen Patients (n = 1,680 Windows)</h3>
    {df_to_html(ai_df)}
    <div class="grid2">
      <div><figure><img src="{f_uri('benchmarks/figures/fig1_ai_model_comparison.png')}"><figcaption>Figure 1: Patient-disjoint accuracy (left) vs compute cost in log MACs (right). v4_mlp_dsp40 cuts MACs 271.2× vs v1 CNN!</figcaption></figure></div>
      <div><figure><img src="{f_uri('benchmarks/figures/fig4_per_class_ai_heatmap.png')}"><figcaption>Figure 2: Per-class ROC-AUC &amp; F1 heatmap. Physics+wavelet features jump BW AUC 0.625 → 0.741 and PLI to 1.000!</figcaption></figure></div>
    </div>

    <h3>9.2 Multi-Patient Denoising, Latency &amp; Clinical R-Peak Results (48 Runs)</h3>
    <p>Evaluated across 3 unseen patients × 8 noise scenarios (<code>BW</code>, <code>EMG</code>, <code>PLI</code>, <code>MA</code>, <code>BW+PLI</code>, <code>BW+EMG</code>, <code>BW+MA</code>, <code>ALL_4</code>) × 2 SNRs (6 &amp; 12 dB). Noisy baseline: <strong>R-Peak F1 = 0.937</strong>, <strong>HR Error = 1.22 BPM</strong>.</p>
    {df_to_html(den_disp)}
    <figure><img src="{f_uri('benchmarks/figures/fig2_denoising_and_rpeak_benchmark.png')}" style="max-height:170px;"><figcaption>Figure 3: Spectral SNR gain (phase-invariant), mean MACs/sample, and clinical R-peak F1 across all four active cascades.</figcaption></figure>

    <!-- ============================= PAGE 6 ============================= -->
    <h2 class="pb">9.3 Real GPX10PRO Telemetry, Power Log &amp; Realistic Noise Stress-Test</h2>
    <figure><img src="{f_uri('benchmarks/figures/fig5_real_gpx10_hardware_recording.png')}" style="max-height:225px;"><figcaption>Figure 4: Real human ECG decoded straight from GPX10PRO hardware recording (<code>demo_2026-12-20_leads_on_C.bin</code>). Top: raw SAR ADC input. Bottom: on-board AI-gated filtered ECG.</figcaption></figure>
    <div class="grid2">
      <div><figure><img src="{f_uri('benchmarks/figures/fig6_power_comparison_log.png')}"><figcaption>Figure 5: Log-scale power positioning across silicon classes. GPX10PRO sits ~1,400× below the PYNQ-Z2 SoC.</figcaption></figure></div>
      <div><figure><img src="{f_uri('benchmarks/figures/fig3_realistic_noise_gallery.png')}"><figcaption>Figure 6: Realistic noise simulator (thorough 50 Hz PLI + random practical BW, bursty EMG, intermittent MA).</figcaption></figure></div>
    </div>

    <h2 class="pb">10. Prototype Showcase — Verified Hardware &amp; Video Captures</h2>
    <p>Every image below is a real photograph, verified circuit diagram, or high-resolution frame extracted directly from our laboratory demonstration videos (properly cropped and oriented):</p>

    <div class="grid2">
      <div class="photo-card">
        <div class="photo-head"><span>GPX10PRO Final Circuit Diagram</span><span>Single 10 kΩ Series</span></div>
        <img class="contain" src="{f_uri('benchmarks/figures/cropped/gpx10_circuit_clean.png')}" style="max-height:190px;">
        <div class="photo-cap">Verified schematic: external <strong>10 kΩ</strong> + on-board <code>R704 (10 kΩ)</code> &amp; <code>C143 (10 µF)</code> form the 0.5× AC stage into <code>JP14 Pin 2</code>.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>Cranium CRTPRO Pin Locator</span><span>JP14 · J65 · J5/J3</span></div>
        <img class="contain" src="{f_uri('benchmarks/figures/cropped/gpx10_pin_locator_clean.png')}" style="max-height:190px;">
        <div class="photo-cap">Exact verified locations for ADC header (JP14), LO+/LO− (J65), J-Link JTAG, DS2–DS4 LEDs, and J5/J3 power jumpers.</div>
      </div>
    </div>

    <div class="grid3">
      <div class="photo-card">
        <div class="photo-head"><span>GPX10PRO Video Frame (t=10s)</span><span>CRTPRO</span></div>
        <img src="{f_uri('benchmarks/figures/cropped/gpx10_video_board_10s.jpg')}" style="height:140px;">
        <div class="photo-cap">Live Ambient GPX10PRO board with J-Link JTAG ribbon, AD8232, and inline 10 kΩ resistor.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>GPX10PRO Video Frame (t=6s)</span><span>AD8232</span></div>
        <img src="{f_uri('benchmarks/figures/cropped/gpx10_video_ad8232_6s.jpg')}" style="height:140px;">
        <div class="photo-cap">Close-up of AD8232 front-end wired to 3-lead cable &amp; solderless perfboard jumper bridge.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>GPX10PRO Video Frame (t=2s)</span><span>Live Wear</span></div>
        <img src="{f_uri('benchmarks/figures/cropped/gpx10_video_electrodes_2s.jpg')}" style="height:140px;">
        <div class="photo-cap">Real human subject connected with RA/LA/RL ECG leads during live GPX10PRO capture.</div>
      </div>
    </div>

    <h2 class="pb">10. Prototype Showcase (Continued) — Unified Studio Live Dashboard</h2>
    <p>Real screenshots captured directly from our running <strong>Intelligent ECG Studio</strong> (Streamlit 1.67, zero warnings) across all three operational modes — Dataset Lab, GPX10PRO live console, and PYNQ-Z2 FPGA controller:</p>

    <div class="photo-card" style="margin:6px 0 8px 0;">
      <div class="photo-head"><span>1. Dataset Lab — Multi-Patient Benchmark &amp; 4-Cascade Comparison</span><span>v4_mlp_dsp40 (271× lighter)</span></div>
      <img class="contain" src="{f_uri('benchmarks/figures/dashboard/dash_dataset_lab.png')}" style="max-height:310px;">
      <div class="photo-cap"><strong>Live AI-gated evaluation:</strong> Shows real 3-way dataset selector (Prebuilt / 18 MIT-BIH patients / Upload), AI classifier switch, causal vs zero-phase toggle, mean probability bars, 4-cascade quality table (<code>MACs/smp</code>, SNR, Spec SNR, Corr, PRD, RMSE), and aligned noisy vs clean waveforms.</div>
    </div>

    <div class="grid2">
      <div class="photo-card">
        <div class="photo-head"><span>2. GPX10PRO Live Console</span><span>v1 MX8 + v4 Shadow</span></div>
        <img class="contain" src="{f_uri('benchmarks/figures/dashboard/dash_gpx10_view.png')}" style="max-height:245px;">
        <div class="photo-cap">USB-UART live/replay controls, threshold tuning, <strong>amber <code>N,1</code> test-noise safety banner</strong>, and side-by-side <code>v4_mlp_dsp40</code> shadow check above the zero-flicker live oscilloscope.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>3. PYNQ-Z2 FPGA Console</span><span>Live HTTP / Sim</span></div>
        <img class="contain" src="{f_uri('benchmarks/figures/dashboard/dash_fpga_view.png')}" style="max-height:245px;">
        <div class="photo-cap">Board/simulator selector, live <strong><code>v1 (tested)</code> vs <code>v4_mlp_dsp40</code></strong> AI model switch, Ethernet URL (<code>:5050</code>), and measured 5 V rail power override.</div>
      </div>
    </div>

    <h2 class="pb">10. Prototype Showcase (Continued) — PYNQ-Z2 Live Electrodes &amp; Dashboard</h2>
    <div class="grid2">
      <div class="photo-card">
        <div class="photo-head"><span>1. Live Electrode Placement (PYNQ-Z2)</span><span>Battery-Isolated</span></div>
        <img src="{f_uri('benchmarks/figures/cropped/fpga_electrode_test_cropped.jpg')}" style="max-height:175px;">
        <div class="photo-cap">3-lead disposable gel pads (RA, LA, RL) worn on-body with portable USB power bank isolation feeding AD8232 → PYNQ-Z2 XADC.</div>
      </div>
      <div class="photo-card">
        <div class="photo-head"><span>2. PYNQ-Z2 + AD8232 Wiring Close-Up</span><span>xc7z020</span></div>
        <img src="{f_uri('benchmarks/figures/cropped/fpga_board_wiring_cropped.jpg')}" style="max-height:175px;">
        <div class="photo-cap">Upright board showing glowing status LEDs, Ethernet link to laptop (<code>192.168.2.99:5050</code>), breadboard divider, and AD8232.</div>
      </div>
    </div>

    <div class="photo-card" style="margin:6px 0 8px 0;">
      <div class="photo-head"><span>3. Real-Time Live Human ECG Capture — PYNQ-Z2 Dashboard (Cropped)</span><span>38.31 dB PLI Drop · +24.11 dB SNR</span></div>
      <img class="contain" src="{f_uri('benchmarks/figures/cropped/fpga_live_dashboard_cropped.jpg')}" style="max-height:200px;">
      <div class="photo-cap"><strong>Real human electrodes in action:</strong> Top red trace is heavily buried in 50 Hz mains interference; bottom blue trace shows crisp, clean P-QRS-T heartbeats (<strong>56.1 BPM</strong>, <strong>38.31 dB</strong> 50 Hz PLI drop, <strong>30.98 dB</strong> HF drop, <strong>+24.11 dB</strong> estimated SNR gain, <strong>22.97 ms</strong> processing, <strong>1.676 W</strong> Vivado estimate).</div>
    </div>

    <div class="card amber" style="margin-bottom:9px;">
      <div class="ck">Practical Next Milestones for Wearable Productization &amp; Publication</div>
      <ol style="margin-bottom:0;font-size:8.05pt;">
        <li><strong>Port <code>v4_mlp_dsp40</code> onto GPX10PRO C Firmware:</strong> Once the main MX8 firmware source tree is integrated, compile <code>gpx10_v4_mlp_weights.h</code> so the board achieves 100% unbroken 128 Hz sampling with <strong>271× fewer AI MACs</strong> (no MX8 sleep pauses).</li>
        <li><strong>Direct Bench Current Logging:</strong> Record multimeter currents across GPX10PRO jumpers <strong>J5</strong> (core) and <strong>J3</strong> (IO/analog), plus inline 5 V USB power on PYNQ-Z2, across Bypass vs Active modes.</li>
        <li><strong>Clean Raw Subject Recordings:</strong> Confirm the dashboard's synthetic test-noise command (<code>N,1</code>) is switched OFF (<code>N,0</code>, no amber banner) for every human-subject dataset archived for publication.</li>
        <li><strong>Transparent Analog Front-End Reporting:</strong> Note clearly that the AD8232 hardware applies ~0.5–40 Hz band-pass conditioning prior to digitization.</li>
      </ol>
    </div>

    <div class="concl">
      <div class="k">11. Conclusion — Ready for the Next Generation of Wearable ECG</div>
      <p>Intelligent cardiac wearables do not need massive cloud models or power-hungry processors to deliver clinical-grade waveforms. By letting an ultra-lightweight, physics-informed AI model (<strong><code>v4_mlp_dsp40</code>: 4,736 MACs, 271.2× lighter than v1, 0.725–0.741 unseen Macro-F1</strong>) gate a mutually exclusive 2nd-order IIR and QRS-protected <strong><code>db4</code> wavelet cascade</strong> (<strong>23.05 MACs/sample, 125 ms delay, 0.946 R-Peak F1</strong>), our architecture preserves clean beats untouched and eliminates noise only when it appears.</p>
      <p style="margin-bottom:0;">Proven on real human electrodes with both the <strong>Digilent PYNQ-Z2 FPGA</strong> (live 38.31 dB PLI drop) and the <strong>Ambient Scientific GPX10PRO</strong> wearable AI SoC (live on-chip MX8 inference + real UART telemetry), this work forms a complete, reproducible foundation for college review, open-source engineering, and peer-reviewed publication.</p>
    </div>
    """

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Intelligent Low-Power ECG Denoising — Complete Master Report (GPX10-Focused)</title>
<style>{CSS}</style></head><body>{body}</body></html>"""

    out_pdf = ROOT / "Intelligent_ECG_Denoising_Complete_Report_GPX10_Focused.pdf"
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "master.html"
        ud = Path(td) / "profile"
        ud.mkdir()
        hp.write_text(html, encoding="utf-8")
        cmd = [
            str(CHROME), "--headless=new", "--disable-gpu", "--no-first-run",
            "--disable-extensions", "--no-pdf-header-footer",
            f"--user-data-dir={ud}", f"--print-to-pdf={out_pdf}",
            hp.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    print(f"MASTER PDF OK: {out_pdf.name} ({out_pdf.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build()
