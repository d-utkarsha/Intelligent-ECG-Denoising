"""Live comparison window: our GPX10 board's live metrics (pulled from the live-data server, 1 x per second)
next to a device picked from a dropdown. Runs entirely in the browser, so choosing a device never reloads the page.

Reference figures are datasheet / manufacturer-published values (or derived from them, marked "derived"); they are
not measured here. Each figure says what it covers: an AFE chip's power is the chip alone, ours is CPU + AI core
(+ AD8232 where stated), so the "covers" line must be read with the number.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

DEVICES: List[Dict[str, Any]] = [
    # ---- this project ----------------------------------------------------------------------------------------
    {"id": "fpga", "group": "This project", "name": "PYNQ-Z2 FPGA build (Zynq-7020)",
     "power_mw": 1666.0, "power_text": "1666 mW", "power_covers": "whole Zynq chip, Vivado power report",
     "latency_ms": None, "latency_text": "PL filters: µs per sample; AI + loop 23 ms",
     "ai": "Yes: CNN on the ARM Cortex-A9, filters in the FPGA fabric", "ai_ms": 22.97, "ai_text": "23 ms (AI + loop)",
     "adaptive": "Yes: filter stages switched by the AI", "fs": "128 Hz (dataset replay)", "leads": "1",
     "mode": "continuous (bench, mains powered)", "source": "FPGA_LIVE/bitstream/power_report.rpt; project report §9"},
    # ---- ECG front-end chips -----------------------------------------------------------------------------------
    {"id": "ad8232", "group": "ECG front-end chips", "name": "Analog Devices AD8232 (the AFE on this board)",
     "power_mw": 0.56, "power_text": "0.56 mW", "power_covers": "front end only: 170 µA typ × 3.3 V",
     "latency_ms": None, "latency_text": "analog (a few ms of filter delay)",
     "ai": "No", "ai_ms": None, "ai_text": "—",
     "adaptive": "No: fixed analog band-pass", "fs": "analog output (needs an ADC)", "leads": "1 (3 electrodes)",
     "mode": "continuous", "source": "AD8232 datasheet (typical supply current)"},
    {"id": "ad8233", "group": "ECG front-end chips", "name": "Analog Devices AD8233 (wearable-size AD8232)",
     "power_mw": 0.15, "power_text": "0.15 mW", "power_covers": "front end only: 50 µA typ × 3 V",
     "latency_ms": None, "latency_text": "analog (a few ms of filter delay)",
     "ai": "No", "ai_ms": None, "ai_text": "—",
     "adaptive": "No: fixed analog band-pass", "fs": "analog output (needs an ADC)", "leads": "1",
     "mode": "continuous", "source": "AD8233 datasheet (typical supply current)"},
    {"id": "max30003", "group": "ECG front-end chips", "name": "Analog Devices / Maxim MAX30003",
     "power_mw": 0.085, "power_text": "0.085 mW", "power_covers": "front end only (85 µW headline figure)",
     "latency_ms": None, "latency_text": "not published",
     "ai": "No (built-in R-to-R heartbeat detector)", "ai_ms": None, "ai_text": "—",
     "adaptive": "No: fixed, selectable digital filters", "fs": "128 / 256 / 512 Hz", "leads": "1",
     "mode": "continuous", "source": "MAX30003 datasheet"},
    {"id": "ads1292r", "group": "ECG front-end chips", "name": "Texas Instruments ADS1292R",
     "power_mw": 0.67, "power_text": "0.67 mW", "power_covers": "front end only: 335 µW per channel × 2",
     "latency_ms": None, "latency_text": "not published",
     "ai": "No", "ai_ms": None, "ai_text": "—",
     "adaptive": "No (filtering done on the host MCU)", "fs": "125 Hz – 8 kHz, 24-bit", "leads": "2 + respiration",
     "mode": "continuous", "source": "TI ADS1292R datasheet"},
    {"id": "ads1298", "group": "ECG front-end chips", "name": "Texas Instruments ADS1298 (12-lead)",
     "power_mw": 6.0, "power_text": "6 mW", "power_covers": "front end only: 0.75 mW per channel × 8",
     "latency_ms": None, "latency_text": "not published",
     "ai": "No", "ai_ms": None, "ai_text": "—",
     "adaptive": "No (filtering done on the host MCU)", "fs": "250 Hz – 32 kHz, 24-bit", "leads": "8 channels (12-lead)",
     "mode": "continuous", "source": "TI ADS1298 datasheet"},
    # ---- wearables ---------------------------------------------------------------------------------------------
    {"id": "polar_h10", "group": "Wearables", "name": "Polar H10 chest strap",
     "power_mw": 1.2, "power_text": "≈1.2 mW average (derived)",
     "power_covers": "whole device; derived from ~400 h battery life on a CR2025 coin cell (~160 mAh × 3 V)",
     "latency_ms": None, "latency_text": "streams ECG over Bluetooth LE in packets; not published",
     "ai": "No (heart rate and R-R intervals on the device)", "ai_ms": None, "ai_text": "—",
     "adaptive": "Not published", "fs": "130 Hz (Polar BLE SDK ECG stream)", "leads": "1",
     "mode": "continuous", "source": "Polar H10 product specifications; Polar BLE SDK"},
    {"id": "apple_watch", "group": "Wearables", "name": "Apple Watch — ECG app",
     "power_mw": None, "power_text": "not published", "power_covers": "—",
     "latency_ms": 30000.0, "latency_text": "result after the 30 s recording",
     "ai": "Yes: rhythm classification (sinus rhythm / AFib / inconclusive)", "ai_ms": None,
     "ai_text": "after each 30 s recording", "adaptive": "Not published",
     "fs": "512 Hz", "leads": "1 (Lead I, finger on the crown)", "mode": "on demand, 30 s",
     "source": "Apple ECG app Instructions for Use"},
    {"id": "kardia6l", "group": "Wearables", "name": "AliveCor KardiaMobile 6L",
     "power_mw": None, "power_text": "not published", "power_covers": "—",
     "latency_ms": 30000.0, "latency_text": "determination after the 30 s recording (phone app)",
     "ai": "Yes, in the phone app (Kardia AI determinations)", "ai_ms": None, "ai_text": "after each 30 s recording",
     "adaptive": "Not published", "fs": "300 Hz", "leads": "6 (from 3 electrodes)", "mode": "on demand, 30 s",
     "source": "AliveCor KardiaMobile 6L Instructions for Use"},
    {"id": "zio", "group": "Wearables", "name": "iRhythm Zio XT patch",
     "power_mw": None, "power_text": "not published", "power_covers": "—",
     "latency_ms": None, "latency_text": "days: analysed in the cloud after the patch is returned",
     "ai": "Yes, offline in the cloud (deep-learning rhythm analysis) + technician review", "ai_ms": None,
     "ai_text": "offline", "adaptive": "Not published", "fs": "not listed here", "leads": "1",
     "mode": "continuous recording, up to 14 days", "source": "iRhythm Zio XT product information"},
    # ---- edge-AI MCUs --------------------------------------------------------------------------------------------
    {"id": "tinyml", "group": "Edge-AI microcontrollers", "name": "TinyML on a wearable MCU (STM32L4 / nRF52840)",
     "power_mw": 10.0, "power_text": "5–15 mW", "power_covers": "MCU while running the model (range from published TinyML ECG reports)",
     "latency_ms": None, "latency_text": "not published",
     "ai": "Yes: INT8 CNN (CMSIS-NN)", "ai_ms": 29.5, "ai_text": "6–53 ms per inference",
     "adaptive": "Possible in software", "fs": "depends on the AFE", "leads": "depends on the AFE",
     "mode": "continuous", "source": "project benchmark table (GPX10_LIVE/benchmarks)"},
]

COMPARE_HTML = r"""
<style>
*{box-sizing:border-box} body{margin:0;font-family:Inter,"Segoe UI",sans-serif;color:#111827;background:transparent}
.wrap{background:#fff;border:1px solid #E5E7EB;border-radius:10px;padding:12px 14px}
.top{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
.top h3{margin:0;font-size:15px} select{font:inherit;font-size:13.5px;padding:6px 10px;border:1px solid #D1D5DB;border-radius:8px;min-width:330px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#9CA3AF;margin-right:5px}
.lv{font-size:12px;color:#6B7280}
table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;background:#F3F4F6;padding:7px 9px;border-bottom:2px solid #E5E7EB;font-weight:600}
td{padding:7px 9px;border-bottom:1px solid #EEF0F3;vertical-align:top}
td.m{color:#4B5563;width:19%} td.o{background:#ECFDF5;font-weight:600;width:30%} td.r{width:30%}
.cov{display:block;font-weight:400;color:#6B7280;font-size:11.5px;margin-top:2px}
.v{font-size:12px;font-weight:600;white-space:nowrap} .good{color:#047857} .bad{color:#B91C1C} .na{color:#9CA3AF;font-weight:400}
.bars{margin-top:12px} .bt{font-size:12.5px;font-weight:600;margin:4px 0 6px}
.br{display:grid;grid-template-columns:270px 1fr 120px;gap:8px;align-items:center;font-size:12px;margin:3px 0}
.bg{background:#F3F4F6;border-radius:4px;height:14px;position:relative} .fl{height:14px;border-radius:4px;background:#9CA3AF}
.br.me .fl{background:#059669} .br.sel .fl{background:#2563EB} .br.me, .br.sel{font-weight:600}
.note{font-size:11.5px;color:#6B7280;margin-top:8px}
</style>
<div class="wrap">
 <div class="top"><h3>Live comparison</h3>
  <span>GPX10 Pro (this board, live) vs</span><select id="dev"></select>
  <span class="lv"><span class="dot" id="dot"></span><span id="age">waiting for live data…</span></span></div>
 <table><thead><tr><th>Metric</th><th>GPX10 Pro — live</th><th id="selh">Selected</th><th>Difference</th></tr></thead><tbody id="tb"></tbody></table>
 <div class="bars"><div class="bt">Power, all devices with a published figure (log scale) — green: ours live, blue: selected</div><div id="pb"></div></div>
 <div class="note">Our numbers update twice a second from the board. Reference figures are datasheet or manufacturer-published
 values (or derived from them, marked "derived"), not measured here. Read each power figure with the line below it: a
 front-end chip's figure is that chip alone, ours is the GPX10 chip (CPU + MX8 AI core), with the AD8232 shown separately.</div>
</div>
<script>
const DEV = __DEVICES__;
const URL_ = "http://127.0.0.1:__PORT__/__NAME__";
let O = null, tO = 0;
const sel = document.getElementById("dev");
const groups = {}; DEV.forEach(d => { (groups[d.group] = groups[d.group] || []).push(d); });
Object.entries(groups).forEach(([g, ds]) => { const og = document.createElement("optgroup"); og.label = g;
  ds.forEach(d => { const o = document.createElement("option"); o.value = d.id; o.textContent = d.name; og.appendChild(o); }); sel.appendChild(og); });
sel.value = localStorage.getItem("ecg_cmp_dev") || "max30003";
sel.onchange = () => { localStorage.setItem("ecg_cmp_dev", sel.value); render(); };
async function pull(){ try { const j = await (await fetch(URL_, {cache: "no-store"})).json(); if (j.ours) { O = j.ours; tO = performance.now(); render(); } } catch(e) {} }
setInterval(pull, 500); pull();
const f = (v, d, u) => (v === null || v === undefined) ? "—" : (v.toFixed(d) + (u || ""));
function ratio(ours, ref, lowerBetter, what){
  if (ours == null || ref == null || ours <= 0 || ref <= 0) return '<span class="v na">not comparable</span>';
  const r = ours / ref, better = lowerBetter ? r < 1 : r > 1, k = r >= 1 ? r : 1 / r;
  if (k < 1.1) return '<span class="v">about the same</span>';
  const word = lowerBetter ? (r < 1 ? "lower" : "higher") : (r > 1 ? "higher" : "lower");
  return `<span class="v ${better ? "good" : "bad"}">ours ${k.toFixed(k < 10 ? 1 : 0)}× ${word}${what ? " " + what : ""}</span>`;
}
function render(){
  const d = DEV.find(x => x.id === sel.value) || DEV[0];
  document.getElementById("selh").textContent = d.name;
  const o = O || {};
  const ourPow = o.power_mw == null ? "waiting…" : f(o.power_mw, 2, " mW") + `<span class="cov">${o.power_measured ? "measured (J5 + J3)" :
     "live estimate, GPX10 chip (CPU " + f(o.clk_mhz, 0, " MHz") + " + MX8 AI)"}${o.board_mw ? "; with AD8232: " + f(o.board_mw, 2, " mW") : ""}</span>`;
  const rows = [
    ["Power", ourPow, `${d.power_text}<span class="cov">${d.power_covers}</span>`, ratio(o.power_mw, d.power_mw, true)],
    ["Sensor → screen latency", o.latency_ms == null ? "waiting…" : f(o.latency_ms, 0, " ms") + `<span class="cov">on-board ${f(o.onboard_ms, 1, " ms")}, rest is filter delay + UART</span>`,
      d.latency_text, ratio(o.latency_ms, d.latency_ms, true)],
    ["AI on the device", "Yes: v1 CNN on the MX8 AI core (noise type: BW / EMG / PLI / MOTION)", d.ai, '<span class="v na">—</span>'],
    ["AI inference time", o.ai_ms == null ? "waiting…" : f(o.ai_ms, 0, " ms") + `<span class="cov">new decision every ${f(o.ai_period_s, 1, " s")}</span>`,
      d.ai_text, ratio(o.ai_ms, d.ai_ms, true)],
    ["Adaptive filtering", "Yes: only the filters for the detected noise are on; db6 wavelet for EMG", d.adaptive, '<span class="v na">—</span>'],
    ["ECG sampling", "128 Hz" + (o.kept_pct ? `<span class="cov">${f(o.kept_pct, 0, " %")} of samples kept (pauses during AI runs)</span>` : ""), d.fs, '<span class="v na">—</span>'],
    ["Leads", "1 (3 electrodes, AD8232)", d.leads, '<span class="v na">—</span>'],
    ["Monitoring", "continuous, live" + (o.bpm ? `<span class="cov">heart rate now ${f(o.bpm, 0, " bpm")}</span>` : ""), d.mode, '<span class="v na">—</span>'],
    ["Source", "measured live on this board (PERF / MX8 / THR telemetry)", d.source, ""],
  ];
  document.getElementById("tb").innerHTML = rows.map(r => `<tr><td class="m">${r[0]}</td><td class="o">${r[1]}</td><td class="r">${r[2]}</td><td>${r[3]}</td></tr>`).join("");
  // power bars, log scale
  const items = DEV.filter(x => x.power_mw).map(x => ({n: x.name, v: x.power_mw, t: x.power_text, c: x.id === d.id ? "sel" : ""}));
  if (o.power_mw) items.push({n: "GPX10 Pro — this board (live)", v: o.power_mw, t: f(o.power_mw, 2, " mW"), c: "me"});
  items.sort((a, b) => a.v - b.v);
  const lo = Math.log10(0.05), hi = Math.log10(3000);
  document.getElementById("pb").innerHTML = items.map(it => `<div class="br ${it.c}"><div>${it.n}</div><div class="bg"><div class="fl" style="width:${
     Math.max(2, 100 * (Math.log10(it.v) - lo) / (hi - lo)).toFixed(1)}%"></div></div><div>${it.t}</div></div>`).join("");
  const age = O ? (performance.now() - tO) / 1000 : null;
  document.getElementById("dot").style.background = (O && age < 3) ? "#10B981" : "#9CA3AF";
  document.getElementById("age").textContent = O ? "live from the board" : "waiting for live data… (connect the board)";
}
render();
setInterval(() => { if (O && (performance.now() - tO) / 1000 > 3) { document.getElementById("dot").style.background = "#9CA3AF";
  document.getElementById("age").textContent = "no new data — board stopped?"; } }, 1000);
</script>
"""


def compare_html(port: int, name: str) -> str:
    return (COMPARE_HTML.replace("__DEVICES__", json.dumps(DEVICES)).replace("__PORT__", str(port))
            .replace("__NAME__", name))
