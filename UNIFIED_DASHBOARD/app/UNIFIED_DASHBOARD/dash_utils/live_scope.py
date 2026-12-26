"""Flicker-free live display: a tiny local HTTP server (127.0.0.1, free port) serves the latest board data as
JSON, and a fixed HTML/canvas component polls it 4x per second and scrolls the ECG smoothly. Streamlit never
re-renders the scopes, so nothing flashes or resets. The page registers a provider() that builds the payload.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

import streamlit as st


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        # providers live on the server object and are re-registered on every page run, so a code reload
        # (Streamlit re-imports changed modules) never leaves the server calling an old function
        fn = getattr(self.server, "providers", {}).get(u.path.strip("/"))
        try:
            body = json.dumps(fn(q) if fn else {"error": "no provider"}, separators=(",", ":")).encode()
            code = 200
        except Exception as exc:  # noqa: BLE001
            body, code = json.dumps({"error": str(exc)}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a: Any) -> None:  # silence
        pass


@st.cache_resource
def live_server_v2() -> Dict[str, Any]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    srv.providers = {}  # type: ignore[attr-defined]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return {"port": srv.server_address[1], "srv": srv}


def register(name: str, fn: Callable[[Dict[str, str]], Dict[str, Any]]) -> int:
    s = live_server_v2()
    s["srv"].providers[name] = fn
    return int(s["port"])


SCOPE_HTML = r"""
<style>
*{box-sizing:border-box} body{margin:0;font-family:Inter,"Segoe UI",sans-serif;color:#111827;background:transparent}
.cards{display:grid;grid-template-columns:1fr 1.25fr 1.25fr;gap:10px;margin-bottom:10px}
.card{background:#fff;border:1px solid #E5E7EB;border-radius:10px;padding:10px 14px;min-height:104px;position:relative}
.lab{font-size:13px;color:#4B5563} .val{font-size:30px;font-weight:650;margin-top:2px;letter-spacing:-.5px}
.sub{font-size:12px;color:#6B7280;margin-top:2px} .card canvas{position:absolute;right:12px;top:14px}
.scope{background:#fff;border:1px solid #E5E7EB;border-radius:10px;padding:8px 10px 4px;margin-bottom:8px}
.st{font-size:13px;font-weight:600} .st span{font-weight:400;color:#6B7280;font-size:12px;margin-left:6px}
.foot{font-size:11.5px;color:#6B7280;margin:2px 2px 0}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:#9CA3AF}
</style>
<div class="cards">
 <div class="card"><div class="lab">Heart rate</div><div class="val" id="bpm">—</div><div class="sub" id="bpm_s">R peaks in the filtered ECG</div></div>
 <div class="card"><div class="lab">Power (live estimate)</div><div class="val" id="pw">—</div><div class="sub" id="pw_s">&nbsp;</div><canvas id="pw_c" width="120" height="34"></canvas></div>
 <div class="card"><div class="lab">Latency, sensor → screen (live)</div><div class="val" id="lat">—</div><div class="sub" id="lat_s">&nbsp;</div><canvas id="lat_c" width="120" height="34"></canvas></div>
</div>
<div class="scope"><div class="st">① Raw ECG <span id="raw_n">AD8232 output → board ADC, no digital filtering</span></div><canvas id="c_raw" height="210"></canvas></div>
<div class="scope"><div class="st">③ Filtered ECG <span id="filt_n">board's AI-selected cascade</span></div><canvas id="c_filt" height="210"></canvas></div>
<div class="foot"><span class="dot" id="live_dot"></span><span id="status">connecting…</span></div>
<script>
const URL_ = "http://127.0.0.1:__PORT__/__NAME__?w=__WIN__";
const WIN = __WIN__, FS = 128;
let D = null, fetchT = 0, dispSeq = null, lastFrame = performance.now(), rate = FS;
const hist_ = [];   // (wall time, newest sample index): measured arrival rate, so the scroll never outruns the data
const lim = {raw: null, filt: null};
async function pull(){
  try { const r = await fetch(URL_, {cache: "no-store"}); const j = await r.json();
        if (!j.error) { D = j; fetchT = performance.now();
          if (j.raw_seq && j.raw_seq.length){ hist_.push([fetchT, j.raw_seq[j.raw_seq.length-1]]); while (hist_.length > 40) hist_.shift();
            if (hist_.length > 8){ const a = hist_[0], b = hist_[hist_.length-1]; const r = (b[1]-a[1]) / ((b[0]-a[0])/1000);
              if (r > 0.5*FS && r < 1.2*FS) rate = r; } } } else { document.getElementById("status").textContent = j.error; } }
  catch(e) { document.getElementById("status").textContent = "live data server not reachable: " + e; }
}
setInterval(pull, 250); pull();
function fit(c){ const w = c.parentElement.clientWidth - 20; if (c.width !== w) c.width = w; }
function robust(a){ if (!a.length) return [0,1]; const s = a.slice().sort((x,y)=>x-y);
  const lo = s[Math.floor(s.length*0.005)], hi = s[Math.floor(s.length*0.995)-1] ?? s[s.length-1]; return [lo, hi]; }
function draw(cid, seq, y, color, key, right){
  const c = document.getElementById(cid); fit(c); const g = c.getContext("2d"), W = c.width, H = c.height;
  const L = 46, B = 18, pw = W - L - 6, ph = H - B - 6;
  g.clearRect(0,0,W,H); g.fillStyle = "#FFFBFB"; g.fillRect(L,4,pw,ph);
  // ECG-paper grid
  // ECG paper: 0.2 s major / 0.04 s minor boxes for short windows, coarser for long ones; labels every 0.5-5 s
  const minor = WIN <= 5 ? 0.04 : (WIN <= 10 ? 0.2 : 1.0), major = WIN <= 5 ? 0.2 : (WIN <= 10 ? 1.0 : 5.0);
  const lstep = WIN <= 3 ? 0.5 : (WIN <= 10 ? 1.0 : 5.0);
  const nMin = Math.round(WIN / minor), perMaj = Math.round(major / minor), perLab = Math.round(lstep / minor);
  for (let k = 0; k <= nMin; k++){ const t = k*minor, x = L + pw - t/WIN*pw;
    g.strokeStyle = (k % perMaj === 0) ? "#F5B5B5" : "#FBE3E3"; g.lineWidth = 1; g.beginPath(); g.moveTo(x,4); g.lineTo(x,4+ph); g.stroke();
    if (k % perLab === 0){ g.fillStyle="#6B7280"; g.font="10px Inter,Segoe UI"; g.textAlign = k === 0 ? "right" : "center";
      g.fillText(t === 0 ? "now" : ("-" + (lstep < 1 ? t.toFixed(1) : t.toFixed(0)) + " s"), x, H-5);} }
  if (!seq || seq.length < 2) { g.fillStyle="#6B7280"; g.font="13px Inter,Segoe UI"; g.textAlign="center"; g.fillText("waiting for data…", L+pw/2, 4+ph/2); return; }
  // vertical scale: robust range of the visible part, eased so it does not jump
  const vis = []; for (let i=0;i<seq.length;i++) if (seq[i] > right - WIN*FS) vis.push(y[i]);
  let [lo, hi] = robust(vis.length ? vis : y); const pad = Math.max((hi-lo)*0.15, 20); lo -= pad; hi += pad;
  if (!lim[key]) lim[key] = [lo,hi]; else { const a = 0.15; lim[key][0] += a*(lo-lim[key][0]); lim[key][1] += a*(hi-lim[key][1]); }
  [lo, hi] = lim[key];
  for (let k=0;k<5;k++){ const v = lo + (hi-lo)*k/4, yy = 4+ph - (v-lo)/(hi-lo)*ph;
    g.strokeStyle="#F5B5B5"; g.beginPath(); g.moveTo(L,yy); g.lineTo(L+pw,yy); g.stroke();
    g.fillStyle="#6B7280"; g.font="10px Inter,Segoe UI"; g.textAlign="right"; g.fillText(Math.round(v), L-4, yy+3); }
  const X = s => L + pw - (right - s)/(WIN*FS)*pw, Y = v => 4 + ph - (v-lo)/(hi-lo)*ph;
  // AI-inference pauses: only drawn (grey bands) when the page asks for the true time axis
  if (D && D.show_pauses){ g.fillStyle = "rgba(156,163,175,0.25)";
    for (let i=1;i<seq.length;i++) if (seq[i]-seq[i-1] > 1){ const a = X(seq[i-1]), b = X(seq[i]); if (b > L && a < L+pw) g.fillRect(Math.max(a,L),4,Math.min(b,L+pw)-Math.max(a,L),ph); } }
  g.save(); g.beginPath(); g.rect(L,4,pw,ph); g.clip();
  g.strokeStyle = color; g.lineWidth = 1.4; g.beginPath(); let pen = false;
  for (let i=0;i<seq.length;i++){ if (seq[i] > right) break; if (seq[i] < right - WIN*FS - 2) { pen=false; continue; }
    if (i>0 && seq[i]-seq[i-1] > 1) pen = false;
    const x = X(seq[i]), yy = Y(y[i]); if (!pen){ g.moveTo(x,yy); pen = true; } else g.lineTo(x,yy); }
  g.stroke(); g.restore();
}
function spark(cid, arr, color){
  const c = document.getElementById(cid), g = c.getContext("2d"), W = c.width, H = c.height; g.clearRect(0,0,W,H);
  if (!arr || arr.length < 2) return; const lo = Math.min(...arr), hi = Math.max(...arr) + 1e-9, r = Math.max(hi-lo, hi*0.05);
  g.strokeStyle = color; g.lineWidth = 1.5; g.beginPath();
  arr.forEach((v,i)=>{ const x = i/(arr.length-1)*W, y = H-3 - (v-lo)/r*(H-6); i ? g.lineTo(x,y) : g.moveTo(x,y); }); g.stroke();
}
function frame(now){
  if (D && D.raw_seq && D.raw_seq.length){
    const latest = D.raw_seq[D.raw_seq.length-1];
    // smooth scroll at the measured arrival rate, ~0.6 s behind the newest sample (absorbs the 0.34 s AI pause
    // and packet bursts), gently pulled toward that target, never ahead of the data
    const lag = (D.delay_s || 0.6) * rate;
    if (dispSeq === null || latest - dispSeq > 3*FS || dispSeq > latest) dispSeq = latest - lag;
    else { dispSeq += (now - lastFrame)/1000*rate; dispSeq += 0.01*((latest - lag) - dispSeq); dispSeq = Math.min(latest, dispSeq); }
    draw("c_raw", D.raw_seq, D.raw, "#374151", "raw", dispSeq);
    draw("c_filt", D.filt_seq, D.filt, "#047857", "filt", dispSeq);
  } else { draw("c_raw", null, null, "", "raw", 0); draw("c_filt", null, null, "", "filt", 0); }
  lastFrame = now; requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
setInterval(()=>{
  if (!D) return; const age = (performance.now()-fetchT)/1000;
  document.getElementById("bpm").textContent = D.bpm ? Math.round(D.bpm) + " bpm" : "—";
  document.getElementById("bpm_s").textContent = D.bpm_note || "R peaks in the filtered ECG";
  document.getElementById("pw").textContent = D.power ? D.power.mw.toFixed(2) + " mW" : "—";
  document.getElementById("pw_s").textContent = D.power ? D.power.note : "waiting for PERF";
  document.getElementById("lat").textContent = D.latency ? Math.round(D.latency.ms) + " ms" : "—";
  document.getElementById("lat_s").textContent = D.latency ? D.latency.note : "waiting for PERF";
  spark("pw_c", D.power ? D.power.series : null, "#2563EB"); spark("lat_c", D.latency ? D.latency.series : null, "#7C3AED");
  document.getElementById("filt_n").textContent = D.filt_note || "";
  document.getElementById("status").textContent = (D.status || "") + (age > 2 ? "  ·  no new data for " + age.toFixed(0) + " s" : "");
  document.getElementById("live_dot").style.background = (D.live && age < 2) ? "#10B981" : "#9CA3AF";
}, 250);
</script>
"""


def scope_html(port: int, name: str, window_s: float) -> str:
    return SCOPE_HTML.replace("__PORT__", str(port)).replace("__NAME__", name).replace("__WIN__", str(int(window_s)))
