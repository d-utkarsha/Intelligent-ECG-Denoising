"""Background poller for the PYNQ-Z2 board server (FPGA_LIVE/arm_live_server.py).

Fixed 22 Dec (previous version: fpga_stream.py.pre_demo): it polled `/api/state`, which the server does not
have (404), on port 5000 instead of 5050, and read field names the server does not send. It now polls
`/snapshot` and maps: noisy_mv -> raw, filtered_mv -> filtered, ai.probabilities / ai.detected,
config.active_enables, perf, status. It also keeps a probability / filter history and can POST /control.
"""

from __future__ import annotations

from collections import deque
import json
import threading
import time
from typing import Any, Deque, Dict, List, Optional
import urllib.request

import numpy as np

DEFAULT_PYNQ_URL = "http://192.168.2.99:5050"


class FPGALiveStreamClient:
    """Thread-safe HTTP poller of the PYNQ-Z2 server's /snapshot."""

    def __init__(self, base_url: str = DEFAULT_PYNQ_URL, poll_interval_s: float = 0.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval_s = poll_interval_s
        self.running = False
        self.connected = False
        self.error: Optional[str] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._snap: Dict[str, Any] = {}
        self._rtt_ms: float = 0.0
        self._rtt_hist: Deque[float] = deque(maxlen=40)
        self._last_rx_ts: Optional[float] = None
        self.hist: Deque[Dict[str, Any]] = deque(maxlen=3600)
        self.events: Deque[Dict[str, Any]] = deque(maxlen=500)
        self._last_en: Optional[Dict[str, bool]] = None
        self._last_seq_end: int = -1

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.error = None
        self.hist.clear()
        self.events.clear()
        self._last_en = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.connected = False

    def post(self, path: str, body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """POST JSON to the server (e.g. /control). Returns the reply or None."""
        try:
            req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self.error = str(exc)
            return None

    def _worker(self) -> None:
        endpoint = self.base_url + "/snapshot"
        while self.running:
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(endpoint, timeout=2.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                ai = data.get("ai") or {}
                cfg = data.get("config") or {}
                en = dict(cfg.get("active_enables") or {})
                probs = dict(ai.get("probabilities") or {})
                fs = float(data.get("fs") or 128.0)
                seq_end = int(data.get("seq_end") or 0)
                now = time.time()
                with self._lock:
                    self._snap = data
                    self._rtt_ms = rtt_ms
                    self._rtt_hist.append(rtt_ms)
                    self._last_rx_ts = time.monotonic()
                    self.connected = True
                    self.error = None
                    if seq_end < self._last_seq_end:       # server restarted
                        self.hist.clear()
                    if seq_end != self._last_seq_end:
                        self.hist.append({"t": seq_end / fs, "wall": now, "probs": probs, "en": en})
                        if en != self._last_en:
                            self.events.append({"t": now, "from": self._last_en, "to": en, "probs": probs})
                            self._last_en = en
                    self._last_seq_end = seq_end
            except Exception as exc:
                with self._lock:
                    self.connected = False
                    self.error = str(exc)
            time.sleep(max(0.0, self.poll_interval_s - (time.perf_counter() - t0)))

    def poll(self) -> Dict[str, Any]:
        with self._lock:
            d = self._snap
            ai = d.get("ai") or {}
            cfg = d.get("config") or {}
            raw = np.array(d.get("noisy_mv", []), dtype=np.float64)
            filt = np.array(d.get("filtered_mv", []), dtype=np.float64)
            seq_end = int(d.get("seq_end") or 0)
            n = min(len(raw), len(filt))
            return {
                "base_url": self.base_url,
                "running": self.running,
                "connected": self.connected,
                "error": self.error,
                "n_samples": n,
                "raw": raw[-n:] if n else raw,
                "filtered": filt[-n:] if n else filt,
                "seq": np.arange(seq_end - n, seq_end) if n else np.array([], dtype=np.int64),
                "fs": float(d.get("fs") or 128.0),
                "measured_fs_hz": d.get("measured_fs_hz"),
                "metrics": dict(d.get("metrics") or {}),
                "probs": dict(ai.get("probabilities") or {}),
                "detected": list(ai.get("detected") or []),
                "classify_ms": ai.get("classify_ms"),
                "active_enables": dict(cfg.get("active_enables") or {}),
                "thresholds": dict(cfg.get("thresholds") or {}),
                "config": dict(cfg),
                "perf": dict(d.get("perf") or {}),
                "status": dict(d.get("status") or {}),
                "rtt_ms": self._rtt_ms,
                "rtt_med_ms": float(np.median(self._rtt_hist)) if self._rtt_hist else 0.0,
                "last_rx_age_s": (time.monotonic() - self._last_rx_ts) if self._last_rx_ts is not None else None,
                "hist": list(self.hist),
                "events": list(self.events),
            }
