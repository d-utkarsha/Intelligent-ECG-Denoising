"""Capture real, fully rendered headless-Chrome screenshots of all 3 Unified Studio pages
using Chrome DevTools Protocol (CDP) via Python's `websockets` package.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import websockets

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "UNIFIED_DASHBOARD" / "app" / "UNIFIED_DASHBOARD"
OUT_DIR = ROOT / "benchmarks" / "figures" / "dashboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
if not CHROME.exists():
    CHROME = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def wait_http(url: str, timeout: float = 25.0) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return urllib.request.urlopen(url, timeout=1.5).read().decode()
        except Exception:
            time.sleep(0.35)
    raise RuntimeError(f"Timed out waiting for {url}")


async def cdp_snap(cdp_port: int, target_url: str, out_path: Path, wait_text: str, width: int, height: int) -> None:
    tabs = json.loads(wait_http(f"http://127.0.0.1:{cdp_port}/json/list"))
    ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t.get("type") == "page")
    async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
        mid = 0

        async def call(method: str, params: dict | None = None):
            nonlocal mid
            mid += 1
            cur = mid
            await ws.send(json.dumps({"id": cur, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == cur:
                    return msg.get("result", {})

        await call("Page.enable")
        await call("Runtime.enable")
        await call("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1.5, "mobile": False
        })
        await call("Page.navigate", {"url": target_url})

        # Poll DOM until Streamlit renders real content & settles
        t0 = time.time()
        while time.time() - t0 < 40.0:
            res = await call("Runtime.evaluate", {"expression": "document.body ? document.body.innerText : ''", "returnByValue": True})
            txt = (res.get("result") or {}).get("value") or ""
            if wait_text in txt and "Running..." not in txt:
                break
            await asyncio.sleep(0.5)
        await asyncio.sleep(4.0)  # Let Plotly/iframes finish painting cleanly

        shot = await call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        out_path.write_bytes(base64.b64decode(shot["data"]))
        print(f"Captured {out_path.name} ({out_path.stat().st_size // 1024} KB)")


def capture_mode(platform_env: str, out_name: str, wait_text: str, st_port: int, cdp_port: int, height: int) -> None:
    env = os.environ.copy()
    env["ECG_PLATFORM"] = platform_env
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    with tempfile.TemporaryDirectory() as td:
        st_dir = Path(td) / ".streamlit"
        st_dir.mkdir()
        (st_dir / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
        env["USERPROFILE"] = td

        st_proc = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "app.py",
                "--server.headless=true", "--server.address=127.0.0.1",
                f"--server.port={st_port}",
            ],
            cwd=str(APP_DIR), env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ud = Path(td) / "chrome_profile"
        ud.mkdir()
        ch_proc = subprocess.Popen(
            [
                str(CHROME), "--headless=new", "--disable-gpu", "--no-first-run",
                "--disable-extensions", "--hide-scrollbars",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={ud}", "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_http(f"http://127.0.0.1:{st_port}/_stcore/health")
            asyncio.run(cdp_snap(cdp_port, f"http://127.0.0.1:{st_port}/", OUT_DIR / out_name, wait_text, 1440, height))
        finally:
            ch_proc.terminate()
            st_proc.terminate()
            for p in (ch_proc, st_proc):
                try:
                    p.wait(timeout=4)
                except Exception:
                    p.kill()


def main() -> None:
    capture_mode("DATASET", "dash_dataset_lab.png", "Denoising quality against clean ECG", 8766, 9226, 1180)
    capture_mode("GPX10", "dash_gpx10_view.png", "Live comparison", 8767, 9227, 1080)
    capture_mode("FPGA", "dash_fpga_view.png", "Live PYNQ-Z2 board", 8768, 9228, 860)

    for dst in (ROOT / "UNIFIED_DASHBOARD" / "proof", ROOT / "Recordings" / "Dashboard_and_Benchmarks"):
        dst.mkdir(parents=True, exist_ok=True)
        for p in OUT_DIR.glob("*.png"):
            shutil.copy2(p, dst / p.name)
    shutil.copy2(OUT_DIR / "dash_gpx10_view.png", ROOT / "GPX10_LIVE" / "proof" / "dash_gpx10_view.png")
    shutil.copy2(OUT_DIR / "dash_gpx10_view.png", ROOT / "Recordings" / "GPX10" / "dash_gpx10_view.png")
    shutil.copy2(OUT_DIR / "dash_fpga_view.png", ROOT / "FPGA_LIVE" / "proof" / "dash_fpga_view.png")
    shutil.copy2(OUT_DIR / "dash_fpga_view.png", ROOT / "Recordings" / "FPGA" / "dash_fpga_view.png")
    print("Mirrored all dashboard screenshots to proof/ and Recordings/")


if __name__ == "__main__":
    main()
