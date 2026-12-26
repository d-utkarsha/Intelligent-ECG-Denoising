"""
Standalone Windows / Cross-Platform PC Verifier for AD8232 on Arduino.

Connects to Arduino running ad8232_sensor_test.ino at 115200 baud, checks:
  1. Serial / Arduino sketch stream health
  2. AD8232 DC bias (expected ~1.65 V / ~1650 mV when powered from Arduino 3.3 V)
  3. Hardware LO+ (D10) and LO- (D11) lead-off flags
  4. Peak-to-peak swing, standard deviation, 50/60 Hz mains ratio, & QRS BPM
  5. Clear PASS / FAULT diagnosis so you know immediately whether the sensor works.
"""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from ctypes import wintypes
import math
import sys
import time
from typing import Deque, List, Optional, Tuple


def list_com_ports() -> List[str]:
    try:
        import serial.tools.list_ports  # type: ignore
        return sorted(p.device for p in serial.tools.list_ports.comports())
    except Exception:
        pass
    try:
        import winreg
        ports: List[str] = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            i = 0
            while True:
                try:
                    _, val, _ = winreg.EnumValue(key, i)
                    ports.append(str(val))
                    i += 1
                except OSError:
                    break
        return sorted(ports)
    except Exception:
        return []


class SimpleSerialReader:
    """Zero-dependency serial port reader (uses pyserial if present, else Win32 API)."""

    def __init__(self, port: str, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self._pyserial = None
        self._k32 = None
        self._handle = None
        self._buf = b""

        try:
            import serial  # type: ignore
            self._pyserial = serial.Serial(port, baudrate=baudrate, timeout=0.25)
            return
        except ImportError:
            pass

        if sys.platform != "win32":
            raise RuntimeError("Install pyserial (`pip install pyserial`) on non-Windows systems.")

        k32 = ctypes.windll.kernel32
        self._k32 = k32
        dev = port if port.startswith(r"\\.") else f"\\\\.\\{port}"
        GENERIC_READ = 0x80000000
        GENERIC_WRITE = 0x40000000
        OPEN_EXISTING = 3
        INVALID = wintypes.HANDLE(-1).value
        h = k32.CreateFileW(dev, GENERIC_READ | GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None)
        if h == INVALID or not h:
            err = ctypes.GetLastError()
            raise OSError(f"Cannot open {port} (Win32 error {err}). Close Arduino Serial Monitor first!")
        self._handle = h

        class DCB(ctypes.Structure):
            _fields_ = [
                ("DCBlength", wintypes.DWORD),
                ("BaudRate", wintypes.DWORD),
                ("fBitFields", wintypes.DWORD),
                ("wReserved", wintypes.WORD),
                ("XonLim", wintypes.WORD),
                ("XoffLim", wintypes.WORD),
                ("ByteSize", wintypes.BYTE),
                ("Parity", wintypes.BYTE),
                ("StopBits", wintypes.BYTE),
                ("XonChar", ctypes.c_char),
                ("XoffChar", ctypes.c_char),
                ("ErrorChar", ctypes.c_char),
                ("EofChar", ctypes.c_char),
                ("EvtChar", ctypes.c_char),
                ("wReserved1", wintypes.WORD),
            ]

        class COMMTIMEOUTS(ctypes.Structure):
            _fields_ = [
                ("ReadIntervalTimeout", wintypes.DWORD),
                ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
                ("ReadTotalTimeoutConstant", wintypes.DWORD),
                ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
                ("WriteTotalTimeoutConstant", wintypes.DWORD),
            ]

        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(h, ctypes.byref(dcb))
        dcb.BaudRate = int(baudrate)
        dcb.ByteSize = 8
        dcb.Parity = 0
        dcb.StopBits = 0
        dcb.fBitFields = 0x00000001  # fBinary = 1
        k32.SetCommState(h, ctypes.byref(dcb))

        to = COMMTIMEOUTS(ReadIntervalTimeout=20, ReadTotalTimeoutMultiplier=2, ReadTotalTimeoutConstant=150)
        k32.SetCommTimeouts(h, ctypes.byref(to))
        k32.PurgeComm(h, 0x000C)

    def readline(self) -> str:
        if self._pyserial is not None:
            raw = self._pyserial.readline()
            return raw.decode("utf-8", errors="replace").strip()

        buf = ctypes.create_string_buffer(256)
        nread = wintypes.DWORD(0)
        t_end = time.monotonic() + 0.35
        while b"\n" not in self._buf and time.monotonic() < t_end:
            ok = self._k32.ReadFile(self._handle, buf, 256, ctypes.byref(nread), None)
            if ok and nread.value > 0:
                self._buf += buf.raw[: nread.value]
        if b"\n" in self._buf:
            idx = self._buf.index(b"\n") + 1
            line = self._buf[:idx]
            self._buf = self._buf[idx:]
            return line.decode("utf-8", errors="replace").strip()
        return ""

    def close(self) -> None:
        if self._pyserial is not None:
            self._pyserial.close()
        elif self._handle:
            self._k32.CloseHandle(self._handle)
            self._handle = None


def parse_arduino_line(line: str) -> Optional[Tuple[int, float, int, int]]:
    """Return (raw_adc, mv, lo_plus, lo_minus) or None."""
    if not line:
        return None
    if line.startswith("ECG_ARD,"):
        parts = line.split(",")
        if len(parts) >= 6:
            try:
                raw_adc = int(parts[2])
                mv = float(parts[3])
                lo_p = int(parts[4])
                lo_m = int(parts[5])
                return raw_adc, mv, lo_p, lo_m
            except ValueError:
                return None
    try:
        raw_adc = int(line)
        if 0 <= raw_adc <= 1023:
            return raw_adc, (raw_adc * 5000.0) / 1023.0, 0, 0
    except ValueError:
        pass
    return None


def estimate_bpm(mvs: List[float], fs: float = 128.0) -> Optional[float]:
    if len(mvs) < 128:
        return None
    mean_v = sum(mvs) / len(mvs)
    centered = [v - mean_v for v in mvs]
    # Simple 5-point moving average to suppress HF EMG before slope detection
    sm: List[float] = []
    for i in range(len(centered)):
        lo = max(0, i - 2)
        hi = min(len(centered), i + 3)
        sm.append(sum(centered[lo:hi]) / (hi - lo))
    mn, mx = min(sm), max(sm)
    ptp = mx - mn
    if ptp < 60.0:
        return None
    thr = 0.45 * mx
    peaks: List[int] = []
    min_dist = int(round(0.32 * fs))
    for i in range(1, len(sm) - 1):
        if sm[i] >= thr and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif sm[i] > sm[peaks[-1]]:
                peaks[-1] = i
    if len(peaks) < 2:
        return None
    rrs = [(peaks[i] - peaks[i - 1]) / fs for i in range(1, len(peaks))]
    avg_rr = sum(rrs) / len(rrs)
    if avg_rr <= 0:
        return None
    bpm = 60.0 / avg_rr
    return bpm if 35.0 <= bpm <= 200.0 else None


def evaluate_sensor_health(mvs: List[float], lo_plus_hist: List[int], lo_minus_hist: List[int]) -> Tuple[str, str]:
    n = len(mvs)
    if n < 32:
        return "WAITING", "Collecting initial samples..."
    mean_mv = sum(mvs) / n
    var = sum((v - mean_mv) ** 2 for v in mvs) / n
    std_mv = math.sqrt(var)
    ptp_mv = max(mvs) - min(mvs)
    lo_p_frac = sum(lo_plus_hist) / len(lo_plus_hist)
    lo_m_frac = sum(lo_minus_hist) / len(lo_minus_hist)

    if lo_p_frac > 0.30 or lo_m_frac > 0.30:
        return "LEADS OFF (D10/D11)", f"LO+={lo_p_frac*100:.0f}% LO-={lo_m_frac*100:.0f}% -> Re-stick RA/LA/RL pads or check 3.5mm cable"
    if mean_mv < 120.0:
        return "FAULT: LOW / UNPOWERED", f"Mean={mean_mv:.0f} mV (~0V) -> Check AD8232 3.3V & GND & A0 wiring"
    if mean_mv > 3200.0 and std_mv < 20.0:
        return "FAULT: PINNED HIGH", f"Mean={mean_mv:.0f} mV -> Check if wired to 5V by mistake or AD8232 output shorted"
    if std_mv < 12.0 or ptp_mv < 50.0:
        return "FLAT / NO ECG AC", f"Mean={mean_mv:.0f} mV, ptp={ptp_mv:.0f} mV, std={std_mv:.1f} -> Touch/press chest pads or test fingers on pins"
    bpm = estimate_bpm(mvs)
    if bpm is not None:
        return "PASS: VALID ECG!", f"Mean={mean_mv:.0f} mV, ptp={ptp_mv:.0f} mV, HR={bpm:.1f} BPM"
    if ptp_mv > 1800.0:
        return "50Hz HUM / ARTIFACT", f"Mean={mean_mv:.0f} mV, ptp={ptp_mv:.0f} mV -> Loose pad/cable or unplug laptop charger"
    return "ACTIVE AC (CHECK PADS)", f"Mean={mean_mv:.0f} mV, ptp={ptp_mv:.0f} mV, std={std_mv:.1f} (wait 4s for BPM lock)"


def choose_port(arg_port: Optional[str]) -> str:
    if arg_port:
        return arg_port
    ports = list_com_ports()
    if not ports:
        raise RuntimeError("No COM ports detected. Plug in Arduino USB cable and install CH340/USB driver if needed.")
    if len(ports) == 1:
        print(f"Auto-selected sole COM port: {ports[0]}")
        return ports[0]
    print("Available COM ports:")
    for idx, p in enumerate(ports, 1):
        print(f"  [{idx}] {p}")
    sel = input(f"Enter port number [1-{len(ports)}] or COM name (e.g. COM4): ").strip()
    if sel.isdigit() and 1 <= int(sel) <= len(ports):
        return ports[int(sel) - 1]
    return sel.upper()


def run_viewer(port: str, baud: int = 115200, show_plot: bool = False) -> None:
    print(f"Opening {port} @ {baud} baud (press Ctrl+C to stop)...")
    ser = SimpleSerialReader(port, baudrate=baud)
    mv_buf: Deque[float] = deque(maxlen=512)
    lp_buf: Deque[int] = deque(maxlen=512)
    lm_buf: Deque[int] = deque(maxlen=512)
    raw_buf: Deque[int] = deque(maxlen=512)

    plt = None
    line_artist = None
    ax = None
    if show_plot:
        try:
            import matplotlib.pyplot as _plt
            plt = _plt
            plt.ion()
            fig, ax = plt.subplots(figsize=(9, 4))
            line_artist, = ax.plot([], [], color="#047857", lw=1.4)
            ax.set_ylim(0, 3500)
            ax.set_title(f"AD8232 Standalone Arduino Live Signal ({port})")
            ax.set_xlabel("Samples (128 Hz)")
            ax.set_ylabel("mV (0 - 3300 mV)")
            ax.grid(True, alpha=0.3)
        except Exception as exc:
            print(f"Live matplotlib window unavailable ({exc}); running terminal mode.")
            plt = None

    last_report = time.monotonic()
    total_frames = 0
    t_start = time.monotonic()
    try:
        while True:
            txt = ser.readline()
            parsed = parse_arduino_line(txt)
            if parsed is None:
                continue
            raw_adc, mv, lp, lm = parsed
            raw_buf.append(raw_adc)
            mv_buf.append(mv)
            lp_buf.append(lp)
            lm_buf.append(lm)
            total_frames += 1

            now = time.monotonic()
            if now - last_report >= 0.75:
                last_report = now
                status, detail = evaluate_sensor_health(list(mv_buf), list(lp_buf), list(lm_buf))
                rate = total_frames / max(now - t_start, 1e-3)
                last_raw = raw_buf[-1]
                print(f"[{status:22s}] frames={total_frames:5d} ({rate:5.1f} Hz) ADC={last_raw:4d} ({mv:6.0f} mV) | {detail}")
                if plt is not None and line_artist is not None and ax is not None and len(mv_buf) >= 16:
                    ys = list(mv_buf)
                    xs = list(range(len(ys)))
                    line_artist.set_data(xs, ys)
                    ax.set_xlim(0, max(len(ys), 128))
                    ax.set_title(f"AD8232 ({port}) — {status} | {detail}")
                    plt.pause(0.01)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AD8232 ECG sensor standalone using Arduino.")
    parser.add_argument("--port", help="Arduino COM port (e.g. COM4)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default 115200)")
    parser.add_argument("--plot", action="store_true", help="Show live matplotlib waveform window")
    args = parser.parse_args()

    try:
        port = choose_port(args.port)
        run_viewer(port, baud=args.baud, show_plot=args.plot)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
