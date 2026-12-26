"""Load the GPX10 demo firmware into the board's RAM over J-Link and check that it runs.
(Copied into GPX10_DEMO\\tools by make_portable.py; works on any Windows laptop with SEGGER J-Link installed.)

Needs: SEGGER J-Link software (free, segger.com -> J-Link Software and Documentation Pack), the J-Link probe
on the board's JTAG header, and the board's USB-UART cable. arm-none-eabi-gdb is bundled in tools\\gdb.
Nothing is written to flash: the firmware runs from RAM and is gone after a power cycle (load it again).

usage: py -3 tools\\portable_load_firmware.py [--port COMx] [--seconds 15]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ELF = os.path.join(ROOT, "firmware", "gpx10_ecg_demo.elf")
META = os.path.join(ROOT, "firmware", "gpx10_ecg_demo.json")
GDB = os.path.join(HERE, "gdb", "arm-none-eabi-gdb.exe")


def find_gdb_server():
    pats = [r"C:\Program Files\SEGGER\JLink*\JLinkGDBServerCL.exe", r"C:\Program Files (x86)\SEGGER\JLink*\JLinkGDBServerCL.exe"]
    hits = sorted(h for p in pats for h in glob.glob(p))
    return hits[-1] if hits else None


def find_board_port():
    try:
        import serial.tools.list_ports
    except ImportError:
        return None
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x10C4:          # Silicon Labs CP210x = the GPX10 board's USB-UART
            return p.device
    return None


def load(elf, sp, pc, server):
    srv = subprocess.Popen([server, "-nogui", "-if", "jtag", "-device", "Cortex-M4", "-endian", "little", "-speed", "1000",
                            "-port", "2331", "-swoport", "2332", "-telnetport", "2333", "-noir", "-noreset",
                            "-localhostonly", "1", "-timeout", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    e = os.path.abspath(elf).replace("\\", "/")
    r = subprocess.run([GDB, "-batch", "-ex", "set confirm off", "-ex", f"file {e}", "-ex", "target remote 127.0.0.1:2331",
                        "-ex", "monitor reset", "-ex", "monitor halt", "-ex", "load",
                        "-ex", "set *(unsigned*)0xE000ED08 = 0x20000000",
                        "-ex", f"set $msp = 0x{sp:08X}", "-ex", f"set $sp = 0x{sp:08X}", "-ex", f"set $pc = 0x{pc & ~1:08X}",
                        "-ex", "set $xpsr = 0x01000000", "-ex", "monitor go", "-ex", "detach"],
                       capture_output=True, text=True, timeout=120)
    time.sleep(1)
    srv.kill()
    ok = "Start address" in (r.stdout + r.stderr)
    if not ok:
        print((r.stdout + r.stderr)[-1500:])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()
    meta = json.load(open(META))
    print(f"Firmware : {os.path.basename(ELF)}  ({meta.get('built', '?')})")
    print(f"           {meta.get('notes', '')}")
    server = find_gdb_server()
    if not server:
        sys.exit("ERROR: SEGGER J-Link software not found (JLinkGDBServerCL.exe). Install the 'J-Link Software and "
                 "Documentation Pack' from segger.com, then run this again.")
    if not os.path.exists(GDB):
        sys.exit(f"ERROR: bundled gdb missing: {GDB}")
    port = a.port or find_board_port()
    ser = None
    if port:
        try:
            import serial
            ser = serial.Serial(port, 9600, timeout=0.2)
            ser.reset_input_buffer()
        except Exception as exc:
            sys.exit(f"ERROR: cannot open {port}: {exc}\nClose the dashboard (Stop) and any serial monitor, then run this again.")
    else:
        print("WARNING: board USB-UART (CP210x) not found; loading anyway, output check skipped.")
    print(f"J-Link   : {server}")
    print("Loading into board RAM ...")
    if not load(ELF, int(meta["sp"], 16), int(meta["pc"], 16), server):
        sys.exit("ERROR: load failed. Check: J-Link USB connected, JTAG cable on the board, board powered.")
    print("load OK")
    if not ser:
        return
    print(f"Listening on {port} for {a.seconds:.0f} s ...")
    t0, buf = time.time(), b""
    while time.time() - t0 < a.seconds:
        buf += ser.read(4096)
    ser.close()
    lines = [ln.decode(errors="ignore").strip() for ln in buf.split(b"\n")]
    keep = [ln[ln.find("CRTPRO"):] if "CRTPRO" in ln else ln for ln in lines]
    for ln in keep:
        for tag in ("CRTPRO_READY", "CRTPRO_IMU", "MX8TEST", "MX8,", "PERF,"):
            i = ln.find(tag)
            if i >= 0:
                print("   " + ln[i:i + 140])
                break
    test = [ln for ln in keep if "MX8TEST" in ln]
    if test:
        same = all((lambda f: f[2:6] == f[6:10])(ln[ln.find("MX8TEST"):].split(",")) for ln in test)
        print(f"AI self-test: {'PASS' if same else 'MISMATCH'} ({len(test)} known windows vs validated board outputs)")
    if b"CRTPRO_READY" in buf or b"\xaa\x55\xb1" in buf:
        print(f"\nRESULT: BOARD IS RUNNING on {port}. Now run 3_Open_Dashboard.bat")
    else:
        print("\nRESULT: no data from the board. Check the USB-UART cable / COM port and power, then try again.")


if __name__ == "__main__":
    main()
