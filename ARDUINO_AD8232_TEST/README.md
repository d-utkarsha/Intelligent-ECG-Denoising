# AD8232 Standalone Test Guide (Arduino Uno / Nano)

This standalone folder isolates the **AD8232 ECG module + 3-lead cable + skin pads** from the Cranium CRTPRO board so you can confirm in 3 minutes whether your sensor hardware is healthy or damaged.

## 1. Exact Wiring (Arduino -> AD8232)

> **CRITICAL:** Power AD8232 from **`3.3V`**, NEVER `5V`!

| AD8232 Pin | Wire To (Arduino Uno / Nano) | Purpose |
|---|---|---|
| `3.3V` | `3.3V` | Clean 3.3 V sensor supply |
| `GND` | `GND` | Common ground |
| `OUTPUT` | `A0` | Analog ECG signal (`~1.65 V` resting mid-rail) |
| `LO+` | `D10` | Hardware RA Lead-Off detect (`1` = detached) |
| `LO-` | `D11` | Hardware LA Lead-Off detect (`1` = detached) |
| `SDN` | **Leave disconnected** | Keeps chip enabled (`HIGH` pull-up internal) |

*(Disconnect all wires between CRTPRO and AD8232 during this test so nothing loads `OUTPUT`.)*

## 2. Upload Sketch in Arduino IDE

1. Open [ad8232_sensor_test.ino](ad8232_sensor_test/ad8232_sensor_test.ino) in Arduino IDE.
2. Select **Tools -> Board -> Arduino Uno** (or Nano) and your **Arduino COM port** (different from `COM7` CRTPRO).
3. Click **Upload**.

## 3. Verify the Sensor (Two Options)

### Option A — One-Click PC Verifier + Live Waveform (`Recommended`)
1. Close Arduino IDE **Serial Monitor / Serial Plotter** (so it releases the COM port).
2. Double-click `Run_AD8232_Arduino_Test.bat` (or run `python ad8232_pc_viewer.py --port COMx --plot`).
3. Put fresh chest/wrist electrodes cleanly (`RA` = Red under right clavicle, `LA` = Yellow under left clavicle, `RL` = Green on lower right abdomen), sit still, and watch the verdict:
   - `[PASS: VALID ECG!]` -> `Mean ~ 1550–1750 mV`, `ptp ~ 350–1400 mV`, `HR = 55–110 BPM`. **Your AD8232 + pads are 100% healthy!**
   - `[LEADS OFF (D10/D11)]` -> Dry pads, loose 3.5 mm jack (push firmly until click), or broken electrode snap/lead wire.
   - `[FLAT / NO ECG AC]` -> `Mean ~ 1650 mV`, `std < 12` -> Pads not making skin contact, OR AD8232 instrumentation amp (`OUTPUT` still at virtual ground) failed.
   - `[FAULT: LOW / UNPOWERED]` -> `Mean ~ 0 mV` -> `3.3V` wire loose, damaged regulator, or `OUTPUT` shorted to `GND`.

### Option B — Built-in Arduino IDE Serial Plotter
1. Change `#define PLOTTER_MODE 0` to `#define PLOTTER_MODE 1` in `ad8232_sensor_test.ino` and re-upload.
2. Open **Tools -> Serial Plotter** and set baud rate to **115200**.
3. You should see sharp periodic R-peaks around count `340` (`~1.65 V` resting on 5 V ADC).

## 4. What Your Result Tells Us for CRTPRO (`JP14`)

- If Arduino shows **`PASS: VALID ECG!`**, the AD8232 is good and the flat `0xB44B` reading on CRTPRO (`~0.70 V` flat DC) came from the CRTPRO breadboard `10K/10K` node or `JP14 Pin 2` jumper losing the AC component (loose breadboard row / wrong pin on `JP14`).
- If Arduino ALSO shows **`LEADS OFF`** or **`FLAT / NO ECG AC`**, try rubbing wet salt-water/gel under pads or touching pins briefly with two thumbs + 1 ankle/rib pad; if `OUTPUT` stays stuck at flat DC, the AD8232 module or its 3-lead cable itself needs replacement.
