# Cranium (`CRTPRO`) Hardware Setup, Pin Locator & Verification Guide

Complete step-by-step guide for running **Intelligent ECG Denoising (`GPX10_LIVE`)** and the **`UNIFIED_DASHBOARD`** on your **Ambient Scientific GPX10PRO Cranium (`CRTPRO`)** board.

---

## 1. Board Pre-Flight Jumper & Switch Checklist (`CRTPRO`)

Verify these physical headers on your **Cranium (`CRTPRO`)** board against [GPX10PRO-DVK-Schematic-V1.pdf](file:///C:/Users/dutka/.gemini/antigravity/brain/f75728fc-b31e-46c4-90fd-120376d82679/scratch/gpx10_inspect/GPX10PRO-DVK-Schematic-V1.pdf) **before powering on**:

| Designator | Required Position | Purpose |
| :--- | :--- | :--- |
| **`J2`**, **`J5`**, **`J3`** | **SHORTED (1–2)** | `3.3 V` (`VDDH` / `VDDH_S9`) & `1.2 V` (`VDDC_S9`) core rails. Green **`DS1`** (`PWR_GOOD`) must glow. |
| **`J93`** | **SHORTED (1–2)** | Powers `VDDH_SENSA` (`3.3 V`) for `U25` MUX, `U156`, `U154` Optic, and `JP14` (`X6`). |
| **`J94`** | **SHORTED (1–2)** | Powers `VDDH_SENSD` (`3.3 V`) for onboard I2C IMU sensors (`U11 MC3419`, `U14 LSM6DSO32XTR`). |
| **`JP5`** | **SHORT 1–2** | Selects `U40` fixed **`1 MHz`** oscillator (`EXTERNAL_CLK = 1024000` Hz). |
| **`JP11`** | **SHORT 1–2** | Routes `1 MHz` to `OSC_CLK` (`2–3` is `32 KHz` — do not use for fast SAR-ADC!). |
| **`JP3` & `JP4`** | **OPEN** *(default)* | Leaves `R888` (`0 Ohm`) and `R889` (`0 Ohm`) direct paths into `ADC_SENS_INP`/`INN` active. *(Only short `JP3` 2–3 if `R888` is unpopulated.)* |
| **`SW5`** | **Both switches same side (`11` = OFF/Left away from `ON`)** | Default **SPI0 Flash Boot** (`BOOT_ID0=1, BOOT_ID1=1`). |
| **`R669` (`VCOM_ADC` `1M` pot)** | **Measure `0.70 V` at `TP86`** | Sets Sensor ADC common-mode reference (`0.7 V`; `R96` is Audio ADC `VCOM_AADC`, `TP68–70` are `MUXSEL`). |

---

## 2. How to Locate Every Pin on Your Board

### A. Connecting External ECG Sensor (`AD8232` → `JP14` & `JP9`)
Locate **`JP14`** (3-pin header in the **lower-left quadrant**, directly left of the middle blue pot) and **`JP9`** (3-pin power header at the **bottom-left edge** beside the mounting hole):
- **Power (`JP9` bottom-left corner):**
  - **Pin 3 (or Pin 2, `VDDH_SENSA`):** `3.3 V` → Connect to **`AD8232 3.3V`**
- **Signal & Ground (`JP14`, square pad / `◀` marks Pin 1):**
  - **Pin 1 (`GND`, left pin):** Ground → Connect to **`AD8232 GND`** *(or `JP9` Pin 1)*
  - **Pin 2 (`X6` via `R704` `10K` → `U25` Pin 2 → `ADC_SENS_INP`, center pin):** Analog ADC Input → Connect to **`AD8232 OUTPUT`**
  - **Pin 3 (`VCOM_ADC`, right pin):** `0.70 V` DC reference bias (`R704` `10K` / `C143` `10uF`) — leave open for normal `AD8232` connection.
  - **`AD8232` `LO+`, `LO-`, `SDN`:** Leave `LO+` and `LO-` unconnected; leave `SDN` floating (or tie `SDN` to `3.3 V` on `JP9` if your module lacks an internal pull-up — never pull `SDN` low).

> **Important Voltage Headroom Note:** GPX10PRO's SAR-ADC uses a `~1.0 V` reference biased near `0.70 V` (`TP86`). If your `AD8232` swings `0–3.3 V`, insert a simple `10K / 10K` resistive divider on `AD8232 OUTPUT` -> `JP14 Pin 2` so QRS R-peaks never clip `0xFFFF`.

### B. Onboard IMU & Optic Sensors (Already Wired Internally!)
- **Digital I2C IMUs (Sheet 4, powered by `J94`):**
  - **`U11` (`MC3419`, `0x4C`)** & **`U14` (`LSM6DSO32XTR`, `0x6A`)** sit on the `I2C_MAS0` bus (upper-mid-lower section near the center `U7` `GPX10-S9` BGA). Firmware reads `MC3419` automatically at `50 Hz`!
- **Optic Sensor (`U154`, Sheet 6, powered by `J93`):**
  - Mounted on the **back** of your `CRTPRO` board (`OUT` pin 6 → `U156` → `U25` `X5`). Sampled periodically on MUX channel `5`.

### C. Debug, UART & Status LEDs
- **`CN1`** (20-pin JTAG, top-left edge): Connect external black **SEGGER J-Link** probe (Pin 1 `VTref` = top square pad).
- **`J1`** (USB-B, bottom-right edge): Connects power + `U141` CP2102 USB-UART (`COM7` on your PC).
- **Status LEDs (Matched 1:1 with PYNQ-Z2 `FPGA_LIVE` `LD0–LD3`):**
  - **`ARM_GPIO_0` (`J65` Header — `LD0`):** **`1 Hz` Sampling Heartbeat** (toggles every 64 samples @ `128 Hz`).
  - **`DS4` (`ARM_GPIO_1` — `LD1`):** **`HPF_BW` Active** (`0.5 Hz` Baseline Wander filter enabled).
  - **`DS3` (`ARM_GPIO_2` — `LD2`):** **`NOTCH_PLI` Active** (`50 Hz` Powerline Notch enabled; `Q=35` or widened `Q=18` in closed loop).
  - **`DS2` (`ARM_GPIO_3` — `LD3`):** **`HPF_MA` / `IMU_NLMS` Active** (`1.0 Hz` Motion Artifact filter + IMU NLMS engaged).

---

## 3. Step-by-Step Software Build & Deployment

### Step 1: Launch Unified Dashboard (Works Immediately in Simulator Mode!)
From `C:\Users\dutka\OneDrive\Documents\DU\Intelligent-ECG-Denoising`:
```powershell
streamlit run UNIFIED_DASHBOARD/app.py
```
- Choose **`Dataset Lab`** → Browse/Upload any signal → tune AI thresholds → inspect all 7 diagnostic views.
- Choose **`FPGA (PYNQ-Z2)`** → Run PYNQ-Z2 PL Q1.15 simulator (`1.666 W`, `1422 LUT`, `24 DSP`) or connect live HTTP server.
- Choose **`GPX10 (Cranium CRTPRO)`** → Run the **`v3` Hybrid CNN + AON 256-pt FFT + IMU + Closed-Loop Q1.15** simulator *or* connect **`COM7`** for real hardware streaming!

### Step 2: Compile & Run `gpx10_ecg_live` Firmware in Ambient Eclipse IDE
1. Launch Eclipse via **`C:\AmbientScientific\setup\sw\ambient-tools\Launch Eclipse (Ambient SDK).bat`**.
2. Go to **File → Import → General → Existing Projects into Workspace**, and browse to:
   `GPX10_LIVE/firmware/eclipse_project`
3. Click **Project → Build Project** (`Debug` config) — generates `gpx10_ecg_live.elf` and `gpx10_ecg_live.bin` (`0` errors, FreeRTOS 10.2.1 + SDK drivers linked).
4. Open **Run → Debug Configurations → GDB SEGGER J-Link Debugging**:
   - **Device:** `Cortex-M4` | **Interface:** `JTAG` | **Speed:** `1000 kHz`
   - **Startup:** **RAM application** (same settings as `test_gpio` / `test-adc-Optic`)
5. Click **Debug**, then **Resume (`F8`)**.
6. Either open **Tera Term / PuTTY** at **`COM7`, `9600` baud** (`8N1` — matches SDK `TRACE_Init`) to verify `CRTPRO_READY` lines, **OR** click **Connect (`COM7`, `9600`)** inside **`UNIFIED_DASHBOARD` → `GPX10 (Cranium CRTPRO)` → `Live Board (COM7 / BLE)`**!

### Step 3: Optional — Compile `v3` Keras `.h5` for MX8 via `gpxCLITool.exe`
If you want to push the quantized `.h5` weights directly through Ambient's Model Forge CLI (`gpxCLITool.exe`):
1. Open **`C:\AmbientScientific\setup\sw\start.bat`**.
2. Run:
```powershell
gpxCLITool.exe -m GPX10_LIVE\ai\ecg_noise_classifier_gpx10_v3_deploy.h5 -d C:\AmbientScientific\setup\chip\fw\applications\test-app\test-app-project --arm=true -o 16 -w 16 -s ArmShift -p 7 -i GPX10_LIVE\ai\sample_input_384.txt --output GPX10_LIVE\ai\_cli_out
```

---

## 4. Measuring Real GPX10PRO Power (`J5` Core & `J3` IO/Analog)
1. Power the board via `J1` USB-B.
2. Remove the **`J5`** jumper cap and connect your Joulescope / ammeter in series across `J5` pins to measure **`VDDC_S9` (Core Power)**.
3. Remove **`J3`** jumper cap and measure across `J3` pins for **`VDDH_S9` (IO/Analog Power)**.
4. Enter both `mW` values into the **"Measured Core J5 (mW)"** and **"Measured IO/Analog J3 (mW)"** boxes inside **`UNIFIED_DASHBOARD` → `GPX10 (Cranium CRTPRO)`** to log live measured vs `1,666 mW` PYNQ-Z2 savings!
