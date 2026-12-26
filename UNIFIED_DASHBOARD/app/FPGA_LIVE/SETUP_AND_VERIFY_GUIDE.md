# Detailed Setup, Wiring & Step-by-Step Verification Guide (`FPGA_LIVE`)

---

## 1. CRITICAL SAFETY RULES (READ FIRST BEFORE ATTACHING ELECTRODES)

Whenever electrical electrodes are attached to human skin:
1. **Unplug your laptop's AC wall charger** — run the laptop strictly on **internal battery**.
2. **Power the PYNQ-Z2 strictly from a 5 V USB Power Bank** (never a wall-outlet DC barrel adapter or wall USB charger):
   - On the PYNQ-Z2 board, set the **Power Source Jumper (`J9` / `JP5` near the power switch)** to **`USB`** (check the silkscreen label `USB` vs `REG`).
   - Plug your 5 V USB power bank into the PYNQ-Z2 **`PRO/UART` Micro-USB** port (or wait: on PYNQ-Z2, **`J14` Micro-USB** powers the board when the jumper is on `USB`).
3. **Never connect AD8232 to `5V`** — AD8232 is a **3.3 V** chip. Connecting `5V` can damage the AD8232 and feed >3.3 V into the PYNQ-Z2 `A0` pin.
4. **Keep `SW` power switch OFF while wiring**, and double-check `3.3V` and `GND` polarity before powering on.

---

## 2. Exact Hardware Wiring (AD8232 ↔ PYNQ-Z2) — Simple Visual Guide

Look at your **AD8232 board**. It has **3 things** on it:
1. **A 3.5 mm Headphone/AUX Jack** → Plug your **AUX-looking cable (with 3 snap/patch connectors)** firmly all the way into this jack!
2. **Three empty holes labeled `RA`, `LA`, `RL`** (next to the AUX jack) → **DO NOT connect anything to these!** They are already internally connected to the AUX jack. **Never connect `RA`, `LA`, or `RL` to the PYNQ-Z2!**
3. **A 6-pin Header (`GND`, `3.3V`, `OUTPUT`, `LO-`, `LO+`, `SDN`)** → Only these pins connect to the **PYNQ-Z2**!

```
  [ YOUR BODY: 3 Stick-on Patch Pads ]
       RA (Right Chest)   LA (Left Chest)   RL (Right Lower Belly)
              \                 |                 /
               \                |                /
                +------- [ 3.5 mm AUX Cable ] ---+
                                |
                    (Plug into 3.5mm jack on AD8232)
                                |
                                ▼
                    ┌───────────────────────┐
                    │     AD8232 SENSOR     │
                    │  (Leave RA/LA/RL      │
                    │   solder holes EMPTY) │
                    └─┬──┬────┬───┬───┬──┬──┘
                      │  │    │   │   │  │
           GND ───────┘  │    │   │   │  └────── SDN ──► Tie to 3.3V (keeps chip ON!)
           3.3V ─────────┘    │   │   └───────── LO+ ──► PYNQ-Z2 Arduino Pin 3 (AR3)
           OUTPUT ────────────┘   └───────────── LO- ──► PYNQ-Z2 Arduino Pin 2 (AR2)
             │
             └─────────────────────────────────────────► PYNQ-Z2 Arduino Pin A0
```

### A. Pin-by-Pin Table (AD8232 6-Pin Header → PYNQ-Z2 Arduino Header)
Look along the bottom edge of your **PYNQ-Z2** board for the **Arduino black female sockets**:
- **Power sockets**: `3V3` and `GND`
- **Analog sockets**: `A0`, `A1`, `A2`, `A3`, `A4`, `A5`
- **Digital sockets**: `0`, `1`, `2`, `3`, ... `13` (also called `AR0`..`AR13`)

Wire the **6 pins** of your **AD8232** like this:

| AD8232 Pin | Connect To (PYNQ-Z2) | Why? (Simple Explanation) |
|---|---|---|
| **`GND`** | **`GND`** (Power row) | Common zero-volt reference |
| **`3.3V`** | **`3V3`** (Power row) | Powers the AD8232 sensor (**NEVER use 5V!**) |
| **`OUTPUT`** | **`A0`** (Analog row) | Sends the amplified ECG signal to PYNQ-Z2's built-in ADC |
| **`LO-`** | **`2`** (`AR2`, Digital row) | Tells FPGA if the negative electrode pad fell off |
| **`LO+`** | **`3`** (`AR3`, Digital row) | Tells FPGA if the positive electrode pad fell off |
| **`SDN`** | **`3V3`** *(tie together with `3.3V` on breadboard, or leave open if no spare `3V3` socket)* | **Shutdown pin** (active-LOW). Tying `SDN` to `3.3V` guarantees the AD8232 stays **100% ON** on every board clone |

> **What about `RA`, `LA`, `RL` holes on the AD8232?**
> Leave them **completely empty**! Those 3 holes are only for soldering bare wires if someone does *not* have the AUX cable. Since you have the AUX cable with 3 snap connectors, plugging in the AUX jack automatically connects `RA`, `LA`, and `RL`!

> **Tip if using a Breadboard:** Plug the AD8232 into your mini breadboard. Connect PYNQ-Z2 **`3V3`** to a breadboard `+` row, then jumper BOTH AD8232 **`3.3V`** and AD8232 **`SDN`** to that same `3.3V` row! Connect PYNQ-Z2 **`GND`** to AD8232 **`GND`**, **`A0`** to **`OUTPUT`**, **`2` (`AR2`)** to **`LO-`**, and **`3` (`AR3`)** to **`LO+`**.

### B. Electrode Pad Placement on the Body (3-Lead Einthoven Lead I)
Clean skin lightly with a tissue/alcohol wipe for good gel contact, snap the 3 electrodes onto the cable, and place them as follows:

| Cable Color *(typical)* | Label | Body Placement |
|---|---|---|
| **Red** *(or White)* | **RA** (Right Arm) | **Right upper chest** (just below right collarbone) or right inner wrist |
| **Yellow** *(or Black)* | **LA** (Left Arm) | **Left upper chest** (just below left collarbone) or left inner wrist |
| **Green** *(or Red)* | **RL** (Right Leg — Ref) | **Right lower abdomen / right lower ribcage** (or right ankle) |

*(Note: Chest placement under the collarbones gives a much cleaner ECG with less muscle tremor than wrist placement when testing initially.)*

### C. Board-to-Laptop Network Connection
1. Connect an **Ethernet cable** from PYNQ-Z2 RJ45 port directly to your laptop's Ethernet port.
2. On Windows, set your Ethernet adapter IPv4 to **Static IP**:
   - IP Address: `192.168.2.1`
   - Subnet Mask: `255.255.255.0`
   - (PYNQ-Z2 default static Ethernet IP is `192.168.2.99`.)
3. Set PYNQ-Z2 boot mode jumper **`JP4`** to **`SD`**.

---

## 3. Build the Vivado Bitstream (`ecg_live_system.bit` + `.hwh`)

Run this command on your PC in PowerShell from the repository root (`Intelligent-ECG-Denoising`):

```powershell
C:\Xilinx\Vivado\2018.2\bin\vivado.bat -mode batch -source FPGA_LIVE/build_live_pynqz2.tcl
```

### Verify Build Output
Confirm all 4 generated files exist in `FPGA_LIVE/bitstream/`:
- `ecg_live_system.bit`
- `ecg_live_system.hwh`
- `power_report.rpt`
- `utilization_report.rpt`

*(Optional: To run the behavioral Verilog testbench in Vivado GUI, add `FPGA_LIVE/src/*.v` and `ecg_live_system_tb.v` as simulation sources and run behavioral simulation—you should see `PASS: VERSION = 0xEC610001` and `ALL TESTS PASSED!`.)*

---

## 4. Deploy onto PYNQ-Z2 & Start the Board Server

1. Copy the following onto your PYNQ-Z2 (e.g. via SCP or Samba share `\\192.168.2.99\xilinx` into `/home/xilinx/ecg_live/`):
   ```
   /home/xilinx/ecg_live/
   ├── FPGA_LIVE/
   │   ├── arm_live_server.py
   │   ├── fpga_live_core.py
   │   ├── model_weights_v1.npz
   │   └── bitstream/
   │       ├── ecg_live_system.bit
   │       ├── ecg_live_system.hwh
   │       ├── power_report.rpt
   │       └── utilization_report.rpt
   └── filters/                  <-- copy from repo root so emg_config.npz & hpf_sos_coeffs.npz exist
   ```
   *(Quick SCP from PC PowerShell:)*
   ```powershell
   scp -r FPGA_LIVE filters xilinx@192.168.2.99:/home/xilinx/ecg_live/
   ```
2. **Easiest Method — Jupyter Notebook (Recommended on PYNQ-Z2)**:
   - Copy `FPGA_LIVE/Run_PYNQ_Live_ECG.ipynb` to `/home/xilinx/jupyter_notebooks/` (or open it directly from `/home/xilinx/ecg_live/FPGA_LIVE/` if uploaded there):
     ```bash
     scp FPGA_LIVE/Run_PYNQ_Live_ECG.ipynb xilinx@192.168.2.99:/home/xilinx/jupyter_notebooks/
     ```
   - Open **`http://192.168.2.99:9090`** (password `xilinx`) in your browser, open **`Run_PYNQ_Live_ECG.ipynb`**, and run **Cell 1**! (Jupyter already runs with `pynq-venv` and `XILINX_XRT` sourced.)

   **Alternative Method — SSH Terminal (`start_board.sh`)**:
   ```bash
   ssh xilinx@192.168.2.99
   sudo bash /home/xilinx/ecg_live/FPGA_LIVE/start_board.sh
   ```
   *(Sources `/etc/profile.d/pynq_venv.sh` and `/etc/profile.d/xrt_setup.sh` so `XILINX_XRT` and `pynq` are both loaded under `sudo`.)*
3. **Verify Board Startup Output:**
   You should see:
   ```
   [ARM-LIVE] Mode: PYNQ-Z2 HARDWARE (XADC + PL)
   [ARM-LIVE] Listening on http://0.0.0.0:5050
   ```
   And on the physical PYNQ-Z2 board:
   - **`LD0`** blinks steadily at **1 Hz** (proves `xadc_sampler_128hz` is running at `128 Hz`!).
   - **`LD5`** blinks **Cyan** (proves ARM streamer is active).

---

## 5. Launch the Laptop Dashboard

On your laptop (unplugged from AC power!), open PowerShell in `Intelligent-ECG-Denoising`:

```powershell
python FPGA_LIVE/laptop_live_ui.py --port 8000
```

Open **http://127.0.0.1:8000** in Chrome/Edge:
1. Top bar dropdown -> select **`PYNQ-Z2 Hardware (AD8232 + XADC)`**.
2. Keep URL as `http://192.168.2.99:5050` and click **Connect**.

---

## 6. Step-by-Step Verification Protocol (Check Input, AI, Cascade & Output)

Follow these **5 verification checks** in order to prove every stage works:

### Check 1: Verify Leads-Off Detection (`LO+` / `LO-`)
1. Leave the 3 electrode pads **unattached** (hanging in air).
2. **Expected Result:**
   - On PYNQ-Z2 board: **`LD4` turns RED**.
   - On Laptop UI: Top-left pill flashes red **`LEADS OFF (LO+:1 LO-:1)`**.
3. Now stick all 3 pads onto your skin (RA, LA, RL) and wait 2 seconds.
4. **Expected Result:**
   - On PYNQ-Z2 board: **`LD4` turns GREEN**.
   - On Laptop UI: Pill turns green **`ELECTRODES OK`**.

### Check 2: Verify XADC Analog Input Voltage (`A0`) & DC Calibration
1. Sit still for 3 seconds with electrodes attached.
2. Look at **`PYNQ-Z2 Pin A0 Voltage`** in the top bar:
   - **Expected:** Should read around **`1.55 V – 1.75 V`** (AD8232's internal 1.65 V midpoint).
   - *(If it reads `0.00 V` or `3.30 V`, check your `3.3V`, `GND`, and `A0` jumper wires.)*
3. Click **`Calibrate Zero`** in the top bar.
   - **Expected:** Toast shows calibrated midpoint (e.g., `1.648 V`) and the **TOP Raw Waveform** centers right around **`0.00 mV`**.

### Check 3: Verify Clean Resting ECG & Heart Rate (BPM)
1. Relax your arms and sit still for 5 seconds.
2. **Expected Result:**
   - You should clearly see **P-QRS-T heartbeat spikes** scrolling smoothly on both **TOP (Raw)** and **BOTTOM (Filtered)** graphs, with green dots marking detected **R-peaks** on the bottom graph.
   - **`Heart Rate (Est. BPM)`** stabilizes around **60–100 BPM** (check against your wrist pulse or smartwatch!).

### Check 4: Verify AI Noise Classification & Dynamic Filter Cascading
Now intentionally introduce real artifacts one by one and watch the **AI bars**, **Active Filter Chain chips**, and **PYNQ-Z2 LEDs (`LD1`, `LD2`, `LD3`)**:
1. **Test PLI (50 Hz Power Line Interference):**
   - Lightly touch a metal surface near the cable or bring an AC-powered phone charger near (without touching!) the electrode leads to induce 50 Hz hum.
   - **Expected:** `PLI` AI bar spikes -> **`NOTCH_PLI (PL)`** chip lights up -> **`LD2`** on PYNQ-Z2 lights up -> Switch to **`Live FFT Spectrum`** tab and verify the **50 Hz spike** on the red (input) trace is suppressed by **20–35 dB** on the cyan (output) trace!
2. **Test Motion Artifact (MA) / Baseline Wander (BW):**
   - Gently tap/wiggle one electrode pad or take a deep breath / shift posture.
   - **Expected:** `BW` / `MA` AI bars rise -> **`HPF_BW (PL)` (`LD1`)** and/or **`HPF_MA (PL)` (`LD3`)** turn ON -> Bottom filtered trace snaps back quickly to the flat `0 mV` baseline!
3. **Test EMG (Muscle Noise):**
   - Clench your fists or tense your chest/arm muscles for 3 seconds.
   - **Expected:** `EMG` probability rises -> **`EMG_WAVELET (ARM)`** purple chip activates -> High-frequency fuzz is smoothed out on the bottom trace while QRS spikes stay sharp!

### Check 5: Save & Inspect Recording Offline
1. Click **`Save Recording`** in the top bar.
2. It saves `.npz` and `.csv` inside `FPGA_LIVE/recordings/`.
3. You can load that saved `.npz` file into **`ecg_filter_lab_ai/app.py`** (`streamlit run ecg_filter_lab_ai/app.py` -> **Upload File**) to inspect spectrograms and zoom into your real recorded ECG!
