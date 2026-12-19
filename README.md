# Vibration-Based Smart Anti-Poaching System for High-Value Trees

End-to-end prototype using an **Arduino Uno R3 (ATmega328P)** + **ADXL345 (GY-291)** 3-axis accelerometer streaming raw vibration data to a PC running **FFT + Random Forest** classification and a completely offline **Flask** real-time alert dashboard.

---

## System Architecture

1. **Edge Sensor Node (Arduino Uno R3 + ADXL345)**
   - Reads 3-axis acceleration over I2C (`0x53`) at **200 Hz** (USB mode) or **50 Hz** (optional HC-05 Bluetooth mode).
   - Configured in full-resolution ±16g mode (`256 LSB/g`) with non-blocking `micros()` timing and catch-up burst protection.
   - Streams raw CSV lines `x,y,z` at **`57600` baud** over USB (avoiding `115200` baud where the board's USB-serial chip produced garbled bytes).

2. **DSP & AI Classifier (Python)**
   - `features.py`: Removes gravity DC via orientation-independent vector magnitude, applies a Hann window + `np.fft.rfft`, and computes 11 time-domain and spectral band features (`rms_dyn`, `peak_dyn`, `crest_factor`, `var_dyn`, `zcr`, `dom_freq`, `band_low_lt5`, `band_mid_5_30`, `band_high_30_100`, `high_low_ratio`, `axis_rms_max`).
   - `train_model.py`: Slices labeled recordings into 1-second windows (50% overlap) and trains a balanced `RandomForestClassifier` (`n_estimators=150`, `max_depth=10`).

3. **Real-Time Alert & Anti-Tamper Dashboard (Flask + Vanilla JS)**
   - Requires **2 consecutive non-`normal` windows** (~1.0s sustained cutting) with confidence `>= 0.60` to trigger `ALERT` (`MONITORING` on the 1st window).
   - **Anti-Tamper Tilt Detection**: Measures angular shift of the mean gravity vector relative to a calibrated baseline and triggers `TAMPER` if tilt exceeds **30°**.
   - **10-Tree Plantation Map (`YIT Campus Plot — Thodar, Moodbidri`)**: Offline SVG map (`GET /api/trees`, calibrated at `cos(13.04°) ≈ 0.9742` with a dynamic `50 m` scale bar) centered on **Yenepoya Institute of Technology** (`GW-01`: `13.04473 N, 74.97776 E`), tracking live `TREE-001` (`13.04475 N, 74.97804 E`) alongside simulated plantation nodes `TREE-002`–`TREE-010` across Plots A–D.
   - Works **100% offline** (zero external CDNs; uses HTML5 Canvas, inline SVG, and Web Audio API).

---

## Hardware Wiring

### 1. ADXL345 (GY-291) to Arduino Uno R3 (Required)

| ADXL345 Pin | Arduino Uno R3 Pin | Notes |
| --- | --- | --- |
| `VCC` | `3.3V` | Use `3.3V` supply rail |
| `GND` | `GND` | Common ground |
| `SDA` | `A4` | Hardware I2C SDA (addr `0x53`) |
| `SCL` | `A5` | Hardware I2C SCL (100 kHz) |

> **Important:** Make sure `SDO` / `ALT ADDRESS` is left unconnected or tied to `GND` so the I2C address remains `0x53`.

### 2. HC-05 Bluetooth Module (Optional, Disabled by Default)

Enable by setting `#define USE_BLUETOOTH true` at the top of `arduino_vibration_stream.ino`.

| HC-05 Pin | Arduino Uno R3 Pin | Notes |
| --- | --- | --- |
| `VCC` | `5V` | Power supply |
| `GND` | `GND` | Common ground |
| `TXD` | `D10` (`SoftwareSerial RX`) | Direct connection (3.3V logic safe for Uno HIGH) |
| `RXD` | `D11` (`SoftwareSerial TX`) via divider | **Must** step 5V down to ~3.3V using 1kΩ / 2kΩ divider |

```text
Arduino D11 (5V TX) ──[ 1kΩ ]──┬──> HC-05 RXD (~3.3V)
                               │
                            [ 2kΩ ]
                               │
                              GND
```

> **Note on Bluetooth Sample Rate:** By default, `USE_BLUETOOTH true` runs at **50 Hz** (`9600` baud). When switching to HC-05 wireless mode, **training sample rate must match inference sample rate** (pass `--rate 50` and `--baud 9600` to `collect_data.py`, `train_model.py`, and `app.py`). To upgrade HC-05 to 200 Hz, configure the module with `AT+UART=57600,0,0`, update `COMM_BAUD` to `57600` and `SAMPLE_INTERVAL_US` to `5000` in `arduino_vibration_stream.ino`, and re-collect/re-train at 200 Hz.

---

## Project Structure

```text
ChandanRakshak/
├── arduino_vibration_stream.ino   # Arduino Uno R3 + ADXL345 firmware
├── requirements.txt               # Python dependencies
├── features.py                    # Time-domain & FFT spectral feature extractor
├── collect_data.py                # Serial CSV dataset collector
├── train_model.py                 # Random Forest trainer & evaluator
├── app.py                         # Flask inference server & simulator (--demo)
├── templates/
│   └── index.html                 # Offline-capable dark forest-tech dashboard
└── README.md                      # Setup, wiring, and usage guide
```

---

## Quick Start (Windows PowerShell)

> **CRITICAL:** Always close the **Arduino IDE Serial Monitor** and **Serial Plotter** before running any Python script, or `COM9` will be locked (`Access is denied`).

### 1. Flash Arduino Firmware
1. Open `arduino_vibration_stream.ino` in Arduino IDE.
2. Select **Board: Arduino Uno** and **Port: COM9** (or your detected COM port).
3. Click **Upload**.
4. *(Optional sanity check)* Open Serial Monitor at **57600 baud**—you should see `READY:200` followed by `x,y,z` lines. **Close Serial Monitor before proceeding.**

### 2. Install Python Dependencies
```powershell
cd ChandanRakshak
pip install -r requirements.txt
```

### 3. Run in Offline Demo Mode (No Hardware Needed)
```powershell
python app.py --demo
```
Open `http://127.0.0.1:5000/` in your browser. Demo mode cycles through **Wind Sway (<2 Hz)** -> **Handsaw (55 + 78 Hz)** -> **Axe Strikes (~65 Hz)** every 24 seconds.

### 4. Collect Labeled Training Data (`COM9`)
Record at least 2–3 separate runs per class (30 seconds each) while mounting the ADXL345 securely to the tree trunk/branch:
```powershell
python collect_data.py --port COM9 --baud 57600 --label normal --duration 30
python collect_data.py --port COM9 --baud 57600 --label sawing --duration 30
python collect_data.py --port COM9 --baud 57600 --label axe --duration 30
```

### 5. Train the Random Forest Model
```powershell
python train_model.py --rate 200 --out model.joblib
```

### 6. Run Live Monitoring Dashboard
```powershell
python app.py --port COM9 --baud 57600 --model model.joblib --rate 200
```
Open `http://127.0.0.1:5000/`, click **Enable Alarm Audio**, and click **Calibrate Tilt Baseline** once the sensor is mounted in its resting orientation.
