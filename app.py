"""Flask real-time vibration monitoring & anti-poaching alert server."""

import argparse
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from flask import Flask, jsonify, render_template
import joblib
import numpy as np
import serial

from features import LSB_PER_G, extract_features


TREE_CONFIG: Dict[str, str] = {
    "tree_id": "TREE-001",
    "species": "Indian Sandalwood (Santalum album)",
    "gps": "12.9716 N, 77.5946 E",
}

CLASSES = ("normal", "sawing", "axe")
ALERT_COOLDOWN_SEC = 5.0
TILT_TAMPER_DEG = 30.0
CONFIDENCE_THRESHOLD = 0.60
STREAK_THRESHOLD = 2

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


class SharedMonitorState:
    """Thread-safe container for live vibration telemetry, inference, and alerts."""

    def __init__(self, mode: str, sample_rate: int, model_loaded: bool) -> None:
        self.lock = threading.Lock()
        self.connected: bool = mode == "DEMO"
        self.connection_text: str = (
            "Demo Signal Generator Active"
            if mode == "DEMO"
            else "Connecting to serial port..."
        )
        self.mode: str = mode
        self.sample_rate: int = sample_rate
        self.model_loaded: bool = model_loaded
        self.achieved_hz: float = 0.0

        self.prediction: str = "normal"
        self.confidence: float = 1.0
        self.probabilities: Dict[str, float] = {
            "normal": 1.0,
            "sawing": 0.0,
            "axe": 0.0,
        }

        self.alert_state: str = "SAFE"
        self.alert_label: str = "TREE SECURE — INITIALIZING BUFFER"
        self.alert_active: bool = False
        self.threat_streak: int = 0

        self.tilt_angle: float = 0.0
        self.tamper: bool = False
        self.baseline_gravity: Optional[np.ndarray] = None
        self.recalibrate_requested: bool = False

        self.dsp: Dict[str, float] = {
            "rms_g": 0.0,
            "peak_g": 0.0,
            "dom_freq": 0.0,
            "band_high": 0.0,
        }
        self.fft_freqs: List[float] = []
        self.fft_power: List[float] = []

        self.window_buf: Deque[List[float]] = deque(maxlen=max(1, sample_rate))
        self.waveform_buf: Deque[float] = deque(maxlen=400)
        self.ema_gravity: Optional[float] = None

        self.alert_log: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._last_log_time: float = 0.0
        self._last_log_event: str = ""

    def push_sample(self, x: float, y: float, z: float) -> None:
        """Append one raw LSB sample to rolling window and EMA waveform buffer."""
        mag_g = math.sqrt(
            (x / LSB_PER_G) ** 2 + (y / LSB_PER_G) ** 2 + (z / LSB_PER_G) ** 2
        )
        alpha = min(0.2, 4.0 / max(1, self.sample_rate))
        with self.lock:
            self.window_buf.append([x, y, z])
            if self.ema_gravity is None:
                self.ema_gravity = mag_g
            else:
                self.ema_gravity = (
                    alpha * mag_g + (1.0 - alpha) * self.ema_gravity
                )
            dyn_g = mag_g - self.ema_gravity
            self.waveform_buf.append(round(dyn_g, 5))

    def set_connection(self, connected: bool, text: str, achieved_hz: float = 0.0) -> None:
        with self.lock:
            self.connected = connected
            self.connection_text = text
            self.achieved_hz = round(float(achieved_hz), 1)

    def get_window_snapshot(self) -> Optional[np.ndarray]:
        with self.lock:
            if len(self.window_buf) < self.sample_rate:
                return None
            return np.asarray(self.window_buf, dtype=np.float64)

    def update_inference(
        self,
        pred_class: str,
        probs: Dict[str, float],
        info: Dict[str, Any],
        mean_gravity_g: np.ndarray,
        achieved_hz: float,
    ) -> None:
        """Update prediction, tilt tamper check, alert state machine, and log."""
        now = time.monotonic()
        with self.lock:
            self.achieved_hz = round(float(achieved_hz), 1)
            self.prediction = pred_class
            self.probabilities = {
                cls: round(float(probs.get(cls, 0.0)), 4) for cls in CLASSES
            }
            conf = float(probs.get(pred_class, 0.0))
            self.confidence = round(conf, 4)

            self.dsp = {
                "rms_g": float(info.get("rms_g", 0.0)),
                "peak_g": float(info.get("peak_g", 0.0)),
                "dom_freq": float(info.get("dom_freq", 0.0)),
                "band_high": float(info.get("band_high", 0.0)),
            }
            self.fft_freqs = list(info.get("fft_freqs", []))
            self.fft_power = list(info.get("fft_power", []))

            # Anti-tamper orientation shift check against calibrated baseline vector
            grav_norm = float(np.linalg.norm(mean_gravity_g))
            if grav_norm > 0.2:
                unit_grav = mean_gravity_g / grav_norm
                if self.baseline_gravity is None or self.recalibrate_requested:
                    self.baseline_gravity = unit_grav
                    self.recalibrate_requested = False
                    self.tilt_angle = 0.0
                else:
                    dot = float(
                        np.clip(np.dot(self.baseline_gravity, unit_grav), -1.0, 1.0)
                    )
                    self.tilt_angle = round(float(np.degrees(np.arccos(dot))), 2)
            self.tamper = self.tilt_angle > TILT_TAMPER_DEG

            # Consecutive non-normal streak logic to avoid transient false alarms
            is_threat = (pred_class != "normal") and (conf >= CONFIDENCE_THRESHOLD)
            if is_threat:
                self.threat_streak += 1
            else:
                self.threat_streak = 0

            if self.threat_streak >= STREAK_THRESHOLD:
                self.alert_state = "ALERT"
                self.alert_label = (
                    f"POACHING THREAT: {pred_class.upper()} DETECTED"
                )
                self.alert_active = True
                log_event = f"{pred_class.capitalize()} Detected"
                log_severity = "CRITICAL"
                log_conf = conf
            elif self.tamper:
                self.alert_state = "TAMPER"
                self.alert_label = (
                    f"TAMPER DETECTED: SENSOR TILTED ({self.tilt_angle:.1f}°)"
                )
                self.alert_active = True
                log_event = f"Tilt Tamper ({self.tilt_angle:.1f}°)"
                log_severity = "HIGH"
                log_conf = min(1.0, self.tilt_angle / 45.0)
            elif self.threat_streak == 1:
                self.alert_state = "MONITORING"
                self.alert_label = (
                    f"SUSPICIOUS VIBRATION ({pred_class.upper()}) — VERIFYING"
                )
                self.alert_active = False
                log_event = ""
                log_severity = ""
                log_conf = conf
            else:
                self.alert_state = "SAFE"
                self.alert_label = "TREE SECURE — NORMAL AMBIENT VIBRATION"
                self.alert_active = False
                log_event = ""
                log_severity = ""
                log_conf = conf

            if self.alert_active and log_event:
                cooldown_elapsed = (now - self._last_log_time) >= ALERT_COOLDOWN_SEC
                event_changed = log_event != self._last_log_event
                if cooldown_elapsed or event_changed:
                    self.alert_log.appendleft(
                        {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "tree_id": TREE_CONFIG["tree_id"],
                            "severity": log_severity,
                            "event": log_event,
                            "confidence": round(float(log_conf), 4),
                            "peak_g": round(self.dsp["peak_g"], 3),
                        }
                    )
                    self._last_log_time = now
                    self._last_log_event = log_event

    def request_calibration(self) -> None:
        with self.lock:
            self.recalibrate_requested = True
            self.tilt_angle = 0.0
            self.tamper = False
            if self.alert_state == "TAMPER":
                self.alert_state = "SAFE"
                self.alert_label = "TILT BASELINE RECALIBRATED"
                self.alert_active = False

    def acknowledge_alert(self) -> None:
        with self.lock:
            self.threat_streak = 0
            self.alert_active = False
            self.alert_state = "SAFE"
            self.alert_label = "ALERT ACKNOWLEDGED — MONITORING RESUMED"

    def to_status_dict(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "connected": self.connected,
                "connection_text": self.connection_text,
                "mode": self.mode,
                "model_loaded": self.model_loaded,
                "sample_rate": self.sample_rate,
                "achieved_hz": self.achieved_hz,
                "prediction": self.prediction,
                "confidence": self.confidence,
                "probabilities": dict(self.probabilities),
                "alert_state": self.alert_state,
                "alert_label": self.alert_label,
                "alert_active": self.alert_active,
                "threat_streak": self.threat_streak,
                "tilt_angle": self.tilt_angle,
                "tamper": self.tamper,
                "dsp": dict(self.dsp),
                "waveform": list(self.waveform_buf),
                "fft_freqs": list(self.fft_freqs),
                "fft_power": list(self.fft_power),
                "alert_log": list(self.alert_log),
                "tree": dict(TREE_CONFIG),
            }


def _heuristic_predict(
    vec: np.ndarray, sample_rate: int
) -> Tuple[str, Dict[str, float]]:
    """Spectral + time-domain fallback classifier when model.joblib is absent."""
    rms_dyn = float(vec[0])
    peak_dyn = float(vec[1])
    crest = float(vec[2])
    dom_freq = float(vec[5])
    band_low = float(vec[6])
    band_high = float(vec[8])
    high_low_ratio = float(vec[9])

    high_freq_floor = 12.0 if sample_rate < 80 else 25.0

    # Score raw evidence for each class and normalize with softmax
    axe_score = 0.0
    saw_score = 0.0
    normal_score = 1.2

    if peak_dyn > 0.45 and crest > 3.2:
        axe_score = 2.5 + min(2.0, peak_dyn) + 0.4 * max(0.0, crest - 3.0)
    elif peak_dyn > 0.30 and crest > 2.8 and band_high > 0.002:
        axe_score = 1.6

    if band_high > 0.004 and (high_low_ratio > 1.2 or dom_freq >= high_freq_floor):
        saw_score = 2.4 + min(2.0, band_high * 40.0)
        if crest <= 3.2:
            saw_score += 0.6

    if rms_dyn < 0.06 and peak_dyn < 0.20 and band_high < 0.002:
        normal_score += 2.2
    elif band_low > band_high and peak_dyn < 0.25:
        normal_score += 1.5

    raw = np.array([normal_score, saw_score, axe_score], dtype=np.float64)
    exp_scores = np.exp(raw - np.max(raw))
    probs_arr = exp_scores / np.sum(exp_scores)
    probs = {
        "normal": float(probs_arr[0]),
        "sawing": float(probs_arr[1]),
        "axe": float(probs_arr[2]),
    }
    pred_class = max(probs, key=lambda k: probs[k])
    return pred_class, probs


def _predict_window(
    window_xyz: np.ndarray,
    sample_rate: int,
    model_bundle: Optional[Dict[str, Any]],
) -> Tuple[str, Dict[str, float], Dict[str, Any], np.ndarray]:
    vec, info = extract_features(window_xyz, sample_rate=sample_rate)
    mean_gravity_g = np.mean(window_xyz / LSB_PER_G, axis=0)

    if model_bundle is not None:
        clf = model_bundle["model"]
        raw_probs = clf.predict_proba(vec.reshape(1, -1))[0]
        probs = {cls: 0.0 for cls in CLASSES}
        for cls_name, p in zip(clf.classes_, raw_probs):
            probs[str(cls_name)] = float(p)
        pred_class = str(max(probs, key=lambda k: probs[k]))
    else:
        pred_class, probs = _heuristic_predict(vec, sample_rate)

    return pred_class, probs, info, mean_gravity_g


def serial_worker(
    state: SharedMonitorState,
    port: str,
    baud: int,
    sample_rate: int,
    model_bundle: Optional[Dict[str, Any]],
    stop_event: threading.Event,
) -> None:
    """Continuously stream ADXL345 CSV data from serial with auto-reconnect."""
    while not stop_event.is_set():
        ser: Optional[serial.Serial] = None
        try:
            state.set_connection(False, f"Opening {port} @ {baud} baud...")
            ser = serial.Serial(port, baud, timeout=0.5)
            time.sleep(2.2)
            ser.reset_input_buffer()
            state.set_connection(True, f"Connected ({port} @ {baud} baud)")

            rate_t0 = time.monotonic()
            rate_samples = 0
            achieved_hz = 0.0
            last_infer_t = time.monotonic()

            while not stop_event.is_set():
                raw_line = ser.readline()
                if not raw_line:
                    continue

                line = raw_line.decode("ascii", errors="ignore").strip()
                if not line:
                    continue

                if line.startswith("READY"):
                    state.set_connection(
                        True, f"Streaming ({line}) on {port}", achieved_hz
                    )
                    continue
                if line.startswith("ERR"):
                    state.set_connection(False, f"Sensor error: {line}", 0.0)
                    continue

                parts = line.split(",")
                if len(parts) != 3:
                    continue
                try:
                    x = float(int(parts[0]))
                    y = float(int(parts[1]))
                    z = float(int(parts[2]))
                except ValueError:
                    continue

                state.push_sample(x, y, z)
                rate_samples += 1

                now = time.monotonic()
                dt_rate = now - rate_t0
                if dt_rate >= 1.0:
                    achieved_hz = rate_samples / dt_rate
                    rate_t0 = now
                    rate_samples = 0

                if (now - last_infer_t) >= 0.5:
                    last_infer_t = now
                    window = state.get_window_snapshot()
                    if window is not None:
                        pred, probs, info, mean_grav = _predict_window(
                            window, sample_rate, model_bundle
                        )
                        state.update_inference(
                            pred, probs, info, mean_grav, achieved_hz
                        )

        except serial.SerialException as exc:
            state.set_connection(
                False, f"Serial disconnected ({port}): {exc}. Retrying in 2s...", 0.0
            )
            stop_event.wait(2.0)
        except Exception as exc:
            state.set_connection(False, f"Stream error: {exc}. Retrying in 2s...", 0.0)
            stop_event.wait(2.0)
        finally:
            if ser is not None and ser.is_open:
                try:
                    ser.close()
                except Exception:
                    pass


def demo_worker(
    state: SharedMonitorState,
    sample_rate: int,
    model_bundle: Optional[Dict[str, Any]],
    stop_event: threading.Event,
) -> None:
    """Simulate 24s cycles of wind sway -> handsaw -> axe strikes."""
    rng = np.random.default_rng(7)
    start_wall = time.monotonic()
    emitted_samples = 0
    last_infer_t = start_wall
    rate_t0 = start_wall
    rate_samples = 0
    achieved_hz = float(sample_rate)
    phase_label = "Demo: Wind Sway (<2 Hz)"

    while not stop_event.is_set():
        now = time.monotonic()
        target_samples = int((now - start_wall) * sample_rate)
        to_emit = min(sample_rate, max(0, target_samples - emitted_samples))

        for _ in range(to_emit):
            sim_t = emitted_samples / float(sample_rate)
            cycle_t = sim_t % 24.0
            noise = rng.normal(0.0, 0.004, size=3)

            if cycle_t < 8.0:
                # Phase 1: Wind sway (< 2 Hz)
                sway = 0.045 * math.sin(2.0 * math.pi * 1.2 * sim_t)
                ax = sway + noise[0]
                ay = 0.6 * sway + noise[1]
                az = 1.0 + 0.75 * sway + noise[2]
                phase_label = "Demo: Wind Sway (<2 Hz)"
            elif cycle_t < 16.0:
                # Phase 2: Handsaw cutting (55 Hz + 78 Hz harmonics modulated by stroke)
                stroke = 0.55 + 0.45 * math.sin(2.0 * math.pi * 1.6 * sim_t)
                saw_sig = (
                    0.34 * math.sin(2.0 * math.pi * 55.0 * sim_t)
                    + 0.22 * math.sin(2.0 * math.pi * 78.0 * sim_t)
                    + 0.09 * math.sin(2.0 * math.pi * 18.0 * sim_t)
                ) * stroke
                ax = saw_sig + 0.025 * rng.normal()
                ay = 0.75 * saw_sig + 0.025 * rng.normal()
                az = 1.0 + 0.45 * saw_sig + 0.025 * rng.normal()
                phase_label = "Demo: Handsaw (55 + 78 Hz)"
            else:
                # Phase 3: Axe strikes (sharp decaying bursts ~65 Hz every 1.2s)
                strike_t = cycle_t % 1.2
                if strike_t < 0.26:
                    env = 1.65 * math.exp(-16.0 * strike_t)
                    burst = env * math.sin(2.0 * math.pi * 65.0 * strike_t)
                    ax = burst + 0.04 * rng.normal()
                    ay = 0.8 * burst + 0.04 * rng.normal()
                    az = 1.0 + 0.6 * burst + 0.04 * rng.normal()
                else:
                    ax = 0.015 * math.sin(2.0 * math.pi * 1.3 * sim_t) + noise[0]
                    ay = noise[1]
                    az = 1.0 + noise[2]
                phase_label = "Demo: Axe Strikes (~65 Hz)"

            state.push_sample(ax * LSB_PER_G, ay * LSB_PER_G, az * LSB_PER_G)
            emitted_samples += 1
            rate_samples += 1

        now = time.monotonic()
        dt_rate = now - rate_t0
        if dt_rate >= 1.0:
            achieved_hz = rate_samples / dt_rate
            rate_t0 = now
            rate_samples = 0
            state.set_connection(True, phase_label, achieved_hz)

        if (now - last_infer_t) >= 0.5:
            last_infer_t = now
            window = state.get_window_snapshot()
            if window is not None:
                pred, probs, info, mean_grav = _predict_window(
                    window, sample_rate, model_bundle
                )
                state.update_inference(pred, probs, info, mean_grav, achieved_hz)

        stop_event.wait(0.015)


def _load_model_bundle(model_arg: str, expected_rate: int) -> Optional[Dict[str, Any]]:
    candidate = Path(model_arg)
    if not candidate.exists():
        alt = Path(__file__).resolve().parent / model_arg
        if alt.exists():
            candidate = alt
        else:
            return None

    bundle = joblib.load(candidate)
    bundle_rate = int(bundle.get("sample_rate", expected_rate))
    if bundle_rate != expected_rate:
        print(
            f"[WARN] Model '{candidate}' was trained at {bundle_rate} Hz, "
            f"but inference --rate is {expected_rate} Hz. Re-train or pass matching --rate.",
            file=sys.stderr,
        )
    print(f"Loaded model bundle from {candidate} (trained @ {bundle_rate} Hz)")
    return bundle


# Global state initialized in create_app/main
MONITOR_STATE: Optional[SharedMonitorState] = None


@app.route("/")
def index() -> str:
    return render_template("index.html", tree=TREE_CONFIG)


@app.route("/api/status")
def api_status():
    if MONITOR_STATE is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    return jsonify(MONITOR_STATE.to_status_dict())


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    if MONITOR_STATE is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    MONITOR_STATE.request_calibration()
    return jsonify({"status": "ok", "message": "Tilt baseline marked for recalibration"})


@app.route("/api/acknowledge", methods=["POST"])
def api_acknowledge():
    if MONITOR_STATE is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    MONITOR_STATE.acknowledge_alert()
    return jsonify({"status": "ok", "message": "Alert acknowledged"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Smart Anti-Poaching vibration classifier & web dashboard."
    )
    parser.add_argument(
        "--port",
        default="COM9",
        help="Serial port for Arduino Uno (default: COM9)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=57600,
        help="Serial baud rate (default: 57600; 9600 for default HC-05)",
    )
    parser.add_argument(
        "--model",
        default="model.joblib",
        help="Trained Random Forest joblib bundle (default: model.joblib)",
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=200,
        help="Expected vibration sample rate in Hz (default: 200)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in vibration simulator instead of reading serial port",
    )
    return parser.parse_args()


def main() -> int:
    global MONITOR_STATE

    args = parse_args()
    if args.rate <= 0:
        print("Error: --rate must be positive.", file=sys.stderr)
        return 1

    model_bundle = _load_model_bundle(args.model, args.rate)
    if model_bundle is None:
        if args.demo:
            print(
                f"[INFO] '{args.model}' not found; using spectral heuristic fallback in --demo mode."
            )
        else:
            print(
                f"[WARN] '{args.model}' not found; using spectral heuristic fallback. "
                "Run train_model.py once data is collected for trained AI classification.",
                file=sys.stderr,
            )

    mode = "DEMO" if args.demo else "LIVE"
    MONITOR_STATE = SharedMonitorState(
        mode=mode,
        sample_rate=args.rate,
        model_loaded=model_bundle is not None,
    )

    stop_event = threading.Event()
    if args.demo:
        worker = threading.Thread(
            target=demo_worker,
            args=(MONITOR_STATE, args.rate, model_bundle, stop_event),
            daemon=True,
        )
    else:
        worker = threading.Thread(
            target=serial_worker,
            args=(MONITOR_STATE, args.port, args.baud, args.rate, model_bundle, stop_event),
            daemon=True,
        )
    worker.start()

    print(f"Starting Anti-Poaching Dashboard ({mode} mode @ {args.rate} Hz) on http://0.0.0.0:5000")
    try:
        # debug=False & use_reloader=False prevents spawning a second process locking COM9
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    finally:
        stop_event.set()
        worker.join(timeout=2.0)

    return 0


if __name__ == "__main__":
    sys.exit(main())
