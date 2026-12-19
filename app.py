"""Flask real-time 10-tree vibration monitoring & anti-poaching alert server."""

import argparse
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
import serial
import serial.tools.list_ports

from features import LSB_PER_G, extract_features


GATEWAY: Dict[str, Any] = {
    "id": "GW-01",
    "name": "Central PC / Base Station (YIT Moodbidri)",
    "lat": 13.04473,
    "lon": 74.97776,
    "gps": "13.04473 N, 74.97776 E",
}

TREES_CONFIG: List[Dict[str, Any]] = [
    {
        "tree_id": "TREE-001",
        "species": "Indian Sandalwood (Santalum album)",
        "plot": "Plot A",
        "lat": 13.04475,
        "lon": 74.97804,
        "source": "LIVE",
        "gps": "13.04475 N, 74.97804 E",
    },
    {
        "tree_id": "TREE-002",
        "species": "Indian Sandalwood (Santalum album)",
        "plot": "Plot A",
        "lat": 13.04520,
        "lon": 74.97739,
        "source": "LIVE",
        "gps": "13.04520 N, 74.97739 E",
    },
    {
        "tree_id": "TREE-003",
        "species": "Indian Sandalwood (Santalum album)",
        "plot": "Plot A",
        "lat": 13.04533,
        "lon": 74.97816,
        "source": "LIVE",
        "gps": "13.04533 N, 74.97816 E",
    },
    {
        "tree_id": "TREE-004",
        "species": "Red Sanders (Pterocarpus santalinus)",
        "plot": "Plot B",
        "lat": 13.04513,
        "lon": 74.97889,
        "source": "LIVE",
        "gps": "13.04513 N, 74.97889 E",
    },
    {
        "tree_id": "TREE-005",
        "species": "Indian Sandalwood (Santalum album)",
        "plot": "Plot A",
        "lat": 13.04463,
        "lon": 74.97726,
        "source": "LIVE",
        "gps": "13.04463 N, 74.97726 E",
    },
    {
        "tree_id": "TREE-006",
        "species": "Red Sanders (Pterocarpus santalinus)",
        "plot": "Plot B",
        "lat": 13.04465,
        "lon": 74.97876,
        "source": "LIVE",
        "gps": "13.04465 N, 74.97876 E",
    },
    {
        "tree_id": "TREE-007",
        "species": "Rosewood (Dalbergia latifolia)",
        "plot": "Plot C",
        "lat": 13.04423,
        "lon": 74.97756,
        "source": "LIVE",
        "gps": "13.04423 N, 74.97756 E",
    },
    {
        "tree_id": "TREE-008",
        "species": "Indian Sandalwood (Santalum album)",
        "plot": "Plot C",
        "lat": 13.04430,
        "lon": 74.97826,
        "source": "LIVE",
        "gps": "13.04430 N, 74.97826 E",
    },
    {
        "tree_id": "TREE-009",
        "species": "Teak (Tectona grandis)",
        "plot": "Plot D",
        "lat": 13.04417,
        "lon": 74.97899,
        "source": "LIVE",
        "gps": "13.04417 N, 74.97899 E",
    },
    {
        "tree_id": "TREE-010",
        "species": "Red Sanders (Pterocarpus santalinus)",
        "plot": "Plot C",
        "lat": 13.04383,
        "lon": 74.97796,
        "source": "LIVE",
        "gps": "13.04383 N, 74.97796 E",
    },
]

TREE_CONFIG: Dict[str, Any] = TREES_CONFIG[0]

CYCLE_SIGNATURES: Dict[str, str] = {
    "TREE-001": "sawing",
    "TREE-002": "axe",
    "TREE-003": "tamper",
    "TREE-004": "sawing",
    "TREE-005": "axe",
    "TREE-006": "sawing",
    "TREE-007": "tamper",
    "TREE-008": "axe",
    "TREE-009": "sawing",
    "TREE-010": "axe",
}

CLASSES = ("normal", "sawing", "axe")
ALERT_COOLDOWN_SEC = 5.0
TILT_TAMPER_DEG = 30.0
CONFIDENCE_THRESHOLD = 0.60
STREAK_THRESHOLD = 2
MIN_SLOT_SEC = 6.0

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


class TreeNodeState:
    """Per-tree telemetry buffers, DSP state, tilt baseline, and alert state."""

    def __init__(
        self,
        config: Dict[str, Any],
        index: int,
        sample_rate: int,
        stream_type: str,
    ) -> None:
        self.config: Dict[str, Any] = dict(config)
        self.tree_id: str = str(config["tree_id"])
        self.index: int = index
        self.sample_rate: int = sample_rate
        self.source: str = "LIVE"
        self.stream_type: str = stream_type

        self.connected: bool = stream_type == "VIRTUAL"
        self.connection_text: str = (
            f"Virtual Live Stream ({self.tree_id})"
            if stream_type == "VIRTUAL"
            else "Connecting to serial port..."
        )
        self.achieved_hz: float = float(sample_rate) if stream_type == "VIRTUAL" else 0.0

        self.prediction: str = "normal"
        self.confidence: float = 1.0
        self.probabilities: Dict[str, float] = {
            "normal": 1.0,
            "sawing": 0.0,
            "axe": 0.0,
        }

        self.alert_state: str = "SAFE"
        self.alert_label: str = (
            "TREE SECURE — NORMAL AMBIENT VIBRATION"
            if stream_type == "VIRTUAL"
            else "TREE SECURE — INITIALIZING BUFFER"
        )
        self.alert_active: bool = False
        self.threat_streak: int = 0

        self.tilt_angle: float = 0.0
        self.tamper: bool = False
        self.baseline_vec: Optional[np.ndarray] = None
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

        self.manual_sim_event: Optional[str] = None
        self.suppress_alerts: bool = False

    def push_sample_unlocked(self, x: float, y: float, z: float) -> None:
        mag_g = math.sqrt(
            (x / LSB_PER_G) ** 2 + (y / LSB_PER_G) ** 2 + (z / LSB_PER_G) ** 2
        )
        alpha = min(0.2, 4.0 / max(1, self.sample_rate))
        self.window_buf.append([x, y, z])
        if self.ema_gravity is None:
            self.ema_gravity = mag_g
        else:
            self.ema_gravity = alpha * mag_g + (1.0 - alpha) * self.ema_gravity
        dyn_g = mag_g - self.ema_gravity
        self.waveform_buf.append(round(dyn_g, 5))

    def reset_to_safe_unlocked(self, label: Optional[str] = None) -> None:
        self.threat_streak = 0
        self.tamper = False
        self.tilt_angle = 0.0
        self.alert_active = False
        self.alert_state = "SAFE"
        self.alert_label = label or "TREE SECURE — NORMAL AMBIENT VIBRATION"
        self.manual_sim_event = None
        self.prediction = "normal"
        self.confidence = 1.0
        self.probabilities = {"normal": 1.0, "sawing": 0.0, "axe": 0.0}

    def apply_inference_unlocked(
        self,
        pred_class: str,
        probs: Dict[str, float],
        info: Dict[str, Any],
        mean_gravity_g: np.ndarray,
        achieved_hz: float,
    ) -> Optional[Dict[str, Any]]:
        """Update tree inference state and return an alert log candidate if active."""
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

        grav_norm = float(np.linalg.norm(mean_gravity_g))
        if grav_norm > 0.2:
            unit_grav = mean_gravity_g / grav_norm
            if self.baseline_vec is None or self.recalibrate_requested:
                self.baseline_vec = unit_grav
                self.recalibrate_requested = False
                self.tilt_angle = 0.0
            else:
                dot = float(np.clip(np.dot(self.baseline_vec, unit_grav), -1.0, 1.0))
                self.tilt_angle = round(float(np.degrees(np.arccos(dot))), 2)

        if self.suppress_alerts:
            self.tamper = False
            self.threat_streak = 0
            self.alert_state = "SAFE"
            self.alert_label = "TREE SECURE — NORMAL AMBIENT VIBRATION"
            self.alert_active = False
            return None

        self.tamper = self.tilt_angle > TILT_TAMPER_DEG

        is_threat = (pred_class != "normal") and (conf >= CONFIDENCE_THRESHOLD)
        if is_threat:
            self.threat_streak += 1
        else:
            self.threat_streak = 0

        if self.threat_streak >= STREAK_THRESHOLD:
            self.alert_state = "ALERT"
            self.alert_label = f"POACHING THREAT: {pred_class.upper()} DETECTED"
            self.alert_active = True
            return {
                "tree_id": self.tree_id,
                "species": self.config["species"],
                "zone": self.config["plot"],
                "gps": self.config["gps"],
                "severity": "CRITICAL",
                "event": f"{pred_class.capitalize()} Detected",
                "confidence": round(conf, 4),
                "peak_g": round(self.dsp["peak_g"], 3),
            }
        if self.tamper:
            self.alert_state = "TAMPER"
            self.alert_label = (
                f"TAMPER DETECTED: SENSOR TILTED ({self.tilt_angle:.1f}°)"
            )
            self.alert_active = True
            return {
                "tree_id": self.tree_id,
                "species": self.config["species"],
                "zone": self.config["plot"],
                "gps": self.config["gps"],
                "severity": "HIGH",
                "event": f"Tilt Tamper ({self.tilt_angle:.1f}°)",
                "confidence": round(min(1.0, self.tilt_angle / 45.0), 4),
                "peak_g": round(self.dsp["peak_g"], 3),
            }
        if self.threat_streak == 1:
            self.alert_state = "MONITORING"
            self.alert_label = (
                f"SUSPICIOUS VIBRATION ({pred_class.upper()}) — VERIFYING"
            )
            self.alert_active = False
            return None

        self.alert_state = "SAFE"
        self.alert_label = "TREE SECURE — NORMAL AMBIENT VIBRATION"
        self.alert_active = False
        return None

    def to_summary_dict_unlocked(self) -> Dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "species": self.config["species"],
            "plot": self.config["plot"],
            "zone": self.config["plot"],
            "lat": self.config["lat"],
            "lon": self.config["lon"],
            "gps": self.config["gps"],
            "source": self.source,
            "stream_type": self.stream_type,
            "connected": self.connected,
            "connection_text": self.connection_text,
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
            "rms_g": self.dsp["rms_g"],
            "peak_g": self.dsp["peak_g"],
            "dom_freq": self.dsp["dom_freq"],
            "band_high": self.dsp["band_high"],
        }


class FleetCoordinator:
    """Thread-safe 10-tree state manager, alert log, and strict sequential demo cycle."""

    def __init__(
        self,
        mode: str,
        sample_rate: int,
        model_loaded: bool,
        slot_sec: float,
    ) -> None:
        self.lock = threading.RLock()
        self.mode = mode
        self.sample_rate = sample_rate
        self.model_loaded = model_loaded

        self.trees: Dict[str, TreeNodeState] = {}
        self.tree_order: List[str] = []
        for idx, cfg in enumerate(TREES_CONFIG):
            tid = str(cfg["tree_id"])
            stream_type = (
                "VIRTUAL"
                if (mode == "DEMO" or idx > 0)
                else "HARDWARE"
            )
            self.trees[tid] = TreeNodeState(cfg, idx, sample_rate, stream_type)
            self.tree_order.append(tid)

        self.selected_tree_id: str = "TREE-001"

        self.alert_log: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._last_log_times: Dict[Tuple[str, str], float] = {}

        # Sequential one-by-one demo cycle state
        self.cycle_pool: List[str] = (
            list(self.tree_order)
            if mode == "DEMO"
            else [tid for tid in self.tree_order if tid != "TREE-001"]
        )
        self.cycle_enabled: bool = mode == "DEMO"
        self.slot_sec: float = max(MIN_SLOT_SEC, float(slot_sec))
        self.active_idx: int = 0
        self.phase: str = "calm" if self.cycle_enabled else "idle"
        self.phase_started_at: float = time.monotonic()
        self.waiting_recovery: bool = False
        self._seed_virtual_trees()

    def _seed_virtual_trees(self) -> None:
        """Pre-seed 1s ambient wind window & FFT for all virtual trees at startup."""
        seed_rng = np.random.default_rng(101)
        for tid in self.tree_order:
            tree = self.trees[tid]
            if tree.stream_type != "VIRTUAL":
                continue
            for i in range(self.sample_rate):
                t = i / float(self.sample_rate)
                x, y, z = _synthesize_sample("normal", t, tree.index, seed_rng)
                tree.push_sample_unlocked(x, y, z)
            win = np.asarray(tree.window_buf, dtype=np.float64)
            vec, info = extract_features(win, sample_rate=self.sample_rate)
            pred_class, probs = _heuristic_predict(vec, self.sample_rate)
            mean_grav = np.mean(win / LSB_PER_G, axis=0)
            tree.apply_inference_unlocked(
                pred_class, probs, info, mean_grav, float(self.sample_rate)
            )
            tree.suppress_alerts = False

    def _slot_durations(self) -> Tuple[float, float, float]:
        calm_sec = max(1.0, round(self.slot_sec * 0.15, 2))
        recover_sec = max(1.2, round(self.slot_sec * 0.20, 2))
        threat_sec = max(3.0, round(self.slot_sec - calm_sec - recover_sec, 2))
        return calm_sec, threat_sec, recover_sec

    def _record_alert_unlocked(self, candidate: Optional[Dict[str, Any]], now: float) -> None:
        if not candidate:
            return
        key = (candidate["tree_id"], candidate["event"])
        last_t = self._last_log_times.get(key, 0.0)
        if (now - last_t) >= ALERT_COOLDOWN_SEC:
            entry = dict(candidate)
            entry["time"] = datetime.now().strftime("%H:%M:%S")
            self.alert_log.appendleft(entry)
            self._last_log_times[key] = now

    def _pool_all_safe_unlocked(self) -> bool:
        return all(self.trees[tid].alert_state == "SAFE" for tid in self.cycle_pool)

    def _fill_calm_window_unlocked(self, tree: TreeNodeState) -> None:
        """Reset a virtual tree's buffer immediately to calm ambient baseline."""
        tree.suppress_alerts = True
        tree.reset_to_safe_unlocked()
        tree.window_buf.clear()
        tree.waveform_buf.clear()
        tree.ema_gravity = None
        for i in range(self.sample_rate):
            t = i / float(self.sample_rate)
            sway = 0.015 * math.sin(2.0 * math.pi * 1.1 * t + tree.index * 0.7)
            tree.push_sample_unlocked(
                sway * LSB_PER_G,
                0.6 * sway * LSB_PER_G,
                (1.0 + 0.7 * sway) * LSB_PER_G,
            )

    def advance_cycle_and_get_targets(self, now: float) -> Dict[str, str]:
        """Step sequential cycle state machine and return per-virtual-tree signal mode."""
        with self.lock:
            targets: Dict[str, str] = {}
            for tid, tree in self.trees.items():
                if tree.stream_type == "VIRTUAL":
                    targets[tid] = "normal"

            # Manual override takes temporary precedence on a virtual tree
            manual_active = False
            for tid, tree in self.trees.items():
                if tree.stream_type == "VIRTUAL" and tree.manual_sim_event is not None:
                    manual_active = True
                    targets[tid] = tree.manual_sim_event
                    tree.suppress_alerts = False

            if manual_active:
                return targets

            if not self.cycle_enabled or not self.cycle_pool:
                self.phase = "idle"
                for tid in self.cycle_pool:
                    self.trees[tid].suppress_alerts = False
                return targets

            calm_sec, threat_sec, recover_sec = self._slot_durations()
            active_tid = self.cycle_pool[self.active_idx]
            active_tree = self.trees[active_tid]
            elapsed = now - self.phase_started_at

            if self.phase == "idle":
                self.phase = "calm"
                self.phase_started_at = now
                elapsed = 0.0

            if self.phase == "calm":
                for tid in self.cycle_pool:
                    self.trees[tid].suppress_alerts = False
                if elapsed >= calm_sec and self._pool_all_safe_unlocked():
                    self.phase = "threat"
                    self.phase_started_at = now
                    targets[active_tid] = CYCLE_SIGNATURES.get(active_tid, "sawing")
                return targets

            if self.phase == "threat":
                for tid in self.cycle_pool:
                    if tid == active_tid:
                        self.trees[tid].suppress_alerts = False
                    else:
                        self.trees[tid].suppress_alerts = True
                targets[active_tid] = CYCLE_SIGNATURES.get(active_tid, "sawing")
                if elapsed >= threat_sec:
                    self.phase = "recover"
                    self.phase_started_at = now
                    active_tree.suppress_alerts = True
                    active_tree.reset_to_safe_unlocked()
                    targets[active_tid] = "normal"
                return targets

            # recover phase
            for tid in self.cycle_pool:
                self.trees[tid].suppress_alerts = True
                if self.trees[tid].alert_state != "SAFE":
                    self.trees[tid].reset_to_safe_unlocked()
            if elapsed >= recover_sec and self._pool_all_safe_unlocked():
                self.active_idx = (self.active_idx + 1) % len(self.cycle_pool)
                self.phase = "calm"
                self.phase_started_at = now
                for tid in self.cycle_pool:
                    self.trees[tid].suppress_alerts = False
            return targets

    def get_cycle_dict_unlocked(self, now: float) -> Dict[str, Any]:
        calm_sec, threat_sec, recover_sec = self._slot_durations()
        total = len(self.cycle_pool)
        active_tid = self.cycle_pool[self.active_idx] if total else None
        next_tid = (
            self.cycle_pool[(self.active_idx + 1) % total] if total else None
        )
        event_type = CYCLE_SIGNATURES.get(active_tid or "", "normal") if self.cycle_enabled else "none"

        elapsed = now - self.phase_started_at
        if not self.cycle_enabled:
            rem = 0.0
        elif self.phase == "calm":
            rem = max(0.0, (calm_sec - elapsed) + threat_sec + recover_sec)
        elif self.phase == "threat":
            rem = max(0.0, (threat_sec - elapsed) + recover_sec)
        elif self.phase == "recover":
            rem = max(0.0, recover_sec - elapsed)
        else:
            rem = self.slot_sec

        return {
            "enabled": self.cycle_enabled,
            "active_tree_id": active_tid,
            "active_index": (self.active_idx + 1) if total else 0,
            "total_trees": total,
            "phase": self.phase if self.cycle_enabled else "idle",
            "event_type": event_type,
            "next_tree_id": next_tid,
            "seconds_remaining": round(rem, 1),
            "slot_sec": round(self.slot_sec, 1),
        }

    def push_hardware_sample(self, x: float, y: float, z: float) -> None:
        with self.lock:
            self.trees["TREE-001"].push_sample_unlocked(x, y, z)

    def set_hardware_connection(
        self, connected: bool, text: str, achieved_hz: float = 0.0
    ) -> None:
        with self.lock:
            t = self.trees["TREE-001"]
            t.connected = connected
            t.connection_text = text
            t.achieved_hz = round(float(achieved_hz), 1)

    def get_hardware_window(self) -> Optional[np.ndarray]:
        with self.lock:
            t = self.trees["TREE-001"]
            if len(t.window_buf) < self.sample_rate:
                return None
            return np.asarray(t.window_buf, dtype=np.float64)

    def update_tree_inference(
        self,
        tree_id: str,
        pred_class: str,
        probs: Dict[str, float],
        info: Dict[str, Any],
        mean_gravity_g: np.ndarray,
        achieved_hz: float,
    ) -> None:
        now = time.monotonic()
        with self.lock:
            tree = self.trees[tree_id]
            candidate = tree.apply_inference_unlocked(
                pred_class, probs, info, mean_gravity_g, achieved_hz
            )
            self._record_alert_unlocked(candidate, now)

    def push_virtual_batch_and_snapshot(
        self, samples_by_tree: Dict[str, List[Tuple[float, float, float]]]
    ) -> None:
        with self.lock:
            for tid, pts in samples_by_tree.items():
                tree = self.trees[tid]
                for x, y, z in pts:
                    tree.push_sample_unlocked(x, y, z)

    def get_virtual_windows(self) -> List[Tuple[str, np.ndarray]]:
        with self.lock:
            out: List[Tuple[str, np.ndarray]] = []
            for tid in self.tree_order:
                tree = self.trees[tid]
                if tree.stream_type == "VIRTUAL" and len(tree.window_buf) >= self.sample_rate:
                    out.append((tid, np.asarray(tree.window_buf, dtype=np.float64)))
            return out

    def apply_virtual_inference_batch(
        self,
        updates: List[Tuple[str, str, Dict[str, float], Dict[str, Any], np.ndarray]],
        achieved_hz: float,
    ) -> None:
        now = time.monotonic()
        with self.lock:
            for tid, pred_class, probs, info, mean_grav in updates:
                tree = self.trees[tid]
                tree.connected = True
                candidate = tree.apply_inference_unlocked(
                    pred_class, probs, info, mean_grav, achieved_hz
                )
                self._record_alert_unlocked(candidate, now)

    def handle_cycle_command(
        self, action: Optional[str], slot_sec: Optional[float]
    ) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            if slot_sec is not None:
                self.slot_sec = max(MIN_SLOT_SEC, float(slot_sec))

            if action in ("pause", "resume", "toggle", "next"):
                # Clear manual sim overrides when controlling auto-cycle
                for tid in self.cycle_pool:
                    self.trees[tid].manual_sim_event = None

            if action == "pause" or (action == "toggle" and self.cycle_enabled):
                self.cycle_enabled = False
                self.phase = "idle"
                for tid in self.cycle_pool:
                    self._fill_calm_window_unlocked(self.trees[tid])
                    self.trees[tid].suppress_alerts = False
            elif action == "resume" or (action == "toggle" and not self.cycle_enabled):
                self.cycle_enabled = True
                self.phase = "calm"
                self.phase_started_at = now
                for tid in self.cycle_pool:
                    self._fill_calm_window_unlocked(self.trees[tid])
                    self.trees[tid].suppress_alerts = False
            elif action == "next" and self.cycle_pool:
                curr_tid = self.cycle_pool[self.active_idx]
                self._fill_calm_window_unlocked(self.trees[curr_tid])
                self.active_idx = (self.active_idx + 1) % len(self.cycle_pool)
                next_tid = self.cycle_pool[self.active_idx]
                for tid in self.cycle_pool:
                    self.trees[tid].suppress_alerts = tid != next_tid
                self.cycle_enabled = True
                self.phase = "threat"
                self.phase_started_at = now

            return self.get_cycle_dict_unlocked(now)

    def simulate_tree(self, tree_id: str, event: str) -> Tuple[bool, str]:
        if tree_id not in self.trees:
            return False, f"Unknown tree_id '{tree_id}'"
        with self.lock:
            tree = self.trees[tree_id]
            if tree.stream_type == "HARDWARE":
                return False, f"{tree_id} is on HARDWARE serial mode; cannot inject virtual simulation"

            if event == "normal":
                tree.manual_sim_event = None
                self._fill_calm_window_unlocked(tree)
                tree.suppress_alerts = False
                return True, f"Cleared manual simulation on {tree_id}"

            if event not in ("sawing", "axe", "tamper"):
                return False, f"Unsupported event '{event}'"

            # Pause auto-cycle and clear any other virtual alerts for mutual exclusion
            self.cycle_enabled = False
            self.phase = "idle"
            for tid, node in self.trees.items():
                if node.stream_type == "VIRTUAL":
                    node.manual_sim_event = None
                    if tid != tree_id:
                        self._fill_calm_window_unlocked(node)
                        node.suppress_alerts = False

            tree.suppress_alerts = False
            tree.manual_sim_event = event
            return True, f"Injected '{event}' simulation on {tree_id}"

    def request_calibration(self, tree_id: str = "TREE-001") -> bool:
        with self.lock:
            tree = self.trees.get(tree_id)
            if tree is None:
                return False
            tree.recalibrate_requested = True
            tree.tamper = False
            tree.tilt_angle = 0.0
            if tree.alert_state == "TAMPER":
                tree.alert_state = "SAFE"
                tree.alert_label = "TILT BASELINE RECALIBRATED"
                tree.alert_active = False
            return True

    def acknowledge_tree(self, tree_id: str = "TREE-001") -> bool:
        now = time.monotonic()
        with self.lock:
            tree = self.trees.get(tree_id)
            if tree is None:
                return False
            tree.manual_sim_event = None
            tree.threat_streak = 0
            tree.tamper = False
            tree.alert_active = False
            tree.alert_state = "SAFE"
            tree.alert_label = "ALERT ACKNOWLEDGED — MONITORING RESUMED"
            if tree.stream_type == "VIRTUAL":
                self._fill_calm_window_unlocked(tree)

            if (
                self.cycle_enabled
                and self.cycle_pool
                and self.cycle_pool[self.active_idx] == tree_id
                and self.phase == "threat"
            ):
                tree.suppress_alerts = True
                self.phase = "recover"
                self.phase_started_at = now
            return True

    def _fleet_snapshot_unlocked(self) -> Tuple[List[Dict[str, Any]], Dict[str, int], bool]:
        fleet: List[Dict[str, Any]] = []
        counts = {"total": 0, "safe": 0, "monitoring": 0, "alert": 0, "tamper": 0, "online": 0}
        any_alert = False
        for tid in self.tree_order:
            t = self.trees[tid]
            summary = t.to_summary_dict_unlocked()
            fleet.append(summary)
            counts["total"] += 1
            if t.connected:
                counts["online"] += 1
            st = t.alert_state.lower()
            if st in counts:
                counts[st] += 1
            if t.alert_active:
                any_alert = True
        return fleet, counts, any_alert

    def to_status_dict(self, requested_tree_id: Optional[str] = None) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            tid = requested_tree_id if requested_tree_id in self.trees else self.selected_tree_id
            if tid not in self.trees:
                tid = "TREE-001"
            self.selected_tree_id = tid
            t = self.trees[tid]
            fleet, counts, any_alert = self._fleet_snapshot_unlocked()

            return {
                "connected": t.connected,
                "connection_text": t.connection_text,
                "mode": self.mode,
                "model_loaded": self.model_loaded,
                "sample_rate": self.sample_rate,
                "achieved_hz": t.achieved_hz,
                "prediction": t.prediction,
                "confidence": t.confidence,
                "probabilities": dict(t.probabilities),
                "alert_state": t.alert_state,
                "alert_label": t.alert_label,
                "alert_active": t.alert_active,
                "threat_streak": t.threat_streak,
                "tilt_angle": t.tilt_angle,
                "tamper": t.tamper,
                "dsp": dict(t.dsp),
                "waveform": list(t.waveform_buf),
                "fft_freqs": list(t.fft_freqs),
                "fft_power": list(t.fft_power),
                "alert_log": list(self.alert_log),
                "tree": dict(t.config, source=t.source, stream_type=t.stream_type),
                "selected_tree_id": tid,
                "fleet": fleet,
                "fleet_counts": counts,
                "any_alert_active": any_alert,
                "gateway": dict(GATEWAY),
                "demo_cycle": self.get_cycle_dict_unlocked(now),
            }

    def to_trees_payload(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            fleet, counts, any_alert = self._fleet_snapshot_unlocked()
            return {
                "plot_label": "YIT Campus Plot — Thodar, Moodbidri",
                "center": {"lat": 13.04475, "lon": 74.97804},
                "gateway": dict(GATEWAY),
                "trees": fleet,
                "fleet_counts": counts,
                "any_alert_active": any_alert,
                "demo_cycle": self.get_cycle_dict_unlocked(now),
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

    axe_score = 0.0
    saw_score = 0.0
    normal_score = 1.2

    if peak_dyn > 0.72 and crest > 4.0:
        axe_score = 2.8 + min(2.2, peak_dyn) + 0.45 * max(0.0, crest - 4.0)
    elif peak_dyn > 0.55 and crest > 3.8 and band_high > 0.002:
        axe_score = 1.8

    if band_high > 0.004 and (high_low_ratio > 1.2 or dom_freq >= high_freq_floor):
        saw_score = 2.6 + min(2.4, band_high * 80.0)
        if crest <= 4.0:
            saw_score += 0.8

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


def _predict_single_window(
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


def _synthesize_sample(
    sig_mode: str,
    sim_t: float,
    tree_idx: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float]:
    """Generate one raw LSB (x, y, z) sample for ambient, sawing, axe, or tamper."""
    phase_off = tree_idx * 0.75
    freq_var = 1.0 + 0.08 * ((tree_idx % 5) - 2)
    amp_var = 0.018 + 0.004 * (tree_idx % 4)
    noise = rng.normal(0.0, 0.004, size=3)

    if sig_mode == "sawing":
        stroke = 0.55 + 0.45 * math.sin(2.0 * math.pi * 1.6 * sim_t)
        saw_sig = (
            0.34 * math.sin(2.0 * math.pi * 55.0 * sim_t)
            + 0.22 * math.sin(2.0 * math.pi * 78.0 * sim_t)
            + 0.09 * math.sin(2.0 * math.pi * 18.0 * sim_t)
        ) * stroke
        ax = saw_sig + 0.025 * rng.normal()
        ay = 0.75 * saw_sig + 0.025 * rng.normal()
        az = 1.0 + 0.45 * saw_sig + 0.025 * rng.normal()
    elif sig_mode == "axe":
        strike_t = sim_t % 1.1
        if strike_t < 0.26:
            env = 1.65 * math.exp(-16.0 * strike_t)
            burst = env * math.sin(2.0 * math.pi * 65.0 * strike_t)
            ax = burst + 0.04 * rng.normal()
            ay = 0.8 * burst + 0.04 * rng.normal()
            az = 1.0 + 0.6 * burst + 0.04 * rng.normal()
        else:
            ax = 0.015 * math.sin(2.0 * math.pi * 1.3 * sim_t + phase_off) + noise[0]
            ay = noise[1]
            az = 1.0 + noise[2]
    elif sig_mode == "tamper":
        # Shift gravity vector smoothly to ~38 deg tilt with mild jostle
        tilt_rad = math.radians(38.0)
        jostle = 0.025 * math.sin(2.0 * math.pi * 2.4 * sim_t)
        ax = math.sin(tilt_rad) + jostle + noise[0]
        ay = 0.5 * jostle + noise[1]
        az = math.cos(tilt_rad) + 0.4 * jostle + noise[2]
    else:
        # Distinct ambient wind sway (< 3 Hz) per tree
        f_wind = 1.1 * freq_var
        sway = amp_var * math.sin(2.0 * math.pi * f_wind * sim_t + phase_off)
        ax = sway + noise[0]
        ay = 0.6 * sway + noise[1]
        az = 1.0 + 0.75 * sway + noise[2]

    return (ax * LSB_PER_G, ay * LSB_PER_G, az * LSB_PER_G)


def _get_windows_bt_names() -> Dict[str, str]:
    """Read paired Windows Bluetooth device names keyed by uppercase MAC."""
    names: Dict[str, str] = {}
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Services\BTHPORT\Parameters\Devices"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as key:
            idx = 0
            while True:
                try:
                    mac = winreg.EnumKey(key, idx)
                    idx += 1
                    with winreg.OpenKey(key, mac) as dkey:
                        try:
                            raw, _ = winreg.QueryValueEx(dkey, "Name")
                            if isinstance(raw, bytes):
                                name = raw.rstrip(b"\x00").decode("utf-8", "ignore")
                            else:
                                name = str(raw)
                            names[mac.upper()] = name
                        except FileNotFoundError:
                            pass
                except OSError:
                    break
    except Exception:
        pass
    return names


def resolve_serial_port(requested_port: str) -> Tuple[str, str]:
    """Resolve 'auto' to an attached USB Arduino or Outgoing ChandanRakshak BT port."""
    if requested_port and requested_port.lower() != "auto":
        return requested_port, requested_port

    ports = list(serial.tools.list_ports.comports())
    bt_names = _get_windows_bt_names()

    # 1. Prefer directly attached USB Arduino ports (Uno 2341:0043 or CH340 1A86:7523)
    for p in ports:
        hwid = (p.hwid or "").upper()
        desc = (p.description or "").upper()
        if "VID:PID=2341:" in hwid or "VID:PID=1A86:7523" in hwid or "CH340" in desc or "USB SERIAL" in desc:
            return p.device, f"{p.device} (USB)"

    # 2. Look for Outgoing Bluetooth SPP matching ChandanRakshak / HC-05
    bt_outgoing: List[Tuple[int, str, str]] = []
    for p in ports:
        hwid = (p.hwid or "").upper()
        desc = (p.description or "").upper()
        if "BTHENUM" not in hwid and "BLUETOOTH" not in desc:
            continue
        if "000000000000" in hwid:
            continue  # Skip Windows Incoming SPP server ports
        dev_name = next((n for mac, n in bt_names.items() if mac in hwid), "")
        lname = dev_name.lower()
        priority = 0 if ("chandan" in lname or "hc-05" in lname or "hc05" in lname or "sylvaguard" in lname) else 1
        bt_outgoing.append((priority, p.device, dev_name or "Bluetooth SPP"))

    if bt_outgoing:
        bt_outgoing.sort(key=lambda item: item[0])
        _, dev, label = bt_outgoing[0]
        return dev, f"{dev} ({label})"

    return "COM9", "COM9 (default)"


def serial_worker(
    coordinator: FleetCoordinator,
    port: str,
    baud: int,
    sample_rate: int,
    model_bundle: Optional[Dict[str, Any]],
    stop_event: threading.Event,
) -> None:
    """Continuously stream ADXL345 CSV data from serial/BT COM port for TREE-001."""
    while not stop_event.is_set():
        ser: Optional[serial.Serial] = None
        active_port, port_label = resolve_serial_port(port)
        is_bt = "BLUETOOTH" in port_label.upper() or "CHANDAN" in port_label.upper() or "HC-05" in port_label.upper()
        if not is_bt:
            for p in serial.tools.list_ports.comports():
                if p.device == active_port and "BLUETOOTH" in (p.description or "").upper():
                    is_bt = True
                    break
        silent_grace_s = 12.0 if is_bt else 5.0
        try:
            coordinator.set_hardware_connection(
                False, f"Opening {port_label} @ {baud} baud..."
            )
            ser = serial.Serial(active_port, baud, timeout=0.25)
            if not is_bt:
                time.sleep(2.2)
                ser.reset_input_buffer()
            coordinator.set_hardware_connection(
                False, f"Port {port_label} open @ {baud} — waiting for sensor stream...", 0.0
            )

            rate_t0 = time.monotonic()
            rate_samples = 0
            achieved_hz = 0.0
            last_infer_t = time.monotonic()
            last_valid_t = time.monotonic()
            ever_received = False
            bad_lines = 0
            rx_buf = bytearray()
            discarded_partial = not is_bt

            while not stop_event.is_set():
                chunk = ser.read(ser.in_waiting or 1)
                now = time.monotonic()

                if not chunk:
                    idle_s = now - last_valid_t
                    if not ever_received and idle_s >= silent_grace_s:
                        coordinator.set_hardware_connection(
                            False,
                            f"No data on {port_label} @ {baud} (check D0/D1 wiring, HC-05 baud=57600, or power). Retrying...",
                            0.0,
                        )
                        break
                    if ever_received and idle_s >= 5.0:
                        coordinator.set_hardware_connection(
                            False,
                            f"Stream stalled on {port_label} ({idle_s:.0f}s silent). Reconnecting...",
                            0.0,
                        )
                        break
                    continue

                rx_buf.extend(chunk)
                while b"\n" in rx_buf:
                    nl_idx = rx_buf.index(b"\n")
                    raw_line = bytes(rx_buf[: nl_idx + 1])
                    del rx_buf[: nl_idx + 1]

                    if not discarded_partial:
                        # Drop first partial line instead of calling PurgeComm on Bluetooth SPP
                        discarded_partial = True
                        continue

                    if any(b > 127 for b in raw_line):
                        bad_lines += 1
                        if not ever_received and bad_lines >= 15:
                            coordinator.set_hardware_connection(
                                False,
                                f"Garbled bytes on {port_label} @ {baud} — check HC-05 AT+UART={baud},0,0!",
                                0.0,
                            )
                            bad_lines = 0
                        continue

                    line = raw_line.decode("ascii", errors="ignore").strip()
                    if not line:
                        continue

                    if line.startswith("READY"):
                        ever_received = True
                        last_valid_t = now
                        coordinator.set_hardware_connection(
                            True, f"Streaming ({line}) on {port_label}", achieved_hz
                        )
                        continue
                    if line.startswith("ERR"):
                        last_valid_t = now
                        coordinator.set_hardware_connection(
                            False, f"Sensor error on {port_label}: {line}", 0.0
                        )
                        continue

                    parts = line.split(",")
                    if len(parts) != 3:
                        bad_lines += 1
                        continue
                    try:
                        x = float(int(parts[0]))
                        y = float(int(parts[1]))
                        z = float(int(parts[2]))
                    except ValueError:
                        bad_lines += 1
                        continue

                    if not ever_received:
                        ever_received = True
                        coordinator.set_hardware_connection(
                            True, f"Streaming ({port_label} @ {baud} baud)", achieved_hz
                        )
                    last_valid_t = now
                    bad_lines = 0

                    coordinator.push_hardware_sample(x, y, z)
                    rate_samples += 1

                    dt_rate = now - rate_t0
                    if dt_rate >= 1.0:
                        achieved_hz = rate_samples / dt_rate
                        rate_t0 = now
                        rate_samples = 0
                        coordinator.set_hardware_connection(
                            True, f"Streaming ({port_label} @ {baud} baud)", achieved_hz
                        )

                    if (now - last_infer_t) >= 0.5:
                        last_infer_t = now
                        window = coordinator.get_hardware_window()
                        if window is not None:
                            pred, probs, info, mean_grav = _predict_single_window(
                                window, sample_rate, model_bundle
                            )
                            coordinator.update_tree_inference(
                                "TREE-001", pred, probs, info, mean_grav, achieved_hz
                            )

        except serial.SerialException as exc:
            coordinator.set_hardware_connection(
                False, f"Serial disconnected ({port_label}): {exc}. Retrying in 3s...", 0.0
            )
            stop_event.wait(3.0)
        except Exception as exc:
            coordinator.set_hardware_connection(
                False, f"Stream error ({port_label}): {exc}. Retrying in 3s...", 0.0
            )
            stop_event.wait(3.0)
        finally:
            if ser is not None and ser.is_open:
                try:
                    ser.close()
                except Exception:
                    pass
        if not stop_event.is_set() and is_bt:
            # Give HC-05 / Windows BT stack time to drop RFCOMM cleanly before reopening
            stop_event.wait(2.5)


def virtual_fleet_worker(
    coordinator: FleetCoordinator,
    sample_rate: int,
    model_bundle: Optional[Dict[str, Any]],
    stop_event: threading.Event,
) -> None:
    """Drive all VIRTUAL tree streams with one vectorized batch inference call per 0.5s."""
    rng = np.random.default_rng(17)
    start_wall = time.monotonic()
    emitted_samples = 0
    last_infer_t = start_wall
    rate_t0 = start_wall
    rate_samples = 0
    achieved_hz = float(sample_rate)

    # Track per-tree phase timing relative to start of its current signal mode
    prev_modes: Dict[str, str] = {}
    mode_start_t: Dict[str, float] = {}

    while not stop_event.is_set():
        now = time.monotonic()
        target_samples = int((now - start_wall) * sample_rate)
        to_emit = min(sample_rate, max(0, target_samples - emitted_samples))

        if to_emit > 0:
            targets = coordinator.advance_cycle_and_get_targets(now)
            batch_samples: Dict[str, List[Tuple[float, float, float]]] = {
                tid: [] for tid in targets
            }
            for tid, mode_name in targets.items():
                if prev_modes.get(tid) != mode_name:
                    prev_modes[tid] = mode_name
                    mode_start_t[tid] = emitted_samples / float(sample_rate)

            for _ in range(to_emit):
                sim_t = emitted_samples / float(sample_rate)
                for tid, mode_name in targets.items():
                    tree_idx = coordinator.trees[tid].index
                    local_t = sim_t - mode_start_t.get(tid, 0.0)
                    sig_t = local_t if mode_name == "axe" else sim_t
                    batch_samples[tid].append(
                        _synthesize_sample(mode_name, sig_t, tree_idx, rng)
                    )
                emitted_samples += 1
                rate_samples += 1

            coordinator.push_virtual_batch_and_snapshot(batch_samples)

        now = time.monotonic()
        dt_rate = now - rate_t0
        if dt_rate >= 1.0:
            achieved_hz = rate_samples / dt_rate
            rate_t0 = now
            rate_samples = 0

        if (now - last_infer_t) >= 0.5:
            last_infer_t = now
            windows = coordinator.get_virtual_windows()
            if windows:
                feature_list: List[np.ndarray] = []
                info_list: List[Dict[str, Any]] = []
                mean_grav_list: List[np.ndarray] = []
                tids: List[str] = []

                for tid, win in windows:
                    vec, info = extract_features(win, sample_rate=sample_rate)
                    feature_list.append(vec)
                    info_list.append(info)
                    mean_grav_list.append(np.mean(win / LSB_PER_G, axis=0))
                    tids.append(tid)

                updates: List[
                    Tuple[str, str, Dict[str, float], Dict[str, Any], np.ndarray]
                ] = []

                if model_bundle is not None:
                    clf = model_bundle["model"]
                    x_batch = np.vstack(feature_list)
                    probs_batch = clf.predict_proba(x_batch)
                    cls_labels = [str(c) for c in clf.classes_]
                    for idx, tid in enumerate(tids):
                        probs = {cls: 0.0 for cls in CLASSES}
                        for cls_name, p in zip(cls_labels, probs_batch[idx]):
                            probs[cls_name] = float(p)
                        pred_class = max(probs, key=lambda k: probs[k])
                        updates.append(
                            (tid, pred_class, probs, info_list[idx], mean_grav_list[idx])
                        )
                else:
                    for idx, tid in enumerate(tids):
                        pred_class, probs = _heuristic_predict(
                            feature_list[idx], sample_rate
                        )
                        updates.append(
                            (tid, pred_class, probs, info_list[idx], mean_grav_list[idx])
                        )

                coordinator.apply_virtual_inference_batch(updates, achieved_hz)

        stop_event.wait(0.015)


def _demo_bundle_is_calibrated(bundle: Dict[str, Any], sample_rate: int) -> bool:
    """Verify loaded model separates canonical demo sawing & axe signals (>=0.60)."""
    clf = bundle.get("model")
    if clf is None:
        return False
    rng = np.random.default_rng(42)
    cls_labels = [str(c) for c in clf.classes_]
    for sig_mode in ("sawing", "axe"):
        pts = [
            _synthesize_sample(sig_mode, i / float(sample_rate), 0, rng)
            for i in range(sample_rate)
        ]
        vec, _ = extract_features(np.asarray(pts, dtype=np.float64), sample_rate)
        raw_probs = clf.predict_proba(vec.reshape(1, -1))[0]
        probs = {c: float(p) for c, p in zip(cls_labels, raw_probs)}
        if probs.get(sig_mode, 0.0) < CONFIDENCE_THRESHOLD:
            return False
    return True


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


COORDINATOR: Optional[FleetCoordinator] = None


@app.route("/")
def index() -> str:
    return render_template("index.html", tree=TREE_CONFIG)


@app.route("/api/status")
def api_status():
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    req_tid = request.args.get("tree_id")
    return jsonify(COORDINATOR.to_status_dict(req_tid))


@app.route("/api/trees")
def api_trees():
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    return jsonify(COORDINATOR.to_trees_payload())


@app.route("/api/demo/cycle", methods=["POST"])
def api_demo_cycle():
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    body = request.get_json(silent=True) or {}
    action = body.get("action")
    slot_sec_raw = body.get("slot_sec")
    slot_sec: Optional[float] = None
    if slot_sec_raw is not None:
        try:
            slot_sec = float(slot_sec_raw)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid slot_sec"}), 400
    cycle_state = COORDINATOR.handle_cycle_command(action, slot_sec)
    return jsonify({"status": "ok", "demo_cycle": cycle_state})


@app.route("/api/trees/<tree_id>/simulate", methods=["POST"])
def api_tree_simulate(tree_id: str):
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    body = request.get_json(silent=True) or {}
    event = str(body.get("event") or body.get("type") or body.get("mode") or "normal").lower()
    ok, msg = COORDINATOR.simulate_tree(tree_id, event)
    if not ok:
        return jsonify({"status": "error", "message": msg}), 400
    return jsonify({"status": "ok", "message": msg})


@app.route("/api/trees/<tree_id>/acknowledge", methods=["POST"])
def api_tree_acknowledge(tree_id: str):
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    if not COORDINATOR.acknowledge_tree(tree_id):
        return jsonify({"status": "error", "message": f"Unknown tree '{tree_id}'"}), 404
    return jsonify({"status": "ok", "message": f"Alert acknowledged on {tree_id}"})


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    body = request.get_json(silent=True) or {}
    tid = str(request.args.get("tree_id") or body.get("tree_id") or "TREE-001")
    if not COORDINATOR.request_calibration(tid):
        return jsonify({"status": "error", "message": f"Unknown tree '{tid}'"}), 404
    return jsonify({"status": "ok", "message": f"Tilt baseline marked for recalibration on {tid}"})


@app.route("/api/acknowledge", methods=["POST"])
def api_acknowledge():
    if COORDINATOR is None:
        return jsonify({"error": "Monitor not initialized"}), 503
    body = request.get_json(silent=True) or {}
    tid = str(request.args.get("tree_id") or body.get("tree_id") or "TREE-001")
    if not COORDINATOR.acknowledge_tree(tid):
        return jsonify({"status": "error", "message": f"Unknown tree '{tid}'"}), 404
    return jsonify({"status": "ok", "message": f"Alert acknowledged on {tid}"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Smart Anti-Poaching 10-tree vibration classifier & dashboard."
    )
    parser.add_argument(
        "--port",
        default="auto",
        help="Serial/Bluetooth port (default: auto-detect USB Arduino or ChandanRakshak-T1 BT)",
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
        help="Run built-in 10-tree sequential demo simulator instead of reading serial port",
    )
    parser.add_argument(
        "--demo-slot-sec",
        type=float,
        default=12.0,
        help="Seconds per tree slot in sequential demo cycle (default: 12.0, min: 6.0)",
    )
    return parser.parse_args()


def main() -> int:
    global COORDINATOR

    args = parse_args()
    if args.rate <= 0:
        print("Error: --rate must be positive.", file=sys.stderr)
        return 1

    slot_sec = max(MIN_SLOT_SEC, float(args.demo_slot_sec))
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
    elif args.demo and not _demo_bundle_is_calibrated(model_bundle, args.rate):
        print(
            f"[WARN] '{args.model}' did not separate demo sawing/axe reference signatures (>= {CONFIDENCE_THRESHOLD}); "
            "falling back to spectral heuristic for --demo virtual streams until retrained.",
            file=sys.stderr,
        )
        model_bundle = None

    mode = "DEMO" if args.demo else "LIVE"
    COORDINATOR = FleetCoordinator(
        mode=mode,
        sample_rate=args.rate,
        model_loaded=model_bundle is not None,
        slot_sec=slot_sec,
    )

    stop_event = threading.Event()
    workers: List[threading.Thread] = []

    virt_worker = threading.Thread(
        target=virtual_fleet_worker,
        args=(COORDINATOR, args.rate, model_bundle, stop_event),
        daemon=True,
    )
    virt_worker.start()
    workers.append(virt_worker)

    if not args.demo:
        hw_worker = threading.Thread(
            target=serial_worker,
            args=(COORDINATOR, args.port, args.baud, args.rate, model_bundle, stop_event),
            daemon=True,
        )
        hw_worker.start()
        workers.append(hw_worker)

    print(
        f"Starting Anti-Poaching 10-Tree Dashboard ({mode} mode @ {args.rate} Hz, "
        f"slot={slot_sec:.1f}s) on http://0.0.0.0:5000"
    )
    try:
        # debug=False & use_reloader=False prevents spawning a second process locking COM9
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    finally:
        stop_event.set()
        for w in workers:
            w.join(timeout=2.0)

    return 0


if __name__ == "__main__":
    sys.exit(main())
