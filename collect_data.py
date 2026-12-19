"""Collect labeled 3-axis vibration CSV recordings from Arduino Uno over serial."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import serial
import serial.tools.list_ports


VALID_LABELS = ("normal", "sawing", "axe")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record labeled ADXL345 vibration data from Arduino serial stream."
    )
    parser.add_argument(
        "--port",
        default="COM9",
        help="Serial port connected to Arduino Uno (default: COM9)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=57600,
        help="Serial baud rate (default: 57600; 9600 for default HC-05)",
    )
    parser.add_argument(
        "--label",
        required=True,
        choices=VALID_LABELS,
        help="Activity class label (normal, sawing, axe)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Recording duration in seconds (default: 30)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.duration <= 0:
        print("Error: --duration must be positive.", file=sys.stderr)
        return 1

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "data" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"run_{timestamp}.csv"

    ser = None
    try:
        is_bt = any(
            p.device == args.port and "BLUETOOTH" in (p.description or "").upper()
            for p in serial.tools.list_ports.comports()
        )
        print(f"Opening {args.port} at {args.baud} baud...")
        ser = serial.Serial(args.port, args.baud, timeout=0.25)

        if not is_bt:
            # Wait for Arduino Uno auto-reset on USB serial open
            time.sleep(2.2)
            ser.reset_input_buffer()

        print(f"Prepare '{args.label}' vibration activity.")
        for sec in (3, 2, 1):
            print(f"Recording starts in {sec}...", flush=True)
            time.sleep(1.0)

        # Drain samples buffered during countdown without PurgeComm on Bluetooth SPP
        if is_bt:
            while ser.in_waiting > 0:
                ser.read(ser.in_waiting)
        else:
            ser.reset_input_buffer()
        print(f"Recording '{args.label}' for {args.duration:.1f}s -> {out_path}")

        sample_count = 0
        warned_sensor_err = False
        rx_buf = bytearray()
        discarded_partial = False
        start_time = time.perf_counter()

        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_ms", "x", "y", "z"])

            while True:
                elapsed = time.perf_counter() - start_time
                if elapsed >= args.duration:
                    break

                chunk = ser.read(ser.in_waiting or 1)
                if not chunk:
                    continue

                rx_buf.extend(chunk)
                while b"\n" in rx_buf:
                    if (time.perf_counter() - start_time) >= args.duration:
                        break
                    nl_idx = rx_buf.index(b"\n")
                    raw_line = bytes(rx_buf[: nl_idx + 1])
                    del rx_buf[: nl_idx + 1]

                    if not discarded_partial:
                        discarded_partial = True
                        continue

                    line = raw_line.decode("ascii", errors="ignore").strip()
                    if not line:
                        continue

                    if line.startswith("READY"):
                        print(f"[Arduino] {line}")
                        continue
                    if line.startswith("ERR"):
                        if not warned_sensor_err:
                            print(f"[Arduino Warning] {line}", file=sys.stderr)
                            warned_sensor_err = True
                        continue

                    parts = line.split(",")
                    if len(parts) != 3:
                        continue

                    try:
                        x = int(parts[0])
                        y = int(parts[1])
                        z = int(parts[2])
                    except ValueError:
                        continue

                    t_ms = int((time.perf_counter() - start_time) * 1000.0)
                    writer.writerow([t_ms, x, y, z])
                    sample_count += 1

                    if sample_count % 200 == 0:
                        now_elapsed = max(1e-6, time.perf_counter() - start_time)
                        achieved_hz = sample_count / now_elapsed
                        print(
                            f"  [{now_elapsed:5.1f}s / {args.duration:.1f}s] "
                            f"Samples: {sample_count} | Rate: {achieved_hz:.1f} Hz",
                            flush=True,
                        )

        total_elapsed = max(1e-6, time.perf_counter() - start_time)
        final_hz = sample_count / total_elapsed
        if sample_count == 0:
            out_path.unlink(missing_ok=True)
            print(
                f"Error: 0 valid x,y,z samples received on {args.port} @ {args.baud} baud.\n"
                "Verify arduino_vibration_stream.ino is uploaded to the Arduino Uno, "
                "ADXL345 is wired to 3.3V/GND/A4/A5, and the baud rate matches.",
                file=sys.stderr,
            )
            return 1

        print(
            f"Done. Saved {sample_count} samples in {total_elapsed:.2f}s "
            f"({final_hz:.1f} Hz) to {out_path}"
        )
        return 0

    except serial.SerialException as exc:
        print(
            f"Serial error on {args.port}: {exc}\n"
            "Make sure the Arduino IDE Serial Monitor/Plotter is closed and the port is correct.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(f"\nRecording interrupted by user. Saved partial data to {out_path}")
        return 0
    finally:
        if ser is not None and ser.is_open:
            ser.close()


if __name__ == "__main__":
    sys.exit(main())
