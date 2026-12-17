"""Train Random Forest vibration classifier from labeled ADXL345 CSV recordings."""

import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from features import FEATURE_NAMES, extract_features


CLASSES = ("normal", "sawing", "axe")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Random Forest model on vibration CSV recordings."
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=200,
        help="Sample rate in Hz matching training recordings (default: 200)",
    )
    parser.add_argument(
        "--out",
        default="model.joblib",
        help="Output model bundle path (default: model.joblib)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional root data directory containing normal/, sawing/, axe/ (default: data/)",
    )
    return parser.parse_args()


def _resolve_data_dir(explicit: str | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    cwd_data = Path.cwd() / "data"
    if cwd_data.exists():
        return cwd_data
    return Path(__file__).resolve().parent / "data"


def _load_csv_xyz(csv_path: Path) -> np.ndarray:
    rows: List[List[float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                if len(row) >= 4:
                    # Expected format: t_ms, x, y, z
                    vals = [float(row[1]), float(row[2]), float(row[3])]
                elif len(row) == 3:
                    vals = [float(row[0]), float(row[1]), float(row[2])]
                else:
                    continue
                rows.append(vals)
            except ValueError:
                # Skip header or malformed rows
                continue
    if not rows:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _window_recording(
    xyz: np.ndarray, sample_rate: int
) -> List[np.ndarray]:
    win_size = sample_rate
    stride = max(1, sample_rate // 2)
    if len(xyz) < win_size:
        return []
    features: List[np.ndarray] = []
    for start in range(0, len(xyz) - win_size + 1, stride):
        window = xyz[start : start + win_size]
        vec, _ = extract_features(window, sample_rate=sample_rate)
        features.append(vec)
    return features


def load_dataset(
    data_dir: Path, sample_rate: int
) -> Tuple[Dict[str, List[Tuple[Path, np.ndarray]]]]:
    """Load windowed features grouped by class and source CSV file."""
    class_files: Dict[str, List[Tuple[Path, np.ndarray]]] = {}
    for cls in CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Missing data directory for class '{cls}': {cls_dir}"
            )
        csv_paths = sorted(cls_dir.glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(
                f"No CSV recordings found in {cls_dir}. "
                f"Run collect_data.py --label {cls} first."
            )

        loaded_files: List[Tuple[Path, np.ndarray]] = []
        for path in csv_paths:
            xyz = _load_csv_xyz(path)
            vecs = _window_recording(xyz, sample_rate)
            if not vecs:
                print(
                    f"Warning: skipping {path.name} (only {len(xyz)} samples, "
                    f"need >= {sample_rate}).",
                    file=sys.stderr,
                )
                continue
            loaded_files.append((path, np.vstack(vecs)))

        if not loaded_files:
            raise ValueError(
                f"Class '{cls}' has CSV files in {cls_dir}, but none contain at least "
                f"{sample_rate} samples (1 second at {sample_rate} Hz)."
            )
        class_files[cls] = loaded_files

    return (class_files,)


def split_dataset(
    class_files: Dict[str, List[Tuple[Path, np.ndarray]]],
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split by file per class when >=2 files exist per class, else stratified windows."""
    min_files = min(len(files) for files in class_files.values())

    if min_files >= 2:
        rng = np.random.default_rng(random_state)
        x_train_parts: List[np.ndarray] = []
        y_train_parts: List[np.ndarray] = []
        x_test_parts: List[np.ndarray] = []
        y_test_parts: List[np.ndarray] = []

        print("Using leak-free group-by-file split (75/25 per class):")
        for cls in CLASSES:
            files = list(class_files[cls])
            indices = np.arange(len(files))
            rng.shuffle(indices)
            n_test = max(1, int(round(0.25 * len(files))))
            n_test = min(n_test, len(files) - 1)
            test_idx = set(indices[:n_test].tolist())

            train_files = [files[i] for i in range(len(files)) if i not in test_idx]
            test_files = [files[i] for i in range(len(files)) if i in test_idx]

            x_tr = np.vstack([arr for _, arr in train_files])
            x_te = np.vstack([arr for _, arr in test_files])
            x_train_parts.append(x_tr)
            y_train_parts.append(np.full(len(x_tr), cls, dtype=object))
            x_test_parts.append(x_te)
            y_test_parts.append(np.full(len(x_te), cls, dtype=object))

            print(
                f"  {cls:7s}: {len(train_files)} train file(s) ({len(x_tr)} win) | "
                f"{len(test_files)} test file(s) ({len(x_te)} win)"
            )

        return (
            np.vstack(x_train_parts),
            np.vstack(x_test_parts),
            np.concatenate(y_train_parts),
            np.concatenate(y_test_parts),
        )

    print(
        "Note: At least one class has only 1 CSV file; falling back to stratified "
        "75/25 window split. Overlapping 50% windows between train and test may "
        "cause leakage—record >= 2 separate runs per class for stricter evaluation."
    )
    x_all_parts: List[np.ndarray] = []
    y_all_parts: List[np.ndarray] = []
    for cls in CLASSES:
        cls_arr = np.vstack([arr for _, arr in class_files[cls]])
        x_all_parts.append(cls_arr)
        y_all_parts.append(np.full(len(cls_arr), cls, dtype=object))

    x_all = np.vstack(x_all_parts)
    y_all = np.concatenate(y_all_parts)
    return train_test_split(
        x_all, y_all, test_size=0.25, stratify=y_all, random_state=random_state
    )


def main() -> int:
    args = parse_args()
    if args.rate <= 0:
        print("Error: --rate must be positive.", file=sys.stderr)
        return 1

    data_dir = _resolve_data_dir(args.data_dir)
    print(f"Loading dataset from {data_dir} at {args.rate} Hz...")
    (class_files,) = load_dataset(data_dir, args.rate)

    x_train, x_test, y_train, y_test = split_dataset(class_files, random_state=42)

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nHold-out Accuracy: {acc * 100:.2f}% ({len(y_test)} test windows)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=list(CLASSES), zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=list(CLASSES))
    print("Confusion Matrix (rows=true, cols=pred):")
    header = "          " + " ".join(f"{c:>8s}" for c in CLASSES)
    print(header)
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:>9s} " + " ".join(f"{val:8d}" for val in row))

    print("\nFeature Importances:")
    importances = sorted(
        zip(FEATURE_NAMES, clf.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    for name, score in importances:
        print(f"  {name:18s}: {score:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": clf,
        "sample_rate": args.rate,
        "classes": list(clf.classes_),
        "feature_names": list(FEATURE_NAMES),
    }
    joblib.dump(bundle, out_path)
    print(f"\nSaved model bundle to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
