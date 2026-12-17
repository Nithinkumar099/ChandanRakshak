"""DSP and feature extraction for ADXL345 3-axis vibration windows."""

from typing import Dict, List, Tuple

import numpy as np

LSB_PER_G = 256.0

FEATURE_NAMES: List[str] = [
    "rms_dyn",
    "peak_dyn",
    "crest_factor",
    "var_dyn",
    "zcr",
    "dom_freq",
    "band_low_lt5",
    "band_mid_5_30",
    "band_high_30_100",
    "high_low_ratio",
    "axis_rms_max",
]


def _compress_spectrum(
    freqs: np.ndarray, amplitudes: np.ndarray, target_bins: int = 40
) -> Tuple[List[float], List[float]]:
    """Compress positive FFT bins into ~40 bins while preserving spectral peaks."""
    if len(freqs) == 0:
        return [], []
    if len(freqs) <= target_bins:
        return (
            [round(float(f), 2) for f in freqs],
            [round(float(a), 6) for a in amplitudes],
        )

    freq_chunks = np.array_split(freqs, target_bins)
    amp_chunks = np.array_split(amplitudes, target_bins)
    out_freqs = [round(float(np.mean(fc)), 2) for fc in freq_chunks if len(fc) > 0]
    out_amps = [round(float(np.max(ac)), 6) for ac in amp_chunks if len(ac) > 0]
    return out_freqs, out_amps


def extract_features(
    window_xyz: np.ndarray, sample_rate: int = 200
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Extract time-domain and FFT spectral features from an (N, 3) raw LSB window.

    Returns (feature_vector, info_dict) where feature_vector matches FEATURE_NAMES.
    """
    arr = np.asarray(window_xyz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected window shape (N, 3), got {arr.shape}")

    n = arr.shape[0]
    if n < 4 or sample_rate <= 0:
        zeros = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        return zeros, {
            "rms_g": 0.0,
            "peak_g": 0.0,
            "dom_freq": 0.0,
            "band_high": 0.0,
            "fft_freqs": [],
            "fft_power": [],
        }

    # Convert raw counts to g and isolate dynamic vibration from gravity DC
    xyz_g = arr / LSB_PER_G
    mag = np.linalg.norm(xyz_g, axis=1)
    mag_dyn = mag - np.mean(mag)
    xyz_dyn = xyz_g - np.mean(xyz_g, axis=0)

    rms_dyn = float(np.sqrt(np.mean(mag_dyn ** 2)))
    peak_dyn = float(np.max(np.abs(mag_dyn)))
    crest_factor = float(peak_dyn / (rms_dyn + 1e-9)) if peak_dyn > 0.0 else 0.0
    var_dyn = float(np.var(mag_dyn))

    # Zero-crossing rate normalized per sample transition [0, 1]
    crossings = np.sum((mag_dyn[:-1] * mag_dyn[1:]) < 0.0)
    zcr = float(crossings / max(1, n - 1))

    axis_rms_max = float(np.max(np.sqrt(np.mean(xyz_dyn ** 2, axis=0))))

    # Apply Hann window + real FFT for one-sided power spectral density (g^2 / Hz)
    hann = np.hanning(n)
    win_energy = float(np.sum(hann ** 2))
    if win_energy <= 1e-12:
        win_energy = float(n)
    win_sum = float(np.sum(hann))
    if win_sum <= 1e-12:
        win_sum = float(n)

    fft_vals = np.fft.rfft(mag_dyn * hann)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))

    psd = (np.abs(fft_vals) ** 2) / (float(sample_rate) * win_energy)
    if len(psd) > 2:
        if n % 2 == 0:
            psd[1:-1] *= 2.0
        else:
            psd[1:] *= 2.0
    elif len(psd) == 2 and n % 2 != 0:
        psd[1:] *= 2.0

    df = float(sample_rate) / float(n)

    # Ignore DC bin 0 for dominant frequency
    if len(freqs) > 1 and float(np.max(psd[1:])) > 1e-12:
        dom_idx = 1 + int(np.argmax(psd[1:]))
        dom_freq = float(freqs[dom_idx])
    else:
        dom_freq = 0.0

    # Adaptive frequency bands for 200 Hz USB vs 50 Hz Bluetooth mode
    high_min = 30.0 if sample_rate >= 80 else 12.0
    high_max = min(100.0, float(sample_rate) / 2.0)

    low_mask = (freqs > 0.0) & (freqs < 5.0)
    mid_mask = (freqs >= 5.0) & (freqs < high_min)
    high_mask = (freqs >= high_min) & (freqs <= high_max)

    band_low = float(np.sum(psd[low_mask]) * df)
    band_mid = float(np.sum(psd[mid_mask]) * df)
    band_high = float(np.sum(psd[high_mask]) * df)
    high_low_ratio = float(band_high / (band_low + 1e-6))

    vec = np.array(
        [
            rms_dyn,
            peak_dyn,
            crest_factor,
            var_dyn,
            zcr,
            dom_freq,
            band_low,
            band_mid,
            band_high,
            high_low_ratio,
            axis_rms_max,
        ],
        dtype=np.float64,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    # Amplitude spectrum (g) for positive bins compressed to ~40 bins for UI plotting
    pos_freqs = freqs[1:]
    pos_amp = (2.0 / win_sum) * np.abs(fft_vals[1:])
    pos_amp = np.nan_to_num(pos_amp, nan=0.0, posinf=0.0, neginf=0.0)
    fft_freqs, fft_power = _compress_spectrum(pos_freqs, pos_amp, target_bins=40)

    info_dict: Dict[str, object] = {
        "rms_g": round(float(vec[0]), 5),
        "peak_g": round(float(vec[1]), 5),
        "dom_freq": round(float(vec[5]), 2),
        "band_high": round(float(vec[8]), 6),
        "fft_freqs": fft_freqs,
        "fft_power": fft_power,
    }
    return vec, info_dict
