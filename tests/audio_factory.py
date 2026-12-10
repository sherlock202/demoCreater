"""Small synthetic tones for the test suite."""

from __future__ import annotations

import numpy as np


def sine(sample_rate: int, frequency: float, seconds: float = 1.0, amplitude: float = 0.5) -> np.ndarray:
    count = int(sample_rate * seconds)
    time = np.arange(count, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def band_energy(mono: np.ndarray, sample_rate: int, frequency: float, width: float = 30.0) -> float:
    signal = np.asarray(mono, dtype=np.float64)
    window = np.hanning(signal.shape[0])
    spectrum = np.fft.rfft(signal * window)
    bins = np.fft.rfftfreq(signal.shape[0], d=1.0 / sample_rate)
    mask = np.abs(bins - frequency) <= width
    if not np.any(mask):
        return 0.0
    return float(np.sum(np.abs(spectrum[mask]) ** 2))
