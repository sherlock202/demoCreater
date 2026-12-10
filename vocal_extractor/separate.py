"""Estimate vocals from the center of a stereo mix.

Vocals in a typical mix sit near the center. This module keeps that mid signal,
tapers energy below about 120 Hz so centered bass stays with the accompaniment,
and tapers energy above about 8 kHz. The instrumental estimate is the original
mix with that vocal estimate removed.

Mono input is duplicated to stereo and then run through the same band limit, so
the result is a vocal-range emphasis rather than a true stereo split.
"""

from __future__ import annotations

import numpy as np

HIGHPASS_HZ = 120.0
LOWPASS_HZ = 8000.0
_MIN_FFT_SAMPLES = 8


def extract_vocals(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vocals, instrumental)`` as float32 arrays shaped ``(frames, 2)``."""
    if sample_rate <= 0:
        raise ValueError("サンプルレートは正の値である必要があります。")

    stereo = _as_stereo(samples)
    if stereo.size and not np.isfinite(stereo).all():
        raise ValueError("音声データに無効な値が含まれています。")
    if stereo.shape[0] == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, empty

    left = stereo[:, 0].astype(np.float64, copy=False)
    right = stereo[:, 1].astype(np.float64, copy=False)
    mid = (left + right) * 0.5
    vocals_mono = _band_limit(mid, sample_rate)
    vocals = np.column_stack((vocals_mono, vocals_mono))
    instrumental = np.column_stack((left - vocals_mono, right - vocals_mono))
    return _limit_peak(vocals), _limit_peak(instrumental)


def _as_stereo(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    if audio.ndim != 2:
        raise ValueError("音声データは 1 次元または 2 次元である必要があります。")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return np.ascontiguousarray(audio, dtype=np.float32)


def _band_limit(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    signal = np.asarray(mono, dtype=np.float64)
    if signal.size < _MIN_FFT_SAMPLES:
        return signal.astype(np.float32)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.shape[0], d=1.0 / sample_rate)
    weights = _band_weights(freqs, sample_rate)
    limited = np.fft.irfft(spectrum * weights, n=signal.shape[0])
    return limited.astype(np.float32)


def _band_weights(freqs: np.ndarray, sample_rate: int) -> np.ndarray:
    weights = np.ones(freqs.shape, dtype=np.float64)
    nyquist = sample_rate / 2.0
    if nyquist <= 1.0:
        return weights

    highpass = min(HIGHPASS_HZ, nyquist * 0.25)
    if highpass > 1.0:
        start = highpass * 0.5
        end = min(highpass * 1.5, nyquist * 0.9)
        if end > start:
            weights[freqs < start] = 0.0
            fade = (freqs >= start) & (freqs < end)
            phase = (freqs[fade] - start) / (end - start)
            weights[fade] = 0.5 - 0.5 * np.cos(np.pi * phase)

    lowpass = min(LOWPASS_HZ, nyquist * 0.95)
    if lowpass < nyquist:
        start = lowpass
        end = min(lowpass * 1.2, nyquist * 0.99)
        if end <= start:
            weights[freqs > start] = 0.0
        else:
            weights[freqs > end] = 0.0
            fade = (freqs >= start) & (freqs <= end)
            phase = (freqs[fade] - start) / (end - start)
            weights[fade] *= 0.5 + 0.5 * np.cos(np.pi * phase)
    return weights


def _limit_peak(audio: np.ndarray, peak: float = 0.99) -> np.ndarray:
    if audio.size == 0:
        return audio.astype(np.float32)
    maximum = float(np.max(np.abs(audio)))
    if maximum > peak:
        audio = audio * (peak / maximum)
    return np.ascontiguousarray(audio, dtype=np.float32)
