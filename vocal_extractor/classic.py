"""Signal-processing vocal estimate, used when the local model is not selected.

Estimate vocals with a stereo, harmonic soft mask.

Vocals in a typical mix sit near the center and last longer than drum hits.
Each time-frequency bin is kept in the vocal when it is centered and tonal,
and left in the instrumental when it is wide in the stereo image or percussive.
Energy below about 80 Hz stays with the instrumental, so centered bass and the
body of a kick drum are not treated as singing. The top end is kept, aside from
a gentle fade toward the Nyquist frequency.

Mono input is duplicated to stereo and run through the same mask.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter

_MIN_SAMPLES = 16
_HIGHPASS_START_HZ = 80.0
_HIGHPASS_END_HZ = 180.0
_LOWPASS_START_HZ = 12000.0
_LOWPASS_END_HZ = 16000.0
_CENTER_FLOOR = 0.40
_PERCUSSIVE_FLOOR = 0.22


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
    if stereo.shape[0] < _MIN_SAMPLES:
        instrumental = _limit_peak(stereo)
        return np.zeros_like(instrumental), instrumental

    left = stereo[:, 0].astype(np.float64, copy=False)
    right = stereo[:, 1].astype(np.float64, copy=False)
    nperseg, noverlap = _window_shape(left.shape[0], sample_rate)
    freqs, left_spec = _stft(left, sample_rate, nperseg, noverlap)
    _, right_spec = _stft(right, sample_rate, nperseg, noverlap)
    mask = _vocal_mask(left_spec, right_spec, freqs, sample_rate, nperseg)

    vocals_left = _istft(left_spec * mask, sample_rate, nperseg, noverlap, left.shape[0])
    vocals_right = _istft(right_spec * mask, sample_rate, nperseg, noverlap, right.shape[0])
    inst_left = _istft(left_spec * (1.0 - mask), sample_rate, nperseg, noverlap, left.shape[0])
    inst_right = _istft(right_spec * (1.0 - mask), sample_rate, nperseg, noverlap, right.shape[0])
    vocals = np.column_stack((vocals_left, vocals_right))
    instrumental = np.column_stack((inst_left, inst_right))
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


def _window_shape(length: int, sample_rate: int) -> tuple[int, int]:
    if sample_rate >= 32000:
        target = 2048
    elif sample_rate >= 12000:
        target = 1024
    else:
        target = 512
    nperseg = min(target, length)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(16, nperseg)
    if nperseg > length:
        nperseg = length if length % 2 == 0 else max(16, length - 1)
    noverlap = (nperseg * 3) // 4
    if noverlap >= nperseg:
        noverlap = nperseg // 2
    return nperseg, noverlap


def _stft(channel: np.ndarray, sample_rate: int, nperseg: int, noverlap: int) -> tuple[np.ndarray, np.ndarray]:
    freqs, _, spectrum = signal.stft(
        channel,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    return freqs, spectrum


def _istft(
    spectrum: np.ndarray,
    sample_rate: int,
    nperseg: int,
    noverlap: int,
    length: int,
) -> np.ndarray:
    _, audio = signal.istft(
        spectrum,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=True,
    )
    rendered = np.asarray(audio, dtype=np.float64)
    if rendered.shape[0] < length:
        rendered = np.pad(rendered, (0, length - rendered.shape[0]))
    return rendered[:length]


def _vocal_mask(
    left_spec: np.ndarray,
    right_spec: np.ndarray,
    freqs: np.ndarray,
    sample_rate: int,
    nperseg: int,
) -> np.ndarray:
    mid = (left_spec + right_spec) * 0.5
    side = (left_spec - right_spec) * 0.5
    magnitude = np.abs(mid)
    center = magnitude / (magnitude + np.abs(side) + 1e-8)
    harmonicity = _harmonicity(magnitude, sample_rate, nperseg)
    band = _vocal_band(freqs, sample_rate)[:, None]
    center_gate = np.clip((center - _CENTER_FLOOR) / (1.0 - _CENTER_FLOOR), 0.0, 1.0) ** 1.25
    tonal = _PERCUSSIVE_FLOOR + (1.0 - _PERCUSSIVE_FLOOR) * np.clip(harmonicity, 0.0, 1.0) ** 1.35
    mask = np.clip(center_gate * tonal * band, 0.0, 1.0)
    smooth = _odd_at_most(5, mask.shape[1])
    if smooth > 1:
        mask = uniform_filter(mask, size=(1, smooth), mode="nearest")
    return np.clip(mask, 0.0, 1.0)


def _harmonicity(magnitude: np.ndarray, sample_rate: int, nperseg: int) -> np.ndarray:
    """Separate sustained partials from short hits with median filters."""
    hop = max(nperseg // 4, 1)
    time_bins = _odd_at_most(int(round(0.18 * sample_rate / hop)), magnitude.shape[1])
    freq_bins = _odd_at_most(int(round(180.0 / (sample_rate / nperseg))), magnitude.shape[0])
    sustained = median_filter(magnitude, size=(1, time_bins), mode="nearest") if time_bins > 1 else magnitude
    transient = median_filter(magnitude, size=(freq_bins, 1), mode="nearest") if freq_bins > 1 else magnitude
    return sustained / (sustained + transient + 1e-8)


def _vocal_band(freqs: np.ndarray, sample_rate: int) -> np.ndarray:
    weights = np.ones(freqs.shape, dtype=np.float64)
    nyquist = sample_rate / 2.0
    if nyquist <= 1.0:
        return weights

    high_start = min(_HIGHPASS_START_HZ, nyquist * 0.12)
    high_end = min(_HIGHPASS_END_HZ, nyquist * 0.28)
    if high_end > high_start:
        weights[freqs < high_start] = 0.0
        fade = (freqs >= high_start) & (freqs < high_end)
        phase = (freqs[fade] - high_start) / (high_end - high_start)
        weights[fade] = 0.5 - 0.5 * np.cos(np.pi * phase)

    low_start = min(_LOWPASS_START_HZ, nyquist * 0.75)
    low_end = min(_LOWPASS_END_HZ, nyquist * 0.97)
    if low_end > low_start:
        weights[freqs > low_end] = 0.0
        fade = (freqs >= low_start) & (freqs <= low_end)
        phase = (freqs[fade] - low_start) / (low_end - low_start)
        weights[fade] *= 0.5 + 0.5 * np.cos(np.pi * phase)
    elif low_start < nyquist:
        weights[freqs > low_start] = 0.0
    return weights


def _odd_at_most(value: int, limit: int) -> int:
    if limit <= 1:
        return 1
    size = max(1, int(value))
    if size % 2 == 0:
        size += 1
    max_odd = limit if limit % 2 else limit - 1
    return max(1, min(size, max_odd))


def _limit_peak(audio: np.ndarray, peak: float = 0.99) -> np.ndarray:
    if audio.size == 0:
        return audio.astype(np.float32)
    maximum = float(np.max(np.abs(audio)))
    if maximum > peak:
        audio = audio * (peak / maximum)
    return np.ascontiguousarray(audio, dtype=np.float32)
