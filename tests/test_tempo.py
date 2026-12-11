"""Tempo and key controls. Separation itself stays on the classic backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.audio_factory import band_energy, sine
from vocal_extractor.audio_io import read_audio, write_audio
from vocal_extractor.pipeline import extract_file

pedalboard = pytest.importorskip("pedalboard")


def _tone(path: Path) -> int:
    sample_rate = 44100
    tone = sine(sample_rate, 440.0, seconds=1.0, amplitude=0.4)
    write_audio(path, np.column_stack((tone, tone)), sample_rate)
    return sample_rate


def test_half_speed_doubles_length_and_octave_down_lowers_pitch(tmp_path: Path):
    sample_rate = _tone(tmp_path / "tone.wav")
    result = extract_file(tmp_path / "tone.wav", speed=0.5, semitones=-12)

    loaded, loaded_rate = read_audio(result.vocals)
    assert loaded_rate == sample_rate
    assert sample_rate * 1.7 < loaded.shape[0] < sample_rate * 2.3
    assert band_energy(loaded[:, 0], loaded_rate, 220.0) > band_energy(loaded[:, 0], loaded_rate, 440.0) * 4


def test_male_timbre_keeps_pitch_and_darkens_the_voice():
    sample_rate = 44100
    count = sample_rate
    time = np.arange(count, dtype=np.float64) / sample_rate
    tone = np.zeros(count, dtype=np.float64)
    for harmonic in range(1, 24):
        tone += (0.55 / harmonic) * np.sin(2 * np.pi * 220.0 * harmonic * time)
    tone *= 0.4 / np.max(np.abs(tone))
    audio = np.column_stack((tone, tone)).astype(np.float32)

    from vocal_extractor.separate import _shift_formants_toward_male

    male = _shift_formants_toward_male(audio, sample_rate)

    assert abs(male.shape[0] - count) < int(0.08 * sample_rate)
    assert _centroid(male[:, 0], sample_rate) < _centroid(audio[:, 0], sample_rate) * 0.92
    assert band_energy(male[:, 0], sample_rate, 220.0) > band_energy(male[:, 0], sample_rate, 110.0)


def _centroid(mono: np.ndarray, sample_rate: int) -> float:
    window = np.hanning(mono.shape[0])
    spectrum = np.abs(np.fft.rfft(mono * window))
    frequencies = np.fft.rfftfreq(mono.shape[0], d=1.0 / sample_rate)
    weight = float(np.sum(spectrum))
    if weight <= 0:
        return 0.0
    return float(np.sum(frequencies * spectrum) / weight)


def test_speed_and_key_are_limited(tmp_path: Path):
    _tone(tmp_path / "tone.wav")
    with pytest.raises(ValueError):
        extract_file(tmp_path / "tone.wav", speed=3)
    with pytest.raises(ValueError):
        extract_file(tmp_path / "tone.wav", semitones=-13)
