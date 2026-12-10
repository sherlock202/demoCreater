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


def test_speed_and_key_are_limited(tmp_path: Path):
    _tone(tmp_path / "tone.wav")
    with pytest.raises(ValueError):
        extract_file(tmp_path / "tone.wav", speed=3)
    with pytest.raises(ValueError):
        extract_file(tmp_path / "tone.wav", semitones=-13)
