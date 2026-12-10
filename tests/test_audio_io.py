"""Tests for WAV and MP3 read/write."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.audio_factory import sine
from vocal_extractor.audio_io import read_audio, write_audio


def test_wav_roundtrip(tmp_path: Path):
    sample_rate = 16000
    left = sine(sample_rate, 440.0, seconds=0.25, amplitude=0.5)
    right = sine(sample_rate, 440.0, seconds=0.25, amplitude=0.25)
    audio = np.column_stack((left, right))
    path = tmp_path / "tone.wav"

    write_audio(path, audio, sample_rate)
    loaded, loaded_rate = read_audio(path)

    assert loaded_rate == sample_rate
    assert loaded.shape == audio.shape
    assert np.max(np.abs(loaded - audio)) < 2e-4


def test_mp3_with_non_ascii_filename(tmp_path: Path):
    sample_rate = 44100
    tone = sine(sample_rate, 440.0, seconds=0.3, amplitude=0.4)
    stereo = np.column_stack((tone, tone))
    path = tmp_path / "关于希望.mp3"

    write_audio(path, stereo, sample_rate, bitrate=128)
    loaded, loaded_rate = read_audio(path)

    assert loaded_rate == sample_rate
    assert loaded.shape[1] == 2
    assert float(np.sqrt(np.mean(np.square(loaded)))) > 0.05


def test_mp3_roundtrip_keeps_energy_and_rate(tmp_path: Path):
    sample_rate = 44100
    tone = sine(sample_rate, 440.0, seconds=1.0, amplitude=0.4)
    stereo = np.column_stack((tone, tone))
    path = tmp_path / "tone.mp3"

    write_audio(path, stereo, sample_rate, bitrate=192)
    loaded, loaded_rate = read_audio(path)

    assert loaded_rate == sample_rate
    assert loaded.shape[1] == 2
    assert float(np.sqrt(np.mean(np.square(loaded)))) > 0.05


def test_rejects_unknown_extension(tmp_path: Path):
    with pytest.raises(ValueError):
        write_audio(tmp_path / "notes.txt", np.zeros(16, dtype=np.float32), 16000)
    with pytest.raises(ValueError):
        read_audio(tmp_path / "notes.flac")


def test_missing_wav_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_audio(tmp_path / "missing.wav")


def test_mp3_bitrate_is_validated(tmp_path: Path):
    tone = sine(44100, 440.0, seconds=0.2)
    with pytest.raises(ValueError):
        write_audio(tmp_path / "too-low.mp3", tone, 44100, bitrate=8)
