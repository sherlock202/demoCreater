"""Tests for center-channel vocal extraction."""

from __future__ import annotations

import numpy as np
import pytest

from tests.audio_factory import band_energy, sine
from vocal_extractor.separate import extract_vocals


def test_center_vocal_is_kept_and_side_energy_is_rejected():
    sample_rate = 44100
    center = sine(sample_rate, 440.0)
    side = sine(sample_rate, 2000.0)
    stereo = np.column_stack((center + side, center - side))

    vocals, instrumental = extract_vocals(stereo, sample_rate)

    vocal = vocals[:, 0]
    accompaniment = instrumental[:, 0]
    assert band_energy(vocal, sample_rate, 440.0) > band_energy(vocal, sample_rate, 2000.0) * 20
    assert band_energy(accompaniment, sample_rate, 2000.0) > band_energy(accompaniment, sample_rate, 440.0) * 10


def test_centered_bass_stays_with_the_instrumental():
    sample_rate = 44100
    bass = sine(sample_rate, 60.0, amplitude=0.8)
    vocal = sine(sample_rate, 440.0, amplitude=0.4)
    stereo = np.column_stack((bass + vocal, bass + vocal))

    vocals, instrumental = extract_vocals(stereo, sample_rate)

    vocal_track = vocals[:, 0]
    instrumental_track = instrumental[:, 0]
    assert band_energy(vocal_track, sample_rate, 440.0) > band_energy(vocal_track, sample_rate, 60.0) * 20
    assert band_energy(instrumental_track, sample_rate, 60.0) > band_energy(vocal_track, sample_rate, 60.0) * 10


def test_mono_input_returns_dual_mono_stereo():
    sample_rate = 16000
    mono = sine(sample_rate, 440.0, seconds=0.5)
    vocals, instrumental = extract_vocals(mono, sample_rate)
    assert vocals.shape == (mono.shape[0], 2)
    assert instrumental.shape == vocals.shape
    assert np.allclose(vocals[:, 0], vocals[:, 1])


def test_extra_channels_are_ignored():
    sample_rate = 16000
    left = sine(sample_rate, 440.0, seconds=0.5)
    right = sine(sample_rate, 440.0, seconds=0.5, amplitude=0.25)
    extra = sine(sample_rate, 880.0, seconds=0.5)
    multi = np.column_stack((left, right, extra))

    vocals, instrumental = extract_vocals(multi, sample_rate)
    expected_vocals, expected_instrumental = extract_vocals(multi[:, :2], sample_rate)

    assert np.allclose(vocals, expected_vocals, atol=1e-5)
    assert np.allclose(instrumental, expected_instrumental, atol=1e-5)


def test_low_sample_rate_does_not_crash():
    sample_rate = 8000
    tone = sine(sample_rate, 400.0, seconds=0.5)
    vocals, instrumental = extract_vocals(np.column_stack((tone, tone)), sample_rate)
    assert vocals.shape == (tone.shape[0], 2)
    assert instrumental.shape == vocals.shape


def test_empty_audio_stays_empty():
    vocals, instrumental = extract_vocals(np.zeros((0, 2), dtype=np.float32), 44100)
    assert vocals.shape == (0, 2)
    assert instrumental.shape == (0, 2)


def test_peak_is_limited():
    sample_rate = 16000
    hot = sine(sample_rate, 440.0, seconds=0.5, amplitude=1.5)
    vocals, instrumental = extract_vocals(np.column_stack((hot, hot)), sample_rate)
    assert float(np.max(np.abs(vocals))) <= 0.99 + 1e-6
    assert float(np.max(np.abs(instrumental))) <= 0.99 + 1e-6


def test_invalid_sample_rate_and_non_finite_values():
    audio = np.zeros((32, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        extract_vocals(audio, 0)
    audio[0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_vocals(audio, 44100)
