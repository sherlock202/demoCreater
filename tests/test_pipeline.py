"""Tests for file-level extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.audio_factory import band_energy, sine
from vocal_extractor.audio_io import read_audio, write_audio
from vocal_extractor.pipeline import default_instrumental_path, extract_file, join_segments


def test_extract_file_writes_default_vocal_wav(tmp_path: Path):
    sample_rate = 16000
    vocal = sine(sample_rate, 440.0, seconds=0.6, amplitude=0.5)
    side = sine(sample_rate, 2000.0, seconds=0.6, amplitude=0.5)
    source = tmp_path / "song.wav"
    write_audio(source, np.column_stack((vocal + side, vocal - side)), sample_rate)

    result = extract_file(source)

    assert result.vocals == tmp_path / "song_vocals.wav"
    assert result.instrumental is None
    assert result.sample_rate == sample_rate
    assert result.vocals.is_file()
    loaded, loaded_rate = read_audio(result.vocals)
    assert loaded_rate == sample_rate
    assert band_energy(loaded[:, 0], loaded_rate, 440.0) > band_energy(loaded[:, 0], loaded_rate, 2000.0) * 10


def test_extract_file_can_write_mp3_and_instrumental(tmp_path: Path):
    sample_rate = 44100
    vocal = sine(sample_rate, 440.0, seconds=1.0, amplitude=0.4)
    side = sine(sample_rate, 2000.0, seconds=1.0, amplitude=0.4)
    source = tmp_path / "song.wav"
    write_audio(source, np.column_stack((vocal + side, vocal - side)), sample_rate)
    vocal_out = tmp_path / "lead.mp3"
    instrumental_out = tmp_path / "band.mp3"

    result = extract_file(source, vocal_out, instrumental_path=instrumental_out, output_format="mp3")

    assert result.vocals == vocal_out
    assert result.instrumental == instrumental_out
    assert vocal_out.stat().st_size > 100
    assert instrumental_out.stat().st_size > 100


def test_default_instrumental_name_strips_vocals_suffix():
    assert default_instrumental_path("song_vocals.wav") == Path("song_instrumental.wav")
    assert default_instrumental_path("mix.mp3") == Path("mix_instrumental.mp3")


def test_join_segments_crossfades_the_boundary():
    sample_rate = 16000
    first = np.ones((sample_rate, 1), dtype=np.float32)
    second = np.full((sample_rate, 1), 0.25, dtype=np.float32)

    joined = join_segments([first, second], sample_rate)

    fade = int(0.05 * sample_rate)
    assert joined.shape == (2 * sample_rate - fade, 1)
    assert joined[sample_rate - fade - 1, 0] == 1
    assert 0.25 < float(joined[sample_rate - fade // 2, 0]) < 1
    assert joined[-1, 0] == 0.25


def test_extract_file_perfect_upload_writes_single_file(tmp_path: Path, monkeypatch):
    sample_rate = 16000
    vocal = sine(sample_rate, 440.0, seconds=1.2, amplitude=0.5)
    side = sine(sample_rate, 2000.0, seconds=1.2, amplitude=0.4)
    source = tmp_path / "song.wav"
    write_audio(source, np.column_stack((vocal + side, vocal - side)), sample_rate)
    monkeypatch.setattr(
        "vocal_extractor.pipeline.vocal_slice_ranges",
        lambda _audio, _sr: [(0, sample_rate // 2), (sample_rate // 2, sample_rate)],
    )

    out = tmp_path / "perfect.wav"
    result = extract_file(source, out, instrumental_path=tmp_path / "inst.wav")

    assert result.vocal_parts == (out,)
    assert result.vocals_joined is None
    assert out.is_file()
    assert not (tmp_path / "perfect_01.wav").exists()
    assert not (tmp_path / "perfect_joined.wav").exists()
    assert result.instrumental_parts == (tmp_path / "inst.wav",)
