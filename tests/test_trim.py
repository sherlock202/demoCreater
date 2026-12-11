"""Tests for trimming the intro before the vocal starts."""

from __future__ import annotations

import numpy as np

from tests.audio_factory import sine
from vocal_extractor.trim import trim_until_vocals, vocal_onset_sample, vocal_slice_ranges


def test_leading_silence_is_removed_from_both_stems():
    sample_rate = 16000
    silence = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
    tone = sine(sample_rate, 440.0, seconds=1.0, amplitude=0.5)
    vocal = np.concatenate((silence, tone))
    vocals = np.column_stack((vocal, vocal))
    instrumental = np.full_like(vocals, 0.2)

    trimmed_vocals, trimmed_instrumental = trim_until_vocals(vocals, instrumental, sample_rate)

    assert trimmed_vocals.shape[0] == trimmed_instrumental.shape[0]
    assert trimmed_vocals.shape[0] < vocals.shape[0] - int(0.4 * sample_rate)
    head = trimmed_vocals[: int(0.35 * sample_rate), 0]
    assert float(np.sqrt(np.mean(head * head))) > 0.05


def _phrase_vocals(count: int, *, tone: float = 0.9, gap: float = 0.45):
    sample_rate = 16000
    parts: list[np.ndarray] = []
    for index in range(count):
        if index:
            parts.append(np.zeros(int(gap * sample_rate), dtype=np.float32))
        parts.append(sine(sample_rate, 440.0, seconds=tone, amplitude=0.5))
    vocal = np.concatenate(parts)
    return np.column_stack((vocal, vocal)), sample_rate


def test_four_sung_lines_stay_one_file():
    vocals, sample_rate = _phrase_vocals(4)
    assert vocal_slice_ranges(vocals, sample_rate) == [(0, vocals.shape[0])]


def test_trailing_line_shorter_than_ten_seconds_joins_the_previous():
    vocals, sample_rate = _phrase_vocals(5, tone=2.6, gap=0.45)
    assert vocal_slice_ranges(vocals, sample_rate) == [(0, vocals.shape[0])]


def test_eight_sung_lines_make_two_files():
    vocals, sample_rate = _phrase_vocals(8, tone=2.6, gap=0.45)
    ranges = vocal_slice_ranges(vocals, sample_rate)
    assert len(ranges) == 2
    assert all(end - start >= int(10 * sample_rate) for start, end in ranges)


def test_slice_shorter_than_ten_seconds_joins_the_next():
    sample_rate = 16000
    parts: list[np.ndarray] = []
    for seconds in (6.0, 6.0, 12.0):
        if parts:
            parts.append(np.zeros(int(1.4 * sample_rate), dtype=np.float32))
        parts.append(sine(sample_rate, 440.0, seconds=seconds, amplitude=0.5))
    vocals = np.column_stack((np.concatenate(parts),) * 2)

    ranges = vocal_slice_ranges(vocals, sample_rate)

    assert len(ranges) == 2
    assert ranges[0][0] == 0
    assert all(end - start >= int(10 * sample_rate) for start, end in ranges)
    assert ranges[0][1] > int(12.5 * sample_rate)
    assert ranges[1][0] >= int(14.0 * sample_rate)


def test_gap_longer_than_one_second_splits():
    sample_rate = 16000
    first = sine(sample_rate, 440.0, seconds=11.0, amplitude=0.5)
    gap = np.zeros(int(1.4 * sample_rate), dtype=np.float32)
    second = sine(sample_rate, 440.0, seconds=11.0, amplitude=0.5)
    vocals = np.column_stack((np.concatenate((first, gap, second)),) * 2)

    ranges = vocal_slice_ranges(vocals, sample_rate)

    assert len(ranges) == 2
    assert ranges[0][0] == 0
    assert ranges[1][1] == vocals.shape[0]
    assert ranges[0][1] <= first.shape[0] + gap.shape[0]
    assert ranges[1][0] >= first.shape[0]
    assert all(end - start >= int(10 * sample_rate) for start, end in ranges)


def test_gap_of_one_second_stays_one_file():
    sample_rate = 16000
    first = sine(sample_rate, 440.0, seconds=0.8, amplitude=0.5)
    gap = np.zeros(sample_rate, dtype=np.float32)
    second = sine(sample_rate, 440.0, seconds=0.8, amplitude=0.5)
    vocals = np.column_stack((np.concatenate((first, gap, second)),) * 2)

    assert vocal_slice_ranges(vocals, sample_rate) == [(0, vocals.shape[0])]


def test_audio_that_already_starts_with_vocals_is_kept():
    sample_rate = 16000
    tone = sine(sample_rate, 440.0, seconds=1.0, amplitude=0.5)
    vocals = np.column_stack((tone, tone))

    assert vocal_onset_sample(vocals, sample_rate) == 0


def test_quiet_bump_before_the_main_vocal_is_skipped():
    sample_rate = 16000
    gap = np.zeros(int(1.0 * sample_rate), dtype=np.float32)
    bump = sine(sample_rate, 180.0, seconds=0.4, amplitude=0.05)
    pause = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
    singing = sine(sample_rate, 440.0, seconds=2.0, amplitude=0.45)
    vocal = np.concatenate((gap, bump, pause, singing))
    vocals = np.column_stack((vocal, vocal))

    start = vocal_onset_sample(vocals, sample_rate)
    singing_at = gap.shape[0] + bump.shape[0] + pause.shape[0]
    assert singing_at - int(0.2 * sample_rate) <= start < singing_at
