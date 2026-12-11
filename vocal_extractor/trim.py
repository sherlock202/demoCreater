"""Drop the intro that has no singing, keeping both stems aligned."""

from __future__ import annotations

import numpy as np

_FRAME_SECONDS = 0.05
_HOP_SECONDS = 0.02
_SUSTAIN_SECONDS = 0.25
_PREROLL_SECONDS = 0.12
_TAIL_SECONDS = 0.25
_ACTIVE_PERCENTILE = 90.0
_THRESHOLD_RATIO = 0.35
_MIN_ACTIVE_RMS = 1e-4
_SPLIT_GAP_SECONDS = 1.0
_PHRASES_PER_SLICE = 4
_BREATH_DROP_DB = 14.0
_BREATH_HALF_SECONDS = 0.8
_BREATH_MIN_GAP_SECONDS = 1.15
_MIN_PHRASE_SECONDS = 0.45
_PHRASE_TARGET_SECONDS = 3.2
_PHRASE_MAX_SECONDS = 6.2
_OUTRO_KEEP_SECONDS = 1.5
_MIN_SLICE_SECONDS = 10.0


def trim_until_vocals(
    vocals: np.ndarray,
    instrumental: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove audio before the first sustained vocal, from both stems."""
    start = vocal_onset_sample(vocals, sample_rate)
    if start <= 0:
        return vocals, instrumental
    vocal_end = vocals.shape[0]
    instrumental_end = instrumental.shape[0]
    return vocals[start:vocal_end], instrumental[min(start, instrumental_end) : instrumental_end]


def vocal_onset_sample(vocals: np.ndarray, sample_rate: int) -> int:
    """Return the sample where singing starts, including a short lead-in."""
    levels, hop = _vocal_levels(vocals, sample_rate)
    if levels is None:
        return 0
    threshold = _vocal_threshold(levels)
    if threshold is None:
        return 0
    sustain = _sustain_frames(sample_rate, hop)
    for index in range(levels.shape[0] - sustain + 1):
        if float(np.min(levels[index : index + sustain])) >= threshold:
            preroll = int(_PREROLL_SECONDS * sample_rate)
            return max(0, index * hop - preroll)
    return 0


def vocal_slice_ranges(vocals: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
    """Split the vocal into numbered pieces of four sung lines.

    A line is singing between breaths. Four lines become one file. A pause
    longer than one second also starts a new piece. A piece shorter than ten
    seconds is joined to the following piece, and a short final piece is
    joined to the one before it. One piece keeps the whole buffer.
    """
    length = int(vocals.shape[0]) if getattr(vocals, "ndim", 0) else 0
    if length <= 0 or sample_rate <= 0:
        return []
    levels, hop = _vocal_levels(vocals, sample_rate)
    if levels is None:
        return [(0, length)]
    threshold = _vocal_threshold(levels)
    if threshold is None:
        return [(0, length)]

    islands = _singing_islands(levels, hop, sample_rate, threshold)
    if not islands:
        return [(0, length)]
    smooth = _smooth_levels(levels, hop, sample_rate)
    breaths = _breath_frames(smooth, hop, sample_rate, threshold)
    groups: list[list[tuple[int, int]]] = []
    for start, end in islands:
        phrases = _phrases_in_island(
            start,
            end,
            breaths,
            levels,
            smooth,
            hop,
            sample_rate,
            threshold,
        )
        for index in range(0, len(phrases), _PHRASES_PER_SLICE):
            groups.append(phrases[index : index + _PHRASES_PER_SLICE])
    if len(groups) <= 1:
        return [(0, length)]
    ranges = _groups_to_sample_ranges(groups, hop, sample_rate, length)
    return _merge_short_slices(ranges, sample_rate)


def _vocal_levels(vocals: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int] | tuple[None, int]:
    if sample_rate <= 0 or vocals.size == 0:
        return None, 1
    mono = np.asarray(vocals, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    frame = max(1, int(_FRAME_SECONDS * sample_rate))
    hop = max(1, int(_HOP_SECONDS * sample_rate))
    if mono.shape[0] < frame:
        return None, hop
    count = 1 + (mono.shape[0] - frame) // hop
    levels = np.empty(count, dtype=np.float64)
    for index in range(count):
        chunk = mono[index * hop : index * hop + frame]
        levels[index] = np.sqrt(np.mean(chunk * chunk))
    return levels, hop


def _vocal_threshold(levels: np.ndarray) -> float | None:
    active = float(np.percentile(levels, _ACTIVE_PERCENTILE))
    if active < _MIN_ACTIVE_RMS:
        return None
    return active * _THRESHOLD_RATIO


def _sustain_frames(sample_rate: int, hop: int) -> int:
    return max(1, int(round(_SUSTAIN_SECONDS * sample_rate / hop)))


def _smooth_levels(levels: np.ndarray, hop: int, sample_rate: int) -> np.ndarray:
    width = max(1, int(round(0.16 * sample_rate / hop)))
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(levels, kernel, mode="same")


def _singing_islands(
    levels: np.ndarray,
    hop: int,
    sample_rate: int,
    threshold: float,
) -> list[tuple[int, int]]:
    """Merge sustained singing when the pause is one second or shorter."""
    sustain = _sustain_frames(sample_rate, hop)
    regions: list[tuple[int, int]] = []
    index = 0
    while index < levels.shape[0]:
        if levels[index] < threshold:
            index += 1
            continue
        end = index + 1
        while end < levels.shape[0] and levels[end] >= threshold:
            end += 1
        if end - index >= sustain:
            regions.append((index, end))
        index = end
    if not regions:
        return []
    islands = [regions[0]]
    for start, end in regions[1:]:
        previous_start, previous_end = islands[-1]
        gap_seconds = (start - previous_end) * hop / sample_rate
        if gap_seconds > _SPLIT_GAP_SECONDS:
            islands.append((start, end))
        else:
            islands[-1] = (previous_start, end)
    return islands


def _breath_frames(
    smooth: np.ndarray,
    hop: int,
    sample_rate: int,
    threshold: float,
) -> list[int]:
    """Frame indexes where a singer takes a breath between lines."""
    half = max(1, int(round(_BREATH_HALF_SECONDS * sample_rate / hop)))
    min_sep = max(1, int(round(_BREATH_MIN_GAP_SECONDS * sample_rate / hop)))
    if smooth.shape[0] <= half * 2:
        return []
    candidates: list[tuple[int, float]] = []
    for index in range(half, smooth.shape[0] - half):
        window = smooth[index - half : index + half + 1]
        if smooth[index] > float(window.min()) + 1e-8:
            continue
        left = float(smooth[index - half : index].max())
        right = float(smooth[index + 1 : index + half + 1].max())
        peak = min(left, right)
        valley = float(smooth[index])
        if peak < threshold:
            continue
        drop_db = 20.0 * np.log10(peak / max(valley, 1e-8))
        if drop_db >= _BREATH_DROP_DB and valley <= max(0.10, peak * 0.30):
            candidates.append((index, drop_db))
    breaths: list[tuple[int, float]] = []
    for index, drop_db in candidates:
        if breaths and index - breaths[-1][0] < min_sep:
            if drop_db > breaths[-1][1]:
                breaths[-1] = (index, drop_db)
            continue
        breaths.append((index, drop_db))
    return [index for index, _drop in breaths]


def _phrases_in_island(
    start: int,
    end: int,
    breaths: list[int],
    levels: np.ndarray,
    smooth: np.ndarray,
    hop: int,
    sample_rate: int,
    threshold: float,
) -> list[tuple[int, int]]:
    cuts = [start] + [breath for breath in breaths if start < breath < end] + [end]
    raw: list[tuple[int, int]] = []
    for left, right in zip(cuts, cuts[1:]):
        span = _active_span(levels, left, right, threshold, hop, sample_rate)
        if span is not None:
            raw.append(span)
    if not raw:
        return [(start, end)]
    durations = [(phrase_end - phrase_start) * hop / sample_rate for phrase_start, phrase_end in raw]
    typical = [duration for duration in durations if 1.6 <= duration <= 6.5]
    target = float(np.median(typical)) if len(typical) >= 3 else _PHRASE_TARGET_SECONDS
    cap = max(_PHRASE_MAX_SECONDS, target * 1.7)
    phrases: list[tuple[int, int]] = []
    for phrase_start, phrase_end in raw:
        phrases.extend(
            _subdivide_phrase(phrase_start, phrase_end, smooth, hop, sample_rate, target, cap)
        )
    return phrases


def _active_span(
    levels: np.ndarray,
    start: int,
    end: int,
    threshold: float,
    hop: int,
    sample_rate: int,
) -> tuple[int, int] | None:
    if end <= start:
        return None
    active = np.flatnonzero(levels[start:end] >= threshold)
    if active.size == 0:
        return None
    phrase_start = start + int(active[0])
    phrase_end = start + int(active[-1]) + 1
    if (phrase_end - phrase_start) * hop / sample_rate < _MIN_PHRASE_SECONDS:
        return None
    return phrase_start, phrase_end


def _subdivide_phrase(
    start: int,
    end: int,
    smooth: np.ndarray,
    hop: int,
    sample_rate: int,
    target: float,
    cap: float,
) -> list[tuple[int, int]]:
    duration = (end - start) * hop / sample_rate
    if duration <= cap:
        return [(start, end)]
    count = max(2, int(round(duration / target)))
    margin = max(1, int(round(0.8 * sample_rate / hop)))
    radius = max(1, int(round(0.7 * sample_rate / hop)))
    cuts: list[int] = []
    previous = start
    for step in range(1, count):
        expect = start + int(round((end - start) * step / count))
        left = max(previous + margin, expect - radius)
        right = min(end - margin, expect + radius)
        if right <= left:
            cut = min(max(expect, previous + 1), end - 1)
        else:
            cut = left + int(np.argmin(smooth[left:right]))
        if cut <= previous or cut >= end:
            continue
        cuts.append(cut)
        previous = cut
    points = [start, *cuts, end]
    return [(points[index], points[index + 1]) for index in range(len(points) - 1) if points[index + 1] > points[index]]


def _groups_to_sample_ranges(
    groups: list[list[tuple[int, int]]],
    hop: int,
    sample_rate: int,
    length: int,
) -> list[tuple[int, int]]:
    frame = max(1, int(_FRAME_SECONDS * sample_rate))
    preroll = int(_PREROLL_SECONDS * sample_rate)
    tail = int(_TAIL_SECONDS * sample_rate)
    outro_keep = int(_OUTRO_KEEP_SECONDS * sample_rate)
    ranges: list[tuple[int, int]] = []
    last_group = len(groups) - 1
    for position, group in enumerate(groups):
        start_frame = group[0][0]
        end_frame = group[-1][1]
        sample_start = 0 if position == 0 else max(0, start_frame * hop - preroll)
        sample_end = min(length, max(0, end_frame - 1) * hop + frame + tail)
        if position == last_group and length - sample_end <= outro_keep:
            sample_end = length
        if ranges and sample_start < ranges[-1][1]:
            midpoint = (ranges[-1][1] + sample_start) // 2
            ranges[-1] = (ranges[-1][0], max(ranges[-1][0] + 1, midpoint))
            sample_start = ranges[-1][1]
        if sample_end > sample_start:
            ranges.append((sample_start, sample_end))
    return ranges or [(0, length)]


def _merge_short_slices(
    ranges: list[tuple[int, int]],
    sample_rate: int,
) -> list[tuple[int, int]]:
    """Join a piece under ten seconds to the following piece."""
    minimum = int(_MIN_SLICE_SECONDS * sample_rate)
    if len(ranges) <= 1:
        return ranges
    merged: list[tuple[int, int]] = []
    start, end = ranges[0]
    for next_start, next_end in ranges[1:]:
        if end - start < minimum:
            end = next_end
        else:
            merged.append((start, end))
            start, end = next_start, next_end
    merged.append((start, end))
    if len(merged) >= 2 and merged[-1][1] - merged[-1][0] < minimum:
        merged[-2] = (merged[-2][0], merged[-1][1])
        merged.pop()
    return merged
