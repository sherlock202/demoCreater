"""File-level vocal extraction shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_extractor.audio_io import read_audio, write_audio
from vocal_extractor.separate import extract_vocals
from vocal_extractor.trim import vocal_slice_ranges

SUPPORTED_FORMATS = ("wav", "mp3")
_JOIN_CROSSFADE_SECONDS = 0.05


@dataclass(frozen=True)
class ExtractResult:
    vocals: Path
    vocal_parts: tuple[Path, ...]
    vocals_joined: Path | None
    instrumental: Path | None
    instrumental_parts: tuple[Path, ...]
    instrumental_joined: Path | None
    sample_rate: int
    frames: int


def extract_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    instrumental_path: str | Path | None = None,
    output_format: str | None = None,
    bitrate: int = 192,
    speed: float = 1.0,
    semitones: float = 0.0,
    male_voice: bool = False,
    perfect_upload: bool = True,
) -> ExtractResult:
    """Extract vocals from ``input_path`` and write them to disk."""
    source = Path(input_path)
    samples, sample_rate = read_audio(source)
    vocals, instrumental, output_rate = extract_vocals(
        samples,
        sample_rate,
        speed=speed,
        semitones=semitones,
        male_voice=male_voice,
    )
    vocal_target = resolve_output_path(source, output_path, output_format, role="vocals")
    instrumental_target = _instrumental_target(
        source,
        vocal_target,
        instrumental_path,
        output_format,
    )
    ranges = vocal_slice_ranges(vocals, output_rate)
    vocal_parts, vocals_joined = _write_outputs(
        vocal_target,
        vocals,
        ranges,
        output_rate,
        bitrate,
        perfect_upload=perfect_upload,
    )
    instrumental_parts: tuple[Path, ...] = ()
    instrumental_joined: Path | None = None
    if instrumental_target is not None:
        instrumental_parts, instrumental_joined = _write_outputs(
            instrumental_target,
            instrumental,
            ranges,
            output_rate,
            bitrate,
            perfect_upload=perfect_upload,
        )

    return ExtractResult(
        vocals=vocal_parts[0],
        vocal_parts=vocal_parts,
        vocals_joined=vocals_joined,
        instrumental=instrumental_parts[0] if instrumental_parts else None,
        instrumental_parts=instrumental_parts,
        instrumental_joined=instrumental_joined,
        sample_rate=output_rate,
        frames=sum(end - start for start, end in ranges),
    )


def _write_outputs(
    base: Path,
    audio: np.ndarray,
    ranges: list[tuple[int, int]],
    sample_rate: int,
    bitrate: int,
    *,
    perfect_upload: bool,
) -> tuple[tuple[Path, ...], Path | None]:
    if perfect_upload:
        return _write_perfect_upload(base, audio, ranges, sample_rate, bitrate)
    return _write_slices(base, audio, ranges, sample_rate, bitrate)


def _write_perfect_upload(
    base: Path,
    audio: np.ndarray,
    ranges: list[tuple[int, int]],
    sample_rate: int,
    bitrate: int,
) -> tuple[tuple[Path, ...], Path | None]:
    """Write one upload-ready file by rejoining detected slices in order."""
    if not ranges:
        ranges = [(0, audio.shape[0])]
    clips: list[np.ndarray] = []
    for start, end in ranges:
        clip_end = min(end, audio.shape[0])
        clip_start = min(start, clip_end)
        clip = audio[clip_start:clip_end]
        if clip.shape[0] > 0:
            clips.append(np.asarray(clip, dtype=np.float32))
    if not clips:
        channels = audio.shape[1] if audio.ndim == 2 else 1
        clips = [np.zeros((0, channels), dtype=np.float32)]
    merged = clips[0] if len(clips) == 1 else join_segments(clips, sample_rate)
    write_audio(base, merged, sample_rate, bitrate=bitrate)
    return (base,), None


def _instrumental_target(
    source: Path,
    vocal_target: Path,
    instrumental_path: str | Path | None,
    output_format: str | None,
) -> Path | None:
    if instrumental_path is None:
        return None
    explicit = str(instrumental_path).strip()
    if explicit:
        return resolve_output_path(source, explicit, output_format, role="instrumental")
    return resolve_output_path(
        source,
        None,
        output_format or vocal_target.suffix.lstrip(".").lower(),
        role="instrumental",
    )


def _write_slices(
    base: Path,
    audio: np.ndarray,
    ranges: list[tuple[int, int]],
    sample_rate: int,
    bitrate: int,
) -> tuple[tuple[Path, ...], Path | None]:
    if not ranges:
        ranges = [(0, audio.shape[0])]
    written: list[Path] = []
    clips: list[np.ndarray] = []
    count = len(ranges)
    for index, (start, end) in enumerate(ranges, start=1):
        target = numbered_output_path(base, index, count)
        clip_end = min(end, audio.shape[0])
        clip_start = min(start, clip_end)
        clip = audio[clip_start:clip_end]
        write_audio(target, clip, sample_rate, bitrate=bitrate)
        written.append(target)
        clips.append(clip)
    joined_path: Path | None = None
    if len(clips) > 1:
        joined_path = joined_output_path(base)
        write_audio(joined_path, join_segments(clips, sample_rate), sample_rate, bitrate=bitrate)
    return tuple(written), joined_path


def join_segments(segments: list[np.ndarray], sample_rate: int) -> np.ndarray:
    """Concatenate slices with a short crossfade so the joins do not click."""
    if not segments:
        return np.zeros((0, 1), dtype=np.float32)
    fade = max(0, int(_JOIN_CROSSFADE_SECONDS * sample_rate))
    joined = np.asarray(segments[0], dtype=np.float32)
    if joined.ndim == 1:
        joined = joined[:, None]
    for segment in segments[1:]:
        nxt = np.asarray(segment, dtype=np.float32)
        if nxt.ndim == 1:
            nxt = nxt[:, None]
        overlap = min(fade, joined.shape[0] // 2, nxt.shape[0] // 2)
        if overlap <= 0:
            joined = np.concatenate((joined, nxt), axis=0)
            continue
        ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
        boundary = joined[-overlap:] * (1.0 - ramp) + nxt[:overlap] * ramp
        joined = np.concatenate((joined[:-overlap], boundary, nxt[overlap:]), axis=0)
    return joined


def joined_output_path(base: Path) -> Path:
    """Path for the file that stitches every numbered slice back together."""
    return base.with_name(f"{base.stem}_joined{base.suffix}")


def numbered_output_path(base: Path, index: int, count: int) -> Path:
    """Number split files as ``name_01.wav``. A single piece keeps ``name.wav``."""
    if count <= 1:
        return base
    return base.with_name(f"{base.stem}_{index:02d}{base.suffix}")


def resolve_output_path(
    input_path: str | Path,
    output_path: str | Path | None,
    output_format: str | None,
    *,
    role: str,
) -> Path:
    """Pick an output path and make its suffix match the requested format."""
    fmt = _normalize_format(output_format) if output_format else None
    if output_path is None or str(output_path).strip() == "":
        chosen = fmt or "wav"
        source = Path(input_path)
        return source.with_name(f"{source.stem}_{role}.{chosen}")

    target = Path(output_path)
    if fmt:
        return target.with_suffix(f".{fmt}")
    if target.suffix.lower() not in {".wav", ".mp3"}:
        return target.with_suffix(".wav")
    return target


def default_instrumental_path(vocal_output: str | Path) -> Path:
    """Build the companion instrumental path for a vocal output file."""
    target = Path(vocal_output)
    stem = target.stem
    if stem.endswith("_vocals"):
        stem = stem[: -len("_vocals")]
    return target.with_name(f"{stem}_instrumental{target.suffix}")


def _normalize_format(output_format: str) -> str:
    cleaned = output_format.strip().lower().lstrip(".")
    if cleaned not in SUPPORTED_FORMATS:
        raise ValueError("出力形式は wav または mp3 です。")
    return cleaned
