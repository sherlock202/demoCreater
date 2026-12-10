"""File-level vocal extraction shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_extractor.audio_io import read_audio, write_audio
from vocal_extractor.separate import extract_vocals
from vocal_extractor.trim import vocal_slice_ranges

SUPPORTED_FORMATS = ("wav", "mp3")


@dataclass(frozen=True)
class ExtractResult:
    vocals: Path
    vocal_parts: tuple[Path, ...]
    instrumental: Path | None
    instrumental_parts: tuple[Path, ...]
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
) -> ExtractResult:
    """Extract vocals from ``input_path`` and write them to disk."""
    source = Path(input_path)
    samples, sample_rate = read_audio(source)
    vocals, instrumental, output_rate = extract_vocals(
        samples,
        sample_rate,
        speed=speed,
        semitones=semitones,
    )
    vocal_target = resolve_output_path(source, output_path, output_format, role="vocals")
    instrumental_target = _instrumental_target(
        source,
        vocal_target,
        instrumental_path,
        output_format,
    )
    ranges = vocal_slice_ranges(vocals, output_rate)
    vocal_parts = _write_slices(vocal_target, vocals, ranges, output_rate, bitrate)
    instrumental_parts: tuple[Path, ...] = ()
    if instrumental_target is not None:
        instrumental_parts = _write_slices(
            instrumental_target,
            instrumental,
            ranges,
            output_rate,
            bitrate,
        )

    return ExtractResult(
        vocals=vocal_parts[0],
        vocal_parts=vocal_parts,
        instrumental=instrumental_parts[0] if instrumental_parts else None,
        instrumental_parts=instrumental_parts,
        sample_rate=output_rate,
        frames=sum(end - start for start, end in ranges),
    )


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
) -> tuple[Path, ...]:
    if not ranges:
        ranges = [(0, audio.shape[0])]
    written: list[Path] = []
    count = len(ranges)
    for index, (start, end) in enumerate(ranges, start=1):
        target = numbered_output_path(base, index, count)
        clip_end = min(end, audio.shape[0])
        clip_start = min(start, clip_end)
        write_audio(target, audio[clip_start:clip_end], sample_rate, bitrate=bitrate)
        written.append(target)
    return tuple(written)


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
