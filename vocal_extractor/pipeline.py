"""File-level vocal extraction shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vocal_extractor.audio_io import read_audio, write_audio
from vocal_extractor.separate import extract_vocals

SUPPORTED_FORMATS = ("wav", "mp3")


@dataclass(frozen=True)
class ExtractResult:
    vocals: Path
    instrumental: Path | None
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
    write_audio(vocal_target, vocals, output_rate, bitrate=bitrate)

    instrumental_target: Path | None = None
    if instrumental_path is not None:
        explicit = str(instrumental_path).strip()
        if explicit:
            instrumental_target = resolve_output_path(
                source,
                explicit,
                output_format,
                role="instrumental",
            )
        else:
            instrumental_target = resolve_output_path(
                source,
                None,
                output_format or vocal_target.suffix.lstrip(".").lower(),
                role="instrumental",
            )
        write_audio(instrumental_target, instrumental, output_rate, bitrate=bitrate)

    return ExtractResult(
        vocals=vocal_target,
        instrumental=instrumental_target,
        sample_rate=output_rate,
        frames=int(vocals.shape[0]),
    )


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
