"""CLI tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from tests.audio_factory import sine
from vocal_extractor.audio_io import write_audio
from vocal_extractor.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + previous if previous else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vocal_extractor", *args],
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _write_mix(path: Path) -> None:
    sample_rate = 16000
    vocal = sine(sample_rate, 440.0, seconds=0.5)
    side = sine(sample_rate, 1800.0, seconds=0.5)
    write_audio(path, np.column_stack((vocal + side, vocal - side)), sample_rate)


def test_cli_writes_vocals_and_instrumental(tmp_path: Path):
    source = tmp_path / "in.wav"
    vocals = tmp_path / "out.wav"
    instrumental = tmp_path / "inst.wav"
    _write_mix(source)

    completed = _run_module(
        str(source),
        "-o",
        str(vocals),
        "--instrumental",
        str(instrumental),
    )

    assert completed.returncode == 0, completed.stderr
    assert vocals.is_file()
    assert instrumental.is_file()
    assert "vocals:" in completed.stdout
    assert "instrumental:" in completed.stdout


def test_cli_help_lists_formats():
    completed = _run_module("--help")
    assert completed.returncode == 0
    assert "mp3" in completed.stdout
    assert "wav" in completed.stdout
    assert "--speed" in completed.stdout
    assert "--semitones" in completed.stdout


def test_windowed_stdio_can_be_written(monkeypatch):
    import sys

    from vocal_extractor.separate import _ensure_stdio

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert _ensure_stdio() is False
    sys.stdout.write("ok")
    sys.stderr.write("ok")


def test_cli_rejects_unknown_extension(tmp_path: Path):
    assert main([str(tmp_path / "notes.txt"), "-o", str(tmp_path / "out.wav")]) == 1


def test_cli_rejects_missing_file(tmp_path: Path):
    assert main([str(tmp_path / "missing.wav"), "-o", str(tmp_path / "out.wav")]) == 1
