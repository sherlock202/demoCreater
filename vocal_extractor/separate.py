"""Separate vocals with a local Demucs model, then optionally change tempo and key.

The default model is Meta's htdemucs. It runs on this machine and does not call
a remote separation API. Weights are downloaded once and reused from the local
torch cache. Set VOCAL_EXTRACTOR_BACKEND=classic to use the signal-processing
estimate instead.
"""

from __future__ import annotations

import importlib
import io
import os
import sys

import numpy as np

SPEED_MIN = 0.5
SPEED_MAX = 2.0
SEMITONE_MIN = -12.0
SEMITONE_MAX = 12.0
_MALE_FORMANT_SEMITONES = -4.0

_separator = None


def extract_vocals(
    samples: np.ndarray,
    sample_rate: int,
    *,
    speed: float = 1.0,
    semitones: float = 0.0,
    male_voice: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(vocals, instrumental, sample_rate)``.

    ``speed`` is a playback-rate multiplier: ``1`` keeps the original length and
    ``0.8`` makes the audio longer without changing pitch. ``semitones`` shifts
    pitch without changing length. Negative values lower the key. ``male_voice``
    lowers the vocal formants so a female timbre reads as male. The melody and
    the instrumental timbre stay on the requested key.
    """
    playback = _validate_speed(speed)
    key = _validate_semitones(semitones)
    if _backend() == "classic":
        from vocal_extractor.classic import extract_vocals as classic_extract

        vocals, instrumental = classic_extract(samples, sample_rate)
        output_rate = sample_rate
    else:
        vocals, instrumental, output_rate = _separate_with_demucs(samples, sample_rate)
    vocals = _apply_tempo_and_key(vocals, output_rate, playback, key)
    instrumental = _apply_tempo_and_key(instrumental, output_rate, playback, key)
    if male_voice:
        vocals = _match_length(
            _shift_formants_toward_male(vocals, output_rate),
            instrumental.shape[0],
        )
    from vocal_extractor.trim import trim_until_vocals

    vocals, instrumental = trim_until_vocals(vocals, instrumental, output_rate)
    return vocals, instrumental, output_rate


def _backend() -> str:
    requested = os.environ.get("VOCAL_EXTRACTOR_BACKEND", "").strip().lower()
    if requested:
        if requested not in {"classic", "demucs"}:
            raise ValueError("VOCAL_EXTRACTOR_BACKEND は classic または demucs です。")
        return requested
    return "demucs"


def _validate_speed(speed: float) -> float:
    try:
        value = float(speed)
    except (TypeError, ValueError) as exc:
        raise ValueError("速度は数値で指定してください。") from exc
    if not np.isfinite(value) or not SPEED_MIN <= value <= SPEED_MAX:
        raise ValueError("速度は 0.5 から 2.0 の範囲で指定してください。1 が原速です。")
    return value


def _validate_semitones(semitones: float) -> float:
    try:
        value = float(semitones)
    except (TypeError, ValueError) as exc:
        raise ValueError("キーは半音数で指定してください。") from exc
    if not np.isfinite(value) or not SEMITONE_MIN <= value <= SEMITONE_MAX:
        raise ValueError("キーは -12 から 12 半音の範囲で指定してください。負の値で下がります。")
    return value


def _separate_with_demucs(
    samples: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    from vocal_extractor.classic import _as_stereo

    stereo = _as_stereo(samples)
    if stereo.size and not np.isfinite(stereo).all():
        raise ValueError("音声データに無効な値が含まれています。")
    if stereo.shape[0] == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, empty, sample_rate

    separator = _load_separator()
    torch = importlib.import_module("torch")
    waveform = torch.from_numpy(np.ascontiguousarray(stereo.T, dtype=np.float32))
    _origin, stems = separator.separate_tensor(waveform, int(sample_rate))
    if "vocals" not in stems:
        raise RuntimeError("分離モデルがボーカルを返しませんでした。")
    vocals = _tensor_to_frames(stems["vocals"])
    others = [stem for name, stem in stems.items() if name != "vocals"]
    if not others:
        instrumental = np.zeros_like(vocals)
    else:
        instrumental = _tensor_to_frames(sum(others))
    if vocals.shape[0] != instrumental.shape[0]:
        frames = min(vocals.shape[0], instrumental.shape[0])
        vocals = vocals[:frames]
        instrumental = instrumental[:frames]
    return vocals, instrumental, int(separator.samplerate)


def _ensure_stdio() -> bool:
    """Windowed EXE builds have no console, so stdout and stderr are None."""
    interactive = sys.stdout is not None and sys.stderr is not None
    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()
    return interactive


def _load_separator():
    global _separator
    if _separator is not None:
        return _separator
    show_progress = _ensure_stdio()
    try:
        demucs_api = importlib.import_module("demucs.api")
    except ImportError as exc:
        raise RuntimeError(
            "ローカル分離モデルには torch と demucs が必要です。"
            " python -m pip install -r requirements-ai.txt を実行してください。"
        ) from exc
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    print(
        "htdemucs で分離しています。CPU では曲の長さより長くかかることがあります。",
        flush=True,
    )
    _separator = demucs_api.Separator(
        model="htdemucs",
        device="cpu",
        shifts=0,
        split=True,
        progress=show_progress,
    )
    return _separator


def _tensor_to_frames(tensor) -> np.ndarray:
    array = tensor.detach().cpu().float().numpy()
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return np.ascontiguousarray(np.swapaxes(array, 0, 1), dtype=np.float32)


def _apply_tempo_and_key(
    audio: np.ndarray,
    sample_rate: int,
    speed: float,
    semitones: float,
    *,
    preserve_formants: bool = True,
) -> np.ndarray:
    if audio.size == 0 or (speed == 1.0 and semitones == 0.0):
        return np.ascontiguousarray(audio, dtype=np.float32)
    try:
        pedalboard = importlib.import_module("pedalboard")
    except ImportError as exc:
        raise RuntimeError(
            "变速、キー変更、音色変更には pedalboard が必要です。"
            " python -m pip install -r requirements-ai.txt を実行してください。"
        ) from exc
    channels_first = np.ascontiguousarray(np.swapaxes(audio, 0, 1), dtype=np.float32)
    stretched = pedalboard.time_stretch(
        channels_first,
        float(sample_rate),
        stretch_factor=float(speed),
        pitch_shift_in_semitones=float(semitones),
        preserve_formants=preserve_formants,
    )
    rendered = np.asarray(stretched, dtype=np.float32)
    if rendered.ndim == 1:
        rendered = rendered.reshape(1, -1)
    return np.ascontiguousarray(np.swapaxes(rendered, 0, 1), dtype=np.float32)


def _shift_formants_toward_male(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Lower vocal-tract resonances without changing the sung pitch."""
    if audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    lowered = _apply_tempo_and_key(
        audio,
        sample_rate,
        1.0,
        _MALE_FORMANT_SEMITONES,
        preserve_formants=False,
    )
    return _apply_tempo_and_key(
        lowered,
        sample_rate,
        1.0,
        -_MALE_FORMANT_SEMITONES,
        preserve_formants=True,
    )


def _match_length(audio: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 0 or audio.shape[0] == frames:
        return np.ascontiguousarray(audio, dtype=np.float32)
    source_x = np.linspace(0.0, 1.0, audio.shape[0], endpoint=False)
    target_x = np.linspace(0.0, 1.0, frames, endpoint=False)
    if audio.ndim == 1:
        matched = np.interp(target_x, source_x, audio)
        return np.ascontiguousarray(matched, dtype=np.float32)
    channels = [
        np.interp(target_x, source_x, audio[:, channel]) for channel in range(audio.shape[1])
    ]
    return np.ascontiguousarray(np.column_stack(channels), dtype=np.float32)
