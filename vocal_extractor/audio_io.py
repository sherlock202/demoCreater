"""Read and write WAV and MP3 audio as float32 PCM."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = {".mp3", ".wav"}


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file.

    Returns ``(samples, sample_rate)`` where ``samples`` has shape ``(frames, channels)``
    and values are float32 in about ``[-1, 1]``.
    """
    audio_path = _validate_extension(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {audio_path}")
    if audio_path.suffix.lower() == ".mp3":
        return _read_mp3(audio_path)
    return _read_wav(audio_path)


def write_audio(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    *,
    bitrate: int = 192,
) -> None:
    """Write float32 PCM to a WAV or MP3 file. Parent directories are created."""
    if sample_rate <= 0:
        raise ValueError("サンプルレートは正の値である必要があります。")
    audio_path = _validate_extension(path)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio = _prepare_samples(samples)
    if audio_path.suffix.lower() == ".mp3":
        _write_mp3(audio_path, audio, sample_rate, bitrate)
        return
    _write_wav(audio_path, audio, sample_rate)


def _validate_extension(path: str | Path) -> Path:
    audio_path = Path(path)
    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        suffix = audio_path.suffix or "(拡張子なし)"
        raise ValueError(f"対応していない形式です: {suffix}。mp3 または wav を指定してください。")
    return audio_path


def _prepare_samples(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    if audio.ndim != 2 or audio.shape[1] < 1:
        raise ValueError("書き出す音声データは 1 次元または (フレーム, チャンネル) である必要があります。")
    if audio.size and not np.isfinite(audio).all():
        raise ValueError("音声データに無効な値が含まれています。")
    return np.ascontiguousarray(audio, dtype=np.float32)


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frame_count = handle.getnframes()
            raw = handle.readframes(frame_count)
    except wave.Error as exc:
        raise ValueError(f"WAV を読み込めませんでした: {path}") from exc
    if channels <= 0 or sample_rate <= 0:
        raise ValueError(f"WAV の形式が不正です: {path}")
    pcm = _decode_pcm(raw, sample_width)
    frames = pcm.size // channels
    audio = pcm[: frames * channels].reshape(frames, channels)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate)


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        unsigned = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (unsigned - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8)
        if raw_bytes.size % 3 != 0:
            raise ValueError("壊れた 24-bit WAV です。")
        triples = raw_bytes.reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        return values.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"未対応の WAV サンプル幅です: {sample_width} バイト")


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    channels = int(pcm.shape[1])
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.reshape(-1).tobytes())


def _read_mp3(path: Path) -> tuple[np.ndarray, int]:
    try:
        import miniaudio
    except ImportError as exc:
        raise RuntimeError("MP3 の読み込みには miniaudio が必要です。") from exc
    try:
        # miniaudio のファイル API はパスを C の fopen 向けに符号化するため、
        # Windows では ANSI コードページ外のファイル名（例: 关于希望.mp3）を開けない。
        decoded = miniaudio.mp3_read_f32(path.read_bytes())
    except Exception as exc:
        raise ValueError(f"MP3 を読み込めませんでした: {path}") from exc
    channels = int(decoded.nchannels)
    sample_rate = int(decoded.sample_rate)
    if channels <= 0 or sample_rate <= 0:
        raise ValueError(f"MP3 の形式が不正です: {path}")
    pcm = np.asarray(decoded.samples, dtype=np.float32)
    frames = pcm.size // channels
    audio = pcm[: frames * channels].reshape(frames, channels)
    return np.ascontiguousarray(audio, dtype=np.float32), sample_rate


def _write_mp3(path: Path, samples: np.ndarray, sample_rate: int, bitrate: int) -> None:
    if not 32 <= int(bitrate) <= 320:
        raise ValueError("MP3 のビットレートは 32 から 320 の範囲で指定してください。")
    channels = int(samples.shape[1])
    if channels not in (1, 2):
        raise ValueError("MP3 に書き出せるのはモノラルまたはステレオだけです。")
    try:
        import lameenc
    except ImportError as exc:
        raise RuntimeError("MP3 の書き出しには lameenc が必要です。") from exc

    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    encoder = lameenc.Encoder()
    encoder.silence()
    encoder.set_bit_rate(int(bitrate))
    encoder.set_in_sample_rate(int(sample_rate))
    encoder.set_channels(channels)
    encoder.set_quality(2)
    try:
        payload = encoder.encode(pcm.reshape(-1).tobytes()) + encoder.flush()
    except Exception as exc:
        raise ValueError(f"MP3 を書き出せませんでした: {path}") from exc
    path.write_bytes(payload)
