"""Command-line interface for vocal extraction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vocal_extractor.pipeline import extract_file


def build_parser() -> argparse.ArgumentParser:
    program = "vocal-extractor"
    if getattr(sys, "frozen", False):
        program = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(
        prog=program,
        description="MP3 / WAV からボーカルを分離し、完美アップロード向けに1本へ整形します。",
    )
    parser.add_argument("input", help="入力ファイル（.mp3 または .wav）")
    parser.add_argument(
        "-o",
        "--output",
        help="ボーカルの出力先。省略時は <入力名>_vocals.wav",
    )
    parser.add_argument(
        "--instrumental",
        nargs="?",
        const="",
        default=None,
        help="伴奏の推定も書き出します。パスを省略すると <入力名>_instrumental.<ext> になります。",
    )
    parser.add_argument(
        "--format",
        choices=("wav", "mp3"),
        help="出力形式。省略時は出力パスの拡張子、それも無ければ wav",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=192,
        help="MP3 のビットレート（既定: 192）",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="再生速度。1 が原速、0.8 で遅くなります。音程は変わりません。範囲は 0.5 から 2.0。",
    )
    parser.add_argument(
        "--male",
        action="store_true",
        help="ボーカルの音色を男声にします。音程は --semitones のまま、伴奏の音色は変えません。",
    )
    parser.add_argument(
        "--semitones",
        type=float,
        default=0.0,
        help="キー変更（半音）。負の値で下げます。長さは変わりません。範囲は -12 から 12。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import multiprocessing

    multiprocessing.freeze_support()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = extract_file(
            args.input,
            args.output,
            instrumental_path=args.instrumental,
            output_format=args.format,
            bitrate=args.bitrate,
            speed=args.speed,
            semitones=args.semitones,
            male_voice=args.male,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"parts: {len(result.vocal_parts)}")
    for path in result.vocal_parts:
        print(f"vocals: {path}")
    for path in result.instrumental_parts:
        print(f"instrumental: {path}")
    if result.vocals_joined is not None:
        print(f"vocals_joined: {result.vocals_joined}")
    if result.instrumental_joined is not None:
        print(f"instrumental_joined: {result.instrumental_joined}")
    print(f"sample_rate: {result.sample_rate}")
    print(f"frames: {result.frames}")
    print(f"speed: {args.speed}")
    print(f"semitones: {args.semitones}")
    print(f"timbre: {'male' if args.male else 'original'}")
    print("upload_mode: perfect")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
