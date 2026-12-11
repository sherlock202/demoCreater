"""Tkinter GUI for vocal extraction."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from vocal_extractor.pipeline import default_instrumental_path, extract_file

AUDIO_FILETYPES = [
    ("MP3 / WAV", "*.mp3 *.wav"),
    ("MP3", "*.mp3"),
    ("WAV", "*.wav"),
    ("すべてのファイル", "*.*"),
]


class VocalExtractorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ボーカル抽出")
        self.geometry("760x470")
        self.minsize(680, 430)
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.instrumental_var = tk.BooleanVar(value=False)
        self.format_var = tk.StringVar(value="wav")
        self.speed_var = tk.DoubleVar(value=100.0)
        self.semitone_var = tk.DoubleVar(value=0.0)
        self.male_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="MP3 または WAV を選択してください。")
        self._busy = False
        self._build()

    def _build(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="入力ファイル").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=6)
        ttk.Entry(frame, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", pady=6)
        ttk.Button(frame, text="参照...", command=self._browse_input).grid(row=0, column=2, padx=(8, 0), pady=6)

        ttk.Label(frame, text="出力ファイル").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=6)
        ttk.Entry(frame, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", pady=6)
        ttk.Button(frame, text="参照...", command=self._browse_output).grid(row=1, column=2, padx=(8, 0), pady=6)

        options = ttk.Frame(frame)
        options.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 4))
        ttk.Label(options, text="出力形式").pack(side="left")
        format_box = ttk.Combobox(
            options,
            textvariable=self.format_var,
            values=("wav", "mp3"),
            width=8,
            state="readonly",
        )
        format_box.pack(side="left", padx=(8, 18))
        ttk.Checkbutton(
            options,
            text="伴奏の推定も保存する",
            variable=self.instrumental_var,
        ).pack(side="left")

        tuning = ttk.Frame(frame)
        tuning.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 4))
        ttk.Label(tuning, text="速度 (%)").pack(side="left")
        ttk.Spinbox(
            tuning,
            from_=50,
            to=200,
            increment=5,
            textvariable=self.speed_var,
            width=8,
        ).pack(side="left", padx=(8, 18))
        ttk.Label(tuning, text="キー (半音)").pack(side="left")
        ttk.Spinbox(
            tuning,
            from_=-12,
            to=12,
            increment=1,
            textvariable=self.semitone_var,
            width=8,
        ).pack(side="left", padx=(8, 0))
        ttk.Label(
            tuning,
            text="100% が原速。キーは負の値で下がります。",
        ).pack(side="left", padx=(16, 0))

        ttk.Checkbutton(
            frame,
            text="女声を男声にする（音程はキーのまま、声の響きだけを変える）",
            variable=self.male_var,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self.extract_button = ttk.Button(frame, text="ボーカルを抽出", command=self._on_extract)
        self.extract_button.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(16, 8))

        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(0, 8))

        ttk.Label(frame, textvariable=self.status_var, wraplength=700, justify="left").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        self.bind("<Return>", lambda _event: self._on_extract())

    def _browse_input(self) -> None:
        selected = filedialog.askopenfilename(title="音声ファイルを選択", filetypes=AUDIO_FILETYPES)
        if not selected:
            return
        self.input_var.set(selected)
        if not self.output_var.get().strip():
            self.output_var.set(self._suggested_output(selected))

    def _browse_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="ボーカルの保存先",
            defaultextension=f".{self.format_var.get()}",
            filetypes=AUDIO_FILETYPES,
        )
        if selected:
            self.output_var.set(selected)

    def _suggested_output(self, input_path: str) -> str:
        source = Path(input_path)
        return str(source.with_name(f"{source.stem}_vocals.{self.format_var.get()}"))

    def _on_extract(self) -> None:
        if self._busy:
            return
        source = self.input_var.get().strip().strip('"')
        if not source:
            self.status_var.set("入力ファイルを指定してください。")
            return
        output = self.output_var.get().strip().strip('"')
        if not output:
            output = self._suggested_output(source)
            self.output_var.set(output)
        output_path = Path(output).with_suffix(f".{self.format_var.get()}")
        self.output_var.set(str(output_path))
        try:
            speed = float(self.speed_var.get()) / 100.0
            semitones = float(self.semitone_var.get())
        except (tk.TclError, ValueError):
            self.status_var.set("速度とキーは数値で指定してください。")
            return
        instrumental = default_instrumental_path(output_path) if self.instrumental_var.get() else None
        output_format = self.format_var.get()
        self._set_busy(True)
        self.status_var.set("ローカルモデルで分離しています。CPU では数分かかることがあります。")
        worker = threading.Thread(
            target=self._extract_worker,
            args=(source, output_path, instrumental, output_format, speed, semitones, self.male_var.get()),
            daemon=True,
        )
        worker.start()

    def _extract_worker(
        self,
        source: str,
        output_path: Path,
        instrumental: Path | None,
        output_format: str,
        speed: float,
        semitones: float,
        male_voice: bool,
    ) -> None:
        try:
            result = extract_file(
                source,
                output_path,
                instrumental_path=instrumental,
                output_format=output_format,
                speed=speed,
                semitones=semitones,
                male_voice=male_voice,
            )
        except Exception as exc:
            message = str(exc)
            self.after(0, lambda: self._finish_error(message))
            return
        self.after(
            0,
            lambda: self._finish_ok(
                result.vocal_parts,
                result.instrumental_parts,
                result.vocals_joined,
                result.instrumental_joined,
            ),
        )

    def _finish_ok(
        self,
        vocals: tuple[Path, ...],
        instrumental: tuple[Path, ...],
        vocals_joined: Path | None,
        instrumental_joined: Path | None,
    ) -> None:
        self._set_busy(False)
        vocal_lines = "\n".join(str(path) for path in vocals)
        message = f"ボーカルを {len(vocals)} 個に保存しました:\n{vocal_lines}"
        if vocals_joined is not None:
            message += f"\nつないだファイル:\n{vocals_joined}"
        if instrumental:
            instrumental_lines = "\n".join(str(path) for path in instrumental)
            message += f"\n伴奏:\n{instrumental_lines}"
        if instrumental_joined is not None:
            message += f"\nつないだ伴奏:\n{instrumental_joined}"
        self.status_var.set(" ".join(message.splitlines()))
        messagebox.showinfo("完了", message)

    def _finish_error(self, message: str) -> None:
        self._set_busy(False)
        self.status_var.set(f"失敗しました: {message}")
        messagebox.showerror("抽出に失敗しました", message)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.extract_button.configure(state="disabled" if busy else "normal")
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()


def main() -> int:
    import multiprocessing

    from vocal_extractor.separate import _ensure_stdio

    multiprocessing.freeze_support()
    _ensure_stdio()
    app = VocalExtractorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
