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
        self.geometry("760x340")
        self.minsize(680, 320)
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.instrumental_var = tk.BooleanVar(value=False)
        self.format_var = tk.StringVar(value="wav")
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

        self.extract_button = ttk.Button(frame, text="ボーカルを抽出", command=self._on_extract)
        self.extract_button.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(16, 8))

        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 8))

        ttk.Label(frame, textvariable=self.status_var, wraplength=700, justify="left").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(4, 0)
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
        instrumental = default_instrumental_path(output_path) if self.instrumental_var.get() else None
        output_format = self.format_var.get()
        self._set_busy(True)
        self.status_var.set("抽出しています...")
        worker = threading.Thread(
            target=self._extract_worker,
            args=(source, output_path, instrumental, output_format),
            daemon=True,
        )
        worker.start()

    def _extract_worker(
        self,
        source: str,
        output_path: Path,
        instrumental: Path | None,
        output_format: str,
    ) -> None:
        try:
            result = extract_file(
                source,
                output_path,
                instrumental_path=instrumental,
                output_format=output_format,
            )
        except Exception as exc:
            message = str(exc)
            self.after(0, lambda: self._finish_error(message))
            return
        self.after(0, lambda: self._finish_ok(result.vocals, result.instrumental))

    def _finish_ok(self, vocals: Path, instrumental: Path | None) -> None:
        self._set_busy(False)
        if instrumental is None:
            message = f"ボーカルを保存しました: {vocals}"
        else:
            message = f"ボーカルを保存しました: {vocals}\n伴奏の推定を保存しました: {instrumental}"
        self.status_var.set(message.replace("\n", " "))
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
    app = VocalExtractorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
