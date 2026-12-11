"""GUI construction tests. They do not enter the Tk main loop."""

from __future__ import annotations

import pytest

pytest.importorskip("tkinter")

from vocal_extractor.gui import VocalExtractorApp


def test_gui_builds_and_exposes_controls():
    app = VocalExtractorApp()
    try:
        app.update()
        assert app.title() == "完美アップロード用ボーカル作成"
        assert app.extract_button.cget("text") == "完美アップロード用に書き出す"
        assert app.format_var.get() == "wav"
        assert app.speed_var.get() == 100.0
        assert app.semitone_var.get() == 0.0
        assert app.male_var.get() is False
        assert app.instrumental_var.get() is False
        assert app.input_var.get() == ""
        suggested = app._suggested_output(r"C:\music\demo.mp3")
        assert suggested.endswith("demo_vocals.wav")
    finally:
        app.destroy()
