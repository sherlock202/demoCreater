"""Packaging files required for the Windows EXE build."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyinstaller_spec_builds_gui_and_cli():
    spec = (ROOT / "vocal_extractor.spec").read_text(encoding="utf-8")
    assert "Analysis(" in spec
    assert "EXE(" in spec
    assert 'name="VocalExtractor"' in spec
    assert 'name="VocalExtractorCLI"' in spec
    assert "console=False" in spec
    assert "console=True" in spec


def test_windows_build_script_invokes_pyinstaller():
    script = (ROOT / "scripts" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "vocal_extractor.spec" in script
    assert "PyInstaller" in script
    assert "SkipInstall" in script


def test_github_actions_workflow_builds_on_windows():
    workflow = (ROOT / ".github" / "workflows" / "build-windows-exe.yml").read_text(encoding="utf-8")
    assert "windows-latest" in workflow
    assert "scripts/build_windows.ps1" in workflow
    assert "pytest" in workflow
    assert "vocal-extractor-windows" in workflow


def test_readme_documents_windows_build():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/build_windows.ps1" in readme or r"scripts\build_windows.ps1" in readme
    assert "vocal_extractor.spec" in readme
    assert "PyInstaller" in readme
    assert ".github/workflows/build-windows-exe.yml" in readme
    assert "VocalExtractor.exe" in readme
