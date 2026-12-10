# -*- mode: python ; coding: utf-8 -*-
"""Windows folder builds for the vocal extractor GUI and CLI.

Torch, Demucs, and pedalboard are collected so the EXE can separate vocals
and change tempo and key without a separate Python install.
"""

import importlib.util

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, collect_submodules

SMALL_PACKAGES = [
    "demucs",
    "pedalboard",
    "huggingface_hub",
    "safetensors",
    "einops",
    "julius",
    "openunmix",
    "yaml",
    "tqdm",
    "sphn",
    "lameenc",
    "miniaudio",
]

TORCH_SKIP_PREFIXES = (
    "torch.testing",
    "torch.utils.tensorboard",
    "torch.distributed",
    "torch.onnx",
    "torch.fx",
    "torch.ao",
    "torch.backends.cuda",
    "torch.backends.cudnn",
    "torch.backends.mps",
    "torch.utils.benchmark",
    "torch.utils.bottleneck",
    "torch.utils.data.dataloader",
)


def _keep_torch_module(name: str) -> bool:
    return not name.startswith(TORCH_SKIP_PREFIXES)


def _bundle_torch(package: str):
    return (
        collect_data_files(package),
        collect_dynamic_libs(package),
        collect_submodules(package, filter=_keep_torch_module),
    )


if importlib.util.find_spec("torch") is None or importlib.util.find_spec("demucs") is None:
    raise SystemExit("Build requires torch and demucs. Install requirements-ai.txt first.")

datas = []
binaries = []
hiddenimports = [
    "lameenc",
    "miniaudio",
    "numpy",
    "scipy",
    "scipy.signal",
    "scipy.ndimage",
    "demucs.api",
    "demucs.htdemucs",
    "demucs.pretrained",
    "demucs.hf",
    "demucs.apply",
]
for package in ("torch", "torchaudio"):
    bundled_datas, bundled_binaries, bundled_hidden = _bundle_torch(package)
    datas += bundled_datas
    binaries += bundled_binaries
    hiddenimports += bundled_hidden
for package in SMALL_PACKAGES:
    if importlib.util.find_spec(package) is None:
        continue
    bundled_datas, bundled_binaries, bundled_hidden = collect_all(package)
    datas += bundled_datas
    binaries += bundled_binaries
    hiddenimports += bundled_hidden


def _analysis(script, extra_hidden, excludes):
    return Analysis(
        [script],
        pathex=[],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports + extra_hidden,
        hookspath=[],
        hooksconfig={},
        runtime_hooks=[],
        excludes=excludes,
        noarchive=False,
        optimize=0,
    )


gui_analysis = _analysis(
    "vocal_extractor/gui.py",
    ["tkinter", "tkinter.filedialog", "tkinter.messagebox", "tkinter.ttk"],
    [],
)
gui_pyz = PYZ(gui_analysis.pure)
gui_exe = EXE(
    gui_pyz,
    gui_analysis.scripts,
    [],
    exclude_binaries=True,
    name="VocalExtractor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
gui_coll = COLLECT(
    gui_exe,
    gui_analysis.binaries,
    gui_analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VocalExtractor",
)

cli_analysis = _analysis(
    "vocal_extractor/cli.py",
    [],
    ["tkinter"],
)
cli_pyz = PYZ(cli_analysis.pure)
cli_exe = EXE(
    cli_pyz,
    cli_analysis.scripts,
    [],
    exclude_binaries=True,
    name="VocalExtractorCLI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
cli_coll = COLLECT(
    cli_exe,
    cli_analysis.binaries,
    cli_analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VocalExtractorCLI",
)
