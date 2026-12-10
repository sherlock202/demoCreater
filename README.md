# Vocal Extractor

ステレオの MP3 / WAV から、中央に定位したボーカルを抽出するオフラインツールです。GUI、CLI、Windows EXE ビルドに対応しています。

## 仕組み

左右チャンネルの中央成分（ミッド）をボーカルの推定として取り出します。約 120 Hz 未満を抑えて、中央に寄りやすいベースの一部を伴奏側へ残し、約 8 kHz より上も抑えます。伴奏の推定は、元のミックスからこのボーカル推定を引いた音です。

歌声が中央に定位したステレオ音源向けです。モノラル入力では、同じ帯域を強調する処理になります。ファイルはメモリ上に読み込んで処理します。

## 必要環境

- Python 3.10 以上
- 実行時パッケージ: numpy、miniaudio、lameenc
- GUI: 標準ライブラリの tkinter
- EXE ビルド: Windows 10 / 11 と PyInstaller

## インストール

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

開発時のテスト依存関係:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## CLI

```powershell
python -m vocal_extractor song.mp3 -o vocals.wav
python -m vocal_extractor song.wav -o vocals.mp3 --instrumental inst.mp3 --bitrate 192
python -m vocal_extractor --help
```

引数を付けずに起動すると GUI が開きます。

```powershell
python -m vocal_extractor
```

パッケージをインストールした場合のコンソールコマンド `vocal-extractor` は常に CLI です。

| オプション | 説明 |
| --- | --- |
| `input` | 入力 `.mp3` または `.wav` |
| `-o`, `--output` | ボーカルの出力先。省略時は `<入力名>_vocals.wav` |
| `--instrumental [PATH]` | 伴奏の推定も書き出す。パスを省略すると `<入力名>_instrumental.<ext>` |
| `--format {wav,mp3}` | 出力形式。省略時は出力パスの拡張子、それも無ければ wav |
| `--bitrate` | MP3 のビットレート。既定は 192 |

## GUI

```powershell
python -m vocal_extractor.gui
```

入力の MP3 または WAV を選び、出力先と形式（wav / mp3）を指定して「ボーカルを抽出」を押します。「伴奏の推定も保存する」を有効にすると、ボーカルを除いた推定音も保存します。

## Windows で EXE をビルドする

### 手元でビルドする

Python 3.10 以上が入っている Windows で、リポジトリのルートから次を実行します。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

`scripts/build_windows.ps1` は `requirements.txt` と `requirements-build.txt` をインストールし、PyInstaller に `vocal_extractor.spec` を渡します。成果物は `dist` に出力されます。

- `dist\VocalExtractor.exe` — tkinter GUI（コンソールなし）
- `dist\VocalExtractorCLI.exe` — コマンドライン

依存関係をすでにインストールしてある環境では、再インストールを省略できます。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -SkipInstall
```

ビルドした CLI の例:

```powershell
.\dist\VocalExtractorCLI.exe song.mp3 -o vocals.wav
```

GUI は `dist\VocalExtractor.exe` を起動します。

### GitHub Actions

`.github/workflows/build-windows-exe.yml` は `windows-latest` でテストを実行したあと、同じ spec から EXE をビルドします。push、pull request、手動実行（`workflow_dispatch`）で動き、成果物を `vocal-extractor-windows` というアーティファクト名でアップロードします。Actions の実行画面から `dist` の EXE をダウンロードできます。

## テスト

```powershell
python -m pytest -q
```

## 入出力

- 入力: `.mp3`、`.wav`
- 出力: `.mp3`、`.wav`（形式を省略したときの既定は WAV）
- 抽出結果はステレオです。ボーカル推定は左右同じ信号になります
