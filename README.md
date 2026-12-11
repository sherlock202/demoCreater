# Vocal Extractor

ステレオの MP3 / WAV から、ローカルの音源分離モデルでボーカルと伴奏を分けます。分けたあと、音程を変えずに速度を変えたり、長さを変えずにキーを上下できます。

## 仕組み

分離には Meta のオープンソースモデル [Demucs](https://github.com/facebookresearch/demucs) の `htdemucs` を、この PC の CPU で使います。音声を外部の分離 API には送りません。初回だけ重みを取得し、以降はローカルのキャッシュを使います。伴奏は、ボーカル以外のステムを足したものです。

速度は Rubber Band（pedalboard）で伸縮し、音程は維持します。キーは半音単位で、マイナスにすると下がります。速度とキーは別々に効くので、遅くしてからキーを下げる、という使い方ができます。ボーカルと伴奏には同じ速度とキーを掛け、ずれないようにします。

Windows EXE にも同じ Demucs 分離、速度、キー変更が入っています。モデルの重みは EXE ではなく、このユーザーの Hugging Face キャッシュを使います。取得済みならオフラインで動きます。書き出す前に、歌声が始まるまでの前奏を切ります。そのあと、歌を 4 句ずつに分け、`_01`、`_02` のように番号を付けます。句と句のあいだの息は同じファイルに残し、1 秒より長い無音はそこで別のファイルにします。できたファイルが 10 秒未満のときは後ろのファイルとつなげ、最後の 1 つだけが 10 秒未満のときは前のファイルとつなげます。全体が 1 つにまとまるときは、番号のない 1 ファイルです。断片が複数あるときは、同じ順で短いクロスフェードをかけて 1 本に戻し、`_joined` を付けて保存します。女声を男声にするときは、歌の高さはキーの設定のまま、声の響きだけを下げます。伴奏の音色は変えません。

- GUI: `dist\VocalExtractor\VocalExtractor.exe`
- CLI: `dist\VocalExtractorCLI\VocalExtractorCLI.exe`

## 必要環境

- Python 3.10 以上
- 実行時パッケージ: numpy、scipy、miniaudio、lameenc
- AI 分離と变速・キー変更: torch、torchaudio、demucs、pedalboard
- GUI: 標準ライブラリの tkinter
- EXE ビルド: Windows 10 / 11 と PyInstaller

## インストール

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt
```

開発時のテスト依存関係:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## CLI

```powershell
python -m vocal_extractor song.mp3 -o vocals.wav --instrumental inst.wav
python -m vocal_extractor song.wav -o vocals.wav --instrumental inst.wav --speed 0.85 --semitones -2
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
| `--speed` | 再生速度。1 が原速、0.8 で遅くなる。音程は変わらない。範囲は 0.5 から 2.0 |
| `--semitones` | キー変更（半音）。負の値で下げる。長さは変わらない。範囲は -12 から 12 |

## GUI

```powershell
python -m vocal_extractor.gui
```

入力の MP3 または WAV を選び、出力先と形式（wav / mp3）を指定して「ボーカルを抽出」を押します。「伴奏の推定も保存する」を有効にすると、ボーカルを除いた音も保存します。速度は 100% が原速で、キーは半音です。負の値でキーが下がります。CPU では分離に数分かかることがあります。

## Windows で EXE をビルドする

### 手元でビルドする

Python 3.10 以上が入っている Windows で、リポジトリのルートから次を実行します。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

`scripts/build_windows.ps1` は `requirements-ai.txt` と `requirements-build.txt` をインストールし、PyInstaller に `vocal_extractor.spec` を渡します。成果物は `dist` にフォルダごと出力されます。

- `dist\VocalExtractor\VocalExtractor.exe` — tkinter GUI（コンソールなし）
- `dist\VocalExtractorCLI\VocalExtractorCLI.exe` — コマンドライン

依存関係をすでにインストールしてある環境では、再インストールを省略できます。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -SkipInstall
```

ビルドした CLI の例:

```powershell
.\dist\VocalExtractorCLI\VocalExtractorCLI.exe song.mp3 -o vocals.wav
```

GUI は `dist\VocalExtractor\VocalExtractor.exe` を起動します。

### GitHub Actions

`.github/workflows/build-windows-exe.yml` は `windows-latest` でテストを実行したあと、同じ spec から EXE をビルドします。push、pull request、手動実行（`workflow_dispatch`）で動き、成果物を `vocal-extractor-windows` というアーティファクト名でアップロードします。Actions の実行画面から `dist` の EXE をダウンロードできます。

## テスト

```powershell
python -m pytest -q
```

## 入出力

- 入力: `.mp3`、`.wav`
- 出力: `.mp3`、`.wav`（形式を省略したときの既定は WAV）
- 抽出結果はステレオです。速度とキーを指定したときは、ボーカルと伴奏の両方に同じ値を掛けます
