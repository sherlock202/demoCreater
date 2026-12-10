# Build VocalExtractor.exe (GUI) and VocalExtractorCLI.exe with PyInstaller.
param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

if (-not $SkipInstall) {
    Write-Host "Installing runtime and build dependencies..."
    python -m pip install --upgrade pip
    python -m pip install -r requirements-ai.txt -r requirements-build.txt
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Building Windows executables from vocal_extractor.spec..."
python -m PyInstaller --noconfirm --clean vocal_extractor.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

$dist = Join-Path $Root "dist"
$exes = @(Get-ChildItem -Path $dist -Filter "*.exe" -Recurse -ErrorAction SilentlyContinue)
if ($exes.Count -eq 0) {
    throw "No EXE was produced in $dist"
}

Write-Host "Built:"
foreach ($exe in $exes) {
    Write-Host $exe.FullName
}
