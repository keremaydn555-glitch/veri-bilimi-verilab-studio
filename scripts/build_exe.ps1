$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Sanal ortam (.venv) bulunamadi. Once Baslat.bat dosyasini veya venv kurulumunu calistirin."
}

Write-Host "[1/2] PyInstaller kontrol ediliyor..."
& ".venv\Scripts\python.exe" -m pip install --upgrade pyinstaller

Write-Host "[2/2] VeriLab-Studio.exe derleniyor..."
& ".venv\Scripts\python.exe" -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name "VeriLab-Studio" `
    --add-data "data;data" `
    --hidden-import "matplotlib.backends.backend_qtagg" `
    --collect-submodules "sklearn.metrics._pairwise_distances_reduction" `
    run.py

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller basarisiz oldu (exit code: $LASTEXITCODE)."
}

Write-Host "[OK] Olusturulan dosya: $Root\dist\VeriLab-Studio.exe"
