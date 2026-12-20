@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
    if not errorlevel 1 goto run_app
    echo [BILGI] Mevcut .venv baska bilgisayardan tasinmis veya bozuk, yeniden olusturuluyor...
    rmdir /s /q ".venv"
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.14 -c "import sys" >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=py -3.14"
    ) else (
        set "PY_CMD=py -3"
    )
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo [HATA] Sistemde Python 3 bulunamadi. Lutfen Python 3.12+ yukleyin.
        pause
        exit /b 1
    )
)

echo [1/2] Sanal ortam (.venv) olusturuluyor...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    pause
    exit /b 1
)

echo [2/2] Bagimliliklar yukleniyor...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [HATA] Bagimliliklar yuklenemedi.
    pause
    exit /b 1
)

:run_app
if not exist "data\telco_customer_churn.csv" (
    echo [BILGI] Ornek veri setleri indiriliyor...
    ".venv\Scripts\python.exe" scripts\download_datasets.py
)

echo VeriLab Studio baslatiliyor...
".venv\Scripts\python.exe" run.py
if errorlevel 1 (
    echo [HATA] Uygulama beklenmedik bir hatayla kapandi.
    pause
    exit /b 1
)
