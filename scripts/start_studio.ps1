# ForensiVision V5 — Full-Stack AI Studio Baslatici
# Kullanim:
#   .\scripts\start_studio.ps1

# Hata durumunda betigi durdur ve proje kok/ortam yollarini cozumle
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $Root "frontend"

# FastAPI backend sunucusunu ayri PowerShell penceresinde baslat
Write-Host "ForensiVision V5 Backend baslatiliyor (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root'; & '$VenvPython' -m uvicorn forensivision.backend.app:app --host 127.0.0.1 --port 8000"
)

# React/Vite gelistirme sunucusunu ayri PowerShell penceresinde baslat
Write-Host "ForensiVision V5 React Frontend baslatiliyor (http://localhost:5173)..." -ForegroundColor Green
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$FrontendDir'; npm run dev"
)

# Kullaniciya erisim adresini bildir
Write-Host "Hazir! Tarayicida http://localhost:5173 adresini acin." -ForegroundColor Yellow
