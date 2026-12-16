# SANATAN KALKI - Acoustic Truth: Expo Mobile Client Launcher
param(
    [switch]$LanOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$MobileDir = Join-Path $RepoRoot "mobile_app"

if (-not (Test-Path $MobileDir)) {
    Write-Host "[ERROR] mobile_app directory not found at $MobileDir" -ForegroundColor Red
    exit 1
}

Set-Location $MobileDir

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SANATAN KALKI - Acoustic Truth | Expo Mobile App" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "[*] Scan the QR code below with Expo Go (Android / iOS)." -ForegroundColor Green
Write-Host ""

if ($LanOnly) {
    npx expo start
} else {
    npx expo start --tunnel
}
