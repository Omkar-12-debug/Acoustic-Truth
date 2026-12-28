# SANATAN KALKI - Acoustic Truth: Expo Mobile Client Launcher
param(
    [ValidateSet("tunnel", "lan")]
    [string]$Mode = "tunnel",
    [switch]$LanOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$MobileDir = Join-Path $RepoRoot "mobile_app"

if (-not (Test-Path (Join-Path $MobileDir "package.json"))) {
    Write-Host "[ERROR] mobile_app/package.json not found at $MobileDir" -ForegroundColor Red
    exit 1
}

if ($LanOnly) {
    $Mode = "lan"
}

Set-Location $MobileDir

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SANATAN KALKI - Acoustic Truth | Expo Mobile App ($Mode)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "[*] Working directory: $MobileDir" -ForegroundColor DarkGray
Write-Host "[*] Scan the QR code below with Expo Go (Android / iOS)." -ForegroundColor Green
Write-Host ""

if ($Mode -eq "lan") {
    npx expo start --lan
} else {
    npx expo start --tunnel
}
