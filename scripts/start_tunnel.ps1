# SANATAN KALKI - Acoustic Truth: Cloudflare Quick Tunnel Launcher
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SANATAN KALKI - Acoustic Truth | Cloudflare Quick Tunnel" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Locate cloudflared in PATH or tools\cloudflared.exe
$CloudflaredExe = $null
$InPath = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($InPath) {
    $CloudflaredExe = $InPath.Source
} elseif (Test-Path (Join-Path $RepoRoot "tools\cloudflared.exe")) {
    $CloudflaredExe = Join-Path $RepoRoot "tools\cloudflared.exe"
}

if (-not $CloudflaredExe) {
    Write-Host ""
    Write-Host "[ERROR] 'cloudflared' CLI not found in PATH or tools\cloudflared.exe." -ForegroundColor Red
    Write-Host ""
    Write-Host "Install in 1 command via Winget:" -ForegroundColor Yellow
    Write-Host "  winget install --id Cloudflare.cloudflared" -ForegroundColor Green
    Write-Host ""
    Write-Host "Or download cloudflared-windows-amd64.exe manually into tools\cloudflared.exe:" -ForegroundColor Yellow
    Write-Host "  https://github.com/cloudflare/cloudflared/releases/latest" -ForegroundColor Cyan
    exit 1
}

Write-Host "[*] Using cloudflared: $CloudflaredExe" -ForegroundColor Green
Write-Host ""
Write-Host "IMPORTANT:" -ForegroundColor Yellow
Write-Host "  Copy the https://*.trycloudflare.com URL and paste it into" -ForegroundColor White
Write-Host "  Mobile App -> Settings -> Backend Server URL." -ForegroundColor Cyan
Write-Host ""

& $CloudflaredExe tunnel --url http://127.0.0.1:8000 --protocol http2 --edge-ip-version 4
