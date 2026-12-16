# SANATAN KALKI - Acoustic Truth: One-Click FastAPI Mobile Backend Launcher
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SANATAN KALKI - Acoustic Truth | FastAPI Mobile Bridge" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Activate local virtual environment if present
$VenvActivate = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    Write-Host "[*] Activating virtual environment: .venv" -ForegroundColor Green
    & $VenvActivate
} else {
    Write-Host "[!] .venv not found, using system Python on PATH" -ForegroundColor Yellow
}

# Detect primary LAN IPv4 address (excluding loopback & APIPA 169.254.x.x)
$LanIp = "127.0.0.1"
try {
    $Candidates = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -ne "127.0.0.1" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.InterfaceAlias -notlike "*Loopback*"
        } |
        Sort-Object -Property InterfaceMetric
    if ($Candidates) {
        $LanIp = ($Candidates | Select-Object -First 1).IPAddress
    }
} catch {
    # Fallback via .NET DNS lookup
    $HostIps = [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
        Where-Object { $_.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and $_.IPAddressToString -ne "127.0.0.1" }
    if ($HostIps) {
        $LanIp = ($HostIps | Select-Object -First 1).IPAddressToString
    }
}

Write-Host ""
Write-Host "  Local LAN URL : http://${LanIp}:8000" -ForegroundColor Green
Write-Host "  Swagger Docs  : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host "  Health Check  : http://127.0.0.1:8000/health" -ForegroundColor Cyan
Write-Host ""

python -m uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
