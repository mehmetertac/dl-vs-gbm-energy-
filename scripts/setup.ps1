# Create a Python 3.11 venv and install dev dependencies.
# Usage (from repo root):  .\scripts\setup.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Resolve-Python311 {
    try {
        $exe = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    } catch {}

    $fallback = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    if (Test-Path $fallback) { return $fallback }

    Write-Host ""
    Write-Host "Python 3.11 is required but was not found." -ForegroundColor Red
    Write-Host "Install it, then re-run this script:" -ForegroundColor Yellow
    Write-Host "  winget install Python.Python.3.11"
    Write-Host ""
    Write-Host "Why: torch<2.5 and numpy<2.0 have no wheels for Python 3.13."
    exit 1
}

$Py311 = Resolve-Python311
Write-Host "Using Python 3.11 at: $Py311"

$Recreate = $false
if (Test-Path ".venv\Scripts\python.exe") {
    $current = & .venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($current -ne "3.11") {
        Write-Host "Replacing existing .venv (Python $current) ..."
        $bak = ".venv.old"
        if (Test-Path $bak) { Remove-Item -Recurse -Force $bak -ErrorAction SilentlyContinue }
        try {
            Rename-Item .venv $bak -ErrorAction Stop
        } catch {
            Write-Host ""
            Write-Host "Could not replace .venv (files in use). Close terminals/IDE using it, then re-run." -ForegroundColor Red
            Write-Host "Or manually: Rename-Item .venv .venv.old; then re-run setup.ps1"
            exit 1
        }
        $Recreate = $true
    }
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv with Python 3.11 ..."
    & $Py311 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}

Write-Host "Upgrading pip ..."
& .venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "Installing requirements-dev.txt (this may take several minutes) ..."
& .venv\Scripts\pip.exe install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host ""
Write-Host "Setup complete. Activate with:" -ForegroundColor Green
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Then run:" -ForegroundColor Green
Write-Host "  py scripts/run_deepar.py -v"
