# TradeOS source install on Windows (spec 9.1): Python venv + pip, npm install + build, init.
#   .\scripts\setup.ps1            # then:  .\.venv\Scripts\tradeos ui
#   .\scripts\setup.ps1 -SkipWeb   # engine only, no Node.js needed
# Needs Python 3.11+ on PATH, and Node.js 20+ with npm for the web app. Uses the pip and npm
# registries only. Safe to run twice.
param([switch]$SkipWeb, [switch]$SkipDemo)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found. $hint" }
}
Need python "Install Python 3.11 or newer from python.org and reopen the terminal."
$ver = python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$ver -lt [version]"3.11") { throw "Python $ver found; TradeOS needs 3.11 or newer." }

Write-Host "[1/5] Python environment"
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --quiet --upgrade pip
.\.venv\Scripts\python.exe -m pip install --quiet -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if (-not $SkipWeb) {
    Write-Host "[2/5] Web app (npm install, build)"
    Need npm "Install Node.js LTS from nodejs.org, or run with -SkipWeb."
    Push-Location web
    try {
        if (Test-Path package-lock.json) { npm ci --no-audit --no-fund } else { npm install --no-audit --no-fund }
        if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "web build failed" }
    } finally { Pop-Location }
} else { Write-Host "[2/5] Web app skipped" }

Write-Host "[3/5] Data folders and instruments"
.\.venv\Scripts\tradeos.exe init
if ($LASTEXITCODE -ne 0) { throw "tradeos init failed" }

Write-Host "[4/5] Keys file"
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "created .env (no key is required for the demo)" }

if (-not $SkipDemo) {
    Write-Host "[5/5] Offline demo check"
    .\.venv\Scripts\tradeos.exe demo
    if ($LASTEXITCODE -ne 0) { throw "tradeos demo failed" }
} else { Write-Host "[5/5] Demo skipped" }

Write-Host ""
Write-Host "Done. Start the app with:  .\.venv\Scripts\tradeos ui"
