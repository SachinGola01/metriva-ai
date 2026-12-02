<#
.SYNOPSIS
Creates and initializes the dedicated isolated release environment (.venv-release/) for MetrivaAI.

.DESCRIPTION
Verifies Python 3.13, creates an isolated virtual environment at .venv-release/, upgrades pip,
and installs ONLY packaging/validation dependencies without modifying .venv or global Python.
#>
[CmdletBinding()]
param(
    [string]$PythonCommand = "python",
    [switch]$Recreate
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ReleaseVenv = Join-Path $RepoRoot ".venv-release"
$ReleasePython = Join-Path $ReleaseVenv "Scripts\python.exe"

Write-Host "=== MetrivaAI Release Environment Setup ===" -ForegroundColor Cyan
Write-Host "Repository Root : $RepoRoot"

# Locate and verify Python 3.13 cleanly before touching disk
$BasePythonCmd = Get-Command $PythonCommand -ErrorAction SilentlyContinue
if (-not $BasePythonCmd) {
    $PyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($PyLauncher) {
        $ResolvedExe = & py -3.13 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ResolvedExe) {
            $BasePythonExe = $ResolvedExe.Trim()
        }
        else {
            throw "Python 3.13 was not found via '$PythonCommand' or 'py -3.13'. Install Python 3.13 (64-bit) first."
        }
    }
    else {
        throw "Python executable '$PythonCommand' not found on PATH."
    }
}
else {
    $BasePythonExe = $BasePythonCmd.Source
}

$VersionCheck = & $BasePythonExe -c "import sys, platform; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{platform.architecture()[0]}|{sys.executable}')"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to inspect Python interpreter at '$BasePythonExe'."
}

$Parts = $VersionCheck.Trim().Split("|")
$PyVersionStr = $Parts[0]
$PyArch = $Parts[1]
$ResolvedBase = $Parts[2]

if (-not $PyVersionStr.StartsWith("3.13.")) {
    throw "Expected Python 3.13.x for .venv-release setup, but '$ResolvedBase' reported Python $PyVersionStr. Pass -PythonCommand or ensure Python 3.13 is first on PATH."
}
if ($PyArch -ne "64bit") {
    throw "Expected 64-bit Python interpreter, found $PyArch ($ResolvedBase)."
}

Write-Host "Base Python     : $PyVersionStr ($PyArch) [$ResolvedBase]"

if ($Recreate -and (Test-Path $ReleaseVenv)) {
    Write-Host "Removing existing .venv-release because -Recreate was specified..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $ReleaseVenv
}

if (-not (Test-Path $ReleasePython)) {
    Write-Host "Creating isolated release environment at $ReleaseVenv..." -ForegroundColor Cyan
    & $ResolvedBase -m venv $ReleaseVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment at $ReleaseVenv."
    }
}
else {
    Write-Host "Using existing .venv-release at $ReleaseVenv" -ForegroundColor Green
}

Write-Host "Upgrading pip inside .venv-release..." -ForegroundColor Cyan
& $ReleasePython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip inside .venv-release."
}

# Keep packaging toolchain completely separate from MetrivaAI runtime dependencies.
# Version floors ensure full PEP 639 (Metadata 2.4 License-Expression / License-File) support.
$PackagingConstraints = @(
    "setuptools>=77.0.3,<86",
    "wheel>=0.45.0",
    "build>=1.2.2",
    "twine>=6.2.0",
    "pkginfo>=1.12.0",
    "packaging>=24.2"
)

Write-Host "Installing isolated packaging tools: $($PackagingConstraints -join ', ')" -ForegroundColor Cyan
& $ReleasePython -m pip install --upgrade @PackagingConstraints
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install packaging dependencies into .venv-release."
}

Write-Host "`nInstalled versions in .venv-release:" -ForegroundColor Cyan
& $ReleasePython -c "import importlib.metadata as md
for p in ('pip', 'setuptools', 'wheel', 'build', 'twine', 'readme-renderer', 'nh3', 'pkginfo', 'packaging'):
    try:
        print(f'  {p:16s} {md.version(p)}')
    except md.PackageNotFoundError:
        print(f'  {p:16s} NOT INSTALLED')
"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to verify installed package versions in .venv-release."
}

# Diagnostic probe for Windows Smart App Control / WDAC blocking of unsigned nh3.pyd
Write-Host "`nProbing Twine readme_renderer / nh3 import compatibility..." -ForegroundColor Cyan
$ErrorActionPreference = "Continue"
$ProbeOutput = & $ReleasePython -c "import nh3, readme_renderer.rst, readme_renderer.markdown; print('NH3_OK')" 2>&1
$ProbeCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"

if ($ProbeCode -eq 0) {
    Write-Host "[PASS] nh3 & readme_renderer loaded cleanly inside .venv-release." -ForegroundColor Green
}
else {
    $ProbeText = ($ProbeOutput | Out-String).Trim()
    if ($ProbeText -match "Application Control policy|nh3") {
        Write-Warning @"
[INFO] .venv-release was created cleanly, and all packaging tools are installed.
However, Windows Application Control / Smart App Control blocked loading unsigned 'nh3.pyd' inside twine -> readme_renderer:
$ProbeText

Actionable guidance:
- Do NOT disable Windows security policies or download external DLLs.
- You can still build clean distributions (`scripts/release/build-package.ps1`), run offline metadata/archive checks (`scripts/release/check-package.ps1`), and run clean install tests (`scripts/release/test-install.ps1`).
- Authoritative 'twine check --strict dist/*' validation runs cleanly on Ubuntu GitHub Actions via '.github/workflows/package-release-check.yml'.
"@
    }
    else {
        Write-Warning "Diagnostic probe returned code ${ProbeCode}:`n$ProbeText"
    }
}

Write-Host "`n[PASS] Dedicated release environment ready at $ReleaseVenv" -ForegroundColor Green
