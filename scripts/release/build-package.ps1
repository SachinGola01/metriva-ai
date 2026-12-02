<#
.SYNOPSIS
Builds clean PyPI wheel and source distribution artifacts into dist/ using .venv-release/.

.DESCRIPTION
Inspects any existing artifacts in dist/, validates repository hygiene, clears stale build caches,
runs `python -m build`, verifies exact wheel and sdist filenames, and checks archives for forbidden files.
#>
[CmdletBinding()]
param(
    [switch]$KeepExistingDist
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ReleasePython = Join-Path $RepoRoot ".venv-release\Scripts\python.exe"
$DistDir = Join-Path $RepoRoot "dist"
$BuildDir = Join-Path $RepoRoot "build"

if (-not (Test-Path $ReleasePython)) {
    throw "Release environment not found at '$ReleasePython'. Run `powershell -ExecutionPolicy Bypass -File scripts/release/setup-release.ps1` first."
}

Write-Host "=== MetrivaAI Release Package Build ===" -ForegroundColor Cyan

# Check existing release artifacts transparently before modifying dist/
if (Test-Path $DistDir) {
    $Existing = @(Get-ChildItem -Path $DistDir -File -ErrorAction SilentlyContinue)
    if ($Existing.Count -gt 0) {
        Write-Host "Existing artifacts found in dist/:" -ForegroundColor Yellow
        foreach ($item in $Existing) {
            Write-Host "  - $($item.Name) ($($item.Length) bytes, modified $($item.LastWriteTime.ToString('s')))"
        }
        if (-not $KeepExistingDist) {
            Write-Host "Clearing prior dist/ artifacts prior to fresh deterministic build..." -ForegroundColor Yellow
            Remove-Item -Path $DistDir -Recurse -Force
        }
    }
}

if (Test-Path $BuildDir) {
    Remove-Item -Path $BuildDir -Recurse -Force
}
Get-ChildItem -Path (Join-Path $RepoRoot "src") -Filter "*.egg-info" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    Remove-Item -Path $_.FullName -Recurse -Force
}

Push-Location $RepoRoot
try {
    Write-Host "Running isolated build (`python -m build`)..." -ForegroundColor Cyan
    & $ReleasePython -m build
    if ($LASTEXITCODE -ne 0) {
        throw "python -m build failed with exit code $LASTEXITCODE."
    }

    Write-Host "`nVerifying built artifacts in dist/..." -ForegroundColor Cyan
    & $ReleasePython -c "
import pathlib, re, sys, tarfile, tomllib, zipfile

root = pathlib.Path('.').resolve()
pyproj = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
name = pyproj['project']['name']
version = pyproj['project']['version']
norm_name = re.sub(r'[-_.]+', '_', name)

expected_whl = root / 'dist' / f'{norm_name}-{version}-py3-none-any.whl'
expected_sdist = root / 'dist' / f'{norm_name}-{version}.tar.gz'

missing = [str(p) for p in (expected_whl, expected_sdist) if not p.is_file()]
if missing:
    raise SystemExit(f'Missing expected build artifacts: {missing}')

forbidden_tokens = (
    '.env',
    '.joblib',
    '.onnx',
    '.pt',
    '.pth',
    '.safetensors',
    'node_modules/',
    '.venv/',
    '.venv-release/',
    '.git/',
    '.metriva/',
    'tests/',
    'scratch/',
)

with zipfile.ZipFile(expected_whl) as zf:
    w_names = zf.namelist()
    bad_w = [n for n in w_names if any(tok in n.lower() for tok in forbidden_tokens)]
    if bad_w:
        raise SystemExit(f'Forbidden entries in wheel: {bad_w}')
    print(f'  [OK] Wheel : {expected_whl.name} ({expected_whl.stat().st_size} bytes, {len(w_names)} entries)')

with tarfile.open(expected_sdist, 'r:gz') as tf:
    s_names = tf.getnames()
    bad_s = [n for n in s_names if any(tok in n.lower() for tok in forbidden_tokens)]
    if bad_s:
        raise SystemExit(f'Forbidden entries in sdist: {bad_s}')
    print(f'  [OK] Sdist : {expected_sdist.name} ({expected_sdist.stat().st_size} bytes, {len(s_names)} entries)')
"
    if ($LASTEXITCODE -ne 0) {
        throw "Artifact verification failed."
    }

    Write-Host "`n[PASS] Clean distribution artifacts built successfully in $DistDir" -ForegroundColor Green
}
finally {
    Pop-Location
}
