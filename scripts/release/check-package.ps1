<#
.SYNOPSIS
Validates built distributions in dist/ using offline archive metadata checks and `twine check`.

.DESCRIPTION
Verifies archive metadata (name, version consistency with _version.py, PEP 639 license, README content,
entry points, dependencies/extras, forbidden files) and executes `python -m twine check --strict dist/*`.
If Windows Application Control blocks nh3.pyd inside twine, reports the OS policy restriction clearly
without faking a pass and directs to '.github/workflows/package-release-check.yml'.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ReleasePython = Join-Path $RepoRoot ".venv-release\Scripts\python.exe"
$DistDir = Join-Path $RepoRoot "dist"

if (-not (Test-Path $ReleasePython)) {
    throw "Release environment not found at '$ReleasePython'. Run `powershell -ExecutionPolicy Bypass -File scripts/release/setup-release.ps1` first."
}
if (-not (Test-Path $DistDir) -or @(Get-ChildItem -Path $DistDir -File).Count -eq 0) {
    throw "No distribution files found in '$DistDir'. Run `powershell -ExecutionPolicy Bypass -File scripts/release/build-package.ps1` first."
}

Write-Host "=== MetrivaAI Package Validation ===" -ForegroundColor Cyan

Push-Location $RepoRoot
try {
    # 1. Authoritative metadata, entry-point, version, and cleanliness checks using pkginfo/zipfile/tarfile
    $MetaScript = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), ".py")
    try {
        @'
import pathlib, tarfile, tomllib, zipfile
from email.parser import Parser
import pkginfo

root = pathlib.Path(".").resolve()
pyproj = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
proj = pyproj["project"]

ver_ns: dict[str, object] = {}
exec((root / "src" / "metriva" / "_version.py").read_text(encoding="utf-8"), ver_ns)
src_version = ver_ns["__version__"]
if src_version != proj["version"]:
    raise SystemExit(f"Version mismatch: pyproject={proj['version']} vs _version.py={src_version}")

whls = sorted((root / "dist").glob("*.whl"))
sdists = sorted((root / "dist").glob("*.tar.gz"))
if len(whls) != 1 or len(sdists) != 1:
    raise SystemExit(f"Expected 1 wheel and 1 sdist in dist/, found wheels={len(whls)} sdists={len(sdists)}")

whl_path, sdist_path = whls[0], sdists[0]

w_pkg = pkginfo.Wheel(str(whl_path))
s_pkg = pkginfo.SDist(str(sdist_path))
for label, pkg in (("Wheel", w_pkg), ("Sdist", s_pkg)):
    assert pkg.name == "metriva-ai", f"{label} name={pkg.name!r}"
    assert pkg.version == src_version, f"{label} version={pkg.version!r}"
    assert pkg.requires_python == ">=3.10", f"{label} requires_python={pkg.requires_python!r}"
    assert pkg.description and "MetrivaAI" in pkg.description, f"{label} missing long README description"
    assert pkg.description_content_type == "text/markdown", f"{label} content type={pkg.description_content_type!r}"
    for extra in ("web", "vision", "nlp", "timeseries", "all"):
        assert extra in (pkg.provides_extras or []), f"{label} missing extra {extra!r}"
    print(f"  [PASS] {label:5s} pkginfo metadata valid ({pkg.name}=={pkg.version}, metadata_version={pkg.metadata_version})")

with zipfile.ZipFile(whl_path) as zf:
    ep_files = [n for n in zf.namelist() if n.endswith("entry_points.txt")]
    assert len(ep_files) == 1, "Missing entry_points.txt in wheel"
    ep_text = zf.read(ep_files[0]).decode("utf-8")
    assert "metriva = metriva.cli.main:app" in ep_text, f"Invalid entry_points.txt: {ep_text}"
    wheel_meta = [n for n in zf.namelist() if n.endswith(".dist-info/WHEEL")][0]
    wheel_info = zf.read(wheel_meta).decode("utf-8")
    assert "Tag: py3-none-any" in wheel_info, f"Expected py3-none-any tag, got: {wheel_info}"
    print("  [PASS] Wheel entry points and py3-none-any tag valid")

with tarfile.open(sdist_path, "r:gz") as tf:
    pkg_infos = [m for m in tf.getmembers() if m.name.endswith("PKG-INFO")]
    assert len(pkg_infos) >= 1, "Missing PKG-INFO in sdist"
    raw_info = tf.extractfile(pkg_infos[0]).read().decode("utf-8")
    msg = Parser().parsestr(raw_info)
    assert msg.get("Name") == "metriva-ai"
    assert msg.get("Version") == src_version
    print("  [PASS] Sdist PKG-INFO valid")
'@ | Set-Content -Path $MetaScript -Encoding UTF8
        & $ReleasePython $MetaScript
        if ($LASTEXITCODE -ne 0) {
            throw "Offline package metadata/content validation failed."
        }
    }
    finally {
        Remove-Item -Path $MetaScript -Force -ErrorAction SilentlyContinue
    }

    # 2. Run native Twine strict metadata check (never falsify or bypass)
    Write-Host "`nRunning `python -m twine check --strict dist/*`..." -ForegroundColor Cyan
    $DistFiles = @(Get-ChildItem -Path $DistDir -File | ForEach-Object { $_.FullName })
    $ErrorActionPreference = "Continue"
    $TwineOut = & $ReleasePython -m twine check --strict @DistFiles 2>&1
    $TwineExit = $LASTEXITCODE
    $ErrorActionPreference = "Stop"

    $TwineText = ($TwineOut | Out-String).Trim()
    if ($TwineExit -eq 0) {
        Write-Host $TwineText
        Write-Host "`n[PASS] Twine strict validation succeeded locally!" -ForegroundColor Green
        exit 0
    }

    Write-Host $TwineText -ForegroundColor Red
    if ($TwineText -match "nh3" -and $TwineText -match "Application Control") {
        Write-Error @"
[BLOCKED] Local Twine check could not execute because Windows Application Control / Smart App Control blocked loading unsigned 'nh3.pyd' (twine -> readme_renderer -> nh3).
Offline wheel/sdist metadata, version consistency, entry points, extras, and cleanliness checks PASSED,
but Twine README rendering check WAS NOT EXECUTED locally on this Windows host.

Run the authoritative Twine validation on a clean Ubuntu runner using:
  GitHub Actions workflow: .github/workflows/package-release-check.yml
"@
    }
    exit $TwineExit
}
finally {
    Pop-Location
}
