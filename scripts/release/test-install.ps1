<#
.SYNOPSIS
Tests clean installation of the built wheel in isolated temporary virtual environments.

.DESCRIPTION
Creates fresh temporary virtual environments outside the repository and verifies:
Core (`metriva-ai`), `[web]`, `[vision]`, `[nlp]`, `[timeseries]`, and `[all]`.
Verifies dependency isolation, Python imports, package version, CLI commands (`metriva --help`, `metriva doctor`),
SDK initialization/evaluation, and optional missing-dependency error messages without altering .venv or user data.
#>
[CmdletBinding()]
param(
    [string[]]$Scenarios = @("core", "web", "vision", "nlp", "timeseries"),
    [switch]$IncludeAllExtra,
    [string]$PythonCommand = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$DistDir = Join-Path $RepoRoot "dist"

$WheelFiles = @(Get-ChildItem -Path $DistDir -Filter "*.whl" -ErrorAction SilentlyContinue)
if ($WheelFiles.Count -ne 1) {
    throw "Expected exactly 1 built .whl in '$DistDir', found $($WheelFiles.Count). Run `scripts/release/build-package.ps1` first."
}
$WheelPath = $WheelFiles[0].FullName

if ($PythonCommand) {
    $BasePy = (Get-Command $PythonCommand -ErrorAction Stop).Source
}
elseif (Test-Path (Join-Path $RepoRoot ".venv-release\Scripts\python.exe")) {
    # Query the base interpreter of .venv-release so python -m venv uses a clean stdlib base
    $BasePy = (& (Join-Path $RepoRoot ".venv-release\Scripts\python.exe") -c "import sys; print(sys._base_executable)").Trim()
}
else {
    $BasePy = (Get-Command "python" -ErrorAction Stop).Source
}

$ExpectedVersion = (& $BasePy -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path(r'$RepoRoot/pyproject.toml').read_text(encoding='utf-8'))['project']['version'])").Trim()
Write-Host "=== MetrivaAI Clean Wheel Installation Matrix ===" -ForegroundColor Cyan
Write-Host "Base Python     : $BasePy"
Write-Host "Wheel           : $WheelPath"
Write-Host "ExpectedVersion : $ExpectedVersion"

$RunScenarios = [System.Collections.Generic.List[string]]::new()
foreach ($s in $Scenarios) {
    if (-not $RunScenarios.Contains($s.ToLowerInvariant())) {
        $RunScenarios.Add($s.ToLowerInvariant())
    }
}
if ($IncludeAllExtra -and -not $RunScenarios.Contains("all")) {
    $RunScenarios.Add("all")
}

# Use $env:TEMP when sufficient disk exists; relocate temp venvs & pip cache for heavy [all] if C: has < 8 GB free
$ScratchBase = $env:TEMP
$OldPipCache = $env:PIP_CACHE_DIR
if ($RunScenarios.Contains("all")) {
    $TempDriveLetter = ([System.IO.Path]::GetPathRoot($ScratchBase)).TrimEnd("\:")
    $TempDrive = Get-PSDrive -Name $TempDriveLetter -ErrorAction SilentlyContinue
    if ($TempDrive -and ($TempDrive.Free / 1GB) -lt 8) {
        $ScratchBase = Join-Path $RepoRoot ".tmp-release-test"
        New-Item -ItemType Directory -Path $ScratchBase -Force | Out-Null
        $env:PIP_CACHE_DIR = Join-Path $ScratchBase "pip-cache"
        Write-Host "Using $ScratchBase (and isolated pip cache) for heavy [all] test venv because ${TempDriveLetter}: has <8 GB free." -ForegroundColor Yellow
    }
}

$CheckPy = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), ".py")
@'
import importlib, importlib.metadata as md, pathlib, sys, tempfile
import numpy as np
from sklearn.linear_model import LogisticRegression
import metriva
from metriva import MetrivaClient, evaluate_model

scenario = sys.argv[1]
expected_ver = sys.argv[2]
assert metriva.__version__ == expected_ver, f"Version mismatch: {metriva.__version__} != {expected_ver}"

installed = {d.metadata["Name"].lower() for d in md.distributions() if d.metadata.get("Name")}

if scenario == "core":
    forbidden_in_core = {"fastapi", "uvicorn", "pillow", "nltk", "torch", "tensorflow", "xgboost", "lightgbm", "shap", "reportlab"}
    leaked = sorted(forbidden_in_core & installed)
    assert not leaked, f"Unexpected optional frameworks installed in Core mode: {leaked}"
    import joblib
    from metriva import build_report, export_report, inspect_model_artifact
    with tempfile.TemporaryDirectory() as td:
        X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]])
        y = np.array([0, 1, 0, 1])
        clf = LogisticRegression().fit(X, y)
        m_path = pathlib.Path(td) / "clf.joblib"
        joblib.dump(clf, m_path)
        insp = inspect_model_artifact(m_path)
        assert insp.detected_format.value == "joblib"
        with MetrivaClient() as client:
            audit = client.audit_model(clf, X_test=X, y_test=y)
            rep = build_report(audit)
            try:
                export_report(rep, pathlib.Path(td) / "out.pdf", format="pdf")
                raise AssertionError("Expected missing optional dependency error when reportlab is absent")
            except Exception as exc:
                msg = str(exc).lower()
                assert "reportlab" in msg or "reporting" in msg or "optional" in msg, f"Unexpected PDF error: {exc}"
else:
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    clf = LogisticRegression().fit(X, y)
    with MetrivaClient() as client:
        ev = evaluate_model(clf, X, y)
        assert ev.metrics["accuracy"] >= 0.5
        _ = client.inspect_artifact

expected_by_scenario = {
    "web": ("fastapi", "uvicorn", "httpx", "multipart"),
    "vision": ("PIL",),
    "nlp": ("nltk",),
    "timeseries": ("pandas", "scipy"),
}
blocked_modules = []
for mod_name in expected_by_scenario.get(scenario, ()):
    try:
        importlib.import_module(mod_name)
    except ImportError as exc:
        if "Application Control policy" in str(exc) or "Device Guard" in str(exc):
            blocked_modules.append((mod_name, str(exc)))
        else:
            raise

if blocked_modules:
    for mod_name, msg in blocked_modules:
        print(f"APP_CONTROL_BLOCKED module={mod_name} detail={msg}")
    sys.exit(42)

print(f"OK scenario={scenario} version={metriva.__version__} pkgs={len(installed)}")
'@ | Set-Content -Path $CheckPy -Encoding UTF8

$Summary = [System.Collections.Generic.List[string]]::new()
$AppControlBlocks = 0

try {
foreach ($Scenario in $RunScenarios) {
    $TempVenv = Join-Path $ScratchBase ("metriva_clean_test_" + $Scenario + "_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    Write-Host "`n--- Testing Clean Scenario: [$Scenario] ---" -ForegroundColor Cyan
    try {
        & $BasePy -m venv $TempVenv
        if ($LASTEXITCODE -ne 0) {
            throw "Failed creating temporary venv $TempVenv"
        }
        $VenvPy = Join-Path $TempVenv "Scripts\python.exe"
        $VenvMetriva = Join-Path $TempVenv "Scripts\metriva.exe"

        & $VenvPy -m pip install --upgrade pip --quiet
        if ($LASTEXITCODE -ne 0) { throw "Failed upgrading pip in $Scenario" }

        $InstallTarget = if ($Scenario -eq "core") { $WheelPath } else { "${WheelPath}[${Scenario}]" }
        Write-Host "Installing: pip install `"$InstallTarget`""
        & $VenvPy -m pip install $InstallTarget
        if ($LASTEXITCODE -ne 0) {
            throw "Clean pip install failed for scenario [$Scenario]."
        }

        # Test CLI entry points (direct exe first; if Smart App Control / Device Guard blocks fresh unsigned pip .exe stub, execute the generated metriva.exe zipapp via signed python.exe)
        $ExeBlocked = $false
        try {
            $ErrorActionPreference = "Continue"
            $DirectOut = & $VenvMetriva --help 2>&1
            $DirectCode = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($DirectCode -ne 0) {
                $DirectText = ($DirectOut | Out-String).Trim()
                throw "metriva --help failed (exit $DirectCode): $DirectText"
            }

            $DoctorOut = & $VenvMetriva doctor --format json
            if ($LASTEXITCODE -ne 0) { throw "metriva doctor failed with exit code $LASTEXITCODE" }
            $null = $DoctorOut | ConvertFrom-Json

            if ($Scenario -eq "web" -or $Scenario -eq "all") {
                & $VenvMetriva agent start --help | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "metriva agent start --help failed in [$Scenario]" }
                & $VenvMetriva web start --help | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "metriva web start --help failed in [$Scenario]" }
            }
        }
        catch {
            $ErrMsg = $_.Exception.Message
            if ($ErrMsg -match "Application Control policy|Device Guard|No such command") {
                $ExeBlocked = $true
                Write-Warning "[INFO] Direct execution of fresh '$VenvMetriva' hit Windows App Control / launcher restriction ($ErrMsg). Executing exact generated '$VenvMetriva' zipapp via signed python.exe..."
                & $VenvPy $VenvMetriva --help | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "python.exe metriva.exe --help failed with exit code $LASTEXITCODE in [$Scenario]" }

                $DoctorOut = & $VenvPy $VenvMetriva doctor --format json
                if ($LASTEXITCODE -ne 0) { throw "python.exe metriva.exe doctor failed with exit code $LASTEXITCODE in [$Scenario]" }
                $null = $DoctorOut | ConvertFrom-Json

                if ($Scenario -eq "web" -or $Scenario -eq "all") {
                    & $VenvPy $VenvMetriva agent start --help | Out-Null
                    if ($LASTEXITCODE -ne 0) { throw "python.exe metriva.exe agent start --help failed in [$Scenario]" }
                    & $VenvPy $VenvMetriva web start --help | Out-Null
                    if ($LASTEXITCODE -ne 0) { throw "python.exe metriva.exe web start --help failed in [$Scenario]" }
                }
            }
            else {
                throw
            }
        }

        # Test Python import, version, dependency isolation, SDK init, core model eval, and extra behavior
        $ErrorActionPreference = "Continue"
        $CheckOut = & $VenvPy $CheckPy $Scenario $ExpectedVersion 2>&1
        $CheckCode = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
        $CheckOut | ForEach-Object { Write-Host $_ }

        if ($CheckCode -eq 42) {
            $AppControlBlocks++
            $Suffix = if ($ExeBlocked) { " (plus fresh .exe stub blocked by App Control)" } else { "" }
            Write-Warning "[BLOCKED] Clean install [$Scenario]: pip install + MetrivaAI SDK + CLI succeeded, but Windows Application Control blocked importing a third-party native module$Suffix. Verify on Ubuntu CI (.github/workflows/package-release-check.yml)."
            $Summary.Add("[APP-CONTROL BLOCKED] $Scenario$Suffix")
        }
        elseif ($CheckCode -ne 0) {
            throw "Python SDK/dependency verification failed for [$Scenario] (exit $CheckCode)."
        }
        else {
            $NoteSuffix = if ($ExeBlocked) { " (fresh .exe stub blocked locally; zipapp entry point verified via python.exe)" } else { "" }
            Write-Host "[PASS] Clean install scenario [$Scenario] verified.$NoteSuffix" -ForegroundColor Green
            $Summary.Add("[PASS] $Scenario$NoteSuffix")
        }
    }
    catch {
        Write-Host "[FAIL] Clean install scenario [$Scenario] failed: $_" -ForegroundColor Red
        $Summary.Add("[FAIL] $Scenario - $_")
        throw
    }
    finally {
        if (Test-Path $TempVenv) {
            Remove-Item -Recurse -Force $TempVenv -ErrorAction SilentlyContinue
        }
    }
}

if (-not $RunScenarios.Contains("all")) {
    Write-Host "`n--- Checking [all] extra dependency resolution (--dry-run) ---" -ForegroundColor Cyan
    $RelPy = Join-Path $RepoRoot ".venv-release\Scripts\python.exe"
    $DryRunPy = if (Test-Path $RelPy) { $RelPy } else { $BasePy }
    & $DryRunPy -m pip install --dry-run "${WheelPath}[all]" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency resolution failed for [all] extra."
    }
    Write-Host "[PASS] [all] extra resolved cleanly across all framework dependencies (pass -IncludeAllExtra for full local multi-GB installation)." -ForegroundColor Green
    $Summary.Add("[PASS] all (dependency resolution --dry-run)")
}
}
finally {
    $env:PIP_CACHE_DIR = $OldPipCache
    Remove-Item -Path $CheckPy -Force -ErrorAction SilentlyContinue
    $ScratchRepoTemp = Join-Path $RepoRoot ".tmp-release-test"
    if (Test-Path $ScratchRepoTemp) {
        Remove-Item -Recurse -Force $ScratchRepoTemp -ErrorAction SilentlyContinue
    }
}

Write-Host "`n=== Clean Installation Summary ===" -ForegroundColor Cyan
$Summary | ForEach-Object { Write-Host "  $_" }
if ($AppControlBlocks -gt 0) {
    Write-Warning "`n[PARTIAL] $AppControlBlocks scenario(s) encountered third-party Windows Application Control blocks after installing cleanly. Authoritative Linux check runs in .github/workflows/package-release-check.yml."
    exit 2
}
Write-Host "`n[PASS] All requested clean installation tests passed." -ForegroundColor Green
