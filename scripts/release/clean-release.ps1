<#
.SYNOPSIS
Cleans generated MetrivaAI build/release artifacts without touching user data or development environments.
#>
[CmdletBinding()]
param(
    [switch]$IncludeVenv
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Write-Host "=== Cleaning MetrivaAI Release Artifacts ===" -ForegroundColor Cyan

$Targets = @(
    (Join-Path $RepoRoot "dist"),
    (Join-Path $RepoRoot "build")
)

Get-ChildItem -Path (Join-Path $RepoRoot "src") -Filter "*.egg-info" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    $Targets += $_.FullName
}

if ($IncludeVenv) {
    $Targets += (Join-Path $RepoRoot ".venv-release")
}

$Removed = 0
foreach ($Target in $Targets) {
    if (Test-Path $Target) {
        Write-Host "Removing $Target" -ForegroundColor Yellow
        Remove-Item -Path $Target -Recurse -Force
        $Removed++
    }
}

Write-Host "[PASS] Release cleanup complete ($Removed item(s) removed). Development .venv and workspace data left untouched." -ForegroundColor Green
