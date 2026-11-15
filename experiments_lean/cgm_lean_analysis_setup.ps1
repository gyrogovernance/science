param()
$ErrorActionPreference = 'Stop'

# Project-local installation: no global Lean default or PATH changes.
$leanProjectRoot = $PSScriptRoot
$leanToolsRoot = Join-Path $leanProjectRoot '.tools'
$leanElanRoot = Join-Path $leanToolsRoot 'elan'
$leanLakePath = Join-Path $leanElanRoot 'bin/lake.exe'
$env:ELAN_HOME = $leanElanRoot

if (-not (Test-Path -LiteralPath $leanLakePath)) {
    New-Item -ItemType Directory -Force -Path $leanToolsRoot | Out-Null
    $leanInstallerArchive = Join-Path $leanToolsRoot 'elan-init.zip'
    $leanInstallerRoot = Join-Path $leanToolsRoot 'installer'
    Invoke-WebRequest 'https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-pc-windows-msvc.zip' -OutFile $leanInstallerArchive
    Expand-Archive -LiteralPath $leanInstallerArchive -DestinationPath $leanInstallerRoot -Force
    & (Join-Path $leanInstallerRoot 'elan-init.exe') -y --no-modify-path --default-toolchain none
    if ($LASTEXITCODE -ne 0) { throw 'Project-local Elan installation failed.' }
}

Push-Location $leanProjectRoot
try {
    $leanPinnedToolchain = (Get-Content -LiteralPath 'lean-toolchain' -Raw).Trim()
    & (Join-Path $leanElanRoot 'bin/elan.exe') toolchain install $leanPinnedToolchain
    if ($LASTEXITCODE -ne 0) { throw 'Pinned Lean toolchain installation failed.' }
    if (-not (Test-Path -LiteralPath '.lake/packages/mathlib')) {
        & $leanLakePath update
        if ($LASTEXITCODE -ne 0) { throw 'Pinned Mathlib dependency setup failed.' }
    }
    & $leanLakePath --version
    if ($LASTEXITCODE -ne 0) { throw 'Lean installation could not execute Lake.' }
} finally {
    Pop-Location
}
