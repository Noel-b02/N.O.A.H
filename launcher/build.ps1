# Builds Noah.exe (the tray launcher) into the repo root using the C# compiler
# that ships with Windows - nothing to install. Re-run after editing
# launcher\NoahLauncher.cs or launcher\make-icon.ps1. Quit Noah first
# (Noah.exe --quit) - Windows won't let a running exe be overwritten.
# Usage:  powershell -File launcher\build.ps1

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "C# compiler not found at $csc" }

# App icon (the HUD's "core") -> launcher\noah.ico + public\noah-icon.png
& (Join-Path $PSScriptRoot 'make-icon.ps1')
$icoPath = Join-Path $PSScriptRoot 'noah.ico'

$out = Join-Path $repoRoot 'Noah.exe'
# /win32icon sets the exe's icon (Explorer, shortcuts); /resource embeds the
# same .ico so the tray can load its proper 16px frame instead of shrinking 32px.
& $csc /nologo /target:winexe "/out:$out" "/win32icon:$icoPath" "/resource:$icoPath,Noah.noah.ico" `
    /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll `
    (Join-Path $PSScriptRoot 'NoahLauncher.cs')
if ($LASTEXITCODE -ne 0) { throw "csc failed ($LASTEXITCODE)" }

Write-Host "Built $out"
