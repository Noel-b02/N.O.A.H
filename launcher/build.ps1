# Builds Noah.exe (the tray launcher) into the repo root using the C# compiler
# that ships with Windows - nothing to install. Re-run after editing
# launcher\NoahLauncher.cs. Usage:  powershell -File launcher\build.ps1

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "C# compiler not found at $csc" }

# Draw a simple icon (cyan ring + N on a dark disc) so the exe and tray icon aren't generic.
Add-Type -AssemblyName System.Drawing
$size = 48
$bmp = New-Object System.Drawing.Bitmap $size, $size
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = 'AntiAlias'
$g.TextRenderingHint = 'AntiAliasGridFit'
$g.Clear([System.Drawing.Color]::Transparent)
$g.FillEllipse((New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 8, 14, 24))), 1, 1, $size - 3, $size - 3)
$pen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(255, 0, 240, 255)), 3
$g.DrawEllipse($pen, 2, 2, $size - 5, $size - 5)
$font = New-Object System.Drawing.Font 'Consolas', 22, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fmt = New-Object System.Drawing.StringFormat
$fmt.Alignment = 'Center'; $fmt.LineAlignment = 'Center'
$g.DrawString('N', $font, (New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 0, 240, 255))), (New-Object System.Drawing.RectangleF 0, 1, $size, $size), $fmt)
$g.Dispose()

# Same image as the page favicon, so Noah's app window/taskbar entry shows it too.
$bmp.Save((Join-Path $repoRoot 'public\noah-icon.png'), [System.Drawing.Imaging.ImageFormat]::Png)

$icoPath = Join-Path $PSScriptRoot 'noah.ico'
$icon = [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
$fs = [System.IO.File]::Create($icoPath)
$icon.Save($fs)
$fs.Close()

$out = Join-Path $repoRoot 'Noah.exe'
& $csc /nologo /target:winexe "/out:$out" "/win32icon:$icoPath" `
    /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll `
    (Join-Path $PSScriptRoot 'NoahLauncher.cs')
if ($LASTEXITCODE -ne 0) { throw "csc failed ($LASTEXITCODE)" }

Write-Host "Built $out"
