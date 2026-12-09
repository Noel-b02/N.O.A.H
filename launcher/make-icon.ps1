# Draws Noah's app icon: a static version of the animated "core" next to the
# N.O.A.H. title in public/index.html (dashed outer ring, dotted middle ring,
# double inner ring, cyan glow, glowing core). Ring opacities are bumped up
# from the HUD's (20-40%) so they survive at taskbar size, and the smallest
# sizes drop the dashed/dotted detail, which just turns to mush at 16-32px.
#
# Writes launcher\noah.ico (16-256px, used for Noah.exe and its tray icon) and
# public\noah-icon.png (the page favicon, which the app window/taskbar uses).
# Called by build.ps1; pass -PreviewPath to also save a side-by-side preview.

param([string]$PreviewPath)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$repoRoot = Split-Path -Parent $PSScriptRoot

function New-Color([int]$a, [string]$hex) {
    $c = [System.Drawing.ColorTranslator]::FromHtml($hex)
    [System.Drawing.Color]::FromArgb($a, $c.R, $c.G, $c.B)
}

function Add-Circle($g, $pen, [double]$cx, [double]$cy, [double]$r) {
    $g.DrawEllipse($pen, [single]($cx - $r), [single]($cy - $r), [single](2 * $r), [single](2 * $r))
}

# Renders the icon at $size px (drawn 4x larger, then downsampled for clean edges).
function New-CoreBitmap([int]$size) {
    $detail = $size -ge 48
    $S = $size * 4
    $c = $S / 2.0
    $big = New-Object System.Drawing.Bitmap $S, $S
    $g = [System.Drawing.Graphics]::FromImage($big)
    $g.SmoothingMode = 'AntiAlias'
    $g.Clear([System.Drawing.Color]::Transparent)

    # Dark backdrop disc (the HUD's slate-950), so it reads on light taskbars too.
    $g.FillEllipse((New-Object System.Drawing.SolidBrush (New-Color 255 '#020617')), 0, 0, $S, $S)

    if ($detail) {
        # Outer ticking ring (dashed, cyan-500)
        $outer = New-Object System.Drawing.Pen (New-Color 200 '#06b6d4'), ([single]($S * 0.022))
        $outer.DashPattern = [single[]](3.2, 2.2)
        Add-Circle $g $outer $c $c ($S * 0.455)

        # Middle geared ring (dotted, cyan-400)
        $mid = New-Object System.Drawing.Pen (New-Color 150 '#22d3ee'), ([single]($S * 0.04))
        $mid.DashCap = 'Round'
        $mid.DashPattern = [single[]](0.01, 1.6)
        Add-Circle $g $mid $c $c ($S * 0.35)

        # Inner ring (double line, cyan-300)
        $inner = New-Object System.Drawing.Pen (New-Color 210 '#67e8f9'), ([single]($S * 0.013))
        Add-Circle $g $inner $c $c ($S * 0.255)
        Add-Circle $g $inner $c $c ($S * 0.225)
    } else {
        # Small sizes: one solid ring keeps the silhouette.
        $ring = New-Object System.Drawing.Pen (New-Color 230 '#22d3ee'), ([single]($S * 0.07))
        Add-Circle $g $ring $c $c ($S * 0.40)
    }

    # Plasma aura / glow (radial falloff)
    $glowR = $S * $(if ($detail) { 0.22 } else { 0.30 })
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddEllipse([single]($c - $glowR), [single]($c - $glowR), [single](2 * $glowR), [single](2 * $glowR))
    $glow = New-Object System.Drawing.Drawing2D.PathGradientBrush $path
    $glow.CenterColor = New-Color 170 '#00f0ff'
    $glow.SurroundColors = [System.Drawing.Color[]]@((New-Color 0 '#00f0ff'))
    $g.FillPath($glow, $path)

    # Core node (cyan-400 with a brighter centre)
    $coreR = $S * $(if ($detail) { 0.12 } else { 0.17 })
    $corePath = New-Object System.Drawing.Drawing2D.GraphicsPath
    $corePath.AddEllipse([single]($c - $coreR), [single]($c - $coreR), [single](2 * $coreR), [single](2 * $coreR))
    $core = New-Object System.Drawing.Drawing2D.PathGradientBrush $corePath
    $core.CenterColor = New-Color 255 '#cffafe'
    $core.SurroundColors = [System.Drawing.Color[]]@((New-Color 255 '#22d3ee'))
    $g.FillPath($core, $corePath)
    $g.Dispose()

    $bmp = New-Object System.Drawing.Bitmap $size, $size
    $g2 = [System.Drawing.Graphics]::FromImage($bmp)
    $g2.InterpolationMode = 'HighQualityBicubic'
    $g2.PixelOffsetMode = 'HighQuality'
    $g2.SmoothingMode = 'AntiAlias'
    $g2.Clear([System.Drawing.Color]::Transparent)
    $g2.DrawImage($big, 0, 0, $size, $size)
    $g2.Dispose()
    $big.Dispose()
    return $bmp
}

# Classic 32-bit DIB icon entry (what every Windows API, incl. System.Drawing.Icon, reads).
function Get-DibBytes($bmp) {
    $w = $bmp.Width; $h = $bmp.Height
    $ms = New-Object System.IO.MemoryStream
    $bw = New-Object System.IO.BinaryWriter $ms
    $bw.Write([int]40); $bw.Write([int]$w); $bw.Write([int]($h * 2))
    $bw.Write([int16]1); $bw.Write([int16]32); $bw.Write([int]0)
    $bw.Write([int]0); $bw.Write([int]0); $bw.Write([int]0); $bw.Write([int]0); $bw.Write([int]0)
    $rect = New-Object System.Drawing.Rectangle 0, 0, $w, $h
    $data = $bmp.LockBits($rect, 'ReadOnly', [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $stride = $data.Stride
    $buf = New-Object byte[] ($stride * $h)
    [System.Runtime.InteropServices.Marshal]::Copy($data.Scan0, $buf, 0, $buf.Length)
    $bmp.UnlockBits($data)
    for ($y = $h - 1; $y -ge 0; $y--) { $bw.Write($buf, $y * $stride, $w * 4) }   # bottom-up BGRA
    $maskRow = [int]([math]::Ceiling($w / 32.0) * 4)
    $bw.Write((New-Object byte[] ($maskRow * $h)))                                  # AND mask (alpha does the work)
    $bw.Flush()
    return ,([byte[]]$ms.ToArray())   # leading comma: stop PowerShell unrolling the array
}

function Get-PngBytes($bmp) {
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    return ,([byte[]]$ms.ToArray())   # leading comma: stop PowerShell unrolling the array
}

$sizes = 16, 24, 32, 48, 64, 128, 256
$images = @{}
foreach ($s in $sizes) { $images[$s] = New-CoreBitmap $s }

# --- .ico: classic DIB entries at every size. PNG-compressed 256px frames are
# the modern norm, but the .NET Framework csc.exe that build.ps1 uses rejects
# them ("Error reading icon ... The data is invalid"), so stay uncompressed. ---
$entries = foreach ($s in $sizes) {
    [byte[]]$bytes = Get-DibBytes $images[$s]
    [pscustomobject]@{ Size = $s; Bytes = $bytes }
}
$icoPath = Join-Path $PSScriptRoot 'noah.ico'
$fs = [System.IO.File]::Create($icoPath)
$bw = New-Object System.IO.BinaryWriter $fs
$bw.Write([int16]0); $bw.Write([int16]1); $bw.Write([int16]$entries.Count)
$offset = 6 + 16 * $entries.Count
foreach ($e in $entries) {
    $dim = if ($e.Size -ge 256) { 0 } else { $e.Size }
    $bw.Write([byte]$dim); $bw.Write([byte]$dim); $bw.Write([byte]0); $bw.Write([byte]0)
    $bw.Write([int16]1); $bw.Write([int16]32)
    $bw.Write([int]$e.Bytes.Length); $bw.Write([int]$offset)
    $offset += $e.Bytes.Length
}
foreach ($e in $entries) { $bw.Write([byte[]]$e.Bytes) }
$bw.Close()

# --- favicon (the app window and its taskbar entry use this) ---
$images[256].Save((Join-Path $repoRoot 'public\noah-icon.png'), [System.Drawing.Imaging.ImageFormat]::Png)

# --- optional preview: every size at 1:1 on dark and light backgrounds ---
if ($PreviewPath) {
    $pad = 16
    $width = [int](($sizes | Measure-Object -Sum).Sum + $pad * ($sizes.Count + 1))
    $sheet = New-Object System.Drawing.Bitmap $width, ([int](256 * 2 + $pad * 3))
    $g = [System.Drawing.Graphics]::FromImage($sheet)
    $g.FillRectangle((New-Object System.Drawing.SolidBrush (New-Color 255 '#1e1e1e')), 0, 0, $width, 256 + $pad * 1.5)
    $g.FillRectangle((New-Object System.Drawing.SolidBrush (New-Color 255 '#f3f3f3')), 0, 256 + $pad * 1.5, $width, 256 + $pad * 1.5)
    foreach ($row in 0, 1) {
        $x = $pad
        foreach ($s in $sizes) {
            $y = $pad + $row * (256 + $pad) + (256 - $s) / 2
            $g.DrawImageUnscaled($images[$s], $x, [int]$y)
            $x += $s + $pad
        }
    }
    $g.Dispose()
    $sheet.Save($PreviewPath, [System.Drawing.Imaging.ImageFormat]::Png)
}

Write-Host "Wrote $icoPath and public\noah-icon.png"
