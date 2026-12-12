# Sets Noah up after cloning: checks the PC and recommends an edition for its
# graphics card, gets chat working, then asks about each extra. Safe to run again - it skips what's done and repairs what isn't.
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
#   -DryRun    say what would be done, change nothing
#   -ChatOnly  set up chat and skip the extras without asking
#   -All       say yes to every extra without asking
#
# Keep this file ASCII: Windows PowerShell 5.1 misreads anything else.
param(
    [switch]$DryRun,
    [switch]$ChatOnly,
    [switch]$All
)

$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$results = [ordered]@{}

function Write-Title($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Write-Note($text) { Write-Host "   $text" }
function Write-Warn($text) { Write-Host "   ! $text" -ForegroundColor Yellow }

function Read-Choice($question) {
    if ($All) { return $true }
    if ($ChatOnly) { return $false }
    return ((Read-Host "`n$question [y/N]") -match '^\s*y')
}

# Runs a program, showing the command. Returns $true if it succeeded.
function Invoke-Tool([string]$Exe, [string[]]$Arguments) {
    Write-Host "   > $(Split-Path -Leaf $Exe) $($Arguments -join ' ')" -ForegroundColor DarkGray
    if ($DryRun) { return $true }
    & $Exe @Arguments | Out-Host
    return ($LASTEXITCODE -eq 0)
}

function Find-Program($name, $fallback) {
    $found = Get-Command $name -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    if ($fallback -and (Test-Path -LiteralPath $fallback)) { return $fallback }
    return $null
}

# The path of an installed Python of this version, or $null.
function Find-Python($version) {
    $probe = "import sys; print(sys.executable if '%d.%d' % sys.version_info[:2] == '$version' else '')"
    foreach ($candidate in @(@('py', "-$version"), @('python'))) {
        if (-not (Get-Command $candidate[0] -ErrorAction SilentlyContinue)) { continue }
        $extra = @($candidate | Select-Object -Skip 1)
        $path = & $candidate[0] @extra -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $path) { return "$path".Trim() }
    }
    return $null
}

# Creates <folder>\venv if it isn't there. Returns its python.exe, or $null.
function New-Venv($folder, $python) {
    $venvPython = Join-Path $PSScriptRoot "$folder\venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython) { return $venvPython }
    if (-not $python) { return $null }
    if (-not (Invoke-Tool $python @('-m', 'venv', "$folder\venv"))) { return $null }
    $null = Invoke-Tool $venvPython @('-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools')
    return $venvPython
}

# torch goes in first and on its own: the plain PyPI build is CPU-only.
function Install-Torch($venvPython, [string[]]$packages) {
    $wrongBuild = $false
    if (Test-Path -LiteralPath $venvPython) {
        & $venvPython -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)' 2>$null
        if ($LASTEXITCODE -eq 0 -or (-not $torchIndex -and $LASTEXITCODE -eq 3)) { Write-Note "torch is already installed."; return $true }
        $wrongBuild = ($LASTEXITCODE -eq 3)
    }
    $install = @('-m', 'pip', 'install') + $packages
    if ($torchIndex) { $install += @('--index-url', $torchIndex) }
    # pip would call a CPU-only torch of the same version good enough.
    if ($wrongBuild) { $install += '--force-reinstall' }
    return (Invoke-Tool $venvPython $install)
}

# Why this folder shouldn't be switched to another edition, or $null if it can be.
function Get-SwitchBlocker {
    if (-not (Test-Path -LiteralPath .git) -or -not (Get-Command git -ErrorAction SilentlyContinue)) {
        return "This isn't a git clone, so download the 8GB release instead: https://github.com/Noel-b02/N.O.A.H/releases"
    }
    if (git status --porcelain --untracked-files=no) { return "Files here have been changed, so it isn't switched for you." }
    $ahead = git rev-list --count '@{upstream}..HEAD' 2>$null
    if ($ahead -and [int]$ahead -gt 0) { return "This branch has commits of its own, so it isn't switched for you." }
    return $null
}

# Asked even with -All or -ChatOnly: those are about extras, not about which
# code you run. Switches, then starts the other edition's copy of this script.
function Switch-ToSmallEdition {
    $blocker = Get-SwitchBlocker
    if ($blocker) {
        Write-Note $blocker
        return
    }
    if ((Read-Host "`nSwitch to the 8GB edition now, before anything is downloaded? [y/N]") -notmatch '^\s*y') {
        Write-Note "Staying on the 16GB edition. To switch later: git checkout 8gb-edition"
        return
    }
    if (-not (Invoke-Tool 'git' @('checkout', '8gb-edition'))) {
        Write-Warn "Couldn't switch. Carrying on with the 16GB edition."
        return
    }
    if ($DryRun) {
        Write-Note "A real run would now start again as the 8GB edition. This dry run carries on as 16GB."
        return
    }
    $again = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'setup.ps1'))
    if ($All) { $again += '-All' }
    if ($ChatOnly) { $again += '-ChatOnly' }
    & powershell @again
    exit $LASTEXITCODE
}

# ---------------------------------------------------------------- this PC
Write-Title "Checking this PC"
if ($DryRun) { Write-Note "Dry run: nothing will be changed." }

$edition = 16
if ((Get-Content -LiteralPath README.md -Raw) -match 'Edition: (\d+)GB') { $edition = [int]$Matches[1] }

$gpuMB = 0
$torchIndex = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    # With more than one card, the biggest is what counts.
    $gpuMB = [int](@(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) |
        ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum
    $header = (nvidia-smi) -join "`n"
    if ($header -match 'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)') {
        $cuda = [int]$Matches[1] * 10 + [int]$Matches[2]
        if ($cuda -ge 130) { $torchIndex = 'https://download.pytorch.org/whl/cu130' }
        elseif ($cuda -ge 126) { $torchIndex = 'https://download.pytorch.org/whl/cu126' }
        else { Write-Warn "Your NVIDIA driver is old (CUDA $($Matches[1]).$($Matches[2])). Update it, then run this again." }
    }
    Write-Note ("NVIDIA graphics card with {0:N0} GB of memory." -f ($gpuMB / 1024))
    # A "16 GB" or "8 GB" card reports slightly under, hence the margins.
    if ($gpuMB -lt 7500) {
        Write-Warn "That's less than the 8 GB Noah is built for. Expect it to struggle; consider chat only (-ChatOnly)."
    }
    if ($edition -eq 16 -and $gpuMB -lt 15000) {
        Write-Warn "Recommended for this card: the 8GB edition. This folder holds the 16GB one."
        Switch-ToSmallEdition
    } elseif ($edition -eq 8 -and $gpuMB -ge 15000) {
        Write-Warn "Your card can run the 16GB edition, which does more. To use it: git checkout master, then run this again."
    } else {
        Write-Note "The ${edition}GB edition, which is what's here, suits it."
    }
} else {
    Write-Warn "No NVIDIA graphics card found. Chat will work but be slow, and pictures aren't offered."
}

$drive = (Get-Item -LiteralPath $PSScriptRoot).PSDrive
Write-Note ("{0:N0} GB free on drive {1}:. Chat needs about 11 GB; everything, about 35 GB." -f ($drive.Free / 1GB), $drive.Name)
if (-not (Test-Path -LiteralPath .git)) { Write-Warn "Not a git clone, so Noah can't change his own code. Everything else works." }

$node = Find-Program 'node' $null
$npm = Find-Program 'npm.cmd' $null
$ollama = Find-Program 'ollama' (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe')
$missing = @()
if (-not $node -or -not $npm -or [int]((& $node -v) -replace '^v(\d+).*', '$1') -lt 20) {
    $missing += "Node.js 20 or newer:  winget install OpenJS.NodeJS.LTS"
}
if (-not $ollama) { $missing += "Ollama:               winget install Ollama.Ollama" }
if ($missing) {
    Write-Warn "Install these, open a new terminal, and run this again:"
    $missing | ForEach-Object { Write-Note "  $_" }
    exit 1
}

$python = Find-Python '3.12'
if (-not $python) {
    Write-Warn "Python 3.12 not found. Voice and pictures need it:  winget install Python.Python.3.12"
}

# ---------------------------------------------------------------- chat
Write-Title "Setting up chat"
if (-not (Invoke-Tool $npm @('install'))) { Write-Warn "npm install failed."; exit 1 }

if (Test-Path -LiteralPath .env) {
    Write-Note ".env already exists, so it's left as it is."
} elseif ($DryRun) {
    Write-Note "Would copy .env.example to .env."
} else {
    Copy-Item -LiteralPath .env.example -Destination .env
    Write-Note "Created .env."
}

$tsx = Join-Path $PSScriptRoot 'node_modules\.bin\tsx.cmd'
$null = Invoke-Tool $tsx @('scripts/ensure-ollama.ts')

$have = @(& $ollama list 2>$null | ForEach-Object { ($_ -split '\s+')[0] })
$models = [ordered]@{ 'qwen3.5:4b' = '3.4 GB'; 'qwen3.5:9b' = '6.6 GB'; 'nomic-embed-text' = '0.3 GB' }
$pulled = $true
foreach ($model in $models.Keys) {
    if ($have -contains $model -or $have -contains "${model}:latest") { Write-Note "$model is already here."; continue }
    Write-Note "Downloading $model ($($models[$model]))."
    if (-not (Invoke-Tool $ollama @('pull', $model))) { $pulled = $false }
}
$results['Chat'] = if ($pulled) { 'ready' } else { 'a model failed to download - run this again' }

# ---------------------------------------------------------------- voice
if (Read-Choice "Voice: talk to Noah and hear him reply? (several GB)") {
    Write-Title "Setting up voice"
    $vpy = New-Venv 'speech' $python
    $ok = [bool]$vpy
    if ($ok) { $ok = Install-Torch $vpy @('torch') }
    if ($ok) { $ok = Invoke-Tool $vpy @('-m', 'pip', 'install', '-r', 'speech\requirements.txt') }
    if ($ok -and -not (Test-Path -LiteralPath speech\.env) -and -not $DryRun) {
        Copy-Item -LiteralPath speech\.env.example -Destination speech\.env
    }
    $results['Voice'] = if ($ok) { 'ready (speech models download the first time Noah starts)' } elseif (-not $vpy) { 'needs Python 3.12' } else { 'failed - see SPEECH_SETUP.md' }
    if ($ok -and (Read-Choice "Also recognise who is speaking? (27 MB)")) {
        if (-not (Invoke-Tool $vpy @('speech\download_speaker_model.py'))) { $results['Voice'] += '; speaker model failed' }
    }
} else { $results['Voice'] = 'skipped' }

# ---------------------------------------------------------------- camera
if (Read-Choice "Camera: let Noah recognise faces? Off until you switch it on. (about 1 GB)") {
    Write-Title "Setting up the camera"
    $visionPython = Find-Python '3.14'
    if (-not $visionPython) { $visionPython = $python }
    $vpy = New-Venv 'vision' $visionPython
    $ok = [bool]$vpy
    if ($ok) { $ok = Invoke-Tool $vpy @('-m', 'pip', 'install', '-r', 'vision\requirements.txt') }
    $results['Camera'] = if ($ok) { 'installed, switched off (turn it on in SETTINGS; read VISION_SETUP.md first)' }
        elseif (-not $vpy) { 'needs Python 3.12' } else { 'failed - see VISION_SETUP.md (insightface may need the Microsoft C++ Build Tools)' }
} else { $results['Camera'] = 'skipped' }

# ---------------------------------------------------------------- web search
if (Read-Choice "Web search: let Noah look things up? (needs Docker Desktop)") {
    Write-Title "Setting up web search"
    $docker = Find-Program 'docker' 'C:\Program Files\Docker\Docker\resources\bin\docker.exe'
    if (-not $docker) {
        Write-Warn "Install Docker Desktop (winget install Docker.DockerDesktop), start it once, then run this again."
        $results['Web search'] = 'needs Docker Desktop'
    } else {
        $null = Invoke-Tool $tsx @('scripts/ensure-searxng.ts')
        $answered = $DryRun
        for ($i = 0; -not $answered -and $i -lt 20; $i++) {
            try {
                $null = Invoke-RestMethod -Uri 'http://localhost:8888/search?q=test&format=json' -TimeoutSec 10
                $answered = $true
            } catch { Start-Sleep -Seconds 3 }
        }
        $results['Web search'] = if ($answered) { 'ready' } else { 'not answering yet - see SEARXNG_SETUP.md' }
    }
} else { $results['Web search'] = 'skipped' }

# ---------------------------------------------------------------- pictures
if ($gpuMB -eq 0) {
    $results['Pictures'] = 'needs an NVIDIA graphics card'
} elseif (Test-Path -LiteralPath 'image23d\Hunyuan3D-2\venv\Scripts\python.exe') {
    $results['Pictures'] = 'already set up'
} elseif (Read-Choice "Pictures: generate and restyle images? (several GB now, about 14 GB more on first use)") {
    Write-Title "Setting up pictures"
    $vpy = New-Venv 'image23d' $python
    $ok = [bool]$vpy
    if ($ok) { $ok = Install-Torch $vpy @('torch', 'torchvision') }
    if ($ok) { $ok = Invoke-Tool $vpy @('-m', 'pip', 'install', '-r', 'image23d\requirements.txt') }
    $results['Pictures'] = if ($ok) { 'ready' } elseif (-not $vpy) { 'needs Python 3.12' } else { 'failed - see IMAGE_SETUP.md' }
} else { $results['Pictures'] = 'skipped' }

# ---------------------------------------------------------------- launcher
if (Read-Choice "Add a desktop shortcut that starts Noah without a terminal?") {
    Write-Title "Building the launcher"
    $exe = Join-Path $PSScriptRoot 'Noah.exe'
    $ok = $true
    if (-not (Test-Path -LiteralPath $exe)) {
        $ok = Invoke-Tool 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'launcher\build.ps1')
    }
    if ($ok -and -not $DryRun) {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Noah.lnk'))
        $link.TargetPath = $exe
        $link.WorkingDirectory = $PSScriptRoot
        $link.Save()
    }
    $results['Shortcut'] = if ($ok) { 'on your desktop' } else { 'failed - run launcher\build.ps1' }
}

# ---------------------------------------------------------------- summary
Write-Title $(if ($DryRun) { "What a real run would give you" } else { "Where things stand" })
foreach ($name in $results.Keys) { Write-Note ("{0,-12} {1}" -f $name, $results[$name]) }
Write-Note ""
Write-Note "Not handled here: Fusion 360 (FUSION_SETUP.md), Telegram (TELEGRAM_SETUP.md),"
Write-Note "printing (PRINTER_SETUP.md). 3D model generation isn't included; HUNYUAN3D_SETUP.md says why."
Write-Note ""
Write-Note "Start Noah with:  npm run dev    then open http://localhost:3000"
