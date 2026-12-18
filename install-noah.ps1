# Gets Noah onto a Windows PC starting from nothing: checks for the programs he
# needs, offers to install any that are missing, downloads his code, and hands
# over to setup.ps1, which does the rest (picks the edition, pulls the models,
# asks about voice, camera, search and pictures).
#
#   powershell -ExecutionPolicy Bypass -File install-noah.ps1
#
# or double-click Install-Noah.cmd, which does the same.
#
#   -Folder <path>   where to put Noah (default: N.O.A.H in your user folder)
#   -DryRun          say what would be done, change nothing
#   -ChatOnly        passed on to setup.ps1: chat only, skip the extras
#   -All             say yes to everything: installing programs and every extra
#   -SkipSetup       download the code but don't run setup.ps1
#   -Repo <url>      where to download from (default: the official repo)
#
# Nothing is installed or downloaded without asking first, and every install
# command is shown before it runs. Safe to run again: it updates a clean copy
# and lets setup.ps1 repair or add whatever is missing.
#
# Keep this file ASCII: Windows PowerShell 5.1 misreads anything else.
param(
    [string]$Folder = (Join-Path $env:USERPROFILE 'N.O.A.H'),
    [string]$Repo = 'https://github.com/Noel-b02/N.O.A.H.git',
    [switch]$DryRun,
    [switch]$ChatOnly,
    [switch]$All,
    [switch]$SkipSetup,
    # For testing only: names of programs to treat as missing (git, node,
    # ollama, python, winget).
    [string[]]$PretendMissing = @()
)

$ErrorActionPreference = 'Continue'
# Run with -File, a list like git,node arrives as one string.
$PretendMissing = @($PretendMissing | ForEach-Object { $_ -split ',' } | Where-Object { $_ })

function Write-Title($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Write-Note($text) { Write-Host "   $text" }
function Write-Warn($text) { Write-Host "   ! $text" -ForegroundColor Yellow }

# Asks a yes/no question. -All answers yes. A dry run never asks.
function Read-Yes($question) {
    if ($All) { return $true }
    if ($DryRun) { return $false }
    return ((Read-Host "`n$question [y/N]") -match '^\s*y')
}

# A program's directories are added to PATH when it is installed, but only for
# new windows. Reading them again lets this one see what was just installed.
function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = "$machine;$user"
}

function Test-Git { return [bool](Get-Command git -ErrorAction SilentlyContinue) }

function Test-Node {
    $node = Get-Command node -ErrorAction SilentlyContinue
    if (-not $node) { return $false }
    try { return ([int]((& $node.Source -v) -replace '^v(\d+).*', '$1') -ge 20) } catch { return $false }
}

function Test-Ollama {
    if (Get-Command ollama -ErrorAction SilentlyContinue) { return $true }
    return (Test-Path -LiteralPath (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'))
}

function Test-Python {
    $probe = "import sys; print('ok' if sys.version_info[:2] == (3, 12) else '')"
    foreach ($candidate in @(@('py', '-3.12'), @('python'))) {
        if (-not (Get-Command $candidate[0] -ErrorAction SilentlyContinue)) { continue }
        $extra = @($candidate | Select-Object -Skip 1)
        $out = & $candidate[0] @extra -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq 'ok') { return $true }
    }
    return $false
}

# True if the program is there. (PretendMissing only exists for testing.)
function Test-Program($p) {
    if ($PretendMissing -contains $p.Key) { return $false }
    return [bool](& $p.Check)
}

# What Noah needs. Required ones stop the install if they can't be had.
$programs = @(
    @{ Key = 'git';    Name = 'Git';             Required = $true;  Id = 'Git.Git';             Check = { Test-Git };    Url = 'https://git-scm.com/download/win';    Why = 'downloads Noah and lets him keep his own code up to date' },
    @{ Key = 'node';   Name = 'Node.js 20+';     Required = $true;  Id = 'OpenJS.NodeJS.LTS';   Check = { Test-Node };   Url = 'https://nodejs.org/en/download';      Why = 'runs Noah' },
    @{ Key = 'ollama'; Name = 'Ollama';          Required = $true;  Id = 'Ollama.Ollama';       Check = { Test-Ollama }; Url = 'https://ollama.com/download';         Why = 'runs the chat models' },
    @{ Key = 'python'; Name = 'Python 3.12';     Required = $false; Id = 'Python.Python.3.12';  Check = { Test-Python }; Url = 'https://www.python.org/downloads/'; Why = 'needed only for voice and pictures' }
)

# ---------------------------------------------------------------- this PC
Write-Title "Checking this PC"
if ($DryRun) { Write-Note "Dry run: nothing will be changed." }
if ($env:OS -ne 'Windows_NT') {
    Write-Warn "This installer is for Windows. On another system, see GETTING_STARTED.md."
    exit 1
}

$missing = @()
foreach ($p in $programs) {
    $found = Test-Program $p
    $p.Found = $found
    $state = if ($found) { 'found' } elseif ($p.Required) { 'MISSING' } else { 'missing (optional)' }
    Write-Note ("{0,-13} {1}" -f $p.Name, $state)
    if (-not $found) { $missing += $p }
}

$hasWinget = (-not ($PretendMissing -contains 'winget')) -and [bool](Get-Command winget -ErrorAction SilentlyContinue)

if ($missing) {
    Write-Title "Programs to install"
    if (-not $hasWinget) {
        Write-Warn "Windows' own installer (winget) isn't available here, so these have to be installed by hand:"
        foreach ($p in $missing) { Write-Note ("{0,-13} {1}   ({2})" -f $p.Name, $p.Url, $p.Why) }
        if ($missing | Where-Object { $_.Required }) {
            Write-Warn "Install the ones not marked optional, open a new PowerShell window, and run this again."
            if (-not $DryRun) { exit 1 }
        }
    } else {
        foreach ($p in $missing) {
            $command = "winget install --id $($p.Id) -e --accept-source-agreements --accept-package-agreements"
            Write-Note ("{0,-13} {1}" -f $p.Name, $p.Why)
            Write-Note "              > $command"
            if ($DryRun) { Write-Note "              (a real run would ask before installing this)"; continue }
            if (-not (Read-Yes "Install $($p.Name) now?")) {
                if ($p.Required) { Write-Warn "$($p.Name) is needed, so this can't go on without it."; exit 1 }
                Write-Note "Skipped. Voice and pictures won't work until Python 3.12 is installed."
                continue
            }
            & winget install --id $p.Id -e --accept-source-agreements --accept-package-agreements | Out-Host
            Update-SessionPath
            if (-not (Test-Program $p)) {
                if ($p.Required) {
                    Write-Warn "$($p.Name) isn't visible yet. Close this window, open a new PowerShell window and run this again."
                    exit 1
                }
                Write-Warn "$($p.Name) isn't visible yet. After a restart of the terminal, run this again to set up voice and pictures."
            } else { Write-Note "$($p.Name) is installed." }
        }
    }
}

# ---------------------------------------------------------------- where it goes
Write-Title "Where Noah goes"
$Folder = [System.IO.Path]::GetFullPath($Folder)
Write-Note $Folder

if ($Folder -match '\\OneDrive') {
    Write-Warn "That folder is inside OneDrive. Noah's voice and picture parts are tens of thousands of files, and syncing them is slow."
    Write-Note "A folder outside OneDrive is better: re-run with  -Folder C:\Noah"
    if (-not (Read-Yes "Use it anyway?")) { if (-not $DryRun) { exit 1 } }
}

try {
    $drive = New-Object System.IO.DriveInfo ([System.IO.Path]::GetPathRoot($Folder))
    $freeGB = [math]::Round($drive.AvailableFreeSpace / 1GB)
    Write-Note "$freeGB GB free on $($drive.Name). Chat needs about 11 GB; everything, about 35 GB."
    if ($freeGB -lt 12) {
        Write-Warn "That's not enough for even the chat models."
        if (-not (Read-Yes "Carry on anyway?")) { if (-not $DryRun) { exit 1 } }
    }
} catch { }

$exists = Test-Path -LiteralPath $Folder
$isEmpty = (-not $exists) -or (-not (Get-ChildItem -LiteralPath $Folder -Force | Select-Object -First 1))
$isNoah = $false
if ($exists -and -not $isEmpty -and (Test-Path -LiteralPath (Join-Path $Folder '.git')) -and (Test-Git)) {
    $remote = (& git -C $Folder remote get-url origin 2>$null)
    # Any clone of a repo called N.O.A.H counts (https, ssh or a fork).
    if ($remote -and ($remote.Trim() -match '(?i)[/:\\]N\.O\.A\.H(\.git)?/?$')) { $isNoah = $true }
}

if ($exists -and -not $isEmpty -and -not $isNoah) {
    Write-Warn "That folder already has something else in it, so it isn't touched."
    Write-Note "Pick another with  -Folder <path>"
    exit 1
}

# ---------------------------------------------------------------- the code
if ($isNoah) {
    Write-Title "Updating Noah's code"
    Write-Note "Noah is already here."
    $changed = (& git -C $Folder status --porcelain --untracked-files=no)
    if ($changed) {
        Write-Note "Files here have been changed, so the code isn't updated. Setup carries on with what's there."
    } elseif ($DryRun) {
        Write-Note "Would update it with: git pull --ff-only"
    } else {
        & git -C $Folder pull --ff-only | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Warn "Couldn't update it. Setup carries on with what's there." }
    }
} else {
    Write-Title "Downloading Noah's code"
    Write-Note "From $Repo"
    if ($DryRun) {
        Write-Note "Would run: git clone $Repo `"$Folder`""
        Write-Note "Then it would hand over to setup.ps1 in that folder."
        exit 0
    }
    if (-not (Read-Yes "Download Noah's code to $Folder now? (a few hundred MB)")) { Write-Note "Nothing downloaded."; exit 0 }
    & git clone $Repo $Folder | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $Folder 'setup.ps1'))) {
        Write-Warn "The download didn't work. Check your internet connection and run this again."
        exit 1
    }
    Write-Note "Done."
}

# ---------------------------------------------------------------- hand over
$setup = Join-Path $Folder 'setup.ps1'
if ($SkipSetup) {
    Write-Title "Done"
    Write-Note "The code is in $Folder. When you're ready:"
    Write-Note "  powershell -ExecutionPolicy Bypass -File `"$setup`""
    exit 0
}
if (-not (Test-Path -LiteralPath $setup)) {
    Write-Warn "setup.ps1 isn't in $Folder, so there is nothing to hand over to."
    exit 1
}

Write-Title "Setting Noah up"
$arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $setup)
if ($DryRun) { $arguments += '-DryRun' }
if ($ChatOnly) { $arguments += '-ChatOnly' }
if ($All) { $arguments += '-All' }
& powershell @arguments
exit $LASTEXITCODE
