# Builds TorqueForge3D.exe (compiled to machine code with Nuitka) and the Windows installer (Inno Setup 6) of
# TorqueForge 3D: the whole program, 2D and 3D (torqueforge + torqueforge3d + Netgen, MKL, PyOpenGL,
# pyqtgraph). It is the only installer; there is none with the 2D part alone.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 [-FemmSetup <FEMM installer .exe>] [-SkipInstaller]
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Edition demo -Expires 2026-12-31
#   -PyInstaller: bundles the Python program with PyInstaller (torqueforge.spec) instead of compiling it with Nuitka:
#                 much faster to build, but the byte code of TorqueForge is readable in it
#   -NoFemm:      a setup without the FEMM installer (and without its page in the wizard)
#
# Nuitka compiles the program (torqueforge, torqueforge3d and their dependencies) to C and then to native code, so the
# shipped program contains no readable Python source or byte code of TorqueForge. Netgen (LGPL-2.1) is not compiled: it
# ships as its own files next to the program (replaceable), with MKL and OpenCASCADE in the folder layout their code
# expects (packaging/product.py stage3d). NGSolve is the own build in packaging\ngsolve: the package of its publisher
# contains parts under the GNU GPL. The build fails if a library with such parts is staged. The full edition asks for no
# license key (noncommercial use is free). The demo edition requires one at every start, verified against the public key in
# torqueforge/_license_pubkey.py; only tools/licensing (private key) can issue keys. It also carries a hard expiry
# backstop (-Expires) and refuses to run after it.
#
# FEMM is not bundled into TorqueForge: the original FEMM 5 installer (default: the newest femm*.exe in
# packaging\vendor, not under version control) is shipped unchanged inside the setup and run as step 1 if the user
# ticks it. With -SkipInstaller it is optional (only the program is built and staged).
#
# Full edition: the setup also contains the wheels for scripting from Python and MATLAB (folder wheels\:
# torqueforge, torqueforge3d and pyfemm-qt; see docs/scripting/README.md). The demo contains none.
#
# Publisher (installer, EXE version info): the copyright holders named in LICENSE (packaging/product.py).
#
# Output: packaging\build\installer\TorqueForge3D-<version>-Setup.exe (demo: ...-demo_limited_time-Setup.exe)
# The build uses its own environment (.venv-build), so a running TorqueForge does not block it.
param(
    [string]$FemmSetup = "",
    [switch]$SkipInstaller,
    [switch]$PyInstaller,
    [switch]$NoFemm,
    [ValidateSet("full", "demo")] [string]$Edition = "full",
    [string]$Expires = ""
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"  # text read back from Python (publisher) as UTF-8
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$Root = Split-Path $PSScriptRoot -Parent
$Pack = $PSScriptRoot
$Build = Join-Path $Pack "build"
$Demo = $Edition -eq "demo"
$Tag = if ($Demo) { "-demo" } else { "" }
$Stage = Join-Path $Build "stage$Tag"
$ExeName = "TorqueForge3D"
$Product = "TorqueForge 3D"
Set-Location $Root

# Demo: the expiry date first (before minutes of building) - a date that has passed gives a setup that refuses to run
if ($Demo) {
    if (-not $Expires) { throw "A demo build needs its last day: -Expires yyyy-MM-dd (e.g. -Expires $((Get-Date).AddDays(30).ToString('yyyy-MM-dd')))." }
    try { $expiry = [datetime]::ParseExact($Expires, "yyyy-MM-dd", [Globalization.CultureInfo]::InvariantCulture) }
    catch { throw "-Expires '$Expires' is no date of the form yyyy-MM-dd." }
    $daysLeft = ($expiry.Date - (Get-Date).Date).Days
    if ($daysLeft -lt 0) { throw "-Expires $Expires lies in the past: the demo and its setup would refuse to run." }
    if ($daysLeft -lt 14) {
        Write-Warning "The demo expires on $Expires - only $daysLeft day(s) from today (it works up to and including that day)."
    }
}

$Version = (Select-String -Path "torqueforge\__init__.py" -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
Write-Host "== $Product $Version ($Edition edition)" -ForegroundColor Cyan

# The tools the installer needs, checked before minutes of building
$iscc = $null
if (-not $SkipInstaller) {
    $iscc = @((Get-Command iscc.exe -ErrorAction SilentlyContinue).Source,
              "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
              "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $iscc) { throw "Inno Setup 6 not found (ISCC.exe). Install it: winget install JRSoftware.InnoSetup - or build only the program with -SkipInstaller." }
}
if ($NoFemm) { $FemmSetup = "" }
elseif (-not $FemmSetup) {
    $FemmSetup = Get-ChildItem (Join-Path $Pack "vendor") -Filter "femm*.exe" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if ($NoFemm) {
    Write-Host "== Setup without the FEMM installer (-NoFemm)" -ForegroundColor Cyan
} elseif (-not $FemmSetup -or -not (Test-Path $FemmSetup)) {
    if (-not $SkipInstaller) { throw "Original FEMM 5 installer not found. Put it into packaging\vendor, pass -FemmSetup or build without it: -NoFemm." }
    Write-Warning "No FEMM 5 installer (packaging\vendor or -FemmSetup): the stage gets none (only the installer needs it)."
    $FemmSetup = ""
} else {
    $sig = Get-AuthenticodeSignature $FemmSetup
    if ($sig.Status -ne "Valid") { throw "FEMM installer '$FemmSetup' has no valid signature ($($sig.Status))." }
    Write-Host "== FEMM installer: $FemmSetup (signed by $($sig.SignerCertificate.Subject))" -ForegroundColor Cyan
}
if (-not (Test-Path (Join-Path $Root "torqueforge\_license_pubkey.py"))) {
    throw "No license public key. Run 'uv run python -m tools.licensing.keygen' once (keep the private key safe)."
}

# 1. Build environment + Nuitka / PyInstaller
$env:UV_PROJECT_ENVIRONMENT = Join-Path $Root ".venv-build"
Write-Host "== Build environment ($env:UV_PROJECT_ENVIRONMENT)" -ForegroundColor Cyan
$groups = @("--group", $(if ($PyInstaller) { "build-py" } else { "build" }), "--group", "3d")
# TorqueForge itself is installed anew every time: uv keeps an editable install as it is, and its .dist-info would
# still hold the license files of an earlier commit, which end up in licenses\python-packages
uv sync --frozen --no-dev --reinstall-package torqueforge @groups
if ($LASTEXITCODE) { throw "uv sync failed" }
# pyfemm-qt (FEMM's Python interface) becomes part of the program; it is no dependency of the project (FEMM is optional)
$PyfemmSrc = Join-Path $Build "pyfemm-src"
uv run --no-sync python (Join-Path $Pack "product.py") pyfemm-project $PyfemmSrc
if ($LASTEXITCODE) { throw "Copying the pyfemm-qt source failed (it comes from the FEMM 5 installation)" }
uv pip install --python $env:UV_PROJECT_ENVIRONMENT --reinstall-package pyfemm-qt $PyfemmSrc
if ($LASTEXITCODE) { throw "Installing pyfemm-qt failed" }
# NGSolve without UMFPACK and CHOLMOD (packaging\ngsolve\build.ps1) in place of the package from PyPI
$ngsolve = Get-ChildItem (Join-Path $Pack "ngsolve") -Filter "ngsolve-*.whl"
if (@($ngsolve).Count -ne 1) { throw "packaging\ngsolve must contain one wheel of NGSolve." }
uv pip install --python $env:UV_PROJECT_ENVIRONMENT --no-deps --reinstall-package ngsolve $ngsolve.FullName
if ($LASTEXITCODE) { throw "Installing the own build of NGSolve failed" }
$site = Join-Path $env:UV_PROJECT_ENVIRONMENT "Lib\site-packages"

# Publisher and contact: from LICENSE and the disclaimer - a build fails rather than guessing them
$Publisher = uv run --no-sync python (Join-Path $Pack "product.py") publisher
if ($LASTEXITCODE -or -not $Publisher) { throw "The publisher could not be read from LICENSE (packaging/product.py)." }
$Publisher = "$Publisher".Trim()
$PublisherUrl = "$(uv run --no-sync python (Join-Path $Pack "product.py") url)".Trim()
if ($LASTEXITCODE -or -not $PublisherUrl) { throw "The contact URL could not be read from the disclaimer (packaging/product.py)." }
Write-Host "== Publisher: $Publisher ($PublisherUrl)" -ForegroundColor Cyan

# Edition module (torqueforge_edition): the edition name, a random clock secret, and for the demo the hard expiry
# backstop. Generated here and compiled into the exe only; the source tree never contains it. There is no password
# in the binary - a license key unlocks the demo at run time.
$edDir = Join-Path $Build "edition$Tag"
New-Item -ItemType Directory -Force $edDir | Out-Null
$env:TF_EDITION_NAME = $Edition
$env:TF_EDITION_EXPIRES = if ($Demo) { $Expires } else { "" }
$env:TF_EDITION_OUT = Join-Path $edDir "torqueforge_edition.py"
uv run --no-sync python -c @"
import os, secrets
lines = ['# Generated by packaging/build.ps1 - do not commit.\n',
         'EDITION = %r\n' % os.environ['TF_EDITION_NAME'],
         'CLOCK_SECRET = %r\n' % secrets.token_bytes(16).hex()]
if os.environ.get('TF_EDITION_EXPIRES'):
    lines.append('EXPIRES = %r\n' % os.environ['TF_EDITION_EXPIRES'])
with open(os.environ['TF_EDITION_OUT'], 'w', encoding='utf-8') as f:
    f.writelines(lines)
"@
if ($LASTEXITCODE) { throw "Generating the edition module failed" }
if ($Demo) { Write-Host "== Demo backstop: refuses to run after $Expires" -ForegroundColor Cyan }

if (-not $PyInstaller) {
# Nuitka: compile the launcher (+ the packages and data of the product, packaging/product.py) to a standalone build
$productArgs = @(uv run --no-sync python (Join-Path $Pack "product.py") nuitka-args $site)
if ($LASTEXITCODE -or -not $productArgs.Count) { throw "The Nuitka options could not be read (packaging/product.py)." }
$nums = @(($Version -replace '[^\d.]', '').Split('.') | Where-Object { $_ -ne '' })
while ($nums.Count -lt 3) { $nums += '0' }
$nums = ($nums[0..2] + '0') -join '.'
$ico = Join-Path $Root "torqueforge\gui\resources\torqueforge.ico"
$title = $Product + $(if ($Demo) { " Demo" } else { "" })
$launcher = Join-Path $Pack "launcher3d.py"
$env:PYTHONPATH = $edDir  # so Nuitka finds the generated torqueforge_edition module
# Nuitka's downloaded C toolchain (MinGW) cannot resolve includes when its cache sits on a deeply nested path:
# gcc builds candidate include paths with ../ segments that overflow the Windows 260-char limit, and <windows.h>
# fails with "threadpoollegacyapiset.h: No such file". Keep the toolchain cache on a SHORT path.
if (-not $env:NUITKA_CACHE_DIR) { $env:NUITKA_CACHE_DIR = "$env:SystemDrive\nk" }
New-Item -ItemType Directory -Force $env:NUITKA_CACHE_DIR | Out-Null

function Invoke-Nuitka([string]$OutName, [bool]$Console, [string]$OutDir) {
    $consoleMode = if ($Console) { "force" } else { "disable" }
    $na = @(
        "--standalone", "--assume-yes-for-downloads", "--remove-output", "--lto=no",
        "--enable-plugin=pyside6",
        "--include-module=torqueforge_edition",
        "--windows-icon-from-ico=$ico",
        "--company-name=$Publisher", "--product-name=$title",
        "--file-version=$nums", "--product-version=$nums",
        "--file-description=$title - electric machine design",
        "--copyright=(c) $Publisher. All rights reserved.",
        "--windows-console-mode=$consoleMode",
        "--output-filename=$OutName", "--output-dir=$OutDir"
    ) + $productArgs
    $na += $launcher
    uv run --no-sync python -m nuitka @na
    if ($LASTEXITCODE) { throw "Nuitka ($OutName) failed" }
}

$guiOut = Join-Path $Build "nuitka$Tag"
Write-Host "== Nuitka: $ExeName.exe (GUI) - this takes several minutes" -ForegroundColor Cyan
Invoke-Nuitka "$ExeName.exe" $false $guiOut
$dist = Join-Path $guiOut "$([IO.Path]::GetFileNameWithoutExtension($launcher)).dist"
if (-not $Demo) {
    # Full edition ships the console twin for model scripts (scripting is disabled in the demo). Built separately
    # and its exe dropped next to the GUI exe; both share the same runtime files in the dist.
    $scriptOut = Join-Path $Build "nuitka-script$Tag"
    Write-Host "== Nuitka: $($ExeName)Script.exe (console)" -ForegroundColor Cyan
    Invoke-Nuitka "$($ExeName)Script.exe" $true $scriptOut
    Copy-Item (Join-Path $scriptOut "$([IO.Path]::GetFileNameWithoutExtension($launcher)).dist\$($ExeName)Script.exe") $dist
}
# NGSolve / Netgen as replaceable files, MKL / OpenCASCADE in their venv layout
Write-Host "== NGSolve / Netgen / MKL next to the program" -ForegroundColor Cyan
uv run --no-sync python (Join-Path $Pack "product.py") stage3d $site $dist
if ($LASTEXITCODE) { throw "Copying NGSolve / Netgen / MKL failed (packaging/product.py stage3d)" }

} else {  # PyInstaller: the Python program with its runtime (torqueforge.spec)
    Write-Host "== PyInstaller" -ForegroundColor Cyan
    $env:TF_EDITION_DIR = if ($Demo) { $edDir } else { "" }  # full edition: no edition module
    uv run --no-sync pyinstaller (Join-Path $Pack "torqueforge.spec") --noconfirm --clean `
        --distpath (Join-Path $Build "dist$Tag") --workpath (Join-Path $Build "work$Tag")
    if ($LASTEXITCODE) { throw "PyInstaller failed" }
    $dist = Join-Path $Build "dist$Tag\$ExeName"
}

# 2. Stage: program, licenses, original FEMM installer (unchanged), wheels
Write-Host "== Staging" -ForegroundColor Cyan
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Force "$Stage\licenses\python-packages", "$Stage\femm-installer" | Out-Null
$gpl = uv run --no-sync python (Join-Path $Pack "product.py") check-gpl $dist
if ($LASTEXITCODE) { throw "The program contains parts under the GNU GPL, which must not be distributed with it: $gpl" }
Copy-Item $dist "$Stage\app" -Recurse
if ($FemmSetup) { Copy-Item $FemmSetup "$Stage\femm-installer" }

# License and notices as UTF-8 with BOM: Inno Setup reads license / info pages without BOM as ANSI (umlauts, ß, é)
$utf8Bom = New-Object System.Text.UTF8Encoding $true
$license = [IO.File]::ReadAllText((Join-Path $Root "LICENSE"))
[IO.File]::WriteAllText("$Stage\licenses\TorqueForge-LICENSE.txt", $license, $utf8Bom)
[IO.File]::WriteAllText("$Stage\LICENSE.txt", $license, $utf8Bom)
$notices = [IO.File]::ReadAllText((Join-Path $Pack "THIRD_PARTY_NOTICES.txt")).TrimEnd() + "`r`n" +
    [IO.File]::ReadAllText((Join-Path $Pack "THIRD_PARTY_NOTICES-3D.txt"))
if ($PyInstaller) {
    $notices = $notices -replace '(?m)^  \* the run-time part of Nuitka[^\r\n]*(\r?\n    [^\r\n]*)*', (
        "  * the PyInstaller bootloader that starts the program (GPL-2.0-or-later with an exception that allows`n" +
        "    distributing the bundled program under any license; text in licenses\python-packages\pyinstaller)")
}
[IO.File]::WriteAllText("$Stage\THIRD_PARTY_NOTICES.txt", ($notices -replace "`r?`n", "`r`n"), $utf8Bom)
# The license page of the setup: the license, then the disclaimer (German setup: with the German text)
foreach ($lang in @(@("", "DISCLAIMER.txt"), @("_DE", "DISCLAIMER_DE.txt"))) {
    $text = [IO.File]::ReadAllText((Join-Path $Root "torqueforge\gui\resources\$($lang[1])"))
    [IO.File]::WriteAllText("$Stage\licenses\TorqueForge-$($lang[1])", $text, $utf8Bom)
    $both = $license.TrimEnd() + "`n`n`n" + ("=" * 80) + "`n`n" + $text
    [IO.File]::WriteAllText("$Stage\LICENSE_AND_DISCLAIMER$($lang[0]).txt", ($both -replace "`r?`n", "`r`n"), $utf8Bom)
}
# License files of everything that went into the build
uv run --no-sync python (Join-Path $Pack "product.py") licenses $site "$Stage\licenses"
if ($LASTEXITCODE) { throw "Collecting the license files failed (packaging/product.py licenses)" }
# pyfemm-qt (FEMM's Python binding, MIT): its wheel carries no license file
New-Item -ItemType Directory -Force "$Stage\licenses\python-packages\pyfemm_qt" | Out-Null
Copy-Item (Join-Path $Pack "licenses\pyfemm-qt-LICENSE.txt") "$Stage\licenses\python-packages\pyfemm_qt\LICENSE.txt"
# CPython itself
$py = uv run --no-sync python -c "import sys; print(sys.base_prefix)"
if (Test-Path "$py\LICENSE.txt") { Copy-Item "$py\LICENSE.txt" "$Stage\licenses\python-packages\Python-LICENSE.txt" }

# Demo: issue a demo license key (valid until the backstop) for handing out, if the private key is present
if ($Demo) {
    $pem = Join-Path $Build "license_private_key.pem"
    if (Test-Path $pem) {
        $demoKey = (uv run --no-sync python -m tools.licensing.issue --name "$Product Demo" --expires $Expires) | Select-Object -First 1
        $keyFile = Join-Path $Build "demo_license.txt"
        Set-Content $keyFile "$Product $Version demo license (valid until $Expires):`r`n$demoKey" -Encoding utf8
        Write-Host "== Demo license key in $keyFile" -ForegroundColor Cyan
    } else {
        Write-Host "== No private key yet: run tools/licensing/keygen, then issue a demo key with tools/licensing/issue" -ForegroundColor Yellow
    }
}

# Wheels for scripting from an installed TorqueForge (full edition only: a wheel is the full edition)
$wheels = @()
if (-not $Demo) {
    Write-Host "== Wheels (Python & MATLAB scripting)" -ForegroundColor Cyan
    $wheelDir = Join-Path $Stage "wheels"
    New-Item -ItemType Directory -Force $wheelDir | Out-Null
    uv build --wheel --out-dir $wheelDir $Root
    if ($LASTEXITCODE) { throw "Building the torqueforge wheel failed" }
    uv build --wheel --out-dir $wheelDir $PyfemmSrc
    if ($LASTEXITCODE) { throw "Building the pyfemm-qt wheel failed" }
    $src = Join-Path $Build "torqueforge3d-src"
    uv run --no-sync python (Join-Path $Pack "product.py") wheel3d-project $src
    if ($LASTEXITCODE) { throw "Preparing the torqueforge3d wheel failed" }
    uv build --wheel --out-dir $wheelDir $src
    if ($LASTEXITCODE) { throw "Building the torqueforge3d wheel failed" }
    Remove-Item (Join-Path $wheelDir ".gitignore") -ErrorAction SilentlyContinue
    $wheels = @(Get-ChildItem $wheelDir -Filter "*.whl" | Sort-Object Name | Select-Object -ExpandProperty Name)
    if ($wheels.Count -ne 3) { throw "Expected 3 wheels in $wheelDir, found: $($wheels -join ', ')" }
    $list = ($wheels | ForEach-Object { "`"<folder>\wheels\$_`"" }) -join " "
    @"
$Product $Version - scripting from Python and MATLAB
$('=' * ($Product.Length + $Version.Length + 36))

This folder contains TorqueForge as Python packages (wheels) for your own Python 3.12 (64 bit):
$(($wheels | ForEach-Object { "  $_" }) -join "`r`n")

Install them together into a Python 3.12 environment; the other requirements (NumPy, SciPy, PySide6, NGSolve, MKL, ...)
come from PyPI. <folder> is the installation folder of $($Product):

  python -m pip install $list

or in PowerShell, all wheels of this folder:

  python -m pip install (Get-ChildItem "<folder>\wheels\*.whl").FullName

Then: python my_machine.py - and in MATLAB (R2024b or newer, Python 3.12):

  pyenv('Version', 'C:\path\to\python.exe', 'ExecutionMode', 'OutOfProcess');
  tf = py.importlib.import_module('torqueforge.api');

FEMM 5 is needed only for field_solver = "femm". Details: docs/scripting/README.md, section "Scripting from an installed TorqueForge".
"@ | Set-Content (Join-Path $wheelDir "INSTALL.txt") -Encoding utf8
}

$stageMB = [math]::Round(((Get-ChildItem $Stage -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB)
Write-Host "== Stage: $stageMB MB ($Stage)" -ForegroundColor Cyan
if ($SkipInstaller) { Write-Host "== Done (no installer): $Stage" -ForegroundColor Green; exit 0 }

# 3. Inno Setup
Write-Host "== Inno Setup" -ForegroundColor Cyan
$isccArgs = @("/DAppVersion=$Version", "/DStage=$Stage",
              "/DAppPublisher=$Publisher", "/DAppURL=$PublisherUrl")
if ($FemmSetup) { $isccArgs += "/DFemmSetupName=$(Split-Path $FemmSetup -Leaf)" }
if ($wheels.Count) { $isccArgs += "/DWheels" }
if ($Demo) { $isccArgs += @("/DDemo", "/DDemoExpires=$($Expires -replace '-', '')") }
& $iscc @isccArgs (Join-Path $Pack "installer.iss")
if ($LASTEXITCODE) { throw "Inno Setup failed" }
$name = "$ExeName-$Version$(if ($Demo) { '-demo_limited_time' })-Setup.exe"
$setup = Join-Path $Build "installer\$name"
Write-Host "== Done: $setup ($([math]::Round((Get-Item $setup).Length / 1MB)) MB)" -ForegroundColor Green
