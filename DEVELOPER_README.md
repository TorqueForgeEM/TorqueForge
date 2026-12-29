# TorqueForge – developer guide

Commands for setting up, checking, building and releasing TorqueForge. The order of the sections is the order of
the (future) build pipeline: **environment → lint → tests → generated files → build → installer → release**.
All commands run from the project root in PowerShell unless noted otherwise.

## 1. Prerequisites

| Tool | Why | Install |
|---|---|---|
| Windows 10/11 x64 | target platform, FEMM, Inno Setup | – |
| [uv](https://docs.astral.sh/uv/) | Python 3.12, dependencies, lock file | `winget install astral-sh.uv` |
| FEMM 5 (femm-qt), optional | alternative field solver, the tests marked `femm` and the installer build; its Python interface `pyfemm` is loaded from the FEMM folder | original FEMM 5 installer |
| Inno Setup 6 | installer (`ISCC.exe`) | `winget install JRSoftware.InnoSetup` |
| C compiler (for Nuitka) | compiles the program to native code | MSVC Build Tools (`winget install Microsoft.VisualStudio.2022.BuildTools`, workload "VC Tools"), **or** let Nuitka download MinGW on the first build (`--assume-yes-for-downloads`, already set) |
| Original FEMM 5 installer | shipped unchanged inside the setup | put `femm*.exe` into `packaging\vendor\` (not in git) |
| Tectonic or XeLaTeX/LuaLaTeX | manual (PDF) only | `winget install Tectonic.Tectonic` |
| Node.js (`npx`) | website deployment only | `winget install OpenJS.NodeJS.LTS` |

TorqueForge finds FEMM via `FEMM_DIR`, the installation folder registered by FEMM's installer (registry key
`FEMM_is1`), or `C:\femm-qt` (`torqueforge/femm/locate.py`).

## 2. Development environment

```powershell
uv sync                                   # .venv with all runtime + dev dependencies (exactly as in uv.lock)
uv run python scripts/check_setup.py      # Python, packages, field solver; FEMM 5 if installed
uv run torqueforge                        # start the 2D GUI
uv run torqueforge my_machine.py          # run a model script
uv sync --group 3d                        # + NGSolve/Netgen, pyqtgraph, PyOpenGL for TorqueForge 3D
uv run --group 3d python -m torqueforge3d.gui   # TorqueForge 3D (or double-click TorqueForge.bat)
```

TorqueForge 3D (`torqueforge3d/`: 3D view and STEP export of the radial-flux machines, axial- and transverse-flux
machines) needs the group `3d`; its documentation is in `docs/3d/`. The Windows installer (section 6) always contains it.

Dependencies: `uv add <pkg>` / `uv remove <pkg>` change `pyproject.toml` and `uv.lock` together; commit both.
`uv lock --upgrade` updates all versions within the bounds in `pyproject.toml`.

## 3. Lint

```powershell
uv run ruff check .                       # line length 120, settings in pyproject.toml
uv run ruff check . --fix                 # apply safe fixes
uv run ruff format --check .              # only if the touched files are ruff-formatted
```

## 4. Tests

```powershell
uv run pytest                             # everything (tests marked "femm" are skipped without FEMM 5)
uv run pytest -m "not femm"               # fast: no FEMM solves (CI without FEMM)
uv run pytest -m femm                     # only the FEMM integration tests (slow)
uv run pytest tests/test_edition.py -q    # one file
```

`tests/test_api.py` also checks that the generated scripting reference (section 5) is current and that every field
of the result classes is documented in `docs/scripting/results.md`. The 3D tests need the group `3d`:
`uv run --group 3d pytest tests/test_afm.py` (and the other `tests/test_3d_*.py`, `tests/test_afm*.py`,
`tests/test_tfm*.py`).

## 5. Generated files

Regenerate and commit these whenever their sources change:

```powershell
uv run python tools/make_scripting_reference.py     # docs/scripting/reference.md (from geometry/catalog.py, femm/settings.py, naming.py)
uv run python -m tools.matdb.build                  # refit loss models + render data sheets of the material database
uv run python -m tools.matdb.build --only m235-35a
uv run python docs/handbook/make_figures.py         # handbook figures that need FEMM
uv run python docs/handbook/build.py               # the documentation of the program (torqueforge/help)
```

The material data (generic grades, typical values) are the JSON files in `torqueforge/materials`, see its `README.md`.

(no output = all released).

### Documentation (Help window, "?" links)

The handbook (German and English editions, switched in the Help window), the scripting API and the TorqueForge 3D
documentation are shown inside the program: the
**Help** button / F1 opens a window with contents, search and back/forward; the "?" of every input links to its entry
in the generated parameter reference. Sources: `docs/handbook/chapters/*.html` (rules in
`docs/handbook/CONVENTIONS.md`, order in `docs/handbook/book.json`), the English edition in
`docs/handbook/chapters_en` (same file names and ids; `docs/handbook/TRANSLATION.md` – a change to a chapter goes into
both), `docs/scripting/*.md`, `docs/3d/pdf/chapters`.
After a change to a chapter, an input or a help text:

```powershell
uv run python docs/handbook/build.py     # -> torqueforge/help (committed; packaged by packaging/product.py)
```

It prints missing references, formulas it cannot draw and missing images. Figures: `docs/handbook/make_figures*.py`.
`tests/test_help.py` checks that the built help is current.

## 6. Build: program and installer

`packaging/build.ps1` does the whole build in its **own environment** `.venv-build` (a running TorqueForge does
not lock it):

1. checks Inno Setup, the original FEMM installer in `packaging\vendor\` (valid Authenticode signature; with
   `-SkipInstaller` both are optional) and the license public key (`torqueforge/_license_pubkey.py`, see section 6a),
2. `uv sync --frozen --no-dev --group build --group 3d`, installs `pyfemm-qt` from the FEMM installation, then generates `torqueforge_edition` (edition name, clock secret,
   demo backstop) and **compiles the program to native code with Nuitka** (`--standalone`): `TorqueForge3D.exe`
   (GUI) and, for the full edition, the console twin `TorqueForge3DScript.exe`; packages and data files (material
   database, drive cycles) come from `packaging/product.py nuitka-args`,
3. stages program, license, disclaimer, third-party licenses, the FEMM installer and – full edition only – the wheels
   `torqueforge`, `torqueforge3d`, `pyfemm-qt` (built from a copy of `pyfemm` in the FEMM installation) for scripting from an own Python /
   MATLAB, with `wheels\INSTALL.txt` (`uv build` fetches hatchling / setuptools from PyPI or the uv cache),
4. compiles `packaging/installer.iss` with Inno Setup.

The first Nuitka build downloads a MinGW toolchain (one-time, a few minutes; cache `C:\nk`, a short path – gcc fails
on deeply nested ones) unless MSVC is installed; each build then takes several minutes. The shipped program contains
**no readable Python source or byte code** of TorqueForge.

Publisher (installer, EXE version info) comes from the copyright line of `LICENSE` (the PolyForm Strict License, which the setup
shows), its web site from the contact line of the disclaimer
(`packaging/product.py publisher` / `url`); the build stops if it names none or two different ones.

**One product:** the only installer is that of TorqueForge 3D, the whole program (2D and 3D); there is none with the 2D
part alone. `TorqueForge3D.exe` + `TorqueForge3DScript.exe` (also `-m torqueforge3d …`) are compiled from
`packaging/launcher3d.py`: `torqueforge`, `torqueforge3d`, PyOpenGL and pyqtgraph. NGSolve/Netgen (LGPL) are **not compiled**: `product.py stage3d` copies
them as replaceable `.py` files and DLLs next to the program, with OpenCASCADE (`bin\`) and MKL Pardiso
(`Library\bin\`) in their venv layout – MKL and Netgen find their DLLs through `importlib.metadata`, so their
`.dist-info` stay under `Lib\site-packages`, which `launcher3d.py` puts on `sys.path` – and the newest
`msvcp140.dll` (NGSolve needs the one delvewheel ships). **The setup contains an own build of NGSolve**
(`packaging/ngsolve/ngsolve-*.whl`), because the package on PyPI has parts under the GNU GPL (UMFPACK, CHOLMOD); `product.py
check-gpl` stops a build that has such a library. It is made by `packaging/ngsolve/build.ps1` from the unmodified source with
`USE_UMFPACK=OFF`, on a computer of GitHub (Actions › NGSolve); with a new version of Netgen it has to be built again. The
development environment keeps the package from PyPI. The standard modules NGSolve imports are compiled in (`product.py raw_imports`). Also the wheel `torqueforge3d` (generated project: requires `torqueforge==<version>` and
the group `3d`).

```powershell
# Full version  ->  packaging\build\installer\TorqueForge3D-<version>-Setup.exe
powershell -ExecutionPolicy Bypass -File packaging\build.ps1

# Only the program, no installer  ->  packaging\build\stage\app\TorqueForge3D.exe
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SkipInstaller

# Another FEMM installer than the newest one in packaging\vendor
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -FemmSetup D:\downloads\femm-qt-py_06oct2026.exe

# Python build (PyInstaller) without the FEMM installer. Build it from a fresh clone of the commit: the wheel
# would otherwise contain untracked files of the source folder
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -PyInstaller -NoFemm

# Demo (license key required, hard expiry at the date; -Expires is required, a past date is refused and fewer than
# 14 days left give a warning)  ->  ...\TorqueForge3D-<version>-demo_limited_time-Setup.exe
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Edition demo -Expires 2026-12-31
```

`-PyInstaller` bundles the Python program (`packaging/torqueforge.spec`, group `build-py`) instead of compiling it:
faster to build, but the byte code of TorqueForge is readable in it.
`-NoFemm` leaves out the FEMM installer and its page in the wizard. The following applies to the Nuitka build.

The full edition asks for no license key. The demo requires one at every start (section 6a); there is no
password in the binary. It additionally refuses to run after `-Expires` (inclusive) and, if the private
key is present, gets a ready demo key written to `packaging\build\demo_license.txt`.
Demo and full version use their own folders (`stage-demo`, `nuitka-demo`, `edition-demo`), install side by side and
have separate AppIds. The demo contains no wheels (a wheel is always the full edition).

Build output (`packaging\build\`, `.venv-build\`, `packaging\vendor\`) is ignored by git.

## 6a. License keys

Only the demo needs a key: an Ed25519-signed license key, issued per user. The program ships only the public
key (`torqueforge/_license_pubkey.py`, committed); the private key signs keys and must stay secret.

```powershell
# Once: create the signing key pair. Private key -> packaging\build\license_private_key.pem (NOT in git).
uv run python -m tools.licensing.keygen          # writes torqueforge\_license_pubkey.py (commit it)

# Issue a key for the demo (hand out the printed key; it is pasted once at the first start)
uv run python -m tools.licensing.issue --name "Trial" --expires 2026-12-31
```

**Back up the private key** and keep it secret: lose it and you cannot issue keys; leak it and anyone can. Changing
the key pair means rebuilding every shipped demo (the public key is compiled in). Clock-rollback is detected for time-limited keys.

### Checksum

```powershell
Get-FileHash packaging\build\installer\TorqueForge3D-<version>-Setup.exe -Algorithm SHA256
```

## 7. Installer smoke test

Silent install into a temporary folder, start, uninstall – without touching an existing installation:

```powershell
$dir = "$env:TEMP\tf-test"
.\packaging\build\installer\TorqueForge3D-<version>-Setup.exe /VERYSILENT /CURRENTUSER /DIR="$dir" /LOG="$env:TEMP\tf-setup.log"
& "$dir\TorqueForge3D.exe"                                 # shows the disclaimer (demo: asks for a license key first)
& "$dir\TorqueForge3DScript.exe" my_machine.py             # any model script, e.g. from Save as… → .py (not in the demo)
& "$dir\unins000.exe" /VERYSILENT
```

The 3D part (Pardiso, OpenCASCADE and the worker processes of the compiled program):

```powershell
& "$dir\TorqueForge3DScript.exe" -m torqueforge3d ipmsm_v --step ipmsm_v.step --solve --mesh-scale 3
# must print "3D FEM: torque …" – the same numbers as  uv run --group 3d python -m torqueforge3d … in the source tree
```

The license key of the demo is stored per user in `QSettings` after the first entry; clear it with
`Remove-ItemProperty HKCU:\Software\TorqueForge\TorqueForge license` to re-test the prompt. Check by hand before a
release: wizard with FEMM **not** installed (box ticked: the original FEMM installer must run as step 1 with its own license
pages; box not ticked: TorqueForge installs and solves without FEMM), a silent install without FEMM, `.tqf` double-click, and for the demo a valid/invalid/expired license key and the expiry message.

## 8. Release checklist

1. Version in **both** `pyproject.toml` and `torqueforge/__init__.py`, then `uv lock` (updates the project entry).
2. `uv run ruff check .` and `uv run pytest` green (with FEMM).
3. Generated files current (section 5), manual PDF rebuilt if the content changed.
4. Build full version (and the demo if it is handed out), smoke test (section 7).
5. Commit, tag and push:

   ```powershell
   git commit -am "Version <version>"
   git tag v<version>
   git push origin main --tags
   ```

6. Publish the setup with its SHA-256. Keep the private key
   (`packaging\build\license_private_key.pem`) and `demo_license.txt` private.

## 9. Website

The website has its own repository, with its tools, tests and a local preview. It takes the browser version as packed by
`webversion/pack.py` from this folder: pack the wanted commit first.

## 10. CI pipeline (outline)

What a pipeline (e.g. GitHub Actions on `windows-latest`) would run, per stage:

| Stage | Commands | Note |
|---|---|---|
| setup | install uv | FEMM 5 only for the stages FEMM tests and build: install it silently in the job or use a self-hosted runner |
| lint | `uv run ruff check .` | every push / PR |
| unit tests | `uv run pytest -m "not femm"` | every push / PR |
| FEMM tests | `uv run pytest -m femm` | slow; nightly or before a release, needs a working FEMM |
| build | `packaging\build.ps1` (+ `-Edition demo`) | FEMM installer from a private artifact store (not in git); Inno Setup via winget/choco |
| sign | `signtool sign /fd sha256 /tr <timestamp-url> ...` on `TorqueForge3D.exe`, `TorqueForge3DScript.exe` and the setup | needs a code-signing certificate (secret); not set up yet |
| release | upload setup + SHA-256 for tags `v*` | license private key only as a protected secret; never ship it |
