"""Product data of the TorqueForge builds, from one source each – used by build.ps1 (Nuitka) and the tests.

* version: ``torqueforge/__init__.py``
* publisher (installer, EXE version info) and contact: the names in the copyright line of
  ``LICENSE`` and the contact line of the disclaimer
* the product: TorqueForge 3D = ``torqueforge`` + ``torqueforge3d`` + the dependency group ``3d`` of
  ``pyproject.toml``
* the wheels for scripting from an installed TorqueForge: ``torqueforge`` (the project itself),
  ``pyfemm-qt`` (FEMM's Python interface, from the FEMM 5 installation) and a
  ``torqueforge3d`` wheel whose requirements are ``torqueforge==<version>`` plus the group ``3d``.

Command line (build.ps1)::

    python packaging/product.py version | publisher | url | mail
    python packaging/product.py wheel3d-project <folder>     # source folder of the torqueforge3d wheel
    python packaging/product.py pyfemm-project <folder>      # copy of the pyfemm-qt source to build its wheel
    python packaging/product.py nuitka-args [<site-packages>]   # Nuitka options from the product data
    python packaging/product.py stage3d <site-packages> <dist>   # NGSolve / Netgen / MKL next to the program
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LICENSE = "LICENSE"
DISCLAIMER = "torqueforge/gui/resources/DISCLAIMER.txt"

# Data files the frozen program reads at run time: (source relative to ROOT, folder inside the bundle).
DATAS = (
    ("torqueforge/gui/resources", "torqueforge/gui/resources"),
    # material database: one JSON file and one data sheet (PDF) per material
    *((f"torqueforge/materials/{d}", f"torqueforge/materials/{d}") for d in ("soft", "magnets", "wedges", "datasheets")),
    # the standard drive cycles of the load profiles (US EPA dynamometer drive schedules, WLTC, Artemis)
    ("torqueforge/loadprofile/cycles", "torqueforge/loadprofile/cycles"),
    # the documentation shown by the Help window and the "?" of every input (built by docs/handbook/build.py)
    ("torqueforge/help", "torqueforge/help"),
    # the pages of the web front end (python -m torqueforge.web)
    ("torqueforge/web/static", "torqueforge/web/static"),
    # the built-in field solver: library, its mesher's licence, the material blocks used without FEMM
    *((f"torqueforge/femm/own/{f}", "torqueforge/femm/own") for f in ("tfcore.dll", "LICENSE-tangle.txt", "matlib.dat")),
    # the fitted reference machines of the TFM templates (torqueforge3d.tfm.reference_machines.FIT_FILE): without it
    # "Load reference machine" would silently fall back to the unfitted dimensions
    ("torqueforge3d/tfm/reference_machines.json", "torqueforge3d/tfm"),
)

# Packages whose DLLs their own code finds through importlib.metadata (RECORD paths relative to site-packages, e.g.
# ../../Library/bin/mkl_rt.3.dll): the compiled program keeps the venv layout for them (stage3d, launcher3d.py).
# mkl: MKL Pardiso, the direct solver of the 3D FEM (torqueforge3d.fem.pardiso); netgen-occt: OpenCASCADE (netgen).
METADATA_LAYOUT = ("mkl", "netgen-occt")
# Further Intel runtimes MKL loads from its own folder (OpenMP threading, TBB, memory framework, thread composability)
MKL_RUNTIMES = ("intel-openmp", "tbb", "tcmlib", "umf")
# DLLs of these packages that the program never loads: MPI cluster libraries (ScaLAPACK, BLACS, cluster FFT), the
# OpenMP GPU offload runtime (omptarget, which needs an Intel GPU runtime that is not installed) and debug builds.
# Leaving them out changes no result.
_UNUSED_DLL = re.compile(r"^(mkl_(scalapack|blacs|cdft)\w*|omptarget[\w.]*|umfd|tcm_debug|libiomp5md_db"
                         r"|libiompstubs5md)\.(\d+\.)?dll$", re.IGNORECASE)


def version() -> str:
    with open(os.path.join(ROOT, "torqueforge", "__init__.py"), encoding="utf-8") as fh:
        return re.search(r'__version__\s*=\s*"([^"]+)"', fh.read()).group(1)


def _text(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8-sig") as fh:
        return fh.read()


def publisher(text: str | None = None) -> str:
    """The copyright holders: the names in the copyright line of ``LICENSE``. A build fails rather than shipping a guessed publisher."""
    text = _text(LICENSE) if text is None else text
    names = set(re.findall(r"^\s*(?:Required Notice:\s*)?Copyright\s+(?:©|\([cC]\))\s*\d{4}(?:\s*[-–]\s*\d{4})?\s+([^,(\n]+?)\s*"
                           r"(?:[,(]|\.\s|\.?$)", text, re.MULTILINE))
    if not names:
        raise ValueError(f"{LICENSE}: no line 'Copyright (c) <year> <licensor> (<url>)' – the publisher is unknown.")
    if len(names) > 1:
        raise ValueError(f"{LICENSE} has two different copyright lines: {', '.join(sorted(names))}.")
    return names.pop()


def contact(text: str | None = None) -> tuple[str, str]:
    """(mail, web site) from the last ``Contact: <mail> / <url>`` line of the disclaimer."""
    text = _text(DISCLAIMER) if text is None else text
    found = re.findall(r"^\s*Contact:\s*(\S+@\S+)\s*/\s*(https?://\S+)\s*$", text, re.MULTILINE)
    if not found:
        raise ValueError(f"{DISCLAIMER}: no line 'Contact: <mail> / <url>'.")
    return found[-1]


def pyproject() -> dict:
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def dependency_group(name: str, data: dict | None = None) -> list[str]:
    """The requirements of a dependency group (PEP 735) of ``pyproject.toml``."""
    data = pyproject() if data is None else data
    out = []
    for item in data["dependency-groups"][name]:
        if isinstance(item, dict):  # {include-group = "..."}
            out += dependency_group(item["include-group"], data)
        else:
            out.append(item)
    return out


def wheel3d_pyproject(data: dict | None = None) -> str:
    """``pyproject.toml`` of the ``torqueforge3d`` wheel: same version, requires exactly this ``torqueforge`` and the
    group ``3d``."""
    data = pyproject() if data is None else data
    proj = data["project"]
    reqs = [f"torqueforge=={proj['version']}", *dependency_group("3d", data)]
    req_lines = "".join(f"    {_toml_str(r)},\n" for r in reqs)
    return (
        "# Generated by packaging/product.py for the torqueforge3d wheel - do not edit.\n"
        "[project]\n"
        'name = "torqueforge3d"\n'
        f"version = {_toml_str(proj['version'])}\n"
        'description = "TorqueForge 3D: axial- and transverse-flux machines, 3D models and 3D FEM (NGSolve)"\n'
        f"license = {_toml_str(proj['license'])}\n"
        f"license-files = {_toml_list(proj['license-files'])}\n"
        f"classifiers = {_toml_list(proj.get('classifiers', []))}\n"
        f"requires-python = {_toml_str(proj['requires-python'])}\n"
        f"dependencies = [\n{req_lines}]\n\n"
        "[build-system]\n"
        f"requires = {_toml_list(data['build-system']['requires'])}\n"
        f"build-backend = {_toml_str(data['build-system']['build-backend'])}\n\n"
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["torqueforge3d"]\n'
    )


def _toml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_list(items) -> str:
    return "[" + ", ".join(_toml_str(x) for x in items) + "]"


_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "build", "dist", "*.egg-info")


def write_wheel3d_project(folder: str) -> None:
    """A source folder for ``uv build --wheel``: ``torqueforge3d/``, the license files and the generated pyproject."""
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    shutil.copytree(os.path.join(ROOT, "torqueforge3d"), os.path.join(folder, "torqueforge3d"), ignore=_IGNORE)
    for name in pyproject()["project"]["license-files"]:
        os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, name), os.path.join(folder, name))
    with open(os.path.join(folder, "pyproject.toml"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(wheel3d_pyproject())


def pyfemm_source() -> str | None:
    """Folder of the pyfemm-qt source: ``pyfemm`` of the installed FEMM 5 (as ``torqueforge.femm.locate`` finds it)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_locate", os.path.join(ROOT, "torqueforge", "femm", "locate.py"))
    locate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(locate)
    return locate.pyfemm_dir()


def write_pyfemm_project(folder: str) -> None:
    """A copy of the pyfemm-qt source (its wheel is built there, never in the FEMM installation folder)."""
    src = pyfemm_source()
    if src is None or not os.path.isfile(os.path.join(src, "pyproject.toml")):
        raise FileNotFoundError(f"pyfemm-qt source not found ({src}): the installer build needs FEMM 5 (or FEMM_DIR)")
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    shutil.copytree(src, folder, ignore=_IGNORE)


def metadata_layout(site_packages: str, names=METADATA_LAYOUT + MKL_RUNTIMES):
    """``(datas, binaries)`` that rebuild the venv layout of these distributions in the bundle –
    their ``.dist-info`` under ``Lib/site-packages`` and the files of their RECORD (DLLs only) at the same place
    relative to it (``../../Library/bin`` -> ``Library/bin``, ``../../bin`` -> ``bin``)."""
    datas, binaries = [], []
    norm = {n.lower().replace("-", "_") for n in names}
    for entry in sorted(os.listdir(site_packages)):
        if not entry.endswith(".dist-info"):
            continue
        dist = entry[: -len(".dist-info")].rsplit("-", 1)[0].lower().replace("-", "_")
        if dist not in norm:
            continue
        info = os.path.join(site_packages, entry)
        if dist in {n.replace("-", "_") for n in METADATA_LAYOUT}:  # found through importlib.metadata
            datas.append((info, f"Lib/site-packages/{entry}"))
        with open(os.path.join(info, "RECORD"), encoding="utf-8") as fh:
            for line in fh:
                rel = line.rsplit(",", 2)[0]
                if not rel.lower().endswith(".dll") or _UNUSED_DLL.match(os.path.basename(rel)):
                    continue
                src = os.path.normpath(os.path.join(site_packages, rel))
                dest = os.path.relpath(os.path.dirname(src), os.path.dirname(os.path.dirname(site_packages)))
                if dest.startswith(".."):
                    raise ValueError(f"{entry}: {rel} lies outside the environment")
                binaries.append((src, dest.replace(os.sep, "/")))
    return datas, binaries


# ---------------------------------------------------------------------------------------------------- Nuitka builds
# NGSolve / Netgen (LGPL-2.1) are not compiled: they ship as their own .py files and DLLs next to the program
# (replaceable), copied after the build by stage3d() – with the DLL folders delvewheel gives them and the BLAS of
# NGSolve. The compiled program imports them at run time (the folder of the program is on sys.path). The package of
# NGSolve on PyPI contains parts of SuiteSparse under the GNU GPL (UMFPACK, CHOLMOD): the setup takes the own build
# without them (packaging/ngsolve), and check_gpl() refuses the other one.
RAW_3D = ("netgen", "ngsolve", "pyngcore", "ngsolve_openblas", "netgen_mesher.libs", "ngsolve.libs")
NOT_COMPILED_3D = ("netgen", "ngsolve", "pyngcore", "ngsolve_openblas")
# parts of Netgen / NGSolve the program never uses (the Tcl/Tk and web GUIs, GPU, PETSc, Metal), as in the earlier
# PyInstaller build: left out of the copy
_RAW_SKIP = re.compile(r"(^|[\\/])(__pycache__|libnggui\.dll|libngguipy\.pyd|togl\.dll|.*\.lib|gui\.py|webgui\.py"
                       r"|ngscuda\.py|ngs2petsc\.py|ngsmetal\.py)$|[\\/]netgen[\\/]include[\\/]", re.IGNORECASE)
# standard modules the raw packages may import that the compiled program would otherwise not contain; never these
_RAW_IMPORT_SKIP = {"tkinter", "code", "readline", "rlcompleter", "__main__", "builtins", "idlelib", "turtle"}


def raw_imports(site_packages: str) -> list[str]:
    """The standard-library modules the not compiled packages (NOT_COMPILED_3D) import: included in the build
    (Nuitka only contains what the compiled code imports)."""
    import ast

    found: set[str] = set()
    for pkg in NOT_COMPILED_3D:
        for dirpath, _dirs, files in os.walk(os.path.join(site_packages, pkg)):
            for f in files:
                path = os.path.join(dirpath, f)
                if not f.endswith(".py") or _RAW_SKIP.search(path):
                    continue
                try:
                    with open(path, encoding="utf-8") as fh:
                        tree = ast.parse(fh.read())
                except (SyntaxError, UnicodeDecodeError):
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        found.update(a.name for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                        found.add(node.module)
    return sorted(m for m in found if m.split(".")[0] in sys.stdlib_module_names
                  and m.split(".")[0] not in _RAW_IMPORT_SKIP)


def nuitka_args(site_packages: str = "") -> list[str]:
    """The Nuitka options that come from the product data (build.ps1 adds the edition, names and paths)."""
    args = ["--include-package=torqueforge", "--include-package=femm", "--include-package=cryptography",
            "--include-module=torqueforge.api", "--include-module=torqueforge.scripting",
            "--include-package-data=ezdxf",
            "--nofollow-import-to=tkinter", "--nofollow-import-to=pytest", "--nofollow-import-to=IPython",
            "--include-package=torqueforge3d", "--include-package=pyqtgraph", "--include-package-data=pyqtgraph",
            "--include-package=OpenGL", "--include-module=PySide6.QtOpenGL",
            "--include-module=PySide6.QtOpenGLWidgets",
            # launcher3d.py runs "-m torqueforge3d ..." itself (Nuitka would refuse it as a self-call)
            "--no-deployment-flag=self-execution",
            # NGSolve / Netgen are imported from their files next to the program (not compiled, by design)
            "--no-deployment-flag=excluded-module-usage",
            *(f"--nofollow-import-to={m}" for m in NOT_COMPILED_3D)]
    for src, dest in DATAS:
        full = os.path.join(ROOT, src)
        args.append(f"--include-data-{'dir' if os.path.isdir(full) else 'files'}={full}={dest}"
                    + ("" if os.path.isdir(full) else "/" + os.path.basename(src)))
    if site_packages:
        args += [f"--include-module={m}" for m in raw_imports(site_packages)]
    return args


def stage3d(site_packages: str, dist: str) -> list[str]:
    """After the Nuitka build: NGSolve / Netgen as plain files next to the program (RAW_3D), MKL and
    OpenCASCADE in the venv layout their code finds through importlib.metadata (metadata_layout; launcher3d.py puts
    ``Lib/site-packages`` on sys.path) and the newest msvcp140.dll (one per process: NGSolve needs the one delvewheel
    ships with it, Qt runs with it as well). Returns the files copied (relative to ``dist``)."""
    copied = []

    def put(src: str, rel: str) -> None:
        dst = os.path.join(dist, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel.replace(os.sep, "/"))

    for name in RAW_3D:
        top = os.path.join(site_packages, name)
        if not os.path.isdir(top):
            raise FileNotFoundError(f"{top}: not installed (the build environment needs the group '3d')")
        for dirpath, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                src = os.path.join(dirpath, f)
                if not _RAW_SKIP.search(src):
                    put(src, os.path.relpath(src, site_packages))
    meta_datas, meta_binaries = metadata_layout(site_packages)
    for info, dest in meta_datas:
        for f in os.listdir(info):
            if os.path.isfile(os.path.join(info, f)):
                put(os.path.join(info, f), os.path.join(dest, f))
    for src, dest in meta_binaries:
        put(src, os.path.join(dest, os.path.basename(src)))
    runtimes = [os.path.join(dp, f) for dp, _d, fs in os.walk(dist) for f in fs if f.lower() == "msvcp140.dll"]
    if runtimes:
        newest = max(runtimes, key=_file_version)
        for path in runtimes:
            if path != newest and _file_version(path) < _file_version(newest):
                shutil.copy2(newest, path)
    return copied


# texts in a library that show parts under the GNU GPL (SuiteSparse: UMFPACK, the supernodal CHOLMOD)
_GPL_MARKS = (b"UMFPACK", b"CHOLMOD", b"under the GNU General Public", b"GNU GENERAL PUBLIC LICENSE")
# the one line of NGSolve's help on its solvers that names UMFPACK also in a build without it
_GPL_HELP = b"umfpack        - solver by Suitesparse/UMFPACK (if NGSolve was configured with USE_UMFPACK=ON)"


def check_gpl(dist: str) -> list[str]:
    """The libraries of a build that contain parts under the GNU GPL (the build fails if there are any)."""
    found = []
    for dirpath, _dirs, files in os.walk(dist):
        for f in files:
            if f.lower().endswith((".dll", ".pyd")):  # (not the .exe: SciPy's Python code names UMFPACK, it has no part of it)
                with open(os.path.join(dirpath, f), "rb") as fh:
                    data = fh.read().replace(_GPL_HELP, b"")
                found += [f"{os.path.relpath(os.path.join(dirpath, f), dist)}: {m.decode()}" for m in _GPL_MARKS if m in data]
    return found


# Qt libraries that come along with the PySide6 plug-ins and are never used: left out of the program
UNUSED_QT = re.compile(r"^(qt6pdf|qpdf|qt6virtualkeyboard\w*|qtvirtualkeyboardplugin|opengl32sw)\.dll$", re.IGNORECASE)


def drop_unused(dist: str) -> list[str]:
    """Delete the libraries of :data:`UNUSED_QT` from a build."""
    gone = []
    for dirpath, _dirs, files in os.walk(dist):
        for f in files:
            if UNUSED_QT.match(f):
                os.remove(os.path.join(dirpath, f))
                gone.append(f)
    return gone


# Parts of the environment that are not in the program: their license files are not collected
_BUILD_ONLY = re.compile(r"^(ordered_set|zstandard|setuptools|pip|pyinstaller_hooks_contrib|altgraph|pefile|pywin32_ctypes"
                         r"|torqueforge|pyside6_(addons|pdf|webengine))$", re.IGNORECASE)
_LICENSE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)


def write_licenses(site_packages: str, folder: str) -> list[str]:
    """Collect the license texts of everything in the setup under ``folder``: those of the packages with their
    sub-folders (NumPy has many files of the same name), the third-party lists of the Intel libraries, and the texts of
    ``packaging/licenses`` for what brings none. Returns the files (relative to ``folder``)."""
    out = []

    def put(src: str, *rel: str) -> None:
        dst = os.path.join(folder, *rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        out.append(os.path.relpath(dst, folder).replace(os.sep, "/"))

    for entry in sorted(os.listdir(site_packages)):
        if not entry.endswith(".dist-info"):
            continue
        package = entry[: -len(".dist-info")].rsplit("-", 1)[0]
        if _BUILD_ONLY.match(package):
            continue
        info = os.path.join(site_packages, entry)
        for dirpath, _dirs, files in os.walk(info):
            inside = os.path.relpath(dirpath, info).split(os.sep)
            for f in files:
                # (Nuitka: only its run-time part is in the program; Qt is used under the LGPL, not commercially)
                if (package.lower() == "nuitka" and f != "LICENSE-RUNTIME.txt") or f.startswith("LicenseRef-Qt-Commercial"):
                    continue
                if _LICENSE_FILE.match(f) or inside[0] == "licenses":
                    put(os.path.join(dirpath, f), "python-packages", package, *(p for p in inside if p not in (".", "licenses")), f)
        with open(os.path.join(info, "RECORD"), encoding="utf-8") as fh:
            for line in fh:
                rel = line.rsplit(",", 2)[0]
                if os.path.basename(rel) in ("third-party-programs.txt", "license.txt") and "licensing" in rel:
                    put(os.path.normpath(os.path.join(site_packages, rel)), "python-packages", package, os.path.basename(rel))
    texts = os.path.join(ROOT, "packaging", "licenses")
    for f in sorted(os.listdir(texts)):
        put(os.path.join(texts, f), "texts", f)
    put(os.path.join(ROOT, "torqueforge", "femm", "own", "LICENSE-tangle.txt"), "texts", "FEMM-MIT-LICENSE.txt")
    return out


def _file_version(path: str) -> tuple:
    """The file version of a DLL from its version resource (Windows), else (0, 0, 0, 0)."""
    try:
        import ctypes
        from ctypes import wintypes

        ver = ctypes.windll.version
        size = ver.GetFileVersionInfoSizeW(path, None)
        if not size:
            return (0, 0, 0, 0)
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(path, 0, size, buf):
            return (0, 0, 0, 0)
        ptr, n = ctypes.c_void_p(), wintypes.UINT()
        if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(n)):
            return (0, 0, 0, 0)
        fixed = ctypes.cast(ptr, ctypes.POINTER(wintypes.DWORD * 13)).contents
        ms, ls = fixed[2], fixed[3]
        return (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)
    except (OSError, AttributeError):
        return (0, 0, 0, 0)


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "version":
        print(version())
    elif cmd == "publisher":
        print(publisher())
    elif cmd == "mail":
        print(contact()[0])
    elif cmd == "url":
        print(contact()[1])
    elif cmd == "wheel3d-project" and len(argv) == 2:
        write_wheel3d_project(argv[1])
    elif cmd == "pyfemm-project" and len(argv) == 2:
        write_pyfemm_project(argv[1])
    elif cmd == "nuitka-args" and len(argv) in (1, 2):
        print("\n".join(nuitka_args(argv[1] if len(argv) == 2 else "")))
    elif cmd == "stage3d" and len(argv) == 3:
        print(f"{len(stage3d(argv[1], argv[2]))} files of NGSolve / Netgen / MKL / OpenCASCADE copied; left out: {', '.join(drop_unused(argv[2]))}")
    elif cmd == "check-gpl" and len(argv) == 2:
        found = check_gpl(argv[1])
        print("\n".join(found) or "no parts under the GNU GPL found")
        return 1 if found else 0
    elif cmd == "licenses" and len(argv) == 3:
        print(f"{len(write_licenses(argv[1], argv[2]))} license files collected")
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
