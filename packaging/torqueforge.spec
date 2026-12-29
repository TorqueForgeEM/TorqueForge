# PyInstaller spec of TorqueForge 3D – run through packaging/build.ps1 -PyInstaller.
# onedir build (not onefile): faster start, fewer antivirus false positives, and the LGPL Qt DLLs stay
# replaceable files.
#
# TorqueForge3D.exe + TorqueForge3DScript.exe: torqueforge with torqueforge3d, NGSolve / Netgen (OpenCASCADE), MKL
# Pardiso, PyOpenGL and pyqtgraph – built in an environment with the dependency group "3d".
import os
import re
import site
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, SPECPATH)
import product  # (packaging/product.py: version, publisher, data files)

VERSION = product.version()
PUBLISHER = product.publisher()
DEMO = os.environ.get("TF_EDITION_NAME") == "demo"
NAME = "TorqueForge3D"  # executable / folder name
TITLE = "TorqueForge 3D" + (" Demo" if DEMO else "")
nums = tuple(int(x) for x in re.findall(r"\d+", VERSION)[:3]) + (0,)
nums = (nums + (0, 0, 0, 0))[:4]

version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=nums, prodvers=nums),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", PUBLISHER),
            StringStruct("FileDescription", f"{TITLE} – electric machine design"),
            StringStruct("FileVersion", VERSION),
            StringStruct("InternalName", NAME),
            StringStruct("LegalCopyright", f"© {PUBLISHER}. All rights reserved."),
            StringStruct("OriginalFilename", f"{NAME}.exe"),
            StringStruct("ProductName", TITLE),
            StringStruct("ProductVersion", VERSION),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

# Demo build: build.ps1 generates the module torqueforge_edition (expiry, clock secret) in this folder
EDITION_DIR = os.environ.get("TF_EDITION_DIR", "")
edition_paths, edition_imports = ([EDITION_DIR], ["torqueforge_edition"]) if EDITION_DIR else ([], [])

datas = [(os.path.join(ROOT, src), dest) for src, dest in product.DATAS] + collect_data_files("ezdxf")
sys.path.insert(0, ROOT)  # (collect_submodules)
# pyfemm-qt (lazy); the API for scripts
# (some modules are imported by name only: all of the program's own)
hiddenimports = ["femm", *collect_submodules("torqueforge"), *collect_submodules("torqueforge_transient"),
                 *edition_imports]
binaries = []
runtime_hooks = []
module_collection_mode = {}
excludes = ["tkinter", "pytest", "IPython", "PyQt5", "PyQt6", "PySide2"]
site_packages = next(p for p in site.getsitepackages() if p.lower().endswith("site-packages"))
hiddenimports += [*collect_submodules("torqueforge3d"), "netgen.occ", "netgen.meshing", "pyqtgraph.opengl",
                  "OpenGL.GL"]
# Netgen's DLLs (nglib, ngcore, libngsolve) next to its modules, without the Tcl/Tk GUI (libnggui, togl)
binaries += [b for b in collect_dynamic_libs("netgen") if not re.search(r"(libnggui|togl)\.dll$", b[0], re.IGNORECASE)]
binaries += collect_dynamic_libs("ngsolve_openblas")
# the C++ runtime delvewheel ships with Netgen / NGSolve (newer than Windows' own; see the msvcp140 note below)
for libs in ("netgen_mesher.libs", "ngsolve.libs"):
    folder = os.path.join(site_packages, libs)
    if os.path.isdir(folder):
        binaries += [(os.path.join(folder, f), libs) for f in os.listdir(folder) if f.lower().endswith(".dll")]
# MKL and OpenCASCADE in the venv layout their own code expects (see product.metadata_layout, rthook)
meta_datas, meta_binaries = product.metadata_layout(site_packages)
datas += meta_datas
binaries += meta_binaries
runtime_hooks.append(os.path.join(SPECPATH, "rthook_site_layout.py"))
# NGSolve / Netgen (LGPL-2.1) as plain .py files next to their DLLs, not inside the archive: replaceable
module_collection_mode = {"netgen": "py", "ngsolve": "py", "pyngcore": "py"}
excludes += ["netgen.gui", "netgen.webgui", "ngsolve.webgui", "ngsolve.ngscuda", "ngsolve.ngs2petsc",
             "ngsolve.ngsmetal"]

a = Analysis(
    [os.path.join(SPECPATH, "launcher3d.py")],
    pathex=[ROOT, *edition_paths],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    runtime_hooks=runtime_hooks,
    excludes=excludes,
    module_collection_mode=module_collection_mode,
    noarchive=False,
)
# Qt parts TorqueForge does not use (Widgets/SVG/OpenGL widgets only), pulled in by Qt plugins: QML/Quick, PDF, virtual
# keyboard and the software OpenGL fallback. (QtOpenGL / QtOpenGLWidgets stay: the 3D views need them.)
_UNUSED = re.compile(r"(Qt6(Quick|Qml|QmlModels|QmlMeta|QmlWorkerScript|Pdf|VirtualKeyboard)\w*\.dll"
                     r"|opengl32sw\.dll|qpdf\.dll|qtvirtualkeyboardplugin\.dll)$",
                     re.IGNORECASE)
a.binaries = [b for b in a.binaries if not _UNUSED.search(os.path.basename(b[0]))]
# PyInstaller also collects the .dist-info of packages queried through importlib.metadata at the top level of the
# bundle, where their RECORD paths (../../Library/bin/...) point outside it and would be found first: only the
# copies in Lib/site-packages stay.
_layout = {n.lower().replace("-", "_") for n in product.METADATA_LAYOUT + product.MKL_RUNTIMES}

def _top_level_dist(dest):
    """'mkl' for 'mkl-2026.2.0.dist-info/RECORD', else None."""
    top = dest.replace("\\", "/").split("/")[0]
    return top[: -len(".dist-info")].rsplit("-", 1)[0].lower() if top.endswith(".dist-info") else None

a.datas = [d for d in a.datas if _top_level_dist(d[0]) not in _layout]
# One msvcp140.dll is loaded per process (the first one wins): take the newest one that was collected – NGSolve
# needs the one delvewheel ships with it (14.50), Qt runs with it as well.
def _file_version(path):
    try:
        import pefile

        pe = pefile.PE(path, fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
        fi = pe.VS_FIXEDFILEINFO[0]
        return fi.FileVersionMS >> 16, fi.FileVersionMS & 0xFFFF, fi.FileVersionLS >> 16, fi.FileVersionLS & 0xFFFF
    except Exception:  # noqa: BLE001
        return (0, 0, 0, 0)

runtimes = [b for b in a.binaries if os.path.basename(b[0]).lower() == "msvcp140.dll"]
if runtimes:
    newest = max((b[1] for b in runtimes), key=_file_version)
    a.binaries = [(name, newest, kind) if os.path.basename(name).lower() == "msvcp140.dll" else (name, path, kind)
                  for name, path, kind in a.binaries]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    icon=os.path.join(ROOT, "torqueforge", "gui", "resources", "torqueforge.ico"),
    version=version_info,
    console=False,
    upx=False,
)
# console twin for model scripts: TorqueForge3DScript.exe my_machine.py (output in the console)
script_exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=f"{NAME}Script",
    icon=os.path.join(ROOT, "torqueforge", "gui", "resources", "torqueforge.ico"),
    version=version_info,
    console=True,
    upx=False,
)
coll = COLLECT(exe, script_exe, a.binaries, a.datas, name=NAME, upx=False)
