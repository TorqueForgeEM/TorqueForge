"""Where FEMM 5 lives. FEMM is a separate program with its own installer and license; TorqueForge only
finds an installed FEMM and runs it as a separate process.

Search order: ``FEMM_DIR`` (explicit), the installation folder FEMM's own installer registered in the
Windows registry, the usual installation folders. The result is handed to pyfemm (and the material
library lookup) via ``FEMM_DIR``; pyfemm finally also searches ``PATH``, which FEMM's installer extends.

FEMM is optional (TorqueForge has a field solver of its own), and so is pyfemm: it is no dependency of TorqueForge but
taken from the FEMM installation (:func:`load_pyfemm`).
"""

from __future__ import annotations

import os
import sys

FEMM_UNINSTALL_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\FEMM_is1"  # FEMM's Inno Setup
DEFAULT_DIRS = (r"C:\femm-qt",)
HEADLESS_EXE = "femm_headlessw.exe" if os.name == "nt" else "femm_headless"


def _bin_dir(root: str) -> str | None:
    """``root`` itself or ``root\\bin`` if it holds the FEMM executable."""
    for d in (root, os.path.join(root, "bin")):
        if os.path.isfile(os.path.join(d, HEADLESS_EXE)):
            return d
    return None


def registered_femm_dirs() -> list[str]:
    """Installation folders of FEMM registered by its installer (machine-wide and per user)."""
    if sys.platform != "win32":
        return []
    import winreg

    out = []
    for hive, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
                       (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
                       (winreg.HKEY_CURRENT_USER, 0)):
        try:
            with winreg.OpenKey(hive, FEMM_UNINSTALL_KEY, 0, winreg.KEY_READ | view) as key:
                loc = winreg.QueryValueEx(key, "InstallLocation")[0]
        except OSError:
            continue
        if loc and loc not in out:
            out.append(loc)
    return out


def find_femm_dir() -> str | None:
    """``bin`` folder of the installed FEMM 5, or None if none is found."""
    candidates = [os.environ.get("FEMM_DIR", ""), *registered_femm_dirs(), *DEFAULT_DIRS]
    for root in filter(None, candidates):
        d = _bin_dir(root)
        if d:
            return d
    return None


def configure_femm_dir() -> None:
    """Point pyfemm (and the material library lookup) at the installed FEMM via ``FEMM_DIR``."""
    d = find_femm_dir()
    if d:
        os.environ["FEMM_DIR"] = d


def pyfemm_dir() -> str | None:
    """The folder ``pyfemm`` of the installed FEMM 5 (beside its ``bin``), None if there is none."""
    d = find_femm_dir()
    for root in (d, os.path.dirname(d)) if d else ():
        folder = os.path.join(root, "pyfemm")
        if os.path.isfile(os.path.join(folder, "femm.py")):
            return folder
    return None


def load_pyfemm():
    """The module ``femm``, FEMM 5's Python interface: the one of this Python (the installed program contains it), else
    that of the FEMM installation."""
    try:
        import femm
        return femm
    except ModuleNotFoundError as e:
        if e.name != "femm":
            raise
    folder = pyfemm_dir()
    if folder is None:
        raise RuntimeError("FEMM 5 was not found on this computer. Install it from https://www.femm.info (or set FEMM_DIR to "
                           "its folder), or choose the built-in field solver (Solver tab › Field solver).")
    import importlib.util

    spec = importlib.util.spec_from_file_location("femm", os.path.join(folder, "femm.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["femm"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["femm"]
        raise
    return module
