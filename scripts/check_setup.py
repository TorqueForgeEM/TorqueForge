"""Checks that Python, the required packages and the built-in field solver work, and FEMM 5 if it is installed.

Run with:  uv run python scripts/check_setup.py
"""

import importlib
import sys


def check(label, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    return ok


def main(argv=None):
    import argparse

    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)  # -h / --help: FEMM not started
    results = [check("Python >= 3.12", sys.version_info >= (3, 12), sys.version.split()[0])]

    for pkg in ("numpy", "scipy", "shapely", "matplotlib"):
        try:
            mod = importlib.import_module(pkg)
            results.append(check(pkg, True, getattr(mod, "__version__", "?")))
        except ImportError as e:
            results.append(check(pkg, False, str(e)))

    from torqueforge.femm.locate import find_femm_dir, load_pyfemm
    from torqueforge.femm.own import available

    results.append(check("Built-in field solver", available()))

    femm_dir = find_femm_dir()
    if femm_dir is None:
        print("[ -- ] FEMM 5 is not installed (optional: only for Field solver = FEMM 5)")
    else:
        results.append(check("FEMM 5 directory", True, femm_dir))
        try:
            femm = load_pyfemm()
        except (ImportError, RuntimeError) as e:
            results.append(check("pyfemm import", False, str(e)))
            femm = None
    if femm_dir is not None and femm is not None:
        results.append(check("pyfemm import", True, getattr(femm, "__file__", "")))
        try:
            femm.openfemm()
            femm.newdocument(0)  # 0 = magnetics problem
            femm.mi_probdef(0, "millimeters", "planar", 1e-8, 100, 30)
            femm.closefemm()
            results.append(check("FEMM 5 start / magnetics document / close", True))
        except Exception as e:  # noqa: BLE001 – report any binding/IPC failure
            results.append(check("FEMM 5 start / magnetics document / close", False, repr(e)))

    print("\nAll checks passed." if all(results) else "\nSome checks failed – see above.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
