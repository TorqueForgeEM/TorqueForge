"""Entry point of the compiled TorqueForge3D.exe / TorqueForge3DScript.exe (Nuitka).

* no argument / a project file: the TorqueForge 3D window (``torqueforge3d.gui.main``, edition checks as in 2D)
* ``my_script.py [args]``: runs a model script (TorqueForge3DScript.exe: output in the console; not in the demo)
* ``-m torqueforge3d[.<module>] [args]``: runs a command line module of the package, e.g.
  ``TorqueForge3DScript.exe -m torqueforge3d ipmsm_v --step ipmsm_v.step`` (as ``python -m torqueforge3d``)
"""

import multiprocessing
import os
import sys

# MKL (torqueforge3d.fem.pardiso, NGSolve) and Netgen (OpenCASCADE) find their DLLs through importlib.metadata: the
# RECORD of their .dist-info names them relative to site-packages (../../Library/bin/mkl_rt.3.dll, ../../bin/
# TKernel.dll). The build keeps that layout next to the program (packaging/product.py stage3d): Lib/site-packages on
# sys.path lets importlib.metadata find those .dist-info folders.
_site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Lib", "site-packages")
if "__compiled__" in globals() and os.path.isdir(_site) and _site not in sys.path:
    sys.path.append(_site)
del _site

if __name__ == "__main__":
    # the 3D FEM runs in worker processes (multiprocessing "spawn"): a worker started from this executable must
    # become the worker, not a second window
    multiprocessing.freeze_support()

    if len(sys.argv) > 1 and sys.argv[1] == "-m":
        import runpy

        from torqueforge import edition

        if edition.is_demo():
            sys.exit("The command line is not available in the TorqueForge demo.")
        module = sys.argv[2] if len(sys.argv) > 2 else ""
        if module.split(".")[0] not in ("torqueforge", "torqueforge3d"):
            sys.exit("usage: TorqueForge3DScript.exe -m torqueforge3d[.<module>] [arguments]")
        sys.argv = [module, *sys.argv[3:]]
        if "__compiled__" in globals():
            # compiled modules have no code object for runpy: run the main() of the module (of a package: of its
            # __main__), as its "if __name__ == '__main__'" block does
            import importlib
            import importlib.util

            target = f"{module}.__main__" if importlib.util.find_spec(f"{module}.__main__") else module
            entry = getattr(importlib.import_module(target), "main", None)
            if entry is None:
                sys.exit(f"{module}: no command line in the compiled program")
            sys.exit(entry())
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    else:
        from torqueforge3d.gui import main

        main()
