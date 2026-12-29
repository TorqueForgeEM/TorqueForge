"""Starts the program in the browser: its own window code on the Qt stand-in, or (``?solve``) the solver for its runs."""
import json
import os
import pickle
import sys
import time
import zipfile

import js

for _z in ("torqueforge", "qtweb"):
    zipfile.ZipFile(f"/app/{_z}.zip").extractall(f"/app/{_z}")
sys.path[:0] = ["/app/qtweb", "/app/torqueforge", "/app"]
SOLVER = bool(js.appSolver)
os.environ["MPLBACKEND"] = "agg" if SOLVER else "qtagg"
os.environ["QT_API"] = "pyside6"
# Python sees one processor in the browser. The program takes one thread less than processors for "Automatic", some of
# it already when it is imported: set before that, in the window and in the solver.
_n = int(js.workerCount) if SOLVER else int(json.loads(js.appInit)["cores"])
os.cpu_count = lambda: _n + 1


class _Later:
    """Libraries that come with their first import."""
    names = {"ezdxf": "ezdxf.zip"}

    def find_spec(self, name, path=None, target=None):
        if name in ("netgen", "ngsolve"):
            raise ModuleNotFoundError("3D field solutions, STEP files and the winding losses with a mesh of the strands are not "
                                      "available in the browser version (the desktop program has them).", name=name)
        f = self.names.pop(name, None)
        if f is None:
            return None
        import importlib.util
        import io
        zipfile.ZipFile(io.BytesIO(js.fetchNow(f).to_bytes())).extractall("/app/later")
        sys.path.append("/app/later")
        importlib.invalidate_caches()
        return importlib.util.find_spec(name)



sys.meta_path.append(_Later())

import solver_shim  # noqa: E402
import speed  # noqa: E402

speed.remember_label_points()
import torqueforge.api  # noqa: E402,F401

speed.install()
solver_shim.fix_spline_shape()
solver_shim.own_only()

if SOLVER:
    solver_shim.install_parallel()
    solver_shim.install_slices()
    import own_shim
    own_shim.install()

    def solve(job, call):
        """``call``: pickled (function, arguments); events go back while it runs."""
        from torqueforge.engine import CancelToken

        class Flag(CancelToken):
            @property
            def cancelled(self):
                return bool(js.runCancelled())

        try:
            fn, args = pickle.loads(call.to_bytes())

            def event(e):
                b = pickle.dumps(e)
                if len(b) < 1 << 19:
                    js.runEvent(job, b.hex())
                else:
                    js.runPart(job, b)

            value = fn(*args, event, Flag())
            fems = [getattr(x, "fem_file", "") for x in (value if isinstance(value, tuple) else (value,))]
            out = (True, value, {f: solver_shim.read_file(f) for f in fems if isinstance(f, str) and f})
            return pickle.dumps(out)
        except BaseException as e:  # noqa: BLE001 – said in the window
            import traceback
            traceback.print_exc()
            try:
                return pickle.dumps((False, e))
            except Exception:  # noqa: BLE001
                return pickle.dumps((False, RuntimeError(f"{type(e).__name__}: {e}")))


def main():
    import app_window
    app_window.main(json.loads(js.appInit))
