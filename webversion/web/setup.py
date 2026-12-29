import os, sys, time, json, zipfile
os.environ["MPLBACKEND"] = "agg"
sys.path[:0] = ["/app/torqueforge.zip.d", "/app"]
zipfile.ZipFile("/app/torqueforge.zip").extractall("/app/torqueforge.zip.d")
import solver_shim, own_shim
t = time.perf_counter()
import speed
speed.remember_label_points()  # (before the modules that take the function over)
from torqueforge.api import Model
speed.install()
solver_shim.own_only()
solver_shim.install_parallel()
own_shim.install()
solver_shim.fix_spline_shape()
IMPORT_S = time.perf_counter() - t

def solve(name, analyses, processes=1):
    base = json.load(open("/app/reference.json", encoding="utf-8"))["models"][name]
    m = Model.from_inputs(base["inputs"])
    t = time.perf_counter()
    say = getattr(__import__('js'), 'progress', None)
    m.run(*analyses, processes=processes, on_event=lambda e: say(e.text) if say and getattr(e, 'text', '') else None)
    s = time.perf_counter() - t
    return json.dumps({"seconds": s, "rows": [list(map(str, r)) for r in m.results.summary()]})
