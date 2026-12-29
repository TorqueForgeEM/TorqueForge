"""The demagnetisation of the desktop against the one in WebAssembly, value by value."""
import os, sys; sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
import dataclasses, numpy as np
from torqueforge.engine import Session
a, b = (Session.load(f).results.demagnetization_result for f in ("out/ref_demag.tqf", "out/wasm_demag.tqf"))
out = []
def walk(x, y, at):
    if dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x): walk(getattr(x, f.name), getattr(y, f.name), f"{at}.{f.name}")
    elif isinstance(x, dict):
        if set(x) != set(y): out.append((9e9, at, "keys"))
        for k in set(x) & set(y): walk(x[k], y[k], f"{at}[{k}]")
    elif isinstance(x, (list, tuple)):
        if len(x) != len(y): out.append((9e9, at, f"{len(x)} {len(y)}"))
        for i, (p, q) in enumerate(zip(x, y)): walk(p, q, f"{at}[{i}]")
    elif isinstance(x, (int, float, np.ndarray, np.number)) and x is not None and y is not None:
        p, q = np.asarray(x, float), np.asarray(y, float)
        if p.shape != q.shape: out.append((9e9, at, f"{p.shape} {q.shape}")); return
        if p.size: out.append((float(np.nanmax(np.abs(p - q), initial=0) / max(np.nanmax(np.abs(p), initial=0), 1e-12)), at, f"{p.ravel()[0]:.6g} {q.ravel()[0]:.6g}"))
walk(a, b, "demag"); out.sort(reverse=True); print(len(out), "values;", sum(e > 1e-3 for e, *_ in out), "off by more than 1e-3 (relative)")
for e in out[:14]: print("%.2e %s %s" % e)
