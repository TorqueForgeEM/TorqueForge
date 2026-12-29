import os, sys; sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
import numpy as np
from torqueforge.engine import Session
def temps(f):
    r = Session.load(f).results; p = r.thermal.point; return p.temps, np.asarray(p.section_temps), p.hotspots
a, b = temps("out/ref.tqf"), temps("out/wasm_thermal.tqf")
print("nodes", len(a[0]), "largest deviation", max(abs(a[0][k] - b[0][k]) for k in a[0]), "K; field", a[1].shape, b[1].shape, "max", a[1].max(), b[1].max(), "min", a[1].min(), b[1].min()); print(a[2], b[2])
