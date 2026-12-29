import numpy as np, sys
a, b = np.load("out/fields_qt.npz"), np.load(sys.argv[1] if len(sys.argv) > 1 else "out/fields_web.npz"); same = set(a) & set(b); print(len(a.files), "desktop,", len(b.files), "web,", len(same), "in common"); w = 0
for k in sorted(same):
    x, y = a[k], b[k]
    if x.shape != y.shape: print("SIZE", k, x.shape, y.shape); continue
    d = np.nanmax(np.abs(x - y)) / max(np.nanmax(np.abs(x)), 1e-30); w = max(w, d)
    if d > 1e-6 or (np.isnan(x) != np.isnan(y)).any(): print("DIFFERENT", k, d)
print("largest relative deviation", w, "| only desktop:", sorted(set(a) - set(b)), "| only web:", sorted(set(b) - set(a)))
