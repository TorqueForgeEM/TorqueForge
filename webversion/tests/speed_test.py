"""web/speed.py against the program's own functions (desktop Python)."""
import os, sys, time, math; sys.path[:0] = [os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")), "web"]
import numpy as np, speed
from torqueforge.engine import Session
from torqueforge.femm import short_circuit as sc
from torqueforge.thermal import setup as ts
old = sc.simulate, sc._curve, ts.section_contacts; s = Session.load("out/ref.tqf"); fm = s.results.flux_map; worst = 0
rng = np.random.default_rng(1); ref_curve = sc._curve
for _ in range(20):
    pts = {float(x): float(y) for x, y in zip(np.sort(rng.uniform(-300, 200, 7)), np.sort(rng.uniform(-.4, .5, 7)))}; a, b = ref_curve(pts), speed._curve(pts)
    worst = max(worst, max(abs(a(x) - b(x)) for x in np.r_[rng.uniform(-400, 300, 200), list(pts)]))
print("curve", worst)
q = {100.0: .3, 200.0: .45}; d = [(-300., -.05), (-200., .05), (0., .25)]
def both(make, i0, w, r):
    sc._curve = old[1]; f1 = make(); t = time.perf_counter(); a = old[0](f1, i0, w, r, 200.0); t1 = time.perf_counter() - t
    sc._curve = speed._curve; f2 = make(); t = time.perf_counter(); b = speed.simulate(f2, i0, w, r, 200.0); t2 = time.perf_counter() - t
    print("short circuit: deviation", f"{max(np.abs(x - y).max() for x, y in zip(a, b)):.1e}", "A, max", round(np.abs(a[1]).max(), 1), "A;", round(t1, 2), "->", round(t2, 2), "s")
both(lambda: sc.characteristic_flux(d, q, (-100., 120.), (.18, .33), 200.), (-100., 120.), 942., .03)
both(lambda: sc.linear_flux(.25, 1e-3, 2e-3), (-50., 100.), 942., .03)
seen = []; ts.section_contacts = lambda *a: seen.append(a) or old[2](*a); s2 = Session.from_dict(s.to_dict()); s2.update({"run_rotation": True, "run_thermal": True}, "analyses"); s2.update({"b_t": 4.3} if "b_t" in str(s.to_dict()) else {"tooth_width": 4.3}, "stator"); s2.plan_status(); a = seen[0]; ts.section_contacts = old[2]
speed.remember_contacts(); print("contacts equal:", all(ts.section_contacts(*x) == old[2](*x) for x in (a, a, (a[0], a[1] + .1, a[2]))), len(seen), "calls")
