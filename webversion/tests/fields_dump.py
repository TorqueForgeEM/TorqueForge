"""Every field view of out/ref.tqf, from the real Qt panel (qt) or without Qt (web) -> out/fields_<mode>.npz"""
import sys, time, json, os
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["MPLBACKEND"] = "agg"
sys.path[:0] = [os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")), "web"]
import numpy as np
from torqueforge.engine import Session
mode = sys.argv[1]; s = Session.load("out/ref.tqf"); r = s.results; out = {}
QS = [None, "B", "H", "A", "J", "B_mean", "B_max", "demag_field"]
if mode == "qt":
    from PySide6.QtWidgets import QApplication
    app = QApplication([]); from torqueforge.gui import results_panel as rp
    p = rp.ResultsPanel(); p.set_rotor_periodic(True)
    d = s.derived.evaluate(s._inp, r.study); p.show_study(r.study, r.type_id, d)
    keep = {}; p._show_fd = lambda fd: keep.update(fd=fd); p._show_none = lambda m="": keep.update(fd=None)
    for v in p._views_all:
        p.view_combo.setCurrentText(v); c = p.quantity_combo
        for full in (0, 1):
            p._full = lambda f=full: bool(f); p._draw_field_view()
            for q in QS:
                i = c.findData(q) if q else c.currentIndex()
                if q and i < 0: continue
                c.setCurrentIndex(i)
                if v == rp.VIEW_ROTATION: p.slider.setValue(5)
                p._draw_field_view(); fd = keep["fd"]
                if fd is not None: out[f"{v}|{c.currentData() if q else ''}|{full}"] = np.r_[np.asarray(fd.values, float), np.asarray(fd.nodes, float).ravel()]
    print(json.dumps([n for n, _ in p._graphs_all]))
else:
    t = time.perf_counter(); import ui_fields as uf; p = uf.show(r, s.to_dict()); print("panel", round(time.perf_counter() - t, 2), "s")
    print(uf.views(p)); w = 0
    for v in uf.views(p):
        for full in (0, 1):
            first, _ = uf.field(p, v, None, full=full); qs = {k for k, _ in first["quantities"]}
            for q in QS:
                if q and q not in qs: continue
                t = time.perf_counter(); m, b = uf.field(p, v, q, position=5 if "Rotation" in v else 0, full=full); w = max(w, time.perf_counter() - t)
                if q is None and "Rotation" not in v or q: 
                    g = lambda k: np.frombuffer(b, m["arrays"][k][2], m["arrays"][k][1], m["arrays"][k][0]).astype(float)
                    out[f"{v}|{q or ''}|{full}"] = np.r_[g("values"), g("nodes")]
        print(" ", v, "|", m["title"][:70], "|", len(b) // 1024, "KB", m["positions"], m["points"][:2], m["marks"][:1], m["names"][:4])
    print("slowest picture", round(w, 3), "s"); bad = []; names = []
    for n, d in uf.graphs(p) + uf._winding(s):
        try: t = time.perf_counter(); png = uf.picture(d, 760, 460, 1, False); names.append(f"{n} {time.perf_counter()-t:.2f}"); open(f"out/plots/{len(names):02d}.png", "wb").write(png)
        except Exception as e: bad.append(f"{n}: {type(e).__name__} {e}")
    print(len(names), "graphs:", names); print("errors:", bad)
np.savez(f"out/fields_{mode}.npz", **out)
