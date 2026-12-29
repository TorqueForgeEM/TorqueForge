"""All machine types, steps and views one after the other, inside the page (run by tests/stress.mjs)."""
import json, sys, tempfile, traceback, os
from PySide6 import QtWidgets as Q
app = Q.QApplication.instance()
bad = []


def pump(n=4):
    for _ in range(n):
        app.processEvents()


def dialogs(where):
    """Close what is open; the text of each."""
    for x in [x for x in Q.QApplication.topLevelWidgets() if isinstance(x, Q.QDialog)]:
        t = " ".join(l.text() for l in x.findChildren(Q.QLabel) if l.text())[:300]
        print("DIALOG", where, "|", x.windowTitle(), "|", t.replace("\n", " "))
        x.reject()


def views(w, where):
    for i in range(w.tabs.count()):
        if w.tabs.isTabVisible(i):
            w.tabs.setCurrentIndex(i); pump(2)
    w.tabs.setCurrentIndex(0)
    for i in range(w.main_tabs.count()):
        if w.main_tabs.isTabVisible(i):
            w.main_tabs.setCurrentIndex(i); pump()
            page = w.main_tabs.widget(i)
            for t in page.findChildren(Q.QTabWidget):
                k = t.currentIndex()
                for j in range(t.count()):
                    if t.isTabVisible(j) and t.isTabEnabled(j) and t.isVisible():
                        t.setCurrentIndex(j); pump(3)
                t.setCurrentIndex(k)
    dialogs(where)


def diff(a, b, p=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in {*a, *b} for x in diff(a.get(k), b.get(k), f"{p}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in diff(u, v, f"{p}[{i}]")]
    if isinstance(a, float) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(abs(a), 1):
        return []
    return [] if a == b else [f"{p}: {str(a)[:80]} -> {str(b)[:80]}"]


def one(w, t):
    """A type: drawn, everything looked at, saved, a different one, opened again: the same inputs."""
    from torqueforge.gui.window_project import save_project_file
    w.type_combo.set_type(t); pump(6)
    if w.type_id != t:
        print("TOUR type not set", t, w.type_id)
    p = w._geometry_problem()
    if p:
        print("TOUR geometry", t, p)
    views(w, t)
    a = w._collect_inputs(); f = "/tmp/tour.tqf"
    save_project_file(f, a, None, w._machine_results())
    w.type_combo.set_type("spmsm" if t != "spmsm" else "ipmsm_v"); pump(6)
    w._saved_inputs = None
    ask, w._ask_save_changes = w._ask_save_changes, lambda *_: True
    try: w.open_project(f)
    finally: del w._ask_save_changes
    pump(6); dialogs(t + " open")
    for d in diff(json.loads(json.dumps(a)), json.loads(json.dumps(w._collect_inputs())))[:6]:
        print("TOUR round trip", t, d)


def types():
    from torqueforge.geometry.catalog import MACHINE_TYPES
    return list(MACHINE_TYPES)


LIGHT = dict(run_static=True, run_rotation=True, steps_per_60=6, run_open_circuit=True, oc_steps_per_60=6, run_fluxmap=True,
             map_resolution="custom", map_ni=3, map_ng=5, map_nd=4, map_nq=3, map_nf=3, run_torque_speed=True, run_effmap=True, em_resolution="custom",
             em_ni=3, em_ng=4, em_nf=2, em_positions=12, run_cycle_losses=True, run_demag=True, demag_positions=2, run_mech=True,
             mech_mesh="coarse", run_thermal=True, em_mtpa=True, em_weighted=True)


def start(w, t):
    """A run with every analysis, coarse."""
    if w.type_id != t:
        ask, Q.QMessageBox.question = Q.QMessageBox.question, staticmethod(lambda *_a, **_k: Q.QMessageBox.StandardButton.Yes)  # (discard the results)
        try: w.type_combo.set_type(t); pump(6)
        finally: Q.QMessageBox.question = ask
    w.analysis_form.set_values(LIGHT)
    for k in LIGHT: w.on_analysis_changed(k)
    pump(6)
    w.run_femm(); pump(2)
    dialogs(t + " start")
    print("RUN", t, "started" if w._femm_worker is not None else "NOT STARTED " + w.results_panel.status.text())


def mem(what):
    """The most memory Python has had so far [MiB]."""
    try:
        import pyodide_js
        print("MEM at", what, round(pyodide_js._module.HEAP8.length / 2**20))
    except ImportError:
        pass


def after(w, t):
    """All results looked at, saved with the results and opened again."""
    from torqueforge.gui.window_project import load_project_file
    rp = w.results_panel
    print("RUN", t, "ended:", rp.status.text()[:300])
    mem("the end of the run")
    w.main_tabs.setCurrentWidget(rp); pump(6)
    for t_ in rp.findChildren(Q.QTabWidget):
        for j in range(t_.count()):
            if t_.isTabVisible(j) and t_.isTabEnabled(j):
                t_.setCurrentIndex(j); pump(4)
                for c in t_.widget(j).findChildren(Q.QComboBox):
                    if c.isVisible() and c.isEnabled() and 1 < c.count() < 40:
                        k = c.currentIndex()
                        for q in range(c.count()):
                            c.setCurrentIndex(q); pump(2)
                        if c.count() > k: c.setCurrentIndex(k); pump(2)
    dialogs(t + " results")
    c = rp._shown_graph_cat()
    if c and (rp._graph_page.parent() is not rp._graph_holders[c] or not rp._graph_page.isVisible() or not rp._graphs):
        print("TOUR graph page", t, c, rp._graph_page.parent() is rp._graph_holders[c], rp._graph_page.isVisible(), len(rp._graphs), rp.thermal is not None)
    f = f"/tmp/run_{t}.tqf"; w._project_path, w._project_type = f, w.type_id
    n0 = sorted(w._done); mem("results looked at")
    w.save_project(); pump(3); dialogs(t + " save"); mem("saved")
    w.open_project(f); pump(8); dialogs(t + " open")
    mem("opened again")
    if sorted(w._done) != n0: print("TOUR results lost", t, n0, sorted(w._done))
    if rp.stale_text(): print("TOUR stale after open", t, rp.stale_text())
    print("SIZE", t, os.path.getsize(f)); os.remove(f)


AXIAL = [f"axial:{t}:{o}" for t in ("sssr", "double_rotor", "double_stator", "multistack") for o in (0, 1)]
TRANS = [f"transverse:{c}:{s}" for c in ("ui", "u", "cp", "z", "e", "td") for s in ("inner", "outer")]


def flux3d():
    return AXIAL + TRANS


def one3d(w, key):
    """An axial- or transverse-flux machine: drawn, looked at, saved, a radial one, opened again."""
    from torqueforge.gui.window_project import save_project_file
    cls, a_, b_ = key.split(":"); x = w.extension
    if x.machine_class != cls: x.class_switch.buttons[cls].click(); pump(6)
    ws = x.ws
    if cls == "axial":
        ws.topology_page.select(a_)
        ws.topology_page.set_values({**ws.topology_page.values(), **({"stator_yoke": "yoked", "rotor_core": "iron", "stack_ends": "stators"} if b_ == "1" else {"stator_yoke": "yokeless", "rotor_core": "coreless", "stack_ends": "rotors"})})
        ws._on_changed("topology")
    else: ws.topology_page.select((a_, b_))
    ws.refresh(); pump(6)
    if ws.errors: print("TOUR geometry", key, ws.errors)
    views(w, key)
    a = w._collect_inputs(); f = "/tmp/tour.tqf"
    save_project_file(f, a, None, w._machine_results())
    x.class_switch.buttons["radial"].click(); pump(6)
    w._ask_save_changes = lambda *_: True
    try: w.open_project(f)
    finally: del w._ask_save_changes
    pump(8); dialogs(key + " open")
    if x.machine_class != cls: print("TOUR class lost", key, x.machine_class)
    for d in diff(json.loads(json.dumps(a)), json.loads(json.dumps(w._collect_inputs())))[:6]: print("TOUR round trip", key, d)
    w.analysis_form.set_values(dict(run_static=False, run_rotation=True, rotation_span="sixth", steps_per_60=6)); w.on_analysis_changed("run_rotation")
    w.run_femm(); pump(3); dialogs(key + " run")
    print("RUN", key, "started" if ws.running else "not started: " + str(ws.results_view.__dict__.get("status") and ws.results_view.status.text()))


def after3d(w, key):
    ws = w.extension.ws; s = ws.results_view.__dict__.get("status")
    print("RUN", key, "ended:", s.text()[:300] if s else "")
    views(w, key + " results")
