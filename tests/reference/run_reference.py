"""Reference models: computing, core and GUI times plus the results, written as a baseline (JSON).

Taken from one version so that a changed program can be compared with it: the same inputs must give the same results
(``tests/test_reference_models.py``), and the times show whether the change made anything slower. The baseline holds
only plain data (inputs as a JSON dict, the results table as text rows, times in seconds) – it does not
depend on the project-file format or on the API of this version.

    uv run python tests/reference/run_reference.py                 # all models, all phases -> baseline/<date>.json
    uv run python tests/reference/run_reference.py --no-gui        # without the GUI times
    uv run python tests/reference/run_reference.py --models ipmsm_v --out my.json

Times
-----
* ``core``: model build without FEMM (default inputs, FemmModel, analysis plan), project save/load.
* ``compute``: every analysis on its own (each call solves only what is missing), wall time and FEMM time of the run
  (``StudyResult.elapsed``), with a fixed number of FEMM processes; then the derived results (efficiency maps,
  torque–speed, losses) on first access.
* ``gui`` (offscreen Qt): window start, a project with results opened, edits of a few inputs as a user makes them
  (``setValue`` on the field), the switch to the Results tab and to a different topology. Each edit is measured as
  wall time of the edit plus the event processing until the window is idle again (no timer pending work for
  ``SETTLE`` s); the CPU time of the process over the same span is stored too.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from torqueforge.gui import window_common

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

PROCESSES = 8  # FEMM processes of every run (fixed: the automatic count depends on the computer)
SETTLE = 0.6  # [s] without event work: the GUI is idle

# The reference models: machine type, changed inputs, the analyses in the order they are timed
MODELS = {
    "ipmsm_v": {
        "type_id": "ipmsm_v",
        "about": "Inner-rotor IPM, single V (default geometry): the most used path – maps, efficiency, mechanics",
        "set": {},
        "analyses": ["static", "rotation", "open_circuit", "flux_map", "efficiency_map", "mechanics"],
        "gui_edits": [("stator_form", "stator_outer_radius", 1.05), ("stator_form", "air_gap", 1.2),
                      ("winding_form", "turns_per_coil", 1.5)],
    },
    "eesm": {
        "type_id": "eesm",
        "about": "Electrically excited synchronous machine: field winding, field-current dimension of the maps",
        "set": {},
        "analyses": ["static", "rotation", "open_circuit", "flux_map"],
        "gui_edits": [("stator_form", "stator_outer_radius", 1.05), ("rotor_form", None, 1.05)],
    },
}


def _git() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], check=False, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _machine() -> dict:
    cpu = platform.processor()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              ("(Get-CimInstance Win32_Processor).Name; "
                              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)")],
                             check=False, capture_output=True, text=True, timeout=30).stdout.split("\n")
        cpu, ram = out[0].strip() or cpu, float(out[1])
    except Exception:  # noqa: BLE001
        ram = None
    return {"cpu": cpu, "cores_logical": os.cpu_count(), "ram_gb": ram, "os": platform.platform(),
            "python": platform.python_version()}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def _model(spec: dict):
    from torqueforge.api import Model

    m = Model(spec["type_id"])
    for k, v in spec["set"].items():
        m.set(k, v)
    m.set("femm_processes_mode", "manual")
    m.set("femm_processes", PROCESSES)
    m.set("femm_window", "headless")
    return m


# ---------------------------------------------------------------------------------------------- core
def core_times(spec: dict, workdir: str) -> dict:
    from torqueforge import core
    from torqueforge.api import Model

    out = {}
    t = time.perf_counter()
    inp = core.default_inputs(spec["type_id"])
    out["default_inputs_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m = _model(spec)
    out["api_model_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m.femm_model()
    out["femm_model_s"] = time.perf_counter() - t
    t = time.perf_counter()
    core.plan_of(m.inputs)
    out["analysis_plan_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m.check()
    out["check_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m.machine(full=True)
    out["machine_geometry_full_s"] = time.perf_counter() - t
    del inp, Model
    return out


# ---------------------------------------------------------------------------------------------- compute
def compute(spec: dict, workdir: str) -> tuple[dict, object]:
    m = _model(spec)
    runs = []
    for a in spec["analyses"]:
        texts = []
        t = time.perf_counter()
        res = m.run(*(spec["analyses"][: spec["analyses"].index(a) + 1]), processes=PROCESSES, workdir=workdir,
                    progress=texts.append)
        wall = time.perf_counter() - t
        st = res.study if res is not None else None
        runs.append({"analysis": a, "wall_s": wall, "femm_elapsed_s": getattr(st, "elapsed", None),
                     "instances": getattr(st, "instances", None), "progress_messages": len(texts)})
        print(f"  {spec['type_id']}: {a:<16} {wall:8.1f} s", flush=True)
    # the derived results on first access (efficiency maps, torque–speed, losses …)
    m._derived_cache = None
    m.derived.clear()
    t = time.perf_counter()
    res = m.results
    rows = res.summary()
    derived = time.perf_counter() - t
    path = os.path.join(workdir, f"{spec['type_id']}.tqf")
    t = time.perf_counter()
    m.save(path)
    save_s = time.perf_counter() - t
    from torqueforge.api import Model

    t = time.perf_counter()
    m2 = Model.load(path)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    m2.results.summary()
    load_results_s = time.perf_counter() - t
    out = {"runs": runs, "total_wall_s": sum(r["wall_s"] for r in runs), "derived_first_access_s": derived,
           "project_save_s": save_s, "project_load_s": load_s, "project_load_results_s": load_results_s,
           "project_size_mb": os.path.getsize(path) / 1e6}
    return out, (m, rows, path)


# ---------------------------------------------------------------------------------------------- GUI
def _settle(app, limit: float = 60.0) -> tuple[float, float]:
    """Process events until nothing happened for SETTLE s: (wall, cpu) up to the last event work."""
    from PySide6.QtCore import QEventLoop

    t0, c0 = time.perf_counter(), time.process_time()
    last_w, last_c = t0, c0
    while time.perf_counter() - t0 < limit:
        a = time.perf_counter()
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        busy = time.perf_counter() - a
        if busy > 0.002:  # work was done
            last_w, last_c = time.perf_counter(), time.process_time()
        elif time.perf_counter() - last_w > SETTLE:
            break
        time.sleep(0.005)
    return last_w - t0, last_c - c0


def gui_times(spec: dict, path: str) -> dict:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["reference"])
    import torqueforge.gui.app as app_mod

    ini = os.path.join(tempfile.mkdtemp(prefix="tf_ref_"), "tf.ini")  # never the user's settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    out = {}
    t = time.perf_counter()
    w = app_mod.MainWindow()
    w.resize(1600, 1000)
    w.show()
    out["window_start_s"] = time.perf_counter() - t + _settle(app)[0]
    t = time.perf_counter()
    w.open_project(path)
    out["open_project_with_results_s"] = time.perf_counter() - t + _settle(app)[0]
    edits = []
    for form_name, key, factor in spec["gui_edits"]:
        form = getattr(w, form_name)
        if key is None:  # the first float input of the form
            key = next(k for k, v in form.values().items() if isinstance(v, float) and v > 0)
        elif key not in form._widgets:  # an API name: its key in the form
            from torqueforge.api import Model

            key = Model(spec["type_id"]).describe(key)["key"]
        widget = form._widgets[key]
        v0 = widget.value()
        new = type(v0)(round(v0 * factor)) if isinstance(v0, int) else v0 * factor
        t, c = time.perf_counter(), time.process_time()
        widget.setValue(new)
        direct, direct_cpu = time.perf_counter() - t, time.process_time() - c  # (the slots run synchronously)
        wall, cpu = _settle(app)
        edits.append({"form": form_name, "key": key, "from": v0, "to": new,
                      "wall_s": direct + wall, "cpu_s": direct_cpu + cpu})
        widget.setValue(v0)  # back: the results of the opened project are current again
        _settle(app)
    out["edits"] = edits
    t = time.perf_counter()
    w.main_tabs.setCurrentWidget(w.results_panel)
    out["show_results_tab_s"] = time.perf_counter() - t + _settle(app)[0]
    tabs = w.results_panel.tabs
    switch = []
    for i in range(tabs.count()):
        t = time.perf_counter()
        tabs.setCurrentIndex(i)
        switch.append({"tab": tabs.tabText(i), "s": time.perf_counter() - t + _settle(app)[0]})
    out["results_subtabs"] = switch
    from torqueforge import core

    other = "spmsm" if spec["type_id"] != "spmsm" else "ipmsm_v"
    t = time.perf_counter()
    w._apply_inputs(core.default_inputs(other))
    out["switch_topology_s"] = {"to": other, "s": time.perf_counter() - t + _settle(app)[0]}
    w.confirm_unsaved = False
    w.close()
    _settle(app)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--out", help="output file (default baseline/<date>.json)")
    a = ap.parse_args(argv)
    out_path = Path(a.out) if a.out else HERE / "baseline" / f"{dt.date.today().isoformat()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_import = time.perf_counter()
    import torqueforge.api  # noqa: F401
    import_s = time.perf_counter() - t_import
    data = {"created": dt.datetime.now().isoformat(timespec="seconds"), "git": _git(), "machine": _machine(),
            "femm_processes": PROCESSES, "settle_s": SETTLE, "import_api_s": import_s, "models": {}}
    work = tempfile.mkdtemp(prefix="tf_reference_")
    for name in a.models:
        spec = MODELS[name]
        print(f"{name}: core", flush=True)
        entry = {"about": spec["about"], "type_id": spec["type_id"], "analyses": spec["analyses"],
                 "core": core_times(spec, work)}
        print(f"{name}: compute", flush=True)
        entry["compute"], (m, rows, path) = compute(spec, os.path.join(work, name))
        entry["inputs"] = _jsonable(m.inputs)
        entry["results"] = [list(r) for r in rows]
        if not a.no_gui:
            print(f"{name}: gui", flush=True)
            entry["gui"] = gui_times(spec, path)
        data["models"][name] = entry
        out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")  # (after each model)
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
