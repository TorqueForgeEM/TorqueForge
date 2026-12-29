"""What the page asks of Python, on top of ``torqueforge.web.service`` (unchanged). The same file runs in both workers:
the editor (inputs, drawing, results) and the solver. Results travel as a project file (.tqf) between them."""
import copy
import json
import os
import time

import js
from torqueforge import core
from torqueforge.engine import CancelToken, PartProgress, Progress, Session
from torqueforge.web import service as sv

SERVICE = sv.Service()
WS = SERVICE.create()
SYNCED: dict = {}  # the inputs as the page knows them
UNDO: list = []
REDO: list = []
EDITED: set = set()  # inputs the user set (the others follow from them)
before_edit = None  # inputs before the edit in progress
_result_schema = (None, {})
LAST = [None, None]  # the results shown last (engine Results) and their inputs: the pictures belong to them
REV = 0  # counts them


def _schema():
    return {(d["section"], d["name"]): d for d in sv.schema_of(WS._machine)}


def _differences():
    """The inputs that differ from those of the stored results (empty: none stored or none differ)."""
    global _result_schema
    m = WS._machine
    if m.stored[0] is None or not (m.outdated or m.stale):
        return []
    if _result_schema[0] is not m.stored[0]:
        old = Session.from_dict(m.result_inputs)
        _result_schema = (m.stored[0], {(d["section"], d["name"]): d for d in sv.schema_of(old)})
    out = []
    for k, d in SYNCED.items():
        o = _result_schema[1].get(k)
        if o is not None and o["value"] != d["value"] and k[0] != "analyses" and (d["active"] or o["active"]):
            out.append({"section": k[0], "name": k[1], "label": d["label"], "unit": d["unit"], "old": o["value"],
                        "new": d["value"], "choices": d["choices"], "own": k in EDITED})
    return out


def _status():
    m = WS._machine
    out = {"type": m.type_id, "check": m.check(), "advice": m.advice(), "stale": m.stale, "stored": m.stored[0] is not None,
           "outdated": m.outdated, "undo": len(UNDO), "redo": len(REDO), "differences": _differences()}
    try:
        plan, pending = m.plan_status()
        out |= {"solutions": sum(plan["counts"][p] for p in pending), "pending": [sv.part_title(p) for p in pending],
                "done": m.done_marks()}
    except Exception as e:  # inputs that cannot be solved: said by check()
        out |= {"solutions": 0, "pending": [], "done": {}, "plan_error": str(e)}
    return out


def state(view="pole"):
    global SYNCED
    SYNCED = _schema()
    s = WS._machine
    return {"steps": sv.steps_of(s), "inputs": list(SYNCED.values()), "geometry": WS.geometry(view),
            "types": [{"id": t, "path": p} for t, p in sv.machine_types("radial").items()], "status": _status()}


def edit(section, name, value, view="pole"):
    """One input, at once: the drawing only. ``sync`` follows when the user pauses."""
    global before_edit
    m = WS._machine
    old = m.to_dict()
    m.update({name: value}, section.split(".", 1)[1] if section.startswith("materials.") else section)
    EDITED.add((section, name))
    if before_edit is None:
        before_edit = old
    return {"geometry": WS.geometry(view)}


def sync():
    """The end of an edit: every input that changed (coupled ones included), checks, plan; one step to undo."""
    global SYNCED, before_edit
    if before_edit is not None:
        if before_edit != WS._machine.to_dict():
            UNDO.append(before_edit)
            del UNDO[:-100]
            REDO.clear()
        before_edit = None
    now = _schema()
    changed = [d for k, d in now.items() if SYNCED.get(k) != d]
    SYNCED = now
    return {"changed": changed, "status": _status()}


def _go(source, target, view):
    if source:
        target.append(WS._machine.to_dict())
        WS._machine.replace_inputs(source.pop())
    return state(view)


def undo(view="pole"):
    sync()
    return _go(UNDO, REDO, view)


def redo(view="pole"):
    return _go(REDO, UNDO, view)


def set_type(type_id, view="pole"):
    UNDO.append(WS._machine.to_dict())
    REDO.clear()
    WS.set_type(type_id)
    return state(view)


def restore(view="pole"):
    UNDO.append(WS._machine.to_dict())
    REDO.clear()
    WS._machine.reset_inputs()
    return state(view)


def geometry(view):
    return WS.geometry(view)


def inputs():
    """As text: JavaScript would turn 26.0 into 26, which counts as another input in the fingerprint of the results."""
    return json.dumps(WS._machine.to_dict())


def results():
    global REV
    m, out = WS._machine, WS.results()
    r = m.results
    if r is not None and r is not LAST[0]:
        LAST[:], REV = [r, m.to_dict()], REV + 1
    elif m.stored[0] is None:
        LAST[:] = [None, None]
    return out | {"rev": REV if LAST[0] is not None else 0}


def _panel():
    import ui_fields
    return ui_fields, ui_fields.show(*LAST)


def _bin(data):
    with open("/tmp/out.bin", "wb") as fh:
        fh.write(data)


def field(**choice):
    """A field picture of the results shown (the arrays are in /tmp/out.bin)."""
    if LAST[0] is None:
        return {"views": [], "message": "No results yet"}
    f, p = _panel()
    out, data = f.field(p, **choice)
    _bin(data)
    return out | {"rev": REV}


def _graphs():
    import ui_fields as f
    return f._winding(WS._machine) + (f.graphs(_panel()[1]) if LAST[0] is not None else [])


def graphs():
    return {"names": [n for n, _ in _graphs()]}


def graph(name, width=900, height=560, scale=1, light=False, kind="png"):
    import ui_fields as f
    draw = dict(_graphs()).get(name)
    if draw is None:
        raise ValueError("This plot is not in the results shown.")
    _bin(f.picture(draw, width, height, scale, light, kind))
    return {"name": name}


def export(kind):
    """The tables of the results: an Excel workbook or a zip of CSV files."""
    import shutil
    import tempfile
    r = WS._machine.results
    if r is None:
        raise ValueError("There are no results for the current inputs.")
    d = tempfile.mkdtemp()
    if kind == "xlsx":
        path = r.export_xlsx(d + "/results.xlsx")
    else:
        r.export_csv(d + "/csv")
        path = shutil.make_archive(d + "/results", "zip", d + "/csv")
    shutil.move(path, "/tmp/out.bin")
    shutil.rmtree(d, ignore_errors=True)
    return {"name": f"{WS._machine.type_id}_results.{'xlsx' if kind == 'xlsx' else 'zip'}"}


def new(view="pole"):
    """The machine as at the first start, without results (one step to undo for the inputs)."""
    UNDO.append(WS._machine.to_dict())
    REDO.clear()
    EDITED.clear()
    WS._machine.clear_results()
    WS._machine.replace_inputs(Session("ipmsm_v").to_dict())
    return state(view) | {"results": results()}


def resume(inputs=None, project=False, view="pole"):
    """The work of the last visit: its project with the results (/tmp/in.tqf), then the inputs edited after it."""
    if project:
        try:
            WS.load_project("/tmp/in.tqf")
            results()
        except Exception as e:  # (kept by another version of the program: the inputs still count)
            print("The stored results cannot be used:", e)
    if inputs:
        WS._machine.replace_inputs(json.loads(inputs))
    return state(view) | {"results": results()}


def save():
    path, name = WS.save_project("/tmp")
    os.replace(path, "/tmp/out.tqf")
    return {"name": name}


def take_results():
    """The results of the solver (/tmp/in.tqf), for the inputs they were solved with; the inputs here stay."""
    m, solved = WS._machine, Session.load("/tmp/in.tqf")
    mine = m.to_dict()
    m.replace_inputs(solved.to_dict())
    study, done, _sig = solved.stored
    m.set_stored(study, done, solved.result_inputs)
    shown = results()  # (of the inputs solved: shown greyed if they changed meanwhile)
    m.replace_inputs(mine)
    return sync() | {"results": shown}


def open_project(view="pole"):
    global before_edit
    before_edit = None
    UNDO.append(WS._machine.to_dict())
    WS.load_project("/tmp/in.tqf")
    return state(view) | {"results": results()}


class _Flag(CancelToken):
    @property
    def cancelled(self):
        return bool(js.runCancelled())


def run(inputs, processes):
    """(solver) Solve what is ticked and missing; the project with the results is in /tmp/out.tqf."""
    m = WS._machine
    m.replace_inputs(json.loads(inputs))
    t = time.perf_counter()

    def event(e):
        if isinstance(e, PartProgress):
            js.runProgress(sv.part_title(e.part), e.done, e.total)
        elif isinstance(e, Progress):
            js.runProgress(e.text, -1, -1)

    m.run(processes=processes, femm_window=False, on_event=event, cancel=_Flag())
    s = time.perf_counter() - t
    return save() | {"seconds": s}


def call(name, args):
    try:
        return json.dumps({"ok": sv.clean(globals()[name](**json.loads(args)))})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"error": sv._message(e)})
