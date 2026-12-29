"""Model scripts: a session written as a Python (``.py``) or MATLAB (``.m``) script of the scripting API, loading such
a script back into a model, and running scripts from the command line (``torqueforge script.py``).

A MATLAB script drives the same Python API through MATLAB's Python interface (``py.``): MATLAB only needs a Python
with TorqueForge installed (``pyenv``).
"""

from __future__ import annotations

import copy
import datetime as _dt
import math
import os
import runpy
import sys

from . import __version__, core
from .geometry.catalog import MACHINE_TYPES, Param
from .naming import public_name

PYTHON_SUFFIX, MATLAB_SUFFIX = ".py", ".m"
SCRIPT_SUFFIXES = (PYTHON_SUFFIX, MATLAB_SUFFIX)
IMPORT_NAME = "__torqueforge_import__"  # __name__ of a script loaded as a model (its main part is skipped)

# section -> (title, setter of the Python API)
_SECTIONS = {
    "stator": ("Geometry – stator", "set_stator"),
    "rotor": ("Geometry – rotor", "set_rotor"),
    "winding": ("Windings", "set_winding"),
    "resistance": ("Windings – phase resistance", "set_resistance"),
    "excitation": ("Operating point – stator currents", "set_excitation"),
    "field": ("Operating point – field winding (EESM)", "set_field"),
    "temperature": ("Operating point – temperatures", "set_temperature"),
    "operating": ("Operating point – speed and DC link", "set_operating"),
    "load_profile": ("Operating point – load profile (drive cycle / duty type)", "set_load_profile"),
    "cooling": ("Cooling (thermal model)", "set_cooling"),
    "analyses": ("Analyses", "set_analyses"),
    "calibration": ("Calibration", "set_calibration"),
    "losses": ("Loss models", "set_losses"),
    "femm": ("FEMM settings", "set_femm"),
}


def _entries(inputs: dict):
    """``(section, title, [(param, value, active)])`` in the order a script sets them; derived values (the
    following side of each air-gap chain and of current / current density) and the temperatures shown in other
    sections are left out."""
    from .api import Model

    m = Model.from_inputs(inputs)
    tid = inputs["type_id"]
    derived = core.derived_keys(m._inp)
    kept = _underived_currents(m._inp)
    for name, params in core.section_params(tid).items():
        vals = core.section_values(m._inp, name)
        rows = [(p, vals[p.key], m._active(name, p)) for p in params
                if p.key in vals and (p.key not in derived or p.key in kept)
                and not (name in ("excitation", "field") and p.key in core._TEMPS)]
        # a derived current the inputs cannot restore (no valid geometry): set first, the driving value after it
        rows.sort(key=lambda r: r[0].key not in kept)
        if not rows:
            continue
        title = _SECTIONS[name][0] if name in _SECTIONS else \
            "Materials – " + next(g.title for g in _material_groups() if f"materials.{g.id}" == name)
        yield name, title, rows


def _underived_currents(inp: dict) -> set[str]:
    """The derived side of current / current density that recomputing the inputs does not restore (e.g. without a
    valid geometry, no conductor area): a script writes it too, else it would load with its default."""
    test = copy.deepcopy(inp)
    keys = []
    for sec, drive, current, density in core.CURRENT_CHAINS:
        key = current if test[sec].get(drive) == "density" else density
        keys.append((sec, key))
        test[sec][key] = math.nan
    try:
        core.update_derived(test)
    except Exception:  # noqa: BLE001,S110 – nothing restored
        pass
    out = set()
    default = core.default_inputs(inp["type_id"])
    for sec, key in keys:
        old, new = inp[sec].get(key), test[sec].get(key)
        if old == default[sec].get(key):  # (loads with this value anyway)
            continue
        try:
            same = math.isclose(float(new), float(old), rel_tol=1e-12, abs_tol=1e-12)
        except (TypeError, ValueError):
            same = False
        if not same:
            out.add(key)
    return out


def _check_machine_class(inputs: dict) -> None:
    """Model scripts drive the radial-flux API: an axial- or transverse-flux session cannot be written as one."""
    cls = (inputs.get("afm") or {}).get("machine_class", "radial")
    if cls in ("axial", "transverse"):
        raise ValueError(f"Model scripts cover the radial-flux machines only – this session is a {cls}-flux machine, "
                         "which the script would not contain. Save it as a project (.tqf) instead.")


MAX_EMBEDDED_SAMPLES = 100_000  # a longer imported profile is named by its file only (a script of megabytes)
# per kind: API call, the columns of the data (keyword = key of ``load_data``), the text keywords
_IMPORT_CALLS = {"cycle": ("import_drive_cycle", ("time", "speed_kmh"), ("name", "source")),
                 "profile": ("import_load_profile", ("time", "speed_rpm", "torque"), ("name",))}


def _imports(inputs: dict) -> list[tuple[str, str, str, dict]]:
    """The imported drive cycle / load profile as ``(kind, API call, path, keywords)``: the keywords carry the data
    itself (a script handed on runs without the CSV file), empty for more than ``MAX_EMBEDDED_SAMPLES``."""
    data = inputs.get("load_data") or {}
    out = []
    for kind, (call, columns, texts) in _IMPORT_CALLS.items():
        d = data.get(kind) or {}
        if not d.get("path") and not d.get("time"):
            continue
        kw: dict = {}
        if len(d.get("time") or ()) <= MAX_EMBEDDED_SAMPLES and all(d.get(c) is not None for c in columns):
            kw = {k: str(d[k]) for k in texts if d.get(k) is not None} | {c: [float(x) for x in d[c]] for c in columns}
        out.append((kind, call, d.get("path") or "", kw))
    return out


def _number_rows(values: list[float], sep: str, width: int = 96) -> list[str]:
    """The numbers (exact: the shortest text that reads back the same float) in rows of about ``width`` characters;
    within a row separated by ``sep``."""
    rows, row = [], ""
    for v in values:
        s = repr(float(v))
        if row and len(row) + len(sep) + len(s) > width:
            rows.append(row)
            row = ""
        row += (sep if row else "") + s
    return [*rows, row] if row else rows


def _python_import(kind: str, call: str, path: str, kw: dict, base: str | None) -> list[str]:
    where = f" from {_script_path(path, base)}" if path else ""
    if not kw:
        return [(f"model.{call}({_script_path(path, base)!r})  # the imported {kind}{where} (too long to write here: "
                "the file is read)")]
    out = [f"model.{call}(  # the imported {kind}{where}: its data are written here, the script needs no file"]
    if path:
        out.append(f"    {_script_path(path, base)!r},")
    for k, v in kw.items():
        if isinstance(v, list):
            rows = _number_rows(v, ", ")
            out += [f"    {k}=[{rows[0]}],"] if len(rows) == 1 else [f"    {k}=[", *(f"        {r}," for r in rows),
                                                                    "    ],"]
        else:
            out.append(f"    {k}={v!r},")
    return [*out, ")"]


def _matlab_import(kind: str, call: str, path: str, kw: dict) -> list[str]:
    where = f" from {path}" if path else ""
    if not kw:
        return [(f"model.{call}({_matlab_value(path)});  % the imported {kind}{where} (too long to write here: the "
                "file is read)")]
    out = [f"% the imported {kind}{where}: its data are written here, the script needs no file",
           f"model.{call}({_matlab_value(path) if path else 'py.None'}, pyargs( ..."]
    items = list(kw.items())
    for i, (k, v) in enumerate(items):
        end = ", ..." if i < len(items) - 1 else "));"
        if isinstance(v, list):
            rows = _number_rows(v, " ")
            out.append(f"    {_matlab_value(k)}, py.list(num2cell([ ...")
            out += [f"        {r} ..." for r in rows]
            out.append(f"    ])){end}")
        else:
            out.append(f"    {_matlab_value(k)}, {_matlab_value(v)}{end}")
    return out


def _waveform_tables(inputs: dict) -> tuple[str, dict]:
    """The waveform kind and the tables of the current waveform (``inputs["waveform_data"]``) to write: ``(kind,
    {"table": rows, "harmonics": rows})`` – empty without tables."""
    data = {k: [[float(x) for x in r] for r in v] for k, v in (inputs.get("waveform_data") or {}).items()
            if k in ("table", "harmonics") and v}
    return str((inputs.get("excitation") or {}).get("current_waveform", "sine")), data


def _friction_curve(inputs: dict) -> list[list[float]]:
    """The loss curve of the mechanical losses to write (rows speed [rpm], loss [W]; empty: none)."""
    return [[float(x) for x in r[:2]] for r in ((inputs.get("losses") or {}).get("fw_table") or [])]


def _matlab_rows(rows: list[list[float]]) -> str:
    return "py.list({" + ", ".join("py.list({" + ", ".join(repr(float(x)) for x in r) + "})" for r in rows) + "})"


def _material_groups():
    from .femm.settings import MATERIAL_GROUPS

    return MATERIAL_GROUPS


def _comment(p: Param, active: bool) -> str:
    text = p.label.strip()
    if p.kind == "choice":
        text += " – " + " | ".join(str(v) for v, _ in p.choices) if len(p.choices) <= 6 else ""
    return text + ("" if active else "  (inactive)")


def _header_lines(inputs: dict) -> list[str]:
    from .api import types

    tid = inputs["type_id"]
    return [f"TorqueForge model script – {MACHINE_TYPES[tid].name}",
            f"Machine type: {tid} ({types()[tid]})",
            f"Generated by TorqueForge {__version__} on {_dt.datetime.now():%Y-%m-%d %H:%M}"]


def _import_calls(inputs: dict) -> list[tuple[str, str, dict, dict, list | None, float | None]]:
    """The DXF imports of the inputs as calls ``(path, part, points per part, settings, layers, tolerance)``: rotor
    and stator of one drawing in one call."""
    dxf = {k: v for k, v in (inputs.get("dxf") or {}).items() if v}
    calls = []
    for part, data in dxf.items():
        pts: dict = {}
        for p in data.get("points", []):
            q = (p["x"], p["y"]) if p.get("direction") is None else (p["x"], p["y"], p["direction"])
            pts.setdefault(p["role"], []).append(q)
        same = next((c for c in calls if c[0] == data.get("source")), None)
        if same is not None:
            same[1] = "both"
            same[2][part] = pts
            same[3].update(data.get("settings") or {})
        else:
            calls.append([data.get("source", ""), part, {part: pts}, dict(data.get("settings") or {}),
                          data.get("layers"), data.get("tolerance")])
    return calls


# ---------------------------------------------------------------------------------------------- Python
def _script_path(path: str, base: str | None) -> str:
    """A path of an imported file as a script writes it: relative to the script's folder ``base`` if the file lies
    in it (script and data move together; the script finds them next to itself), else absolute; with "/" (also on
    Windows, readable and valid)."""
    if base and path and os.path.isabs(path):
        try:
            rel = os.path.relpath(path, base)
        except ValueError:  # (another drive)
            rel = None
        if rel is not None and not rel.startswith(os.pardir):
            path = rel
    return path.replace(os.sep, "/") if os.sep == "\\" else path


def python_script(inputs: dict, base: str | None = None) -> str:
    """The session as a Python script of the scripting API (``base``: folder the script is written to – imported
    files in it are named relative to it)."""
    _check_machine_class(inputs)
    tid = inputs["type_id"]
    head = _header_lines(inputs)
    out = ['"""' + head[0] + ".", "", *head[1:], "",
           "Rebuilds the complete model. Run it with  python <this file>  (or  TorqueForge3D.exe <this file>),",
           "or open it in TorqueForge (Open… → Python script) to load the model into the GUI.",
           '"""', "", "from torqueforge.api import Model", "",
           f"model = Model({tid!r})", ""]
    for name, title, rows in _entries(inputs):
        out.append(f"# --- {title}")
        if name == "load_profile":  # the imported data first: an import selects its source, the setter then the saved one
            for kind, call, path, kw in _imports(inputs):
                out += _python_import(kind, call, path, kw, base)
        kind, tables = _waveform_tables(inputs)
        if name == "excitation" and tables:  # the tables of the current waveform (the kind follows in the setter)
            out.append("model.set_current_waveform(")
            out.append(f"    {kind!r},")
            for key, table in tables.items():
                out.append(f"    {key}=[")
                out += [f"        ({', '.join(repr(x) for x in r)})," for r in table]
                out.append("    ],")
            out.append(")")
        curve = _friction_curve(inputs)
        if name == "losses" and curve:  # the loss curve of the mechanical losses (the model follows in the setter)
            out.append("model.set_friction_curve([")
            out += [f"    ({', '.join(repr(x) for x in r)})," for r in curve]
            out.append("])")
        if name.startswith("materials."):
            out.append(f"model.set_material({name.split('.', 1)[1]!r},")
        else:
            out.append(f"model.{_SECTIONS[name][1]}(")
        for p, v, active in rows:
            out.append(f"    {public_name(p.key)}={v!r},  # {_comment(p, active)}")
        out.append(")")
        if name == "stator":
            span = inputs.get("coil_span")
            out += ["", "# --- Winding layout (coil span in slot pitches; see model.coil_span_options())",
                    f"model.set_coil_span({span!r})"]
            for path, part, pts, settings, layers, tolerance in _import_calls(inputs):
                args = [repr(_script_path(path, base)), repr(part)] + [f"{k}={v!r}" for k, v in pts.items()]
                args += [f"layers={layers!r}"] if layers else []
                args += [f"tolerance={tolerance!r}"] if tolerance else []
                args += [f"{k}={v!r}" for k, v in settings.items()]
                note = f"# --- {part.capitalize()} from a DXF drawing: every region by a point (see Model.import_dxf)"
                out += ["", note, "model.import_dxf(" + ", ".join(args) + ")"]
        out.append("")
    display = inputs.get("display") or {}
    if display:
        out += ["# --- Display options of the GUI (no effect on the results)", f"model.set_display(**{display!r})", ""]
    out += [
        'if __name__ == "__main__":',
        "    results = model.run(progress=print)  # the ticked analyses; FEMM runs hidden",
        "    print(results.summary_text())",
        "    # results.get('rotation.torque'), results.keys(), results.export_csv('results'), results.save_mat('r.mat')",
        f"    # model.save({tid + '.tqf'!r})  # project with all results, opens in the GUI",
        "    # model.show()  # visible mode: the model and its results in the TorqueForge window",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- MATLAB
def _matlab_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"


def _python_for_matlab() -> str | None:
    """The Python interpreter MATLAB should load (None in the frozen TorqueForge3D.exe)."""
    return None if getattr(sys, "frozen", False) else sys.executable


def matlab_script(inputs: dict) -> str:
    """The session as a MATLAB script that drives the Python API through MATLAB's Python interface."""
    _check_machine_class(inputs)
    tid = inputs["type_id"]
    py = _python_for_matlab()
    dup = _duplicate_keys(tid)
    out = [f"% {line}" for line in _header_lines(inputs)] + [
        "%",
        "% Rebuilds the complete model with the TorqueForge Python API through MATLAB's Python interface (py.).",
        "% MATLAB needs a Python with TorqueForge installed (pyenv, once per MATLAB session).",
        "",
        "pe = pyenv;",
        'if pe.Status == "NotLoaded"',
        (f"    pyenv('Version', {_matlab_value(py)}, 'ExecutionMode', 'OutOfProcess');" if py else
         "    % pyenv('Version', 'C:\\path\\to\\python.exe', 'ExecutionMode', 'OutOfProcess');  % Python with TorqueForge"),
        "end",
        "tf = py.importlib.import_module('torqueforge.api');",
        "",
        f"model = tf.Model({_matlab_value(tid)});",
        "",
    ]
    for name, title, rows in _entries(inputs):
        out.append(f"% --- {title}")
        if name == "load_profile":  # the imported data first: an import selects its source, the inputs then the saved one
            for kind, call, path, kw in _imports(inputs):
                out += _matlab_import(kind, call, path, kw)
        wave_kind, tables = _waveform_tables(inputs)
        if name == "excitation" and tables:  # the tables of the current waveform (the kind follows below)
            args = ", ".join(f"{_matlab_value(k)}, {_matlab_rows(v)}" for k, v in tables.items())
            out.append(f"model.set_current_waveform({_matlab_value(wave_kind)}, pyargs({args}));")
        curve = _friction_curve(inputs)
        if name == "losses" and curve:  # the loss curve of the mechanical losses
            out.append(f"model.set_friction_curve({_matlab_rows(curve)});")
        for p, v, active in rows:
            section = f", {_matlab_value(name)}" if p.key in dup else ""
            out.append(f"model.set_value({_matlab_value(public_name(p.key))}, {_matlab_value(v)}{section});"
                       f"  % {_comment(p, active)}")
        if name == "stator":
            span = inputs.get("coil_span")
            out += ["", "% --- Winding layout (coil span in slot pitches)",
                    f"model.set_coil_span({span if span is not None else 'py.None'});"]
            for path, part, _pts, _settings, _layers, _tol in _import_calls(inputs):
                out += [f"% The {part} comes from the DXF drawing {path}: import it in a Python script",
                        "% (Model.import_dxf) or open the project file (.tqf), which keeps it."]
        out.append("")
    out += [
        "% --- Run the ticked analyses (FEMM runs hidden) and read the results",
        "results = model.run();",
        "disp(char(results.summary_text()));",
        "% Every result by its path, as MATLAB numbers (see results.keys('rotation')):",
        "% T = double(results.get('rotation.torque'));",
        "% results.save_mat('results.mat');  % all results as a .mat file (load('results.mat'))",
        f"% model.save('{tid}.tqf');  % project with all results, opens in the GUI",
        "",
    ]
    return "\n".join(out)


def _duplicate_keys(type_id: str) -> set[str]:
    seen, dup = set(), set()
    for name, ps in core.section_params(type_id).items():
        for p in ps:
            if name in ("excitation", "field") and p.key in core._TEMPS:
                continue
            (dup if p.key in seen else seen).add(p.key)
    return dup


def write_script(path: str, inputs: dict, language: str | None = None) -> str:
    """Write the session as a script; the language follows the suffix (``.m``: MATLAB, else Python)."""
    lang = (language or ("matlab" if path.lower().endswith(MATLAB_SUFFIX) else "python")).lower()
    base = os.path.dirname(os.path.abspath(path))  # (imported files in its folder: relative paths)
    text = matlab_script(inputs) if lang in ("matlab", "m") else python_script(inputs, base)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


# ---------------------------------------------------------------------------------------------- loading / running
def load_script_model(path: str):
    """Run a model script in import mode (its ``if __name__ == "__main__":`` part is skipped) and return the model
    it builds: the variable ``model``, else the last ``Model`` it created."""
    from .api import Model

    if path.lower().endswith(MATLAB_SUFFIX):
        raise ValueError("MATLAB scripts run in MATLAB; open the Python script (.py) or the project (.tqf).")
    namespace = _run(path, IMPORT_NAME)
    model = namespace.get("model")
    if not isinstance(model, Model):
        models = [v for v in namespace.values() if isinstance(v, Model)]
        if not models:
            raise ValueError(f"The script {os.path.basename(path)} builds no TorqueForge model "
                             "(expected a variable 'model = Model(...)').")
        model = models[-1]
    return model


def _run(path: str, run_name: str, argv: list[str] | None = None) -> dict:
    from . import edition

    if edition.is_demo():  # every way a script runs (command line, Open in the GUI) passes here
        raise PermissionError("Scripting is not available in the TorqueForge demo.")
    from .api import SCRIPT_DIR

    path = os.path.abspath(path)
    old_argv, old_path = sys.argv, list(sys.path)
    sys.argv = [path, *(argv or [])]
    sys.path.insert(0, os.path.dirname(path))  # the script may import modules next to it
    token = SCRIPT_DIR.set(os.path.dirname(path))  # its DXF / CSV files by relative paths: next to it
    try:
        return runpy.run_path(path, run_name=run_name)
    finally:
        SCRIPT_DIR.reset(token)
        sys.argv, sys.path[:] = old_argv, old_path


def run_script(path: str, argv: list[str] | None = None) -> None:
    """Run a script as the main program (``torqueforge script.py [args]``) – invisible: no window opens unless
    the script asks for one (``Model(visible=True)`` / ``model.show()``)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    _run(path, "__main__", argv)
