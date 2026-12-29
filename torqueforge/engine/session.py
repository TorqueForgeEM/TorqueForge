"""The session: every input of one machine, the rules between them, the stored results and the runs – without UI.

A :class:`Session` is what every front end works on: the Qt window, the scripting API (``torqueforge.api.Model``
derives from it), a web server, a batch worker or an optimiser. It is plain data plus behaviour:

* **inputs** – one dict (``core.default_inputs`` / ``core.complete``), changed only through :meth:`Session.set` /
  :meth:`Session.update` so that the couplings of the inputs (air-gap chains, coil span after a new slot / pole
  combination, current ↔ current density, a lamination grade's stacking factor, …) apply the same everywhere;
* **schema** – :meth:`Session.schema`: every input with name, unit, range, choices, whether it is active – enough
  to build a form (Qt, HTML) or to check an optimiser's parameters;
* **results** – the stored FEMM results with the settings fingerprint of every part; :attr:`Session.results` gives
  the parts that belong to the current inputs with the quantities derived from them, :attr:`Session.stale` the others;
* **runs** – :meth:`Session.run` solves what is missing for the current inputs, synchronously or through an executor
  (:mod:`torqueforge.engine.execution`), reporting events and stoppable;
* **plain data** – :meth:`Session.to_dict` / :meth:`Session.from_dict` (inputs) and the project file
  (:meth:`Session.save` / :meth:`Session.load`): a session can be rebuilt in any process.

Observers (:meth:`Session.subscribe`) hear about input and result changes – the Qt window and the visible mode of the
API follow a session this way.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import math
import os
import threading
import warnings
from collections.abc import Callable

import numpy as np

from .. import core
from ..core import PARTS
from ..femm.settings import MATERIAL_GROUPS, torque_speed_source
from ..geometry.catalog import MACHINE_TYPES, Param, gap_chains, topology_path
from ..naming import index as _name_index
from ..naming import public_name, unit
from .derived import Evaluator
from .editing import Editor
from .execution import (
    CancelToken,
    Event,
    EventHandler,
    Failed,
    Finished,
    RunSpec,
    SyncExecutor,
    execute,
)
from .results import PART_NAMES, Results
from .rules import follow

# run(...) names -> tick of the Analyses step
ANALYSES = {"static": "run_static", "rotation": "run_rotation", "open_circuit": "run_open_circuit",
            "flux_map": "run_fluxmap", "torque_speed": "run_torque_speed", "efficiency_map": "run_effmap",
            "mechanics": "run_mech", "demagnetization": "run_demag", "critical_current": "run_demag_crit",
            "simulation_model": "run_simmodel", "thermal": "run_thermal",
            # (from the efficiency map, which it ticks: core.plan_of)
            "drive_cycle_losses": "run_cycle_losses"}
# analysis tick (or option of the demagnetisation check) -> the parts that are its results (the torque–speed estimate:
# those of ``torque_speed_source``)
DONE_PARTS = {"run_rotation": ("rotation", "ac_rotation"), "run_open_circuit": ("open_circuit", "ac_open_circuit"),
              "run_fluxmap": ("fluxmap",), "run_effmap": ("effmap", "ac_map"), "run_mech": ("mechanics",),
              "run_simmodel": ("simmodel",), "run_thermal": ("thermal", "effmap_temps"),
              "run_demag": ("demag", "demag_map", "demag_scmap"), "run_demag_crit": ("demag_crit",),
              "demag_oc": ("demag",), "demag_sc": ("demag",), "demag_own": ("demag",), "demag_map": ("demag_map",),
              "demag_scmap": ("demag_scmap",)}
_PLAIN_DATA = ("display", "dxf", "load_data", "waveform_data", "done")  # top-level inputs that are data


def types() -> dict[str, str]:
    """All machine types: ``{type id: topology path}`` (e.g. ``"ipmsm_v": "Inner runner › PMSM › IPM › Single V"``)."""
    return {tid: topology_path(tid) for tid in MACHINE_TYPES}


def coerce(p: Param, value, name: str | None = None):
    """``value`` as the type of parameter ``p`` (numbers from MATLAB arrive as floats); raises ValueError if it does
    not fit (wrong choice, out of range). ``name``: the name used in the messages (default: the public name)."""
    name = name or public_name(p.key)
    if isinstance(value, np.generic):
        value = value.item()
    if p.kind == "bool":
        if isinstance(value, bool | int | float) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            return value.lower() in ("true", "1", "yes", "on")
        raise ValueError(f"{name}: expected True/False, got {value!r}")
    if p.kind == "choice":
        values = [v for v, _ in p.choices]
        if value in values:
            return value
        if isinstance(value, int | float) and not isinstance(value, bool):  # a number for a choice given as text
            for v in values:  # (solver_precision=1e-9, e.g. from MATLAB)
                try:
                    if math.isclose(float(v), float(value), rel_tol=1e-9):
                        return v
                except (TypeError, ValueError):
                    continue
        text = str(value)
        for v, label in p.choices:  # also the shown text of the choice, or its value in any case
            if text.lower() in (str(v).lower(), label.lower(), label.split(" · ")[0].lower()):  # ("M270-35A")
                return v
        options = ", ".join(f"{v!r} ({label})" for v, label in p.choices)
        raise ValueError(f"{name}: {value!r} is not a valid choice. Options: {options}")
    if isinstance(value, str | bytes | bool) or value is None:  # (True is no number of the model)
        raise ValueError(f"{name}: expected a number, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError):  # (a list, an object): the same error as for a text
        raise ValueError(f"{name}: expected a number, got {value!r}") from None
    if p.kind == "int":
        if not f.is_integer():
            raise ValueError(f"{name}: expected an integer, got {value!r}")
        value = int(f)
    else:
        value = f
        if not math.isfinite(value):
            raise ValueError(f"{name}: expected a finite number, got {value!r}")
    if p.minimum is not None and value < p.minimum:
        raise ValueError(f"{name} = {value:g} is below the minimum {p.minimum:g}")
    if p.maximum is not None and value > p.maximum:
        raise ValueError(f"{name} = {value:g} is above the maximum {p.maximum:g}")
    return value


def _changed_value(old, value) -> bool:
    """A value that changes the input (setting an input to its current value – e.g. a script that writes every
    input – does not switch the driving dimension of an air-gap chain)."""
    try:
        return old is None or abs(float(value) - float(old)) > 1e-9
    except (TypeError, ValueError):
        return value != old


def _plain_text(html: str) -> str:
    import re

    return re.sub(r"<[^>]+>", "", html).replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")


def _has_public_name(key: str) -> bool:
    try:
        public_name(key)
        return True
    except KeyError:
        return False


def locked(fn):
    """A method that reads or changes the state of a session as a whole: one thread at a time (``Session.lock``)."""
    @functools.wraps(fn)
    def run(self, *args, **kw):
        with self.lock:
            return fn(self, *args, **kw)
    return run


_locked = locked


class Session:
    """One machine: all inputs, the stored results and the runs. ``Session(type_id)`` starts with the default machine
    of that type (see :func:`types`)."""

    machine_class = "radial"  # (engine.machine_class.MACHINE_CLASSES)

    def __init__(self, type_id: str = "ipmsm_v"):
        if type_id not in MACHINE_TYPES:
            raise ValueError(f"Unknown machine type '{type_id}'. Known types: {', '.join(MACHINE_TYPES)}")
        self.lock = threading.RLock()  # a run in another thread stores its results while a front end edits
        self._inp = core.default_inputs(type_id)
        self._study = None  # StudyResult of the stored results
        self._sig = None  # inputs (core.signature_of) the stored results belong to
        self._done: dict[str, str] = {}  # part -> settings fingerprint of the stored result
        self._result_inputs: dict | None = None  # the inputs the stored results were computed with
        self._derived_cache: tuple | None = None  # (inputs, study, Results)
        self.derived = Evaluator(on_maps=lambda _lossmap: self._notify("maps"))
        self._status_cache: tuple | None = None  # (inputs, study, done, core.current_results(...))
        self._femm_session = None  # FEMM session kept open when its window is shown
        self._warned_paths = None  # parallel paths value already warned about
        self._notes: list[str] | None = None  # (while an Editor edits: :meth:`_note`)
        self.editor = Editor(self)  # interactive editing (a front end with forms)
        self._observers: list[Callable[[str], None]] = []
        self.machine_results: dict = {}  # results of the 3D machine classes in the project (kept for save)

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, inputs: dict, results=None):
        """A session from an inputs dict (:meth:`to_dict`, a project file); ``results`` (a StudyResult) are taken as
        the results of these inputs for the analyses listed in ``inputs["done"]``."""
        s = cls(inputs.get("type_id", "ipmsm_v"))
        s._inp = core.complete(inputs)
        if results is not None and s._inp.get("done"):
            given = inputs.get("result_inputs")
            s.set_stored(results, s._inp["done"], given if isinstance(given, dict) else None)
        return s

    from_inputs = from_dict

    def to_dict(self) -> dict:
        """All inputs as plain data (a copy, JSON-serialisable apart from imported data) – rebuilds the session with
        :meth:`from_dict` in any process."""
        return self.inputs

    @classmethod
    def load(cls, path: str):
        """A session from a project file with its stored results."""
        from ..project import load as load_project

        project = load_project(path)
        for w in project.warnings:
            warnings.warn(w, UserWarning, stacklevel=2)
        s = cls.from_dict(project.inputs, project.results)
        s.machine_results = project.machine_results
        return s

    def save(self, path: str) -> str:
        """Save inputs and results as a project file (the suffix is added if missing)."""
        from ..project import SUFFIX
        from ..project import save as save_project

        if not path.lower().endswith(SUFFIX):
            path += SUFFIX
        inputs = self.inputs
        study = self._valid()[0] if inputs["done"] else None
        if study is not None:  # (to go back to them after opening it again: reset_inputs)
            inputs["result_inputs"] = self._result_inputs
        derived = self.derived.snapshot(study)
        if derived is None:
            save_project(path, inputs, study, self.machine_results)
            return path
        try:  # with the efficiency maps evaluated: shown again without evaluating them
            save_project(path, inputs, dataclasses.replace(study, derived=derived), self.machine_results)
        except TypeError:  # (a derived result that cannot be stored: evaluated again on opening)
            save_project(path, inputs, dataclasses.replace(study, derived=None), self.machine_results)
        return path

    @_locked
    def copy(self):
        """An independent copy (inputs and results)."""
        s = type(self).__new__(type(self))
        Session.__init__(s, self.type_id)
        s._inp = copy.deepcopy(self._inp)
        s._study, s._sig, s._done = self._study, self._sig, dict(self._done)
        s._result_inputs = self._result_inputs
        s.machine_results = dict(self.machine_results)
        return s

    # ------------------------------------------------------------------------------------------ observers
    def subscribe(self, fn: Callable[[str], None]) -> Callable[[], None]:
        """Call ``fn(what)`` after every change: ``"inputs"``, ``"results"`` or – from a worker thread – ``"maps"``
        (efficiency maps evaluated in the background are there). Returns the unsubscribe function."""
        self._observers.append(fn)
        return lambda: self._observers.remove(fn) if fn in self._observers else None

    def _notify(self, what: str) -> None:
        for fn in list(self._observers):
            fn(what)

    # ------------------------------------------------------------------------------------------ inputs
    @property
    def type_id(self) -> str:
        return self._inp["type_id"]

    @property
    def topology(self) -> str:
        return types()[self.type_id]

    @_locked
    def set_type(self, type_id: str):
        """Change the machine type: its default stator and rotor (the other inputs stay). An imported stator stays
        (the default rotor of the type is scaled into its air gap); an imported rotor sets the type –
        :meth:`remove_import` first."""
        if type_id not in MACHINE_TYPES:
            raise ValueError(f"Unknown machine type '{type_id}'. Known types: {', '.join(MACHINE_TYPES)}")
        rot, sta = core.imported(self._inp, "rotor"), core.imported(self._inp, "stator")
        if rot is not None and type_id != self.type_id:
            raise ValueError("The rotor is imported from a DXF drawing; its regions set the machine type – "
                             "remove_import('rotor') first.")
        if rot is not None:
            return self
        arr = MACHINE_TYPES[type_id].arrangement
        if sta is not None and arr != ("outer" if sta.side == "outer" else "inner"):
            raise ValueError(f"The stator is imported from a DXF drawing ({'outer' if sta.side == 'outer' else 'inner'}"
                             f" runner); the {MACHINE_TYPES[type_id].name} ({type_id}) is "
                             f"{'a double rotor' if arr == 'double' else f'an {arr} runner'} – remove_import('stator') "
                             "first.")
        inp = copy.deepcopy(self._inp)
        inp["type_id"] = type_id
        core.geometry_defaults(inp)
        inp["display"] = {}
        if sta is not None:  # the imported stator stays: the default rotor of the type scaled into its air gap
            inp.pop("dxf", None)
            inp = core.apply_import(inp, {"stator": sta})
        self._inp = inp
        self._changed()
        return self

    @property
    @_locked
    def inputs(self) -> dict:
        """All inputs as plain data (a copy) – the content of a project file."""
        out = copy.deepcopy(self._inp)
        out["coil_span"] = self.coil_span
        out["done"] = dict(self._valid()[1])
        return out

    def sections(self) -> list[str]:
        return list(core.section_params(self.type_id))

    def keys(self, section: str | None = None) -> list[str]:
        """Names of the inputs of a section (all sections if None), in the order of the GUI steps. The temperatures
        are listed under "temperature"."""
        if section is not None:
            return [public_name(p.key) for p in self._section(section)]
        out: list[str] = []
        for name, ps in core.section_params(self.type_id).items():
            for p in ps:
                n = public_name(p.key)
                if n not in out and not (name in ("excitation", "field") and p.key in core._TEMPS):
                    out.append(n)
        return out

    def values(self, section: str | None = None) -> dict:
        """``{name: value}`` of every input (of one section if given)."""
        return {n: self.get(n, section) for n in self.keys(section)}

    def schema(self) -> list[dict]:
        """Every input of the current machine type as :meth:`describe` gives it, section by section in the order of
        the GUI steps – what a form (Qt, HTML) or an optimiser needs. JSON-serialisable. Each temperature once (where
        it is entered), the coil span after the turns per coil."""
        out = []
        entered = {name for sec in ("excitation", "field") if sec in self.sections() for name in self.keys(sec)}
        for sec in self.sections():
            short = sec.split(".", 1)[1] if sec.startswith("materials.") else sec
            for name in self.keys(sec):
                if sec == "temperature" and name in entered:
                    continue
                out.append(self.describe(name, short) | {"section": sec})
                if (sec, name) == ("winding", "turns_per_coil"):
                    out.append(self.describe("coil_span"))
        for d in out:
            d["choices"] = None if d["choices"] is None else [[k, v] for k, v in d["choices"].items()]
        return out

    def _section(self, section: str) -> tuple[Param, ...]:
        secs = core.section_params(self.type_id)
        if section in secs:
            return secs[section]
        if f"materials.{section}" in secs:
            return secs[f"materials.{section}"]
        raise ValueError(f"Unknown section '{section}'. Sections: {', '.join(secs)}")

    def _find(self, name: str, section: str | None = None) -> list[tuple[str, Param]]:
        """``(section, param)`` of every section that holds the input ``name`` (its public name or its storage key;
        temperatures: canonical section only)."""
        hits = _name_index(self.type_id).get(name, [])
        if section is not None:
            self._section(section)  # known section?
            full = section if section in core.section_params(self.type_id) else f"materials.{section}"
            shown = {p.key for p in self._section(section)}  # temperatures: shown here, stored in "temperature"
            hits = [(s, p) for s, p in hits if s == full or (s == "temperature" and p.key in shown)]
            if not hits:
                raise KeyError(f"'{name}' is not an input of section '{section}' ({self.type_id}); its inputs: "
                               f"{', '.join(self.keys(section))}")
        if not hits:
            import difflib

            close = difflib.get_close_matches(name, self.keys(), n=4, cutoff=0.6)
            raise KeyError(f"'{name}' is not an input of the {self.type_id} model"
                           + (f" – did you mean {', '.join(close)}?" if close else ".")
                           + " See keys() for all inputs.")
        return hits

    def describe(self, name: str, section: str | None = None) -> dict:
        """Everything about an input: ``name`` (public), ``key`` (in project files), ``section``, ``label`` (GUI),
        ``unit``, ``kind`` (float / int / bool / choice), ``value``, ``default``, ``minimum``, ``maximum``,
        ``choices`` ({value: text}), ``active`` (has an effect for the current inputs) and ``help``."""
        if name == "coil_span":  # (an input of the winding layout, not of a section)
            opts = self.coil_span_options()
            return {"name": "coil_span", "key": "coil_span", "section": "winding", "label": "Coil span y",
                    "unit": "slot pitches", "kind": "int", "value": self.coil_span, "default": None,
                    "minimum": min((y for y, _ in opts), default=None), "maximum": max((y for y, _ in opts), default=None),
                    "choices": {y: f"k_w1 = {kw:.4f}" for y, kw in opts}, "active": self.winding is not None,
                    "help": "Coil span of the stator winding in slot pitches (set_coil_span; None = the best "
                            "fundamental winding factor). Options: coil_span_options()."}
        sec, p = self._find(name, section)[0]
        vals = core.section_values(self._inp, sec)
        return {"name": public_name(p.key), "key": p.key, "section": sec, "label": p.label, "unit": unit(p),
                "kind": p.kind, "value": vals.get(p.key), "default": p.default, "minimum": p.minimum,
                "maximum": p.maximum, "choices": dict(p.choices) if p.choices else None,
                "active": self._active(sec, p), "help": _plain_text(p.help)}

    def _active(self, section: str, p: Param) -> bool:
        """Whether the GUI shows the input for the current values (others keep their value but have no effect)."""
        group = next((g for g in MATERIAL_GROUPS if section == f"materials.{g.id}"), None)
        if group is not None:  # a component the machine does not have
            if group.types is not None and self.type_id not in group.types:
                return False
            if group.shown is not None and not group.shown(
                    core.params(self._inp) | core.material_values(self._inp) | {"type_id": self.type_id}):
                return False
        if p.visible is None:
            return True
        if p.key in core.DRIVE_KEYS:  # hidden in the GUI (a click on the greyed input switches), but in effect
            return section != "field" or self.type_id in core.FIELD_WOUND_TYPES
        vals = core.section_values(self._inp, section) | {"type_id": self.type_id}
        if section in ("analyses", "operating"):
            vals = core.analysis_values(self._inp) | {"type_id": self.type_id}
        elif section.startswith("materials.") or section in ("calibration", "losses"):
            vals = core.material_values(self._inp) | {"type_id": self.type_id}
        elif section in ("stator", "rotor"):
            vals = core.params(self._inp) | {"type_id": self.type_id}
        try:
            return bool(p.visible(vals))
        except Exception:  # noqa: BLE001
            return True

    def get(self, name: str, section: str | None = None):
        """Value of an input by its name (``section`` is only needed where the name is ambiguous)."""
        if name == "coil_span":
            return self.coil_span
        sec, p = self._find(name, section)[0]
        return core.section_values(self._inp, sec)[p.key]

    @_locked
    def set(self, name: str, value, section: str | None = None, *, scale: bool = False):
        """Set an input by its name, with the couplings of the inputs. ``scale=True`` with ``stator_outer_radius``:
        scale every length of stator and rotor with it. Returns the session (calls can be chained)."""
        if name == "coil_span":
            return self.set_coil_span(value)
        with self._atomic():
            before = self._combination()
            hits = self._find(name, section)
            for sec, p in hits:
                self._set_one(sec, p, coerce(p, value, name), scale=scale)
            self._after_inputs(before, {p.key for _, p in hits})
        self._changed()
        return self

    @_locked
    def update(self, values: dict | None = None, section: str | None = None, **kw):
        """Set several inputs: ``update({"stator_outer_radius": 120, "slots": 36})`` or
        ``update(stator_outer_radius=120)``; ``section`` restricts the names to one section. All or nothing."""
        items = {**(values or {}), **kw}
        with self._atomic():
            before, keys = self._combination(), set()
            for name, value in items.items():
                if name == "coil_span":
                    self.set_coil_span(value)
                    before = self._combination()  # (a span set in the same call is the one chosen)
                    continue
                for sec, p in self._find(name, section):
                    self._set_one(sec, p, coerce(p, value, name))
                    keys.add(p.key)
            self._after_inputs(before, keys)
        self._changed()
        return self

    @contextlib.contextmanager
    def _atomic(self):
        """All or nothing: an input that is refused (unknown, out of range, …) leaves the session as it was before
        the call – also the inputs set before it in the same call."""
        big = ("dxf", "load_data", "waveform_data")  # (plain data that is replaced, never changed in place)
        saved = {k: v if k in big else copy.deepcopy(v) for k, v in self._inp.items()}
        try:
            yield
        except BaseException:
            self._inp = saved
            self._derived_cache = None
            self._notify("inputs")
            raise

    def _combination(self) -> tuple[int, int, int | None]:
        """Slots, pole pairs and the chosen coil span (None: the best one) of the inputs."""
        st = self._inp["stator"]
        return int(st["N_slot"]), int(st["Zp"]), self._inp.get("coil_span")

    def _after_inputs(self, before: tuple[int, int, int | None], keys: set[str]) -> None:
        """After the inputs of one call: a coil span chosen before a new slot / pole combination is kept where the new
        one has it; parallel paths set in the call must share the coils of a phase – refused (the whole
        call) otherwise."""
        slots0, zp0, span0 = before
        if self._combination()[:2] != (slots0, zp0):
            self._follow_coil_span(slots0, 2 * zp0, span0)
        if "parallel_paths" in keys:
            from ..winding import divides_coils, parallel_paths_problem

            w, a = self.winding, int(self._inp["winding"]["parallel_paths"])
            if w is not None and not divides_coils(w, a):
                raise ValueError(f"parallel_paths: {parallel_paths_problem(w, a)}")

    def _follow_coil_span(self, slots0: int, poles0: int, span0: int | None) -> None:
        """The coil span after a new slot / pole combination (:func:`torqueforge.winding.follow_coil_span`)."""
        from ..winding import follow_coil_span

        slots, zp, _ = self._combination()
        self._inp["coil_span"], note = follow_coil_span((slots0, poles0), span0, (slots, 2 * zp))
        if note:
            self._note(note, 6)

    def _note(self, text: str, stacklevel: int) -> None:
        """An input that was adapted: a warning – or, while an :class:`~torqueforge.engine.editing.Editor` edits, a note
        it returns."""
        if self._notes is not None:
            self._notes.append(text)
        else:
            warnings.warn(text, UserWarning, stacklevel=stacklevel + 1)

    @contextlib.contextmanager
    def _collect_notes(self):
        self._notes = notes = []
        try:
            yield notes
        finally:
            self._notes = None

    def _set_one(self, section: str, p: Param, value, scale: bool = False) -> None:
        """One input with its couplings."""
        old = core.section_values(self._inp, section).get(p.key)
        self._set_value(section, p, value, scale)
        if section in ("stator", "rotor") and value != old:  # the dimensions that follow (the coil span: _after_inputs)
            stator, rotor = follow(self.type_id, self._inp["stator"], self._inp["rotor"], p.key, old, section=section)
            self._inp["stator"].update(stator)
            self._inp["rotor"].update(rotor)

    def _set_value(self, section: str, p: Param, value, scale: bool = False) -> None:
        inp, tid, key = self._inp, self.type_id, p.key
        mt = MACHINE_TYPES[tid]
        if section in ("temperature", "excitation", "field") and key in core._TEMPS:
            core.sync_temperatures(inp, {key: value})
            return
        old = core.section_values(inp, section).get(key)
        if section == "stator" and key in ("Zp", "N_slot") and value != old:
            part = "rotor" if key == "Zp" else "stator"
            if core.imported(inp, part) is not None:
                what = "pole pairs" if key == "Zp" else "slots"
                raise ValueError(f"The imported {part} fixes the {what} ({public_name(key)} = {old}) – "
                                 f"remove_import('{part}') first.")
        core.section_values(inp, section)[key] = value
        if section == "stator":
            arr = mt.arrangement
            p_all = core.params(inp)
            outer_gap = "air_gap" if arr == "outer" else "air_gap_o"
            if key == "R_out" and scale and old and value > 0:
                self.scale(value / old, _skip_r_out=True)
            elif key in ("air_gap", outer_gap) and _changed_value(old, value):  # a new gap makes it the driving one
                for c in gap_chains(tid, p_all):
                    if c["gap"] == key:
                        inp["stator"][c["drive"]] = "air_gap"
        elif section == "rotor" and _changed_value(old, value) and any(c["rotor"] == key
                                                                        for c in gap_chains(tid, core.params(inp))):
            # setting the rotor radius at a gap makes it driving: that air gap follows
            for c in gap_chains(tid, core.params(inp)):
                if c["rotor"] == key:
                    inp["stator"][c["drive"]] = "rotor"
        elif section.startswith("materials.") and key.endswith("_steel"):  # a grade brings its stacking factor
            k_s = core.lamination_stacking(value)
            if k_s is not None:
                core.section_values(inp, section)[key[:-len("steel")] + "stacking"] = k_s
            if key == "rotor_steel":  # and its mechanical data (yield strength, Young's modulus)
                core.section_values(inp, section).update(core.lamination_mechanics(value))
        elif section in ("excitation", "field") and _changed_value(old, value):
            # setting the current or its density makes it the driving one: the other follows (update_derived)
            for sec, drive, current, density in core.CURRENT_CHAINS:
                if sec == section and key in (current, density):
                    inp[sec][drive] = "density" if key == density else "current"

    @_locked
    def scale(self, k: float, *, _skip_r_out: bool = False):
        """Scale every length of stator and rotor (radii, slots, magnets, barriers, air gap) by ``k``; angles,
        ratios, counts and the stack length stay. Every scaled length must stay within its range."""
        if isinstance(k, str | bytes | bool) or not isinstance(k, int | float | np.number) \
                or not math.isfinite(float(k)) or float(k) <= 0:
            raise ValueError(f"scale: expected a positive number, got {k!r}")
        secs = core.section_params(self.type_id)
        new: dict[str, dict] = {}
        for section in ("stator", "rotor"):
            vals = self._inp[section]
            for p in secs[section]:
                if p.kind == "float" and "[mm]" in p.label and p.key != "stack_length" \
                        and not (_skip_r_out and p.key == "R_out"):
                    try:  # (all checked before one changes)
                        new.setdefault(section, {})[p.key] = coerce(p, round(vals[p.key] * float(k), 4))
                    except ValueError as e:
                        raise ValueError(f"scale({float(k):g}): {e}") from None
        for section, vals in new.items():
            self._inp[section].update(vals)
        self._changed()
        return self

    @property
    def coil_span(self) -> int | None:
        """Coil span y of the stator winding (slot pitches); None without a symmetric winding."""
        w = self.winding
        return None if w is None else w.coil_span

    @_locked
    def set_coil_span(self, y: int | None):
        """Coil span (one of :meth:`coil_span_options`; None = the best fundamental winding factor)."""
        if y is not None:
            y = coerce(Param("coil_span", "Coil span", 1, "int"), y, "coil_span")  # (not 8.7 -> 8, True -> 1)
            opts = [s for s, _ in self.coil_span_options()]
            if y not in opts:
                raise ValueError(f"Coil span {y} is not possible for this slot/pole combination; options: {opts}")
        self._inp["coil_span"] = y
        self._changed()
        return self

    def coil_span_options(self) -> list[tuple[int, float]]:
        """Useful coil spans with their fundamental winding factor, best first."""
        from ..winding import coil_span_options, is_balanced

        q, poles = int(self._inp["stator"]["N_slot"]), 2 * int(self._inp["stator"]["Zp"])
        return coil_span_options(q, poles) if is_balanced(q, poles) else []

    def parallel_path_options(self) -> list[int]:
        """Parallel paths a with equal branch voltages for the current winding (the values the GUI offers)."""
        from ..winding import parallel_path_options

        w = self.winding
        return list(parallel_path_options(w)) if w is not None else [1]

    @property
    def winding(self):
        """The stator winding layout (``WindingLayout``), None without a symmetric three-phase winding."""
        return core.layout_of(self._inp)

    def _fit_parallel_paths(self) -> None:
        """A branch count that cannot share the coils of a phase (after a new slot / pole combination or coil span) is
        no winding – the largest possible one below it is set, with a warning."""
        from ..winding import fit_parallel_paths, phase_coils

        w = self.winding
        if w is None:
            return
        a = int(self._inp["winding"]["parallel_paths"])
        new = fit_parallel_paths(w, a)
        if new != a:
            self._inp["winding"]["parallel_paths"] = new
            self._note(f"parallel_paths: a = {a} parallel branches cannot share the {len(phase_coils(w, 0))} coils of a "
                       f"phase of the {w.slots}/{w.poles} winding – set to a = {new}", 4)

    def _changed(self) -> None:
        """After every change of the inputs: the dependent inputs follow, observers hear of it."""
        self._fit_parallel_paths()
        core.update_derived(self._inp)
        from ..winding import parallel_paths_problem

        w, a = self.winding, int(self._inp["winding"]["parallel_paths"])
        problem = parallel_paths_problem(w, a) if w is not None else ""
        if problem and a != self._warned_paths and self._notes is None:
            self._warned_paths = a  # once per value: a script setting every input does not repeat it
            warnings.warn(f"parallel_paths: {problem}", UserWarning, stacklevel=3)
        elif not problem:
            self._warned_paths = None
        self._notify("inputs")

    @_locked
    def replace_inputs(self, inputs: dict) -> None:
        """Take over a complete inputs dict (e.g. edited in a front end that keeps its own copy); the stored results
        stay and count where their signatures still match."""
        self._inp = core.complete(inputs)
        self._derived_cache = None
        self._changed()

    # ------------------------------------------------------------------------------------------ DXF import
    @_locked
    def apply_import(self, result: dict) -> None:
        """Take over an imported rotor / stator (``dxf_import.import_dxf`` result)."""
        from ..geometry import generate_machine

        inp = core.apply_import(self._inp, result)
        generate_machine(inp["type_id"], core.params(inp))  # built before it is taken over: no half import
        self._inp = inp
        self._changed()

    @_locked
    def remove_import(self, part: str = "both"):
        """Back to the parametric rotor / stator ("both")."""
        self._inp = core.remove_import(self._inp, part)
        self._changed()
        return self

    @property
    def imports(self) -> dict:
        """The imported parts ``{"rotor": ImportedRotor | None, "stator": ImportedStator | None}``."""
        return {part: core.imported(self._inp, part) for part in ("rotor", "stator")}

    # ------------------------------------------------------------------------------------------ geometry and checks
    def machine(self, full: bool = False, num_poles: int = 1, rotate_rotor_deg: float = 0.0):
        """The cross-section (``geometry.Machine``: stator / rotor / air-gap polygons, ``valid`` flag)."""
        from ..geometry import generate_machine

        return generate_machine(self.type_id, core.params(self._inp), full_machine=full, num_poles=num_poles,
                                rotate_rotor_deg=rotate_rotor_deg, winding=self.winding)

    @property
    def valid(self) -> bool:
        """True if the geometry has no overlaps and the winding is symmetric."""
        try:
            return self.machine().valid and self.winding is not None
        except Exception:  # noqa: BLE001
            return False

    def check(self) -> list[str]:
        """Problems of the inputs (empty list: ready to run)."""
        out = self._range_problems()
        if out:  # (the geometry and winding of such inputs fail with messages that do not name them)
            return out
        try:
            if not self.machine().valid:
                out.append("The geometry has overlaps.")
        except Exception as e:  # noqa: BLE001
            out.append(f"Geometry error: {e}")
        if self.winding is None:
            out.append("No symmetric three-phase winding for this slot/pole combination.")
        try:
            from ..waveform import CurrentWaveform

            wave = CurrentWaveform.from_values(core.excitation_values(self._inp))
            out += [] if wave.kind == "sine" else wave.problems()
        except ValueError as e:
            out.append(str(e))
        paths = self._parallel_paths_problem()
        if paths:
            out.append(f"Parallel paths: {paths}")
        try:
            cu = self.copper()
        except Exception as e:  # noqa: BLE001 – e.g. a rotor that cannot be built: listed, not raised
            cu = {"error": str(e)}
        if cu["error"] and cu["error"] != paths:  # (a that shares no coils: said once)
            out.append(f"Copper losses: {cu['error']}")
        magnet = self._magnet_problem()
        if magnet:
            out.append(magnet)
        if self.type_id in core.FIELD_WOUND_TYPES:  # the field current range I_f,min … I_f,max
            from ..femm.model import field_range_problem

            rng = field_range_problem(self.type_id, self._inp["field"])
            if rng:
                out.append(rng)
        return out

    @_locked
    def advice(self) -> list[str]:
        """What to look at although the inputs can be solved: the operating point outside the drive limits, a load
        profile the machine cannot follow (:mod:`torqueforge.engine.checks`)."""
        from .checks import load_profile_warnings, operating_point_warnings

        out = operating_point_warnings(self._inp)
        if self._inp["load_profile"].get("lp_on"):
            profile, note = self.derived.load_profile(self._inp)
            out += [note] if profile is None else load_profile_warnings(self._inp, profile)
        return out

    def _range_problems(self) -> list[str]:
        """Inputs that are no valid value of their parameter (range, whole number, choice) – inputs from a
        project file or :meth:`from_dict` do not pass the checks of :meth:`set`. The dimension that follows in an
        air-gap chain is left to the geometry check, which names its cause."""
        out: list[str] = []
        derived = self._derived_gap_keys()
        for sec, params in core.section_params(self.type_id).items():
            vals = (self._inp.get("materials", {}).get(sec.split(".", 1)[1], {}) if sec.startswith("materials.")
                    else self._inp.get(sec, {}))
            for p in params:
                if p.key not in vals:
                    continue
                v, name = vals[p.key], public_name(p.key) if _has_public_name(p.key) else p.key
                if p.kind == "bool" and v not in (True, False):
                    out.append(f"{name} = {str(v)[:60]!r} is neither True nor False")
                elif p.kind == "choice" and v not in [c for c, _ in p.choices]:
                    try:  # (a grade under another of its names, a number given as text)
                        coerce(p, v, name)
                    except ValueError:
                        out.append(f"{name} = {str(v)[:60]!r} is not one of its choices")
                if p.kind not in ("float", "int"):
                    continue
                try:
                    f = float(v) if not isinstance(v, str | bool) else math.nan
                except (TypeError, ValueError):
                    f = math.nan
                if not math.isfinite(f) or (p.kind == "int" and not f.is_integer()):
                    text = f"{name} = {v!r} is not a {'whole' if p.kind == 'int' else 'finite'} number"
                elif p.key not in derived and (p.minimum is not None and f < p.minimum
                                               or p.maximum is not None and f > p.maximum):
                    rng = (f"{p.minimum:g}…{p.maximum:g}" if p.minimum is not None and p.maximum is not None
                           else f"≥ {p.minimum:g}" if p.minimum is not None else f"≤ {p.maximum:g}")
                    text = f"{name} = {f:g} is outside its range {rng}"
                else:
                    continue
                if text not in out:  # (temperatures: in more than one section)
                    out.append(text)
        return out

    def _derived_gap_keys(self) -> set[str]:
        """Keys of the inputs that follow from the driving dimension of an air-gap chain (:func:`gap_chains`)."""
        st = self._inp.get("stator", {})
        out = {k for k in ("air_gap", "air_gap_o") if st.get("gap_drive" if k == "air_gap" else "gap_drive_o") == "rotor"}
        try:
            p = core.params(self._inp)
            out |= {c["rotor"] for c in gap_chains(self.type_id, p)
                    if p.get(c["drive"], "air_gap") == "air_gap" and c["rotor"] in self._inp.get("rotor", {})}
        except Exception:  # noqa: BLE001,S110 – a rotor that cannot be built: its error is reported by the check
            pass
        return out

    def _magnet_problem(self) -> str:
        """Magnets whose remanence the temperature coefficient (and k_Br) bring to B_r ≤ 0 ("" otherwise)."""
        if not MACHINE_TYPES[self.type_id].magnets:
            return ""
        from ..femm.materials import magnet_properties

        try:
            mag = magnet_properties(core.material_values(self._inp))
        except Exception:  # noqa: BLE001 – an unknown grade: reported by the run
            return ""
        if not mag or mag["factor"] > 0:
            return ""
        return (f"Magnets: at {mag['temp']:g} °C the remanence B_r drops to 0 (temperature factor × k_Br = "
                f"{mag['factor']:.3g}) – the magnets would carry no flux. Check the magnet temperature, α(B_r) and "
                "k_Br.")

    def _parallel_paths_problem(self, blocking: bool = False) -> str:
        """Why the parallel paths do not suit the winding ("" if they do): unequal branch voltages (the run still
        goes) or – also with ``blocking`` – a branch count that cannot share the coils of a phase (no winding)."""
        from ..winding import divides_coils, parallel_paths_problem

        w, a = self.winding, int(self._inp["winding"]["parallel_paths"])
        if w is None or (blocking and divides_coils(w, a)):
            return ""
        return parallel_paths_problem(w, a)

    def copper(self) -> dict:
        """Phase resistance ``R_s`` [Ω] (and field resistance ``R_f``, coefficient ``c_f`` for EESM)."""
        return core.copper_of(self._inp)

    def femm_model(self):
        """The FEMM model (``femm.FemmModel``: sketch, materials, excitation) that a run sends to FEMM."""
        from ..femm import build_model

        return build_model(self.type_id, core.params(self._inp), self.winding, core.excitation_values(self._inp),
                           core.femm_values(self._inp))

    def plan(self) -> dict:
        """What :meth:`run` does with the ticked analyses (number of FEMM solutions per part, …)."""
        return core.plan_of(self._inp)

    # ------------------------------------------------------------------------------------------ analyses
    def select_analyses(self, *analyses: str) -> None:
        """Tick exactly these analyses (names of :data:`ANALYSES`), untick all others."""
        unknown = [a for a in analyses if a not in ANALYSES]
        if unknown:
            raise ValueError(f"Unknown analyses {unknown}; known: {', '.join(ANALYSES)}")
        ticks = {v: False for v in ANALYSES.values()} | {ANALYSES[a]: True for a in analyses}
        if ticks["run_demag_crit"]:  # (an option of the check: runs on its load cases)
            ticks["run_demag"] = True
        self.update(ticks, "analyses")

    @_locked
    def pending(self, force: bool = False) -> list[str]:
        """The parts (``core.PARTS``) a run would solve now: ticked and not stored for the current inputs."""
        return self.plan_status(force=force)[1]

    @_locked
    def plan_status(self, ticks: dict | None = None, *, force: bool = False, memo: dict | None = None) -> tuple:
        """``(plan, pending)``: everything the ticked analyses need – with what they take from stored results – and
        the parts of it a run would solve now. ``ticks``: other analysis settings than those of the inputs;
        ``memo``: an empty dict shared by calls for the same inputs (what follows from them is computed once)."""
        inp = self._inp if not ticks else self._inp | {"analyses": self._inp["analyses"] | ticks}
        plan = core.plan_of(inp, memo)
        have, have_done = (None, {}) if force else self._valid()
        mat, a = core.material_values(inp), inp["analyses"]
        core.prepare_demag(plan, inp, have, have_done)  # flux basis (stored, else of this run) / loss maps
        core.prepare_ac(plan, inp, have, have_done)  # FEMM results the AC losses take their field from
        return plan, core.pending_parts(plan, have, have is not None, have_done,
                                        lambda part, pl: core.part_signature(part, pl, mat, a))

    @_locked
    def done_marks(self) -> dict[str, bool]:
        """Analysis tick (and option of the demagnetisation check) -> its results exist for the current inputs and
        settings, ticked or not."""
        if not self._valid()[1]:
            return dict.fromkeys((*DONE_PARTS, "run_torque_speed"), False)
        out, memo = {}, {}
        source = torque_speed_source(self._inp["analyses"])
        for key, parts in (DONE_PARTS | {"run_torque_speed": (source,)}).items():
            demag = key.startswith("demag_") or key == "run_demag_crit"
            plan, pending = self.plan_status(({"run_demag": True} if demag else {}) | {key: True}, memo=memo)
            out[key] = not set(parts) & set(pending) and not (key == "run_thermal" and plan.get("thermal_error"))
        return out

    @_locked
    def prepare_run(self, *, force: bool = False, femm_window: bool | None = None, processes: int | None = None,
                    workdir: str | None = None) -> RunSpec | None:
        """Everything a run of the ticked analyses needs (None: everything is stored for the current inputs).
        Raises ValueError for inputs that cannot be solved."""
        from ..femm import build_model
        from ..femm.mechanics import build_mech_model
        from ..femm.settings import core_loss

        inp = self._inp
        # a resistance that cannot be estimated or unequal parallel branches do not block the run; a branch count
        # that shares no coils does (no winding)
        problems = [p for p in self.check() if not p.startswith(("Copper", "Parallel paths"))]
        if self._parallel_paths_problem(blocking=True):
            problems.append(f"Parallel paths: {self._parallel_paths_problem(blocking=True)}")
        if problems:
            raise ValueError("The model cannot be solved: " + " ".join(problems))
        plan, pending = self.plan_status(force=force)
        if plan.get("thermal_error") and not pending:  # (a machine the thermal model does not cover)
            raise ValueError(plan["thermal_error"])
        if plan["solutions"] == 0:
            raise ValueError("Select at least one analysis (select_analyses(...) or run('static', ...)).")
        have, have_done = (None, {}) if force else self._valid()
        mat, a = core.material_values(inp), inp["analyses"]
        part_sig = lambda part, pl: core.part_signature(part, pl, mat, a)
        if not pending:
            return None
        run_parts = {p: part_sig(p, plan) for p in pending}
        for p in PARTS:
            plan[p] = p in pending
        plan["solutions"] = sum(plan["counts"][p] for p in pending)
        plan["field_solver"] = inp["femm"]["field_solver"]
        model = build_model(self.type_id, core.params(inp), self.winding, core.excitation_values(inp),
                            core.femm_values(inp))
        if plan["mechanics"]:
            mvals = mat | core.excitation_values(inp) | {"mech_rho_iron": core_loss(mat).rotor.density,
                                                          "mech_rotor": a["mech_rotor"], "mech_mesh": a["mech_mesh"]}
            plan["mech_model"] = build_mech_model(self.type_id, core.params(inp), mvals)
        headless = not (femm_window if femm_window is not None else inp["femm"]["run_mode"] == "gui")
        return RunSpec(model=model, plan=plan, run_parts=run_parts, signature=core.signature_of(inp),
                       currents=core.current_signatures(core.excitation_values(inp)), kept=have,
                       kept_done=dict(have_done), inputs=copy.deepcopy(inp), headless=headless,
                       instances=core.instances_of(inp["femm"]) if processes is None else int(processes),
                       workdir=workdir)

    @_locked
    def apply_run(self, spec: RunSpec, study, femm_session=None) -> None:
        """Merge the results of a finished run into the stored ones (also when the inputs changed meanwhile: then
        they are stored for the inputs they were solved with and come back when the inputs do)."""
        self._close_femm()
        self._femm_session = femm_session
        kept, kept_done = spec.kept, spec.kept_done
        self._study = core.merge_results(kept, study)
        self._done = core.stamp_currents((dict(kept_done) if kept is not None else {}) | spec.run_parts,
                                         spec.currents, parts=spec.run_parts)
        self._sig, self._result_inputs = spec.signature, _without_results(spec.inputs)
        self._derived_cache = None
        self._notify("results")

    def run(self, *analyses: str, force: bool = False, femm_window: bool | None = None, processes: int | None = None,
            progress: Callable[[str], None] | None = None, workdir: str | None = None,
            on_event: EventHandler | None = None, executor=None, cancel: CancelToken | None = None):
        """Solve the ticked analyses (or exactly ``analyses``, see :data:`ANALYSES`) that are missing for the current
        inputs and return :attr:`results` – or, with an asynchronous ``executor`` (``ThreadExecutor``), a ``Job`` at
        once. ``force``: everything again; ``femm_window``: show the FEMM window; ``processes``: FEMM processes
        (default: the FEMM setting, 0 = automatic); ``progress``: called with status texts; ``on_event``: called with
        the run's :class:`~torqueforge.engine.execution.Event` objects; ``cancel``: a CancelToken to stop it."""
        if analyses:
            self.select_analyses(*analyses)
        spec = self.prepare_run(force=force, femm_window=femm_window, processes=processes, workdir=workdir)
        if spec is None:
            return self.results if executor is None or isinstance(executor, SyncExecutor) else _done_job(self.results)

        def emit(e: Event) -> None:
            if progress is not None and hasattr(e, "text"):
                progress(e.text)
            if on_event is not None:
                on_event(e)

        def work(token: CancelToken):
            self._close_femm()
            try:
                study, femm_session = execute(spec, emit, token)
            except BaseException as e:
                emit(Failed(str(e), cancelled=token.cancelled))
                raise
            self.apply_run(spec, study, femm_session)
            emit(Finished(tuple(spec.run_parts), float(getattr(study, "elapsed", 0.0) or 0.0),
                          int(getattr(study, "instances", 1) or 1)))
            return self.results

        return (executor or SyncExecutor()).submit(work, cancel)

    # ------------------------------------------------------------------------------------------ results
    def _valid(self) -> tuple:
        """``(study, done)`` of the stored results that belong to the current inputs – the parts solved at other
        currents or with other settings left out (the stored results stay: going back to the earlier inputs restores
        them)."""
        study, done, _stale = self._status()
        return study, done

    @property
    @_locked
    def signature(self) -> str:
        """Fingerprint of every input a FEMM result depends on."""
        return core.signature_of(self._inp)

    @property
    @_locked
    def outdated(self) -> bool:
        """There are stored results, but of another model (geometry, winding, excitation …): they are kept until the
        next run and count again when the inputs go back (:meth:`reset_inputs`)."""
        return self._study is not None and self._sig != core.signature_of(self._inp)

    @property
    def result_inputs(self) -> dict | None:
        """The inputs the stored results were computed with (None: no results)."""
        return copy.deepcopy(self._result_inputs)

    @_locked
    def reset_inputs(self) -> bool:
        """Every input back to the values the stored results were computed with; the display settings stay. False if
        there are none, or if they do not reproduce the model of the results."""
        if self._study is None or self._result_inputs is None:
            return False
        self.replace_inputs(self._result_inputs | {"display": self._inp["display"], "done": {}})
        return not self.outdated

    def status(self) -> tuple:
        """``(study, done, stale parts)``: the stored results that belong to the current inputs, their fingerprints
        and the parts left out because a current or a setting of theirs changed."""
        return self._status()

    @_locked
    def _status(self) -> tuple:
        """``(study, done, stale parts)`` (:func:`torqueforge.core.current_results`)."""
        if self._study is None or self._sig != core.signature_of(self._inp):
            return None, {}, []
        key = repr(self._inp)
        if self._status_cache is None or self._status_cache[0] != key \
                or self._status_cache[1] is not self._study or self._status_cache[2] != self._done:
            self._status_cache = (key, self._study, dict(self._done),
                                  core.current_results(self._inp, self._study, self._done))
        return self._status_cache[3]

    @property
    @_locked
    def stored(self) -> tuple:
        """``(study, done, signature)`` of everything stored, current or not."""
        return self._study, dict(self._done), self._sig

    @_locked
    def set_stored(self, study, done: dict, result_inputs: dict | None = None) -> None:
        """Replace the stored results by ``study`` with the fingerprints ``done``, results of the current model.
        ``result_inputs``: all inputs they were computed with, if a setting differs by now."""
        self._study, self._done = study, dict(done or {})
        self._sig = None if study is None else core.signature_of(self._inp)
        self._result_inputs = None if study is None else _without_results(result_inputs or self._inp)
        self._derived_cache = None
        self._notify("results")

    @property
    def stale(self) -> list[str]:
        """Names of the stored results that no longer belong to the current inputs (an input or a setting of theirs
        changed): left out of :attr:`results` until :meth:`run` solves them again (or the inputs go back)."""
        return [PART_NAMES[p] for p in self._status()[2]]

    @property
    @_locked
    def results(self) -> Results | None:
        """Results for the current inputs (None if there are none, or an input they depend on has changed).
        Quantities evaluated live (iron losses, torque–speed, efficiency maps, mechanics) follow the current
        operating point, loss data and limits without a new run."""
        study, done, stale = self._status()
        if study is None:
            return None
        key = repr(self._inp)  # live inputs (speed, limits, loss data) change the derived quantities
        if self._derived_cache is None or self._derived_cache[0] != key or self._derived_cache[1] is not study:
            derived = self.derived.evaluate(self._inp, study)
            derived["stale"] = [PART_NAMES[p] for p in stale]
            derived["stale_notice"] = " ".join(filter(None, (
                core.stale_notice([core.PART_NAMES[p] for p in stale]),
                core.field_range_notice(self.type_id, self._study, stale, core.field_range_of(self._inp)))))
            derived["notes"] = "\n".join(filter(None, (derived["stale_notice"], derived["notes"])))
            self._derived_cache = (key, study, Results(study, self.type_id, derived, dict(done)))
        return self._derived_cache[2]

    def metrics(self) -> dict[str, float]:
        """Key figures of the current results as plain numbers with fixed names (optimiser objectives) – see
        :func:`torqueforge.engine.metrics.metrics_of`."""
        from .metrics import metrics_of

        return metrics_of(self)

    @_locked
    def clear_results(self):
        self._study, self._sig, self._done, self._derived_cache = None, None, {}, None
        self._result_inputs = None
        self._notify("results")
        return self

    def _close_femm(self) -> None:
        if self._femm_session is not None:
            try:
                self._femm_session.close()
            except Exception:  # noqa: BLE001,S110 – window may already be closed
                pass
            self._femm_session = None

    def close(self) -> None:
        """Close the FEMM window of the last run (if shown)."""
        self._close_femm()

    def __repr__(self) -> str:
        done = self._valid()[1]
        res = ", ".join(PART_NAMES[p] for p in PARTS if done.get(p)) or "none"
        return f"<TorqueForge {type(self).__name__} {self.type_id} ({self.topology}); results: {res}>"


def _without_results(inputs: dict) -> dict:
    """A copy of ``inputs`` without what tells which results they have."""
    return copy.deepcopy({k: v for k, v in inputs.items() if k not in ("done", "result_inputs")})


def _done_job(value):
    from .execution import Job

    job = Job()
    job._finish(value)
    return job


def workdir_for(name: str) -> str:
    """A work folder of its own for a run (batch: one per session, so FEMM files never collide)."""
    import tempfile

    return tempfile.mkdtemp(prefix=f"tf_{name}_", dir=os.environ.get("TORQUEFORGE_WORKDIR") or None)
