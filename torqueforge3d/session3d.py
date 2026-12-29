"""Axial- and transverse-flux machines without UI: the counterpart of :class:`torqueforge.engine.Session` (no Qt here).

    from torqueforge3d.session3d import AxialSession

    s = AxialSession("double_rotor")
    s.update(slots=12, pole_pairs=5, air_gap=0.8, model="fem3d")
    s.run("static", on_event=print)
    print(s.metrics()["static_torque"])

(or through the registry, without naming this package: ``torqueforge.engine.new_session("axial", "double_rotor")``).

The inputs are those of the project file: the machine's own ones (section ``"afm"`` / ``"tfm"``: topology, stator, rotor,
field model) and the shared TorqueForge ones (winding, materials, operating point, analyses, …; the names are those of
the radial-flux sessions). :meth:`Session3d.schema` lists both. What a run solves, which results belong to the inputs and
the evaluation are :mod:`torqueforge3d.evaluation3d`, the same code the window runs on.

A project keeps all results: the studies with their curves and field pictures, the flux maps, the sweep and the
demagnetisation. After opening it nothing has to be solved again.

3D solutions in parallel, and a run through an asynchronous executor, start child processes: a script needs the usual
``if __name__ == "__main__":``.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import difflib
import re
import threading
import time
import warnings
from collections.abc import Callable
from typing import ClassVar

from torqueforge import core
from torqueforge.engine.execution import (
    CancelToken,
    Event,
    EventHandler,
    Failed,
    Finished,
    Job,
    SyncExecutor,
)
from torqueforge.engine.session import coerce, locked
from torqueforge.femm.settings import ANALYSIS_PARAMS as TF_ANALYSIS_PARAMS
from torqueforge.geometry.catalog import Param
from torqueforge.naming import public_name, unit

from .afm import evaluation as afm_eval
from .afm import params as afm_params
from .afm.evaluation import AfmEvaluation
from .analyses3d import requested_parts
from .evaluation3d import EXTRA_BH, HIDDEN_ANALYSIS_ROWS, LIVE_3D_KEYS, VIS_TYPE, Evaluation3d, plain, shared_sections
from .paramcheck import param_errors
from .results_data import Results3d, metrics_of
from .runs3d import PART_OF_STUDY
from .tfm import evaluation as tfm_eval
from .tfm import params as tfm_params
from .tfm.evaluation import TfmEvaluation

# run(...) names -> tick of the Analyses step (as torqueforge.engine.ANALYSES; the others need iron losses or the 2D FEMM
# model of the radial-flux machines)
ANALYSES = {"static": "run_static", "rotation": "run_rotation", "open_circuit": "run_open_circuit",
            "flux_map": "run_fluxmap", "torque_speed": "run_torque_speed", "demagnetization": "run_demag"}
STATIC_PARAM = next(q for q in TF_ANALYSIS_PARAMS if q.key == "run_static")
# inputs of the shared sections that act on the 3D machine classes (the material groups: MATERIAL_GROUPS of the class)
_SHARED = {
    "winding": ("turns_per_coil", "parallel_paths", "cu_fill", "connection"),
    "resistance": ("rs_mode", "r_phase"),
    "excitation": ("current_peak", "current_angle", "current_max"),  # (the angle: always from the q-axis)
    "temperature": ("cu_temp", "magnet_temp"),
    "operating": ("speed_rpm", "u_dc", "n_max"),
    "calibration": ("cal_bh_stator", "cal_bh_rotor", "cal_br", "cal_rs"),
}
_ANALYSIS_PREFIXES = ("run_fluxmap", "run_torque_speed", "torque_speed_", "ts_", "map_", "run_demag", "demag_")
_COERCIVITY = ("magnet_hcj", "magnet_alpha_hcj", "magnet_knee")  # (live, but the demagnetisation margins need them)


def _plain_text(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")



class Session3d(Evaluation3d):
    """What the sessions of both 3D machine classes have in common; see the module docstring."""

    machine_class = ""  # "axial" | "transverse"
    PROJECT_KEY = ""  # section of the inputs with the machine's own ones
    OWN: ClassVar[dict[str, tuple[Param, ...]]] = {}  # step -> the machine's own inputs
    NAMES: ClassVar[dict[str, str]] = {}  # key of an own input -> its public name (others: the key)
    MATERIALS: tuple[str, ...] = ()  # material groups that apply
    HIDDEN: tuple[str, ...] = ()  # shared inputs that do not
    FEMM: tuple[str, ...] = ()  # FEMM settings that apply
    MESH_PRESETS: ClassVar[dict] = {}
    _module = None  # the evaluation module of the class (assemble, shared_updates)
    _params_module = None

    def __init__(self, type_id: str | None = None):
        self._reset_state()
        self._inp = core.default_inputs(VIS_TYPE)
        self._own = self._own_defaults(self._parse_type(type_id))
        self._template: str | None = None
        self._apply_shared(self._default_updates())
        self._inp[self.PROJECT_KEY] = {}

    def _reset_state(self) -> None:
        self.lock = threading.RLock()  # a run in another thread stores its results while a front end edits
        self._init_results()
        self._observers: list[Callable[[str], None]] = []
        self._running = False
        self._version = 0  # counts the changes of inputs and results (caches)
        self._model_cache: tuple | None = None
        self._results_cache: tuple | None = None
        self._radial: tuple | None = None  # (StudyResult, done, signature) of the radial-flux part of a project
        self._other_results: dict = {}  # results of the other 3D machine class of a project (kept for save)

    # ------------------------------------------------------------------------------------------ class hooks
    @classmethod
    def types(cls) -> dict[str, str]:
        """The topologies of the class: ``{type id: name}``."""
        raise NotImplementedError

    @classmethod
    def _parse_type(cls, type_id: str | None) -> dict:
        """The own inputs a type id stands for."""
        raise NotImplementedError

    @classmethod
    def _own_defaults(cls, chosen: dict) -> dict:
        """The default own inputs of the topology in ``chosen``."""
        d = cls._class_defaults(chosen) | {"run_static": STATIC_PARAM.default}
        return {q.key: d[q.key] for ps in cls.OWN.values() for q in ps}

    @classmethod
    def _class_defaults(cls, chosen: dict) -> dict:
        raise NotImplementedError

    def _default_updates(self) -> list[tuple[str, dict]]:
        """The shared inputs of a new session (winding, operating point) that differ from the radial-flux defaults."""
        raise NotImplementedError

    def _own_changed(self, key: str, old) -> None:
        """Couplings of the machine's own inputs after ``key`` was set (``old``: its former value)."""

    def _after_inputs(self, keys: set[str]) -> None:
        """After the inputs of one call."""

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, inputs: dict, results=None, machine_results: dict | None = None):
        """A session from an inputs dict (:meth:`to_dict`, a project file). ``machine_results``: the results of the 3D
        machine classes of a project (:attr:`torqueforge.project.Project.machine_results`); ``results``: those of its
        radial-flux part (kept for :meth:`save`, not used here)."""
        kind = core.machine_class(inputs)
        if kind != cls.machine_class:
            raise ValueError(f"These are inputs of a machine of the class '{kind}', not '{cls.machine_class}' – "
                             "torqueforge.engine.open_session opens every class.")
        s = cls()
        s._take_inputs(inputs)
        others = dict(machine_results or {})
        failed = s.apply_stored_results(others.pop(cls.PROJECT_KEY, None))
        s._other_results = others
        if failed:
            warnings.warn(f"Results not restored (run again): {', '.join(failed)}.", UserWarning, stacklevel=2)
        if results is not None and s._inp.get("done"):
            s._radial = (results, dict(s._inp["done"]), core.signature_of(s._inp))
        return s

    from_inputs = from_dict

    def _take_inputs(self, inputs: dict) -> None:
        inp = core.complete(inputs)
        src = inputs.get("excitation") or {}
        # (the currents as given: from a current density they would follow with the slots of the radial-flux machine)
        inp["excitation"].update({k: float(src[k]) for k in ("current_peak", "current_max") if k in src})
        inp["excitation"].update(current_drive="current", current_max_drive="current")
        sec = dict(inp.get(self.PROJECT_KEY) or {})
        stored = self.stored_params(dict(sec.pop("params", None) or {}))
        own = self._own_defaults(stored)
        self._own = own | {k: v for k, v in stored.items() if k in own}
        self._template = sec.pop("template", None)
        inp[self.PROJECT_KEY] = sec  # (the view settings)
        self._inp = inp
        if src.get("angle_ref") == "phase_a":  # φ relative to phase A: γ with the coils of this machine
            exc = inp["excitation"]
            exc.update(angle_ref="phase_a", phase_angle=float(src.get("phase_angle", 0.0)))
            exc.update(angle_ref="dq", current_angle=self.params()["gamma"])

    @locked
    def to_dict(self) -> dict:
        """All inputs as plain data (a copy), without the results – rebuilds the session with :meth:`from_dict` in any
        process, and with ``torqueforge.engine.open_session`` whatever its class."""
        out = copy.deepcopy(self._inp)
        out["done"] = {}
        out[self.PROJECT_KEY] = out.get(self.PROJECT_KEY, {}) | self._own_section()
        out["afm"] = dict(out.get("afm") or {}) | {"machine_class": self.machine_class}
        return out

    def _own_section(self) -> dict:
        return {"params": plain(self._own)}

    @property
    def inputs(self) -> dict:
        """All inputs as plain data (:meth:`to_dict`)."""
        return self.to_dict()

    @classmethod
    def load(cls, path: str):
        """A session from a project file with its stored results."""
        from torqueforge.project import load as load_project

        project = load_project(path)
        for w in project.warnings:
            warnings.warn(w, UserWarning, stacklevel=2)
        return cls.from_dict(project.inputs, project.results, project.machine_results)

    @locked
    def save(self, path: str) -> str:
        """Save inputs and results as a project file, as the window does (the suffix is added if missing)."""
        from torqueforge.project import SUFFIX
        from torqueforge.project import save as save_project

        if not path.lower().endswith(SUFFIX):
            path += SUFFIX
        inputs = self.to_dict()
        radial = None
        if self._radial is not None and self._radial[2] == core.signature_of(self._inp):
            radial, inputs["done"] = self._radial[0], dict(self._radial[1])
        save_project(path, inputs, radial, self._other_results | {self.PROJECT_KEY: self.stored_results()})
        return path

    @locked
    def copy(self):
        """An independent copy (inputs and results)."""
        s = type(self).__new__(type(self))
        s._reset_state()
        s._inp, s._own, s._template = copy.deepcopy(self._inp), dict(self._own), self._template
        s.results_by_study = dict(self.results_by_study)
        s._run_params = copy.deepcopy(self._run_params)
        s.extras, s.extras_seconds = dict(self.extras), dict(self.extras_seconds)
        s.extras_models, s._radial = dict(self.extras_models), self._radial
        s._other_results = dict(self._other_results)
        return s

    # ------------------------------------------------------------------------------------------ observers
    def subscribe(self, fn: Callable[[str], None]) -> Callable[[], None]:
        """Call ``fn(what)`` after every change: ``"inputs"`` or ``"results"``. Returns the unsubscribe function."""
        self._observers.append(fn)
        return lambda: self._observers.remove(fn) if fn in self._observers else None

    def _notify(self, what: str) -> None:
        with self.lock:
            self._version += 1
        for fn in list(self._observers):
            fn(what)

    # ------------------------------------------------------------------------------------------ inputs
    @property
    def type_id(self) -> str:
        raise NotImplementedError

    @property
    def topology(self) -> str:
        return self.types()[self.type_id]

    @classmethod
    def _sections(cls) -> dict[str, tuple[Param, ...]]:
        """Section -> its inputs: the machine's own steps, then the shared sections with what applies here."""
        if cls not in _SECTIONS:
            _SECTIONS[cls] = cls._make_sections()
        return _SECTIONS[cls]

    @classmethod
    def _make_sections(cls) -> dict[str, tuple[Param, ...]]:
        out = {k: ps for k, ps in cls.OWN.items() if k != "analyses"}
        for name, ps in core.section_params(VIS_TYPE).items():
            if name.startswith("materials."):
                if name.split(".", 1)[1] not in cls.MATERIALS:
                    continue
                unused = (set(LIVE_3D_KEYS) - set(_COERCIVITY)) | set(cls.HIDDEN) | {
                    "mech_yield", "mech_E_iron", "mech_magnet"}
                keep = [cls._with_extra_bh(q) for q in ps if q.key not in unused]
            elif name == "analyses":
                keep = [q for q in ps if q.key in ("run_rotation", "steps_per_60", "run_open_circuit", "oc_steps_per_60")
                        or (q.key.startswith(_ANALYSIS_PREFIXES) and q.key not in HIDDEN_ANALYSIS_ROWS
                            and q.key != "map_add_f")]
            else:
                keys = cls.FEMM if name == "femm" else _SHARED.get(name, ())
                keep = [q for q in ps if q.key in keys and q.key not in cls.HIDDEN]
            if keep:
                out[name] = (cls.OWN["analyses"] if name == "analyses" else ()) + tuple(keep)
        return out

    @staticmethod
    def _with_extra_bh(q: Param) -> Param:
        """The B–H curves the 3D models accept besides the lamination database."""
        if q.key not in ("stator_bh", "rotor_bh"):
            return q
        have = {c for c, _ in q.choices}
        return dataclasses.replace(q, choices=(*q.choices, *((n, n) for n in EXTRA_BH if n not in have)))

    def _is_own(self, section: str, key: str) -> bool:
        return key in self._own and any(q.key == key for q in self.OWN.get(section, ()))

    def _name(self, section: str, q: Param) -> str:
        return self.NAMES.get(q.key, q.key) if self._is_own(section, q.key) else public_name(q.key)

    def _values(self, section: str) -> dict:
        """The value dict that holds the shared inputs of ``section``."""
        return core.section_values(self._inp, section)

    def sections(self) -> list[str]:
        return list(self._sections())

    def keys(self, section: str | None = None) -> list[str]:
        """Names of the inputs of a section (all sections if None), in the order of the steps."""
        secs = self._sections()
        if section is not None:
            section = self._full_section(section, secs)
            return [self._name(section, q) for q in secs[section]]
        return [self._name(s, q) for s, ps in secs.items() for q in ps]

    def values(self, section: str | None = None) -> dict:
        """``{name: value}`` of every input (of one section if given)."""
        return {n: self.get(n, section) for n in self.keys(section)}

    @staticmethod
    def _full_section(section: str, secs: dict) -> str:
        for s in (section, f"materials.{section}"):
            if s in secs:
                return s
        raise ValueError(f"Unknown section '{section}'. Sections: {', '.join(secs)}")

    def _find(self, name: str, section: str | None = None) -> tuple[str, Param]:
        """``(section, param)`` of an input by its public name or its storage key."""
        secs = self._sections()
        if section is not None:
            full = self._full_section(section, secs)
            secs = {full: secs[full]}
        for by_name in (True, False):  # (the public name wins over a storage key)
            for s, ps in secs.items():
                for q in ps:
                    if name == (self._name(s, q) if by_name else q.key):
                        return s, q
        names = [self._name(s, q) for s, ps in secs.items() for q in ps]
        close = difflib.get_close_matches(str(name), names, n=4, cutoff=0.6)
        where = f"section '{section}' of the" if section is not None else "the"
        raise KeyError(f"'{name}' is not an input of {where} {self.machine_class}-flux model"
                       + (f" – did you mean {', '.join(close)}?" if close else ".") + " See keys() for all inputs.")

    def describe(self, name: str, section: str | None = None) -> dict:
        """Everything about an input, as :meth:`torqueforge.engine.Session.describe`; ``default``: its value in a new
        session of this topology."""
        sec, q = self._find(name, section)
        own = self._is_own(sec, q.key)
        return {"name": self._name(sec, q), "key": q.key, "section": sec, "label": q.label, "unit": unit(q),
                "kind": q.kind, "value": self.get(name, section), "default": self._default(sec, q, own),
                "minimum": q.minimum, "maximum": q.maximum, "choices": dict(q.choices) if q.choices else None,
                "active": self._active(sec, q, own), "help": _plain_text(q.help or "")}

    def schema(self) -> list[dict]:
        """Every input as :meth:`describe` gives it, section by section. JSON-serialisable (the choices as lists)."""
        out = []
        for sec, ps in self._sections().items():
            for q in ps:
                d = self.describe(q.key, sec)
                d["choices"] = None if d["choices"] is None else [[k, v] for k, v in d["choices"].items()]
                out.append(d)
        return out

    def _default(self, section: str, q: Param, own: bool):
        key = (type(self), self.type_id)
        if key not in _DEFAULTS:
            _DEFAULTS[key] = type(self)(self.type_id)
        s = _DEFAULTS[key]
        return s._own[q.key] if own else s._values(section).get(q.key)

    def _active(self, section: str, q: Param, own: bool) -> bool:
        """Whether the input has an effect for the current values."""
        if own and q.key in (self._params_module.MESH3D_KEYS):
            return True  # (greyed under a preset in the window: setting one makes the mesh custom)
        if q.visible is None:
            return True
        if own:
            vals = self._own
        elif section == "analyses":
            vals = self.analysis_values()
        elif section.startswith("materials.") or section == "calibration":
            vals = core.material_values(self._inp)
        else:
            vals = self._values(section)
        try:
            return bool(q.visible(vals | {"type_id": VIS_TYPE, "flux3d": True}))
        except Exception:  # noqa: BLE001 – a condition on an input this class does not have
            return True

    def get(self, name: str, section: str | None = None):
        """Value of an input by its name."""
        sec, q = self._find(name, section)
        return self._own[q.key] if self._is_own(sec, q.key) else self._values(sec).get(q.key)

    def set(self, name: str, value, section: str | None = None):
        """Set an input by its name, with the couplings of the inputs. Returns the session (calls can be chained)."""
        return self.update({name: value}, section)

    @locked
    def update(self, values: dict | None = None, section: str | None = None, **kw):
        """Set several inputs: ``update({"air_gap": 0.8, "slots": 12})`` or ``update(air_gap=0.8)``; ``section``
        restricts the names to one section. All or nothing."""
        with self._atomic():
            keys = set()
            for name, value in {**(values or {}), **kw}.items():
                sec, q = self._find(name, section)
                self._set_one(sec, q, coerce(q, value, name))
                keys.add(q.key)
            self._after_inputs(keys)
        self._notify("inputs")
        return self

    @contextlib.contextmanager
    def _atomic(self):
        """An input that is refused leaves the session as it was before the call."""
        saved = copy.deepcopy(self._inp), dict(self._own), self._template
        try:
            yield
        except BaseException:
            self._inp, self._own, self._template = saved
            raise

    def _set_one(self, section: str, q: Param, value) -> None:
        key = q.key
        if self._is_own(section, key):
            old, self._own[key] = self._own[key], value
            if key == "mesh3d_quality":  # a preset: its values into the mesh inputs (custom keeps them)
                self._own.update(self.MESH_PRESETS.get(value) or {})
            elif key in self._params_module.MESH3D_KEYS and value != old:
                self._own["mesh3d_quality"] = "custom"
            self._own_changed(key, old)
            return
        if section == "temperature":
            core.sync_temperatures(self._inp, {key: value})
            return
        self._values(section)[key] = value
        if section.startswith("materials.") and key.endswith("_steel"):  # a grade brings its stacking factor
            k_s = core.lamination_stacking(value)
            if k_s is not None:
                self._values(section)[key[:-len("steel")] + "stacking"] = k_s

    def _apply_shared(self, updates: list[tuple[str, dict]]) -> None:
        """Write ``(section, values)`` of ``shared_updates`` into the inputs (keys a section does not have: ignored)."""
        for section, values in updates:
            targets = self._inp["materials"].values() if section == "materials" else [self._inp[section]]
            for d in targets:
                d.update({k: values[k] for k in d if k in values})
        core.sync_temperatures(self._inp, self._inp["temperature"])

    @locked
    def set_params(self, values: dict):
        """Take over machine parameters as the study functions use them (``default_params``, ``template`` …: own and
        shared ones in one dict). Returns the session."""
        v = self.stored_params(dict(values))
        with self._atomic():
            self._own.update({k: v[k] for k in self._own if k in v})
            self._template = v.get("template")
            self._apply_shared(self._module.shared_updates(v))
        self._notify("inputs")
        return self

    @locked
    def replace_inputs(self, inputs: dict) -> None:
        """Take over a complete inputs dict; the stored results stay and count where they still belong."""
        if core.machine_class(inputs) != self.machine_class:
            raise ValueError(f"replace_inputs: these are not the inputs of a machine of the class {self.machine_class}.")
        self._take_inputs(inputs)
        self._notify("inputs")

    @locked
    def params(self) -> dict:
        """All machine parameters as the study functions take them (the current angle resolved)."""
        return self._module.assemble(dict(self._own), shared_sections(self._inp))

    def analysis_values(self) -> dict:
        return dict(self._inp["analyses"]) | {"n_max": self._inp["operating"]["n_max"], "run_mech": False}

    # ------------------------------------------------------------------------------------------ geometry and checks
    @locked
    def _built(self) -> tuple:
        """``(model, errors)`` of the current inputs."""
        if self._model_cache is None or self._model_cache[0] != self._version:
            self._model_cache = (self._version, self.build(self.params()))
        return self._model_cache[1]

    @property
    def model(self):
        """The geometry model of the current inputs (None: invalid, see :meth:`check`)."""
        return self._built()[0]

    def machine(self):
        """The geometry: ``AfmModel`` (layers, coils, symmetry) or ``TfmModel`` (one pole pair of one phase)."""
        m, errors = self._built()
        if m is None:
            raise ValueError("The geometry cannot be built: " + " ".join(errors))
        return m

    @property
    def valid(self) -> bool:
        """True if the geometry can be built."""
        return self._built()[0] is not None

    @locked
    def check(self) -> list[str]:
        """Problems of the inputs (empty list: ready to run)."""
        out = []
        for sec, ps in self._sections().items():
            shared = [q for q in ps if not self._is_own(sec, q.key)]  # (the own ones: part of the class's check)
            out += param_errors(self._values(sec), shared) if shared else []
        out += [e for e in self._built()[1] if e not in out]
        if not out:
            cu = self.copper()
            if cu["error"]:
                out.append(f"Phase resistance: {cu['error']}")
        return out

    # ------------------------------------------------------------------------------------------ analyses
    @locked
    def select_analyses(self, *analyses: str) -> None:
        """Tick exactly these analyses (names of :data:`ANALYSES`), untick all others."""
        unknown = [a for a in analyses if a not in ANALYSES]
        if unknown:
            raise ValueError(f"Unknown analyses {unknown} for a machine of the class {self.machine_class}; known: "
                             f"{', '.join(ANALYSES)}")
        for name, tick in ANALYSES.items():
            (self._own if tick in self._own else self._inp["analyses"])[tick] = name in analyses
        self._notify("inputs")

    def _jobs(self, p: dict, force: bool) -> list[tuple]:
        if not force:
            return self.pending_jobs(p)
        parts = requested_parts(self.plan(p))
        return ([(s, m, n) for s, n in self.ticked_studies(p) for m in self.field_models(p)]
                + ([("extras", self.backend_solver(p), parts)] if parts else []))

    @locked
    def pending(self, force: bool = False) -> list[str]:
        """The parts a run would solve now: ticked and not stored for the current inputs."""
        return list(self._part_names(self._jobs(self.params(), force)))

    def run(self, *analyses: str, force: bool = False, femm_window: bool | None = None, processes: int | None = None,
            progress: Callable[[str], None] | None = None, workdir: str | None = None,
            on_event: EventHandler | None = None, executor=None, cancel: CancelToken | None = None):
        """Solve the ticked analyses (or exactly ``analyses``, see :data:`ANALYSES`) that are missing for the current
        inputs and return :attr:`results` – or, with an asynchronous ``executor`` (``ThreadExecutor``), a ``Job`` at
        once. The arguments are those of :meth:`torqueforge.engine.Session.run`; ``processes``: FEMM processes of the
        2.5D slices (the 3D ones: the input ``processes_3d``); ``workdir`` is not used (the FEMM files of the slices
        have names of their own).

        With an executor or a ``cancel`` token the 3D solutions run in a child process, which a cancel ends at once;
        else in the calling process. A run that is stopped or fails keeps the analyses it had finished."""
        with self.lock:
            if self._running:
                raise RuntimeError("This session is running already.")
            if analyses:
                self.select_analyses(*analyses)
            problems = [e for e in self.check() if not e.startswith("Phase resistance")]
            if problems:
                raise ValueError("The model cannot be solved: " + " ".join(problems))
            p = self.params()
            if not self.anything_ticked(p):
                raise ValueError("Select at least one analysis (select_analyses(...) or run('static', ...)).")
            jobs = self._jobs(p, force)
            if not jobs:
                if executor is None or isinstance(executor, SyncExecutor):
                    return self.results
                return _done_job(self.results)
            if processes is not None and "instances" in p:
                p["instances"] = int(processes)
            if femm_window is not None and "headless" in p:
                p["headless"] = not femm_window
            self.start_run(p)
            work = self.start_jobs(p, jobs)
            self._running = True
        parts = self._part_names(jobs)
        separate = cancel is not None or not (executor is None or isinstance(executor, SyncExecutor))

        def emit(e: Event) -> None:
            if progress is not None and hasattr(e, "text"):
                progress(e.text)
            if on_event is not None:
                on_event(e)

        def store(study: str, solver: str, result) -> None:
            with self.lock:
                self.store_result(study, solver, result, p)
            self._notify("results")

        def solve(token: CancelToken):
            start = time.perf_counter()
            client = self.new_client() if separate else None
            try:
                self.solve_jobs(work, p, client, emit, token, store)
            except BaseException as e:
                emit(Failed(str(e), cancelled=token.cancelled))
                raise
            finally:
                self._running = False
                if client is not None:
                    client.close()
            emit(Finished(parts, time.perf_counter() - start, self._femm_processes(jobs, p)))
            return self.results

        try:
            return (executor or SyncExecutor()).submit(solve, cancel)
        except BaseException:
            self._running = False
            raise

    # ------------------------------------------------------------------------------------------ results
    # (Evaluation3d keeps the study results under the name ``results``; a session's ``results`` are the evaluated ones)
    @property
    @locked
    def results(self) -> Results3d | None:
        """Results for the current inputs (None if there are none): the studies, flux maps, sweep and demagnetisation
        that belong to them, and what is evaluated live from these (torque–speed, resistance, masses, induced voltage at
        the current speed)."""
        if self._results_cache is None or self._results_cache[0] != self._version:
            ctx = self.results_context()
            empty = not ctx["summaries"] and ctx["extras"] is None
            self._results_cache = (self._version, None if empty else Results3d(self, ctx))
        return self._results_cache[1]

    @property
    @locked
    def stored(self) -> tuple:
        """``(studies, further analyses)`` – everything stored, current or not."""
        return dict(self.results_by_study), self.extras_object()

    @property
    @locked
    def stale(self) -> list[str]:
        """Names of the stored results that no longer belong to the current inputs."""
        return self.stale_names()

    @locked
    def metrics(self) -> dict[str, float]:
        """Key figures of the current results as plain numbers with fixed names – see
        :func:`torqueforge3d.results_data.metrics_of`."""
        r = self.results
        return {} if r is None else metrics_of(r)

    @locked
    def clear_results(self):
        self._init_results()
        self._radial, self._other_results = None, {}
        self._notify("results")
        return self

    def close(self) -> None:
        """Nothing stays open after a run (as :meth:`torqueforge.engine.Session.close`)."""

    def __repr__(self) -> str:
        have = [PART_OF_STUDY.get(s, s) for s in dict.fromkeys(s for s, _m in self.results_by_study)]
        have += list(self.extras)
        return (f"<TorqueForge {type(self).__name__} {self.type_id} ({self.topology}); results: "
                f"{', '.join(have) or 'none'}>")


_SECTIONS: dict = {}  # class -> its sections (they do not depend on the values)
_DEFAULTS: dict = {}  # (class, type id) -> a new session (the defaults of describe)


def _done_job(value) -> Job:
    job = Job()
    job._finish(value)
    return job


# ---------------------------------------------------------------------------------------------- axial flux
class AxialSession(AfmEvaluation, Session3d):
    """An axial-flux machine. ``AxialSession(type_id)``: the topology ("sssr", "double_rotor", "double_stator",
    "multistack")."""

    machine_class = "axial"
    PROJECT_KEY = afm_eval.PROJECT_KEY
    OWN: ClassVar = {"topology": afm_params.TOPOLOGY_PARAMS, "stator": afm_params.STATOR_PARAMS,
           "rotor": afm_params.ROTOR_PARAMS, "model": afm_params.SOLVER_PARAMS, "analyses": (STATIC_PARAM,)}
    NAMES: ClassVar = {"rotor_core": "inner_rotor_core", "n_stators": "stator_discs", "N_slot": "slots", "R_o": "outer_radius",
             "R_i": "inner_radius", "g": "air_gap", "b_s": "slot_width", "h_s": "slot_depth",
             "h_s0": "tooth_shoe_height", "b_s0": "slot_opening_width", "h_sy": "stator_yoke_height",
             "tooth_skew": "tooth_skew_angle", "tooth_fillet": "tooth_corner_radius", "Zp": "pole_pairs",
             "h_m": "magnet_thickness", "alpha_m": "magnet_arc_ratio", "h_ry": "rotor_yoke_height",
             "h_rc": "inner_rotor_core_height", "h_mt": "through_magnet_thickness",
             "magnet_focus": "magnet_side_focal_point", "magnet_skew": "magnet_skew_angle",
             "mag_overhang_i": "magnet_overhang_inside", "mag_overhang_o": "magnet_overhang_outside",
             "solver": "model", "n_slices": "slices", "mesh3d_quality": "mesh_3d_quality",
             "mesh3d": "mesh_3d_element_size", "mesh3d_gap_layers": "mesh_3d_gap_layers",
             "mesh3d_dz": "mesh_3d_prism_height", "processes3d": "processes_3d", "end_space": "outer_air_space"}
    MATERIALS = afm_eval.MATERIAL_GROUPS
    HIDDEN = afm_eval.HIDDEN_ROWS
    FEMM = ("rotor_angle", "mesh", "precision", "min_angle", "field_solver", "run_mode", "instances_mode",
            "instances")
    MESH_PRESETS = afm_params.MESH3D_PRESETS
    _module = afm_eval
    _params_module = afm_params

    @classmethod
    def types(cls) -> dict[str, str]:
        return dict(afm_params.TOPOLOGIES)

    @classmethod
    def _parse_type(cls, type_id: str | None) -> dict:
        type_id = type_id or "sssr"
        if type_id not in cls.types():
            raise ValueError(f"Unknown axial-flux topology '{type_id}'. Known: {', '.join(cls.types())}")
        return {"topology": type_id}

    @classmethod
    def _class_defaults(cls, chosen: dict) -> dict:
        return afm_params.default_params(chosen.get("topology") or "sssr")

    def _default_updates(self) -> list[tuple[str, dict]]:
        d = afm_params.default_params()
        return afm_eval.shared_updates({k: d[k] for k in ("turns", "parallel_paths", "fill_factor", "current", "gamma",
                                                          "speed")} | {"current_max": d["current"]})

    @property
    def type_id(self) -> str:
        return self._own["topology"]

    def _after_inputs(self, keys: set[str]) -> None:
        """Parallel paths must share the coils of a phase: refused when set, fitted after a new slot / pole number."""
        if not keys & {"parallel_paths", "N_slot", "Zp"}:
            return
        try:
            options = afm_params.parallel_paths(self._own)
        except Exception:  # noqa: BLE001 – no symmetric winding: reported by check()
            return
        a = int(self._inp["winding"]["parallel_paths"])
        if a in options:
            return
        if "parallel_paths" in keys:
            raise ValueError(f"parallel_paths: {a} is not possible for {self._own['N_slot']} slots / "
                             f"{2 * self._own['Zp']} poles; options: {options}")
        new = max((x for x in options if x <= a), default=1)
        self._inp["winding"]["parallel_paths"] = new
        warnings.warn(f"parallel_paths: a = {a} is not possible for {self._own['N_slot']} slots / "
                      f"{2 * self._own['Zp']} poles – set to a = {new}", UserWarning, stacklevel=4)


# ---------------------------------------------------------------------------------------------- transverse flux
class TransverseSession(TfmEvaluation, Session3d):
    """A transverse-flux machine. ``TransverseSession(type_id)``: stator side and core as in "is_ui" (inner stator,
    UI-core) or "os_cp" (outer stator, claw pole); see :meth:`types`."""

    machine_class = "transverse"
    PROJECT_KEY = tfm_eval.PROJECT_KEY
    OWN: ClassVar = {"topology": tfm_params.TOPOLOGY_PARAMS, "stator": tfm_eval.STATOR_FORM_PARAMS,
           "rotor": tfm_eval.ROTOR_FORM_PARAMS, "model": tfm_eval.SOLVER_PARAMS, "analyses": (STATIC_PARAM,)}
    NAMES: ClassVar = {"core": "stator_core", "p": "pole_pairs", "D_g": "air_gap_diameter", "g": "air_gap",
             "L_ph": "phase_length", "h_win": "coil_window_height", "h_back": "stator_yoke_height",
             "coil_clear": "coil_clearance", "h_pole": "pole_height", "b_leg": "leg_width", "b_tip": "pole_tip_width",
             "h_tip": "pole_tip_height", "c_back": "back_chamfer_axial", "c_back_r": "back_chamfer_radial",
             "alpha_U": "core_width_ratio", "alpha_I": "i_core_width_ratio", "b_mid": "middle_leg_width",
             "L_I": "i_core_length", "L_I_top": "i_core_length_at_coil", "h_I": "i_core_height",
             "h_claw": "claw_thickness", "t_wall": "side_wall_thickness", "l_claw": "claw_length",
             "alpha_root": "claw_root_width_ratio", "alpha_tip": "claw_tip_width_ratio",
             "h_cut": "cut_height", "alpha_cut": "cut_width_ratio", "alpha_cut_top": "cut_top_width_ratio",
             "t_disc": "disc_thickness", "h_tooth": "tooth_height", "alpha_t": "tooth_width_ratio",
             "h_slot": "slot_bottom_depth", "alpha_slot": "slot_bottom_width_ratio", "h_m": "magnet_thickness",
             "alpha_m": "magnet_arc_ratio", "alpha_fc": "magnet_width_ratio", "l_m": "magnet_length",
             "z_m": "magnet_row_position", "l_mid": "middle_magnet_length", "h_ry": "rotor_yoke_height",
             "L_r": "rotor_length", "mesh3d_quality": "mesh_3d_quality", "mesh3d": "mesh_3d_element_size",
             "mesh3d_gap_layers": "mesh_3d_gap_layers", "mesh3d_dr": "mesh_3d_prism_height",
             "processes3d": "processes_3d", "end_space": "axial_air_space", "air_space": "radial_air_space"}
    MATERIALS = tfm_eval.MATERIAL_GROUPS
    HIDDEN = (*tfm_eval.HIDDEN_ROWS, "parallel_paths")  # (one hoop coil per phase)
    FEMM = ("rotor_angle",)
    MESH_PRESETS = tfm_params.MESH3D_PRESETS
    _module = tfm_eval
    _params_module = tfm_params

    @classmethod
    def types(cls) -> dict[str, str]:
        return {f"{prefix}_{core_}": f"{tfm_params.CORE_LABEL[core_]}, {tfm_params.SIDE_LABEL[side]}"
                for core_, _ in tfm_params.CORES for prefix, side in _SIDES.items()}

    @classmethod
    def _parse_type(cls, type_id: str | None) -> dict:
        type_id = type_id or "is_ui"
        if type_id not in cls.types():
            raise ValueError(f"Unknown transverse-flux topology '{type_id}'. Known: {', '.join(cls.types())}")
        side, core_ = type_id.split("_", 1)
        return {"core": core_, "stator_side": _SIDES[side]}

    @classmethod
    def _class_defaults(cls, chosen: dict) -> dict:
        return tfm_params.default_params(chosen.get("core") or "ui", chosen.get("stator_side") or "inner")

    def _default_updates(self) -> list[tuple[str, dict]]:
        return [*tfm_eval.operating_defaults(), ("materials", {"magnet": tfm_params.default_params()["magnet"]})]

    @property
    def type_id(self) -> str:
        side = next(k for k, v in _SIDES.items() if v == self._own["stator_side"])
        return f"{side}_{self._own['core']}"

    def _own_changed(self, key: str, old) -> None:
        if key == "core" and self._own["core"] != old:  # its stator and rotor, the main dimensions kept
            d = tfm_eval.core_change(self._own["core"], self._own["stator_side"], self._own)
            self._own.update({q.key: d[q.key] for s in ("stator", "rotor") for q in self.OWN[s]})
        if key in ("core", "stator_side", "rotor_type") and self._own[key] != old:
            self._template = None

    @locked
    def load_template(self, key: str, fitted: bool = True):
        """A reference machine of Kaiser et al. (2023): all its inputs; the results then compare with its published
        ones. ``fitted``: with the inner dimensions fitted to them."""
        if key not in dict(tfm_params.TEMPLATES):
            raise ValueError(f"Unknown reference machine '{key}'. Known: {', '.join(dict(tfm_params.TEMPLATES))}")
        return self.set_params(tfm_eval.reference_machine(key, fitted) | {"template": key})

    @locked
    def params(self) -> dict:
        return tfm_eval.assemble(dict(self._own), shared_sections(self._inp), self._template)

    def _own_section(self) -> dict:
        return super()._own_section() | {"template": self._template}


_SIDES = {"is": "inner", "os": "outer"}  # prefix of a type id -> side of the stator
