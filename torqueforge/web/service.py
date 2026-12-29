"""The sessions of the web front end: everything a page can do, as plain data and without HTTP.

One :class:`WebSession` per page, with one lock. Every access to its inputs or results takes the lock; a run holds it
only while it is prepared (the inputs are copied into its ``RunSpec``) and while its results are merged. So inputs can
be edited during a run: the results are stored for the inputs they were solved with (``Session.apply_run``).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import importlib
import importlib.util
import math
import os
import re
import secrets
import shutil
import threading
import time
import traceback
import warnings
import zipfile

from .. import core
from ..engine import (
    MACHINE_CLASSES,
    Failed,
    Finished,
    MachineSession,
    PartProgress,
    Progress,
    Session,
    ThreadExecutor,
    coerce,
    machine_types,
    new_session,
    session_class,
)
from ..engine.session import workdir_for
from ..femm.settings import MATERIAL_GROUPS
from .charts import charts_of, figures_of
from .drawing import drawing_of, views_of

MAX_SESSIONS = 16
MAX_EVENTS = 1000  # kept per run (older ones are dropped; the state of the run holds the sums)
MAX_UNPACKED = 4 << 30  # [bytes] content of an uploaded project file

CLASS_TITLES = {"radial": "Radial flux", "axial": "Axial flux", "transverse": "Transverse flux"}

# the steps of the form and their sections, as the tabs of the desktop program (a class shows the sections it has)
STEPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Geometry", (("topology", "Topology"), ("stator", "Stator"), ("rotor", "Rotor"))),
    ("Windings", (("winding", "Stator winding"), ("resistance", "Resistance"))),
    ("Materials", tuple((f"materials.{g.id}", g.title) for g in MATERIAL_GROUPS if g.params)),
    ("Operating Point", (("operating", "Speed and voltage"), ("excitation", "Stator current"),
                         ("field", "Field winding"), ("temperature", "Temperatures"),
                         ("load_profile", "Load profile"))),
    ("Cooling", (("cooling", "Cooling"),)),
    ("Analyses", (("analyses", "Analyses"),)),
    ("Loss Models", (("losses", "Loss models"),)),
    ("Calibration", (("calibration", "Calibration"),)),
    ("Field model", (("model", "Field model"), ("femm", "Rotor position and solver"))),
)
# radial flux: only the FEMM model; transverse flux: no FEMM, the section holds the rotor position
STEP_TITLES = {"radial": {"Field model": "Solver"}}
SECTION_TITLES = {"radial": {"femm": "Model, mesh and solver"}, "transverse": {"femm": "Rotor position"}}
_HIDDEN = {("femm", "femm_window")}  # runs of the server never show the FEMM window
# inputs of the 2.5D slices (FEMM), without effect in an axial-flux machine that is solved in 3D only
_SLICES_ONLY = {"mesh_quality", "solver_precision", "mesh_min_angle", "femm_processes_mode", "femm_processes"}


class ServiceError(Exception):
    """A request that cannot be done: ``status`` (HTTP), the message for the user and – for a refused input – its
    ``name``."""

    def __init__(self, status: int, message: str, name: str | None = None):
        super().__init__(message)
        self.status, self.name = status, name


def _message(e: BaseException) -> str:
    return str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e) or type(e).__name__


# ---------------------------------------------------------------------------------------------- notices
class Notices:
    """What the engine says with ``warnings.warn`` (e.g. a coil span that had to change), collected per thread.

    ``warnings.catch_warnings`` swaps the state of the whole process and is not usable with several threads; this
    installs one hook for the life of the server that hands a warning to the thread that caused it."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._before = None

    def install(self) -> None:
        self._before = (warnings.showwarning, warnings.filters[:])
        previous = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            found = getattr(self._local, "found", None)
            if found is not None and issubclass(category, UserWarning):
                if str(message) not in found:
                    found.append(str(message))
            else:
                previous(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        warnings.simplefilter("always", UserWarning)

    def uninstall(self) -> None:
        if self._before is not None:
            warnings.showwarning, warnings.filters[:] = self._before
            self._before = None

    @contextlib.contextmanager
    def collect(self):
        self._local.found = found = []
        try:
            yield found
        finally:
            self._local.found = None


# ---------------------------------------------------------------------------------------------- session and run
class Run:
    """The events and the state of one run, for pages that ask for them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: collections.deque = collections.deque(maxlen=MAX_EVENTS)
        self._seq = 0
        self._parts: dict[str, list[int]] = {}
        self._text = ""
        self._start, self._end = time.monotonic(), None
        self.job = None

    def on_event(self, e) -> None:
        if isinstance(e, Progress):
            self._add({"type": "progress", "text": e.text})
        elif isinstance(e, PartProgress):
            self._add({"type": "part", "part": e.part, "done": e.done, "total": e.total})
        elif isinstance(e, Finished):
            self._add({"type": "finished", "parts": list(e.parts), "elapsed": e.elapsed, "instances": e.instances})
        elif isinstance(e, Failed):
            self._add({"type": "failed", "message": e.message, "cancelled": e.cancelled})

    def _add(self, event: dict) -> None:
        with self._lock:
            self._seq += 1
            self._events.append({"seq": self._seq} | event)
            if event["type"] == "progress":
                self._text = event["text"]
            elif event["type"] == "part":
                self._parts[event["part"]] = [event["done"], event["total"]]
            elif event["type"] in ("finished", "failed"):
                self._end = time.monotonic()
                if event["type"] == "finished":  # (a 3D study reports a position when it starts it)
                    self._parts = {p: [n, n] for p, (_d, n) in self._parts.items()}

    @property
    def running(self) -> bool:
        return self.job is not None and not self.job.done

    def to_dict(self, after: int = 0) -> dict:
        running, error = self.running, ""
        if running:
            state = "running"
        else:
            try:
                self.job.result(0)
                state = "done"
            except Exception as e:  # noqa: BLE001 – the error of the run, for the page
                state, error = ("cancelled", "") if self.job.cancel_token.cancelled else ("failed", _message(e))
        with self._lock:
            return {"state": state, "error": error, "text": self._text,
                    "stopping": running and self.job.cancel_token.cancelled,
                    "parts": [{"part": p, "title": part_title(p), "done": d, "total": n}
                              for p, (d, n) in self._parts.items()],
                    "elapsed": round((self._end or time.monotonic()) - self._start, 2), "last": self._seq,
                    "events": [e for e in self._events if e["seq"] > after]}


class _RunExecutor(ThreadExecutor):
    """A thread per run; ``cleanup`` is called when the run has ended, whatever its outcome."""

    def __init__(self, cleanup):
        super().__init__("torqueforge web run")
        self.cleanup, self.submitted = cleanup, False

    def submit(self, work, cancel=None):
        def guarded(token):
            try:
                return work(token)
            finally:
                self.cleanup()

        job = super().submit(guarded, cancel)
        self.submitted = True
        return job


class WebSession:
    """The session of one page: its machine, its last run and the lock of both."""

    def __init__(self, service: Service):
        self.service = service
        self.id = secrets.token_urlsafe(18)
        self.used = time.monotonic()
        self.revision = 0  # counts the changes of the inputs
        self.run: Run | None = None
        self._lock = threading.RLock()  # which machine this is; taken before the lock of the machine
        self._machine: MachineSession = Session()
        self._others: dict[str, MachineSession] = {}  # the machines of the classes used before

    @contextlib.contextmanager
    def _locked(self):
        with self._lock, self._machine.lock:
            yield self._machine

    @property
    def running(self) -> bool:
        return self.run is not None and self.run.running

    # -------------------------------------------------------------------------------------- inputs
    def state(self) -> dict:
        """Everything a page needs to build itself."""
        with self._locked() as s:
            return {"class": s.machine_class, "type": s.type_id, "topology": s.topology, "revision": self.revision,
                    "steps": steps_of(s), "analyses": list(analyses_of(s)), "inputs": schema_of(s),
                    "notices": []} | self._status(s)

    def _status(self, s: MachineSession) -> dict:
        return {"type": s.type_id, "check": s.check(),
                "advice": s.advice() if isinstance(s, Session) else [], "stale": s.stale, "stored": has_results(s),
                "running": self.running}

    def _change(self, action) -> dict:
        """``action(session)`` and what it changed: the inputs that differ afterwards, with their new description."""
        with self._locked() as s, self.service.notices.collect() as notes:
            before = {(d["section"], d["name"]): d for d in schema_of(s)}
            try:
                action(s)
            finally:  # (a run that cannot start still may have ticked its analyses)
                after = schema_of(s)
                changed = [d for d in after if before.get((d["section"], d["name"])) != d]
                self.revision += bool(changed)
            return {"changed": changed, "notices": list(notes), "revision": self.revision} | self._status(s)

    def set_values(self, values, section: str | None = None) -> dict:
        """Set inputs by name (all or none); the answer lists every input that changed, coupled ones included."""
        if not isinstance(values, dict) or not values:
            raise ServiceError(400, "'values' must be an object {name: value} with at least one input.")
        if section is not None and not isinstance(section, str):
            raise ServiceError(400, "'section' must be a text.")
        for name, v in values.items():
            if v is not None and not isinstance(v, bool | int | float | str):
                raise ServiceError(422, f"{name}: expected a single value.", name)

        def action(s: MachineSession) -> None:
            try:
                s.update(values, section)
            except (ValueError, KeyError, OverflowError) as e:
                text = _message(e)
                name = next(iter(values)) if len(values) == 1 else next((n for n in values if n in text), None)
                if isinstance(e, OverflowError):
                    text = f"{name or 'Input'}: the number is too large."
                raise ServiceError(422, text, name) from e

        return self._change(action)

    def set_type(self, type_id, kind=None) -> dict:
        """Another machine type; ``kind``: another machine class, too (None: the class stays). The machine of the
        class left is kept with its results for the way back."""
        with self._locked() as s, self.service.notices.collect() as notes:
            if type_id is None and kind is None:
                raise ServiceError(422, "A machine class or a machine type is needed.")
            kind = s.machine_class if kind is None else kind
            if not isinstance(kind, str) or kind not in MACHINE_CLASSES:
                raise ServiceError(422, "Unknown machine class.")
            if type_id is not None and not isinstance(type_id, str):
                raise ServiceError(422, "The machine type must be a text.")
            if kind != s.machine_class:
                if self.running:
                    raise ServiceError(409, "A run is in progress: stop it before changing the machine class.")
                reason = unavailable(kind)
                if reason:
                    raise ServiceError(422, reason)
                new = self._others.get(kind) or new_session(kind)
                change_type(new, type_id)
                self._others.pop(kind, None)
                self._others[s.machine_class] = s
                self._machine, self.run = new, None
            else:
                change_type(s, type_id)
            self.revision += 1
            return self.state() | {"notices": list(notes)}

    # -------------------------------------------------------------------------------------- drawing
    def geometry(self, view: str = "") -> dict:
        """The drawing of one view (unknown ones: the first of the class)."""
        with self._locked() as s:
            views = views_of(s)
            view = view if view in dict(views) else views[0][0]
            about = {"views": [{"id": i, "title": t} for i, t in views], "view": view, "revision": self.revision}
            try:
                drawing = drawing_of(s, view)
            except Exception as e:  # noqa: BLE001 – inputs that give no geometry: said on the page
                if s.machine_class != "radial" and s.valid:  # (a defect of the drawing)
                    traceback.print_exc()
                return {"valid": False, "error": _message(e), "layers": []} | about
            return drawing | {"error": "" if drawing["valid"] else "The geometry has overlaps."} | about

    # -------------------------------------------------------------------------------------- runs
    def start(self, analyses=None, force: bool = False) -> dict:
        """Start the ticked analyses (or exactly ``analyses``) in the background."""
        if analyses is not None and (not isinstance(analyses, list) or not analyses
                                     or not all(isinstance(a, str) for a in analyses)):
            raise ServiceError(400, "'analyses' must be a list of names.")

        def action(s: MachineSession) -> None:
            if self.running:
                raise ServiceError(409, "A run is in progress: stop it or wait for its end.")
            gate = self.service.run_gate
            if not gate.acquire(blocking=False):
                raise ServiceError(409, "Another session of this server is computing: wait for its end.")
            folder = None

            def cleanup() -> None:
                if folder is not None:
                    shutil.rmtree(folder, ignore_errors=True)
                gate.release()

            executor, run = _RunExecutor(cleanup), Run()
            try:
                folder = workdir_for("web")
                run.job = s.run(*(analyses or ()), force=bool(force), femm_window=False, workdir=folder,
                                on_event=run.on_event, executor=executor)
            except (ValueError, KeyError) as e:
                raise ServiceError(422, _message(e)) from e
            finally:
                if not executor.submitted:  # refused, or everything is stored already
                    cleanup()
            if not executor.submitted:
                run.on_event(Progress("Nothing to solve: the results for these inputs are stored."))
            self.run = run

        return self._change(action) | {"run": self.events()}

    def cancel(self) -> dict:
        run = self.run
        if run is not None and run.running:
            run.job.cancel()
        return self.events()

    def events(self, after: int = 0) -> dict:
        run = self.run
        if run is None:
            return {"state": "idle", "error": "", "text": "", "stopping": False, "parts": [], "elapsed": 0.0,
                    "last": 0, "events": []}
        return run.to_dict(after)

    # -------------------------------------------------------------------------------------- results
    def results(self) -> dict:
        """The results table, the key figures and the charts for the current inputs."""
        with self._locked() as s:
            r = s.results
            out = {"stored": has_results(s), "stale": s.stale, "current": r is not None, "rows": [],
                   "metrics": {}, "figures": [], "charts": [], "notes": "", "revision": self.revision}
            if r is not None:
                metrics = s.metrics()
                out |= {"rows": [list(row) for row in r.summary()], "metrics": metrics, "figures": figures_of(metrics),
                        "charts": charts_of(s), "notes": getattr(r, "notes", "") or ""}
            return out

    # -------------------------------------------------------------------------------------- project file
    def save_project(self, folder: str) -> tuple[str, str]:
        """Write the project file into ``folder``: ``(path, name to offer)``."""
        with self._locked() as s:
            name = s.type_id if s.machine_class == "radial" else f"{s.machine_class}_{s.type_id}"
            return s.save(os.path.join(folder, "project")), f"{name}.tqf"

    def load_project(self, path: str) -> dict:
        """Take over the machine of an uploaded project file (``torqueforge.project.load``, which runs no code)."""
        from ..project import ProjectError, load

        if self.running:
            raise ServiceError(409, "A run is in progress: stop it before opening a project.")
        try:
            _check_archive(path)
            project = load(path)
        except ProjectError as e:
            raise ServiceError(422, _message(e)) from e
        notes: list[str] = []
        try:
            kind = core.machine_class(project.inputs)
            reason = unavailable(kind)
            if reason:
                raise ServiceError(422, reason)
            _check_directions([project.results, project.machine_results])
            if kind == "radial":
                new = Session.from_dict(project.inputs, project.results)
                new.machine_results = project.machine_results
                _check_choices(new)
            else:
                with self.service.notices.collect() as notes:  # (e.g. results that cannot be read)
                    new = _open_3d(kind, project)
            schema_of(new), new.check()  # (used once before the old machine is given up)
        except ServiceError:
            raise
        except Exception as e:  # a file of the right format with contents that are no machine
            raise ServiceError(422, f"The inputs of the project cannot be used: {_message(e)}") from e
        with self._lock:
            if self.running:  # (started meanwhile)
                raise ServiceError(409, "A run is in progress: stop it before opening a project.")
            self._machine, self.run = new, None
            self._others.clear()
            self.revision += 1
            return self.state() | {"notices": [*project.warnings, *notes]}


# ---------------------------------------------------------------------------------------------- service
class Service:
    """All sessions of one server. One run at a time: a run takes the FEMM processes of the whole computer."""

    def __init__(self) -> None:
        self.notices = Notices()
        self.run_gate = threading.Lock()
        self._lock = threading.Lock()
        self._sessions: dict[str, WebSession] = {}

    def create(self) -> WebSession:
        with self._lock:
            if len(self._sessions) >= MAX_SESSIONS:  # the one unused for longest goes
                idle = [s for s in self._sessions.values() if not s.running]
                if not idle:
                    raise ServiceError(503, "Too many sessions.")
                del self._sessions[min(idle, key=lambda s: s.used).id]
            s = WebSession(self)
            self._sessions[s.id] = s
            return s

    def get(self, session_id: str | None) -> WebSession:
        with self._lock:
            s = self._sessions.get(session_id or "")
            if s is None:
                raise ServiceError(404, "Unknown session (the server was restarted, or the session was unused for "
                                        "long).")
            s.used = time.monotonic()
            return s

    def close(self, timeout: float = 30.0) -> None:
        """Stop the runs; waits until FEMM has ended (at most ``timeout`` seconds)."""
        with self._lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            s.cancel()
        for s in sessions:
            if s.running:
                s.run.job.wait(timeout)


# ---------------------------------------------------------------------------------------------- plain data
def unavailable(kind: str) -> str:
    """Why machines of this class cannot be used here ("": they can)."""
    if kind == "radial":
        return ""
    title = CLASS_TITLES.get(kind, kind)
    try:
        session_class(kind)
    except (RuntimeError, ImportError):
        return f"{title} machines need the package TorqueForge 3D, which is not installed completely."
    if importlib.util.find_spec("ngsolve") is None:
        return f"{title} machines need the 3D solver NGSolve, which is not installed."
    return ""


def machine_classes() -> list[dict]:
    """The machine classes with their types; one that cannot be used: the reason and no types."""
    out = []
    for kind in MACHINE_CLASSES:
        reason = unavailable(kind)
        out.append({"id": kind, "title": CLASS_TITLES.get(kind, kind), "available": not reason, "reason": reason,
                    "types": [] if reason else [{"id": t, "path": path} for t, path in machine_types(kind).items()]})
    return out


def change_type(s: MachineSession, type_id: str | None) -> None:
    """Give the machine another type of its class (None: no change)."""
    if type_id is None:
        return
    if type_id not in machine_types(s.machine_class):
        raise ServiceError(422, f"Unknown machine type '{type_id}'.")
    try:
        if s.machine_class == "radial":
            s.set_type(type_id)
        elif type_id != s.type_id:  # the topology is among the inputs of the 3D classes
            new = new_session(s.machine_class, type_id)
            names = ["topology"] if s.machine_class == "axial" else ["stator_core", "stator_side"]
            s.update({n: new.get(n, "topology") for n in names}, "topology")
    except ValueError as e:
        raise ServiceError(422, _message(e)) from e


def has_results(s: MachineSession) -> bool:
    """Whether anything is stored, for the current inputs or others."""
    if s.machine_class == "radial":
        return s.stored[0] is not None
    return any(bool(x) for x in s.stored)


def analyses_of(s: MachineSession) -> tuple[str, ...]:
    """The names ``start`` takes for this machine class."""
    return tuple(importlib.import_module(type(s).__module__).ANALYSES)


def part_title(part: str) -> str:
    text = core.PART_NAMES.get(part) or part.replace("_", " ")
    return text[:1].upper() + text[1:]


def steps_of(s: MachineSession) -> list[dict]:
    """The steps of the form with the sections this class has."""
    kind, have = s.machine_class, set(s.sections())
    steps, titles = STEP_TITLES.get(kind, {}), SECTION_TITLES.get(kind, {})
    out = [{"title": steps.get(t, t), "sections": [{"id": i, "title": titles.get(i, n)} for i, n in secs if i in have]}
           for t, secs in STEPS]
    return [step for step in out if step["sections"]]


def schema_of(s: MachineSession) -> list[dict]:
    """``schema()`` of the session as the form shows it: without the settings of the desktop program, the coil spans
    with their number, the FEMM settings of an axial-flux machine only if FEMM is used."""
    out = [d for d in s.schema() if (d["section"], d["name"]) not in _HIDDEN]
    only_3d = s.machine_class == "axial" and s.get("model", "model") == "fem3d"
    for d in out:
        if d["name"] == "coil_span":
            d["choices"] = [[y, f"{y} ({text})"] for y, text in d["choices"]]
        if only_3d and d["section"] == "femm" and d["name"] in _SLICES_ONLY:
            d["active"] = False
    return out


def clean(o):
    """``o`` as strict JSON: numbers that are not finite become null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if hasattr(o, "item"):  # numpy scalar
        o = o.item()
    return None if isinstance(o, float) and not math.isfinite(o) else o


# ---------------------------------------------------------------------------------------------- uploaded projects
def _check_archive(path: str) -> None:
    """An archive that would unpack to more than :data:`MAX_UNPACKED` or is damaged is refused before it is read.
    Anything that is no archive is left to the messages of ``project.load``."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"PK\x03\x04":
            return
    try:
        with zipfile.ZipFile(path) as zf:
            size = sum(i.file_size for i in zf.infolist())
    except (zipfile.BadZipFile, OSError, ValueError) as e:
        raise ServiceError(422, "The project file is damaged.") from e
    if size > MAX_UNPACKED:
        raise ServiceError(413, "The contents of the project file are too large.")


def _check_choices(s: Session) -> None:
    """The choices and switches of an uploaded project must be values of the program: unlike the numbers they are not
    checked by ``Session.check``, and some of them reach FEMM as text. ValueError otherwise."""
    inputs = s.inputs
    for sec, params in core.section_params(s.type_id).items():
        vals = core.section_values(inputs, sec)
        for p in params:
            if p.kind in ("choice", "bool") and p.key in vals:
                coerce(p, vals[p.key])


_DIRECTION = re.compile(r"(?:\s+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\b(?:theta|x|y|r|pi|sin|cos|tan|atan2|sqrt|abs)\b"
                        r"|[-+*/(),])*")


def _check_directions(results) -> None:
    """Magnetisation directions in stored results may be formulas of the angle ("theta+180"), which the
    demagnetisation check evaluates: only arithmetic with its own names is accepted from an uploaded file."""
    stack, seen = [results], set()
    while stack:
        o = stack.pop()
        if o is None or isinstance(o, str | bytes | bool | int | float | complex) or id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            stack += [*o.keys(), *o.values()]
        elif isinstance(o, list | tuple | set | frozenset):
            stack += o
        elif getattr(getattr(o, "dtype", None), "kind", "") == "O":
            stack += list(o.ravel())
        elif dataclasses.is_dataclass(o) or hasattr(o, "__dict__"):
            state = vars(o) if hasattr(o, "__dict__") else {}
            d = state.get("magdir", 0.0)
            if not isinstance(d, int | float) and not (isinstance(d, str) and len(d) <= 500 and "**" not in d
                                                       and _DIRECTION.fullmatch(d)):
                raise ServiceError(422, "The results of the project hold a magnetisation direction that is no formula "
                                        "of TorqueForge: the file is not opened.")
            stack += state.values()


# -------------------------------------------------------------------------- uploaded projects of the 3D classes
def _open_3d(kind: str, project) -> MachineSession:
    """The session of an uploaded axial- or transverse-flux project after the checks of its contents."""
    new = session_class(kind).from_dict(project.inputs, project.results, project.machine_results)
    _check_values(new)
    _ = new.results  # (evaluated once: results that are none are refused here)
    new.metrics()
    return new


def _check_values(s: MachineSession) -> None:
    """Every input of an uploaded axial- or transverse-flux project must be a value of its kind, the shared ones that
    this class does not show included (some reach FEMM as text). ValueError otherwise."""
    shown = set()
    for d in s.schema():
        shown.add((d["section"], d["key"]))
        v = d["value"]
        ok = (any(v == c and type(v) is type(c) for c, _text in d["choices"]) if d["choices"] is not None
              else isinstance(v, bool) if d["kind"] == "bool"
              else isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v))
        if not ok:
            raise ValueError(f"'{d['label']}' has a value that is not possible.")
    inputs = s.inputs
    for sec, params in core.section_params(inputs["type_id"]).items():
        vals = core.section_values(inputs, sec)
        for p in params:
            if p.key in vals and (sec, p.key) not in shown and vals[p.key] is not None:
                coerce(p, vals[p.key])
    template = (inputs.get("tfm") or {}).get("template")
    if template is not None:
        from torqueforge3d.tfm.params import TEMPLATES

        if template not in dict(TEMPLATES):
            raise ValueError("unknown reference machine.")
