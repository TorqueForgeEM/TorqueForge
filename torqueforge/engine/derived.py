"""The quantities derived from the stored FEMM results for the current inputs – losses, torque–speed curve, efficiency
maps, drive-cycle losses, demagnetisation margins, stresses, temperatures, masses – without a new run.

:class:`Evaluator` is the one evaluation of every front end. It keeps each part while its FEMM result and its inputs
stay the same, so an edit of an unrelated input evaluates nothing again. What takes seconds (the efficiency maps, the
drive-cycle losses) is handled as the caller asks (``maps``):

* ``"compute"`` – evaluated now, in the calling thread (scripts, batch, optimiser);
* ``"background"`` – evaluated in a thread; ``on_maps`` is called when the maps are there (a window, a server);
* ``"keep"`` – not evaluated: maps of earlier inputs are left out and named in ``"stale"`` (the live refresh of a form
  while it is edited).

Maps and drive-cycle losses can be stored with the project (:meth:`Evaluator.snapshot`, ``StudyResult.derived``) and are
taken from there while their inputs are the same.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from .. import core
from ..femm.settings import efficiency_strategies, losses_ticked, torque_speed_source

# derived results that wait for the next run after a change of their inputs (names of the stale notice)
STALE_EFFMAPS = "efficiency maps"
STALE_CYCLE = "drive-cycle losses"

MAPS = ("compute", "background", "keep")
# the results of :meth:`Evaluator.evaluate` (each None if there is none)
FIELDS = ("losses", "torque_speed", "effmaps", "mechanics", "demag", "load_profile", "profile_losses", "thermal")


class MapsJob:
    """Efficiency maps being computed in a thread: of ``lossmap`` with the inputs ``key``."""

    def __init__(self, lossmap, key: tuple):
        self.lossmap, self.key = lossmap, key


class Evaluator:
    """Evaluates the derived quantities of one session (see the module text)."""

    def __init__(self, on_maps: Callable[[object], None] | None = None):
        self.on_maps = on_maps  # called in the worker thread with the loss map whose maps are done
        self.cycle_requested = False  # a run asked for the drive-cycle losses: evaluated once the maps are there
        self.job: MapsJob | None = None
        self._cache: dict[str, tuple] = {}  # part -> (FEMM result, inputs, (value, note))
        self._lossmap = None  # of the study evaluated last: a job for another one is out of date
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ cache
    def clear(self, *parts: str) -> None:
        """Forget the evaluated ``parts`` (none given: all)."""
        for p in parts or tuple(self._cache):
            self._cache.pop(p, None)

    def _cached(self, part: str, source, inputs: tuple, compute):
        """``compute()`` → (value, note), reused while the FEMM result (by identity) and the inputs are the same."""
        hit = self._cache.get(part)
        if hit is not None and hit[0] is source and hit[1] == inputs:
            return hit[2]
        out = compute()
        self._cache[part] = (source, inputs, out)
        return out

    # ------------------------------------------------------------------------------------------ parts
    def machine(self, inp: dict) -> dict:
        """Machine constants known without a run: resistances (``"copper"``), active masses, rotor inertia and the
        drive limits."""
        return {"copper": copper(inp), **self.masses(inp), "drive": core.drive_of(inp["operating"])}

    def masses(self, inp: dict) -> dict:
        """Active masses and rotor inertia (:func:`core.masses_of`). The currents do not enter them: a new current or
        current density does not build the whole machine again."""
        def compute():
            try:
                return core.masses_of(inp), ""
            except Exception as e:  # noqa: BLE001 – the table shows what is known
                return {"masses": {}, "inertia": None, "notes": [f"Masses: {e}"]}, ""

        exc = core.excitation_values(inp)
        key = {k: inp.get(k) for k in ("type_id", "stator", "rotor", "coil_span", "winding", "resistance",
                                       "temperature", "materials", "femm", "calibration", "dxf")}
        key["fills"] = (exc.get("cu_fill"), exc.get("cu_fill_field"))
        return self._cached("masses", None, (repr(key),), compute)[0]

    def load_profile(self, inp: dict):
        """The load profile of the inputs: ``(LoadProfile | None, note)``."""
        values = inp.get("load_profile") or {}
        cycle = values.get("lp_on") and values.get("lp_source", "cycle") == "cycle"
        inertia = float(self.masses(inp).get("inertia") or 0.0) if cycle else 0.0  # (the cycle accelerates the rotor)
        key = (repr(sorted(values.items())), repr(inp.get("load_data")), inertia)
        return self._cached("load_profile", None, key, lambda: core.load_profile_input(inp, inertia))

    # ------------------------------------------------------------------------------------------ everything
    def evaluate(self, inp: dict, study, maps: str = "compute") -> dict:
        """Everything derived from ``study`` (results that belong to the inputs ``inp``): the :data:`FIELDS`, the
        ``"copper"`` resistances, the ``"machine"`` constants, ``"notes"`` (text) and ``"stale"`` (names of what
        waits for a run – only with ``maps="keep"``)."""
        if maps not in MAPS:
            raise ValueError(f"maps = {maps!r}: one of {', '.join(MAPS)}")
        out: dict = dict.fromkeys(FIELDS)
        machine = self.machine(inp)
        out |= {"machine": machine, "copper": machine["copper"], "stale": []}
        if study is None:
            return out | {"notes": ""}
        a, cu = core.analysis_values(inp), machine["copper"]
        mat = core.with_friction(core.material_values(inp), inp)  # (with the mechanical-loss model of the machine)
        ctx = _Context(inp, study, a, cu, mat)
        core.set_live(study, a["speed_rpm"], ctx.connection)
        notes: list[str] = []
        if losses_ticked(a):
            out["losses"], note = self._cached(
                "losses", study.rotation, (a["speed_rpm"], ctx.mat_key, *ctx.copper_key,
                                           id(getattr(study, "ac_rotation", None))),
                lambda: core.losses_of(study, mat, cu))
            notes.append(note)
        basis = core.torque_speed_basis(study, torque_speed_source(a))
        if a["run_torque_speed"] and basis is not None:
            out["torque_speed"], note = self._cached(
                "torque_speed", basis, (a["u_dc"], ctx.r_s, a["n_max"], ctx.connection, a.get("ts_strategy")),
                lambda: core.torque_speed_of(basis, a, ctx.r_s, ctx.connection))
            notes.append(note)
        self._effmaps(ctx, maps, out, notes)
        notes.append(core.limit_comparison_of(out["torque_speed"], out["effmaps"], a))
        if study.mechanics is not None:
            out["mechanics"] = self._cached("mechanics", study.mechanics, (a["mech_overspeed"], a["n_max"], ctx.mat_key),
                                            lambda: (core.mechanics_of(study.mechanics, a, mat), ""))[0]
        check, crit = getattr(study, "demag", None), getattr(study, "demag_crit", None)
        if check is not None or crit is not None:
            dmap, scmap = getattr(study, "demag_map", None), getattr(study, "demag_scmap", None)
            out["demag"] = self._cached("demag", crit if crit is not None else check,
                                        (ctx.mat_key, a.get("demag_tol"), id(check), id(dmap), id(scmap)),
                                        lambda: (core.demag_of(check, mat, a, dmap, scmap, crit), ""))[0]
        self._cycle(ctx, maps, out, notes)
        if a.get("run_thermal"):  # temperatures from the losses above
            from ..thermal.evaluate import thermal_of

            key = (repr({k: inp.get(k) for k in ("cooling", "analyses", "operating", "temperature", "materials", "stator",
                                                 "rotor", "winding", "excitation", "field")}),
                   *(id(out[k]) for k in ("losses", "effmaps", "profile_losses", "demag")),
                   id(getattr(study, "lossmap_temps", None)))
            out["thermal"], note = self._cached("thermal", getattr(study, "thermal", None), key,
                                                lambda: thermal_of(inp, study, out, a))
            notes.append(note)
        out["notes"] = "\n".join(filter(None, notes))
        return out

    def warm(self, inp: dict, study) -> None:
        """Evaluate ``study`` ahead in the calling thread (the run's worker, right after the solver): the same
        evaluation as :meth:`evaluate`, whose parts are kept – the window then takes them from the cache instead of
        waiting for them (torque–speed curve of a wound rotor: several seconds). The efficiency maps are not touched;
        an error is left to :meth:`evaluate`, which reports it."""
        lossmap = self._lossmap
        try:
            self.evaluate(inp, study, "keep")
        except Exception:  # noqa: BLE001,S110 – see above
            pass
        finally:
            if self.job is not None:  # (maps of other results being computed: still wanted until these are shown)
                self._lossmap = lossmap

    def _effmaps(self, ctx: _Context, maps: str, out: dict, notes: list[str]) -> None:
        """The efficiency maps of the ticked strategies: evaluated, reused, from the project, or left out."""
        study, a = ctx.study, ctx.a
        lossmap = self._lossmap = study.lossmap
        strategies = efficiency_strategies(a)
        if lossmap is None or not strategies:
            return
        key = (a["u_dc"], *ctx.copper_key, ctx.mat_key, a["n_max"], strategies, a["em_k_rotor"], ctx.connection,
               ctx.ac_id)
        hit = self._cache.get("effmaps")
        if hit is None or hit[0] is not lossmap:  # a project opened: its maps, if stored for these inputs
            stored = _stored(study, "effmaps", _stored_effmap_key(key))
            if stored is not None:
                hit = self._cache["effmaps"] = (lossmap, key, stored)
        current = hit is not None and hit[0] is lossmap
        job = self.job
        if maps == "compute" or (current and hit[1] == key):
            out["effmaps"], note = self._cached("effmaps", lossmap, key, ctx.effmaps)
        elif maps == "background" or (job is not None and job.lossmap is lossmap and not current):
            self._start(MapsJob(lossmap, key), ctx.effmaps)
            note = "Efficiency maps: being computed in the background …"
        elif current:  # maps of earlier inputs: the next run evaluates them, not every edit
            note = ""
            out["stale"].append(STALE_EFFMAPS)
        else:
            note = "Efficiency maps: press Run Analysis to compute them."
        notes.append(note)

    def _cycle(self, ctx: _Context, maps: str, out: dict, notes: list[str]) -> None:
        """The load profile and the losses along it (from the efficiency maps – motor and generator map of the same
        inputs)."""
        study, a = ctx.study, ctx.a
        on = bool((ctx.inp.get("load_profile") or {}).get("lp_on"))
        profile, note = self.load_profile(ctx.inp) if on else (None, "")
        out["load_profile"] = profile
        notes.append(note)
        em = out["effmaps"]
        if a.get("run_cycle_losses"):
            if not on:
                notes.append("Drive-cycle losses: no load profile – define it in the Operating Point tab.")
            elif profile is not None and STALE_EFFMAPS in out["stale"]:
                out["stale"].append(STALE_CYCLE)
            elif profile is not None and em:
                key = (repr(sorted(ctx.inp["load_profile"].items())), repr(ctx.inp.get("load_data")),
                       self._cache["load_profile"][1][2], id(em), id(study.lossmap), ctx.ac_id,
                       a.get("cl_strategy", "me"), a["u_dc"], *ctx.copper_key, ctx.mat_key, a["n_max"],
                       a["em_k_rotor"], ctx.connection)
                hit = self._cache.get("profile_losses")
                if not (hit is not None and hit[0] is profile and hit[1] == key):
                    stored = _stored(study, "profile_losses", _stored_profile_key(key))
                    if stored is not None and stored[0] is not None and stored[0].motor_map is em.get(
                            getattr(stored[0], "strategy", None)):  # (evaluated with the maps restored)
                        hit = self._cache["profile_losses"] = (profile, key, stored)
                if (hit is not None and hit[0] is profile and hit[1] == key) or maps != "keep" or self.cycle_requested:
                    out["profile_losses"], note = self._cached("profile_losses", profile, key,
                                                               lambda: ctx.profile_losses(profile, em))
                    notes.append(note)
                else:  # ticked or changed: evaluated by the next run
                    out["stale"].append(STALE_CYCLE)
            elif profile is not None and maps == "compute":  # (no efficiency map: the note says what is missing)
                notes.append(ctx.profile_losses(profile, em)[1])
        if em:  # (the maps are here: the drive-cycle losses a run asked for are evaluated by now)
            self.cycle_requested = False

    # ------------------------------------------------------------------------------------------ background maps
    def _start(self, job: MapsJob, compute) -> None:
        """Compute the maps of ``job`` in a thread (one job at a time per loss map)."""
        if self.job is not None and self.job.lossmap is job.lossmap:
            return
        self.job = job

        def work():
            try:
                out = compute()
            except Exception as e:  # noqa: BLE001 – reported with the results; the job ends
                out = (None, f"Efficiency maps could not be computed: {e}")
            with self._lock:
                if self.job is job:
                    self.job = None
                if self._lossmap is job.lossmap:  # (else: other results by now – not needed any more)
                    self._cache["effmaps"] = (job.lossmap, job.key, out)
            if self.on_maps is not None:
                self.on_maps(job.lossmap)

        threading.Thread(target=work, name="efficiency maps", daemon=True).start()

    # ------------------------------------------------------------------------------------------ stored with the project
    def snapshot(self, study) -> dict | None:
        """The efficiency maps and drive-cycle losses evaluated for ``study`` with the inputs they belong to
        (``StudyResult.derived``): opening the project shows them without evaluating them again."""
        hit = self._cache.get("effmaps")
        if study is None or hit is None or hit[0] is not study.lossmap or not hit[2][0]:
            return None
        out = {"effmaps": {"key": repr(_stored_effmap_key(hit[1])), "out": tuple(hit[2])}}
        prof = self._cache.get("profile_losses")
        if prof is not None and prof[2][0] is not None and prof[1][4] == id(study.lossmap):
            out["profile_losses"] = {"key": repr(_stored_profile_key(prof[1])), "out": tuple(prof[2])}
        return out


class _Context:
    """What the parts of one evaluation share."""

    def __init__(self, inp: dict, study, analyses: dict, cu: dict, materials: dict):
        self.inp, self.study, self.a, self.cu, self.materials = inp, study, analyses, cu, materials
        self.connection = inp["winding"]["connection"]
        self.r_s = 0.0 if cu["error"] else cu["R_s"]
        self.copper_key = (self.r_s, cu["c_f"], cu["error"])
        self.mat_key = repr(sorted(materials.items()))
        self.ac_map = getattr(study, "ac_map", None)  # AC winding losses of the loss-map points (None: DC only)
        self.ac_id = None if self.ac_map is None else id(self.ac_map)
        self._ac = {} if self.ac_map is None else {"ac": self.ac_map}

    def effmaps(self):
        return core.efficiency_maps_of(self.study.lossmap, self.a, self.cu, self.materials, self.connection, **self._ac)

    def profile_losses(self, profile, effmaps):
        return core.load_profile_of(profile, effmaps, self.study.lossmap, self.a, self.cu, self.materials,
                                    self.connection, **self._ac)


def copper(inp: dict) -> dict:
    """Phase resistance and field copper-loss coefficient; inputs without a buildable geometry give them with an
    ``"error"`` instead of raising."""
    try:
        return core.copper_of(inp)
    except Exception as e:  # noqa: BLE001 – named where the resistance is shown
        return {"R_s": float(inp["resistance"].get("r_phase", 0.0)), "c_f": 0.0, "info": [], "error": str(e)}


def evaluate(inp: dict, study, done: dict | None = None) -> dict:
    """:meth:`Evaluator.evaluate` once, without a session. With ``done`` (part -> fingerprint of the stored results)
    only the parts that belong to the inputs are evaluated (:func:`core.current_results`); the others are named in
    ``"stale"`` and in ``"notes"``, and ``"study"`` is the study of the current parts (None: nothing current)."""
    stale: list[str] = []
    if done is not None:
        study, done, stale = core.current_results(inp, study, done)
    out = Evaluator().evaluate(inp, study)
    names = [core.PART_NAMES[p] for p in stale]
    return out | {"stale": names, "study": study,
                  "notes": "\n".join(filter(None, (core.stale_notice(names), out["notes"])))}


def _stored(study, part: str, key: tuple):
    """``(result, note)`` of a derived result stored with the project, if it was evaluated with the inputs ``key``."""
    entry = (getattr(study, "derived", None) or {}).get(part)
    if not isinstance(entry, dict) or entry.get("key") != repr(key):
        return None
    out = entry.get("out")
    return tuple(out) if isinstance(out, list | tuple) and len(out) == 2 else None


def _stored_effmap_key(key: tuple) -> tuple:
    """The inputs of the efficiency maps as stored: whether there is an AC map instead of its identity (last)."""
    return key[:-1] + (key[-1] is not None,)


def _stored_profile_key(key: tuple) -> tuple:
    """The inputs of the drive-cycle losses as stored: without the identities of the maps they came from."""
    return key[:3] + key[6:] + (key[5] is not None,)
