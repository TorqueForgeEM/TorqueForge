"""Evaluation of the axial- and transverse-flux machines without UI: what the inputs ask for, which stored results belong
to them, the jobs of a run and everything derived from the results. One version for the window
(:class:`torqueforge3d.afm.gui_afm.AfmWorkspace`, :class:`torqueforge3d.tfm.gui_tfm.TfmWorkspace`) and the sessions
(:mod:`torqueforge3d.session3d`); no Qt here.

:class:`Evaluation3d` holds the results of one machine; its machine class (:class:`torqueforge3d.afm.evaluation.
AfmEvaluation`, :class:`torqueforge3d.tfm.evaluation.TfmEvaluation`) adds the model, the phase resistance, the result key
and the rows of the table. Whoever uses it provides ``params()`` (all machine parameters of the inputs),
``analysis_values()`` (the Analyses tab with ``n_max``) and ``model`` (the geometry model of the inputs or None).
"""

from __future__ import annotations

import json

import numpy as np

from torqueforge import core

from .analyses3d import Extras3d, demag_evaluation, part_keys, plan3d, requested_parts, torque_speed_of
from .report3d import SOLVER_LABEL
from .runs3d import Runs3d

EXTRAS_TITLE = "Flux maps, torque–speed, demagnetisation"
MODEL_TEXT = {"slices": "rotor positions with the 2.5D slices (each position: all slices)",
              "fem3d": "3D solutions", "hybrid": "rotor positions with the 2.5D slices plus the 3D reference positions"}
# the operating point: not an input of the flux maps, the sweep and the demagnetisation check (they run at Î_max)
OPERATING_POINT_KEYS = ("current", "gamma", "current_angle", "phase_angle", "angle_ref", "speed")
# Inputs no field solution of the axial- and transverse-flux classes depends on (left out of their result keys): they
# compute no iron, magnet, sleeve or wedge losses (loss data and loss calibration unused), the speed enters only the
# evaluation (induced voltage, power, efficiency, recomputed from the stored flux linkages), the coercivity only the
# demagnetisation margins (evaluated live), the number of processes only the run time.
LIVE_3D_KEYS = tuple(f"{part}_{k}" for part in ("stator", "rotor")
                     for k in ("thickness", "conductivity", "p_ref", "b_ref", "f_ref", "k_e", "alpha", "loss_model")) + (
    "magnet_sigma", "magnet_seg_width", "magnet_seg_axial", "magnet_hcj", "magnet_alpha_hcj", "magnet_knee",
    "cal_fe_stator", "cal_fe_rotor", "cal_pm", "cal_sl", "cal_wd", "cal_rf", "speed", "processes3d")
# a stored part of the further analyses whose analysis is not ticked now: checked with the settings it would be solved
# with (the flux maps: their own tick or the torque–speed estimate's maps)
EXTRA_TICKS = {"fluxmap": ({"run_fluxmap": True}, {"run_torque_speed": True}),
               "angle_sweep": ({"run_torque_speed": True, "run_fluxmap": False, "torque_speed_method": "fast"},),
               "demag": ({"run_demag": True},), "demag_map": ({"run_demag": True, "demag_map": True},)}
EXTRA_NAMES = {"fluxmap": "flux maps", "angle_sweep": "current angle sweep", "demag": "demagnetisation check",
               "demag_map": "demagnetisation map"}
EXTRA_CLASSES = {"fluxmap": ("PolarFluxMap", "FluxMapResult"), "angle_sweep": ("CurrentAngleSweep",),
                 "demag": ("DemagResult",), "demag_map": ("DemagMap",)}  # part -> the classes of its value
STUDY_NAMES = {"static": "single position", "rotation": "rotation", "no_load": "open circuit"}

# the TorqueForge inputs see a surface-magnet machine (magnet temperature, no field winding)
VIS_TYPE = "spmsm"
# settings of the flux map, torque–speed and demagnetisation analyses that do not apply (EESM field levels, the
# short-circuit map of the efficiency map, the FEMM mesh and the rotor choice of the radial-flux mechanics)
HIDDEN_ANALYSIS_ROWS = ("map_nf", "run_demag_crit", "demag_scmap", "demag_scmap_strategy", "demag_scmap_ns",
                        "demag_scmap_nt", "mech_mesh", "mech_rotor")
# B–H curves the 3D models (AFM, TFM) accept besides the lamination database of the Materials tab: soft magnetic
# composite and solid steels of the FEMM library (e.g. claw-pole stators, solid rotor back irons)
EXTRA_BH = ("SMC (soft magnetic composite)", "Powdered iron, sintered and annealed", "ARMCO Pure Iron",
            "1010 Steel (hot rolled)", "1018 Steel (hot rolled)", "1020 Steel (hot rolled)",
            "1117 Steel (hot rolled)", "Hot rolled low-carbon steel", "Steel castings, as cast")


def plain(value):
    """JSON-safe copy of a value (numpy scalars → Python numbers)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _key(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def shared_sections(inputs: dict) -> dict:
    """The values of the shared TorqueForge inputs the machine classes read, from an inputs dict (the window builds the
    same from its forms: :func:`torqueforge3d.workspace3d.form_sections`)."""
    return {"materials": core.material_values(inputs), "instances": core.instances_of(inputs["femm"]),
            **{k: inputs[k] for k in ("winding", "excitation", "operating", "femm", "analyses", "temperature",
                                      "resistance")}}


class Evaluation3d(Runs3d):
    """See the module docstring."""

    STUDIES: tuple = ()  # (study, run tick, style key, positions key)
    is_tfm = False
    model = None
    result_class: type = object  # of the study results

    def _init_results(self) -> None:
        self.results_by_study: dict = {}  # (study, solver) -> AfmStudyResult of the inputs in _run_params
        self._run_params: dict | None = None  # inputs of the shown / running results
        self._init_extras()

    def _init_extras(self) -> None:
        self.extras: dict = {}  # part -> (key, value) of the inputs in _run_params
        self.extras_seconds: dict = {}
        self.extras_models: dict = {}  # part -> the field model it was solved with
        self._extras_keys: dict | None = None  # the part keys of the running extras job (its inputs at the start)

    # ------------------------------------------------------------------ hooks of the machine class
    @staticmethod
    def ticked_studies(p: dict) -> list:
        raise NotImplementedError

    @staticmethod
    def field_models(p: dict) -> list[str]:
        """The field models every ticked study runs with."""
        return ["fem3d"]

    def wrap_result(self, study: str, result):
        """A finished job's result as it is stored."""
        return result

    # ------------------------------------------------------------------ studies
    def is_done(self, study: str, solver: str, p: dict | None = None) -> bool:
        """A result of ``study`` with ``solver`` exists for the current inputs."""
        r = self.results_by_study.get((study, solver))
        if r is None:
            return False
        return self.result_current(study, solver, r.params, len(r.angles), self.params() if p is None else p)

    def done_studies(self) -> dict[str, bool]:
        """Study -> all its models (2.5D / 3D as chosen) done for the current inputs."""
        p = self.params()
        return {s: all(self.is_done(s, solver, p) for solver in self.field_models(p)) for s, *_ in self.STUDIES}

    def field_results(self) -> dict:
        out: dict = {}
        for (study, solver), r in self.results_by_study.items():
            out.setdefault(study, {})[solver] = r
        return out

    @classmethod
    def study_order(cls, sums: dict) -> list:
        return [s for s, *_ in cls.STUDIES if s in sums]

    # ------------------------------------------------------------------ runs
    def anything_ticked(self, p: dict) -> bool:
        """The Analyses tab asks for something: a study, a further analysis or a live evaluation."""
        a = self.analysis_values()
        return bool(self.ticked_studies(p) or self.plan(p).get("fluxmap")
                    or any(a.get(k) for k in ("run_demag", "run_torque_speed", "run_mech")))

    def pending_jobs(self, p: dict) -> list[tuple]:
        """What a run of the ticked analyses solves now: ``(study, field model, rotor positions)`` in the order it
        runs, the further analyses as one job ``("extras", field model, parts)`` at the end."""
        queue = [(study, solver, n) for study, n in self.ticked_studies(p) for solver in self.field_models(p)
                 if not self.is_done(study, solver, p)]
        parts = self.extras_todo(p)
        return queue + ([("extras", self.backend_solver(p), parts)] if parts else [])

    def start_run(self, p: dict) -> list[tuple]:
        """A run with the inputs ``p`` starts: results of other inputs are discarded, those of ``p`` kept; returns
        :meth:`pending_jobs`."""
        if self._run_params is not None and self.result_key(self._run_params) != self.result_key(p):
            self.results_by_study = {}
        self.clear_extras(p)  # (the parts keep their own keys: not the operating point)
        self._run_params = p
        return self.pending_jobs(p)

    def extras_job(self, p: dict, solver: str, parts: list[str]) -> dict:
        """The job of the further analyses (:func:`torqueforge3d.analyses3d.run_extras`)."""
        self.start_extras(p)
        return {"kind": "extras", "params": p, "solver": solver, "plan": self.plan(p), "parts": parts,
                "current": float(p.get("current_max", p["current"])), "live": self.live(p),
                "basis": self.extras_basis()}

    # ------------------------------------------------------------------ further analyses
    def clear_extras(self, p: dict | None = None) -> None:
        """Forget the stored parts – with ``p`` only those whose key no longer matches these inputs."""
        keys = self.part_keys(p) if p is not None else {}
        for part in list(self.extras):
            if p is None or keys.get(part) != self.extras[part][0]:
                self.extras.pop(part)
                self.extras_seconds.pop(part, None)
                self.extras_models.pop(part, None)

    @property
    def extras_model(self) -> str:
        """The field model of the stored parts (several: listed)."""
        models = list(dict.fromkeys(m for m in self.extras_models.values() if m))
        return " / ".join(models)

    def plan(self, p: dict | None = None) -> dict:
        return plan3d(self.analysis_values())

    def live(self, p: dict) -> dict:
        """The inputs of the live evaluations (torque–speed, short circuit)."""
        a = self.analysis_values()
        cu = self.copper(p)
        return {"u_dc": float(p.get("u_dc", 400.0)), "connection": p.get("connection", "star"),
                "r_phase": 0.0 if cu["error"] else float(cu["R_s"]), "n_max": float(a.get("n_max", 10000.0)),
                "temp": float(p.get("magnet_temp", 20.0)), "strategy": a.get("ts_strategy", "mtpa"),
                "model_note": f"{self._basis_model() or 'the field model'} of the {'TFM' if self.is_tfm else 'AFM'}"}

    def _basis_model(self) -> str:
        """The field model of the torque–speed basis (the sweep or the flux maps)."""
        part = "angle_sweep" if self.plan().get("angle_sweep") else "fluxmap"
        return self.extras_models.get(part) or self.extras_model

    def part_keys(self, p: dict, plan: dict | None = None) -> dict:
        plan = plan or self.plan(p)
        live = self.live(p)
        keys = part_keys(plan, {k: live[k] for k in ("u_dc", "connection", "r_phase", "n_max", "temp")})
        base = self.extras_base_key(p)
        return {k: _key([base, v]) for k, v in keys.items() if v is not None}

    def extras_base_key(self, p: dict) -> list:
        """The machine inputs the parts depend on (the result key of the workspace without the operating point, plus
        the drive limit Î_max) and the field model."""
        key = {k: v for k, v in self.result_key(p).items() if k not in OPERATING_POINT_KEYS}
        return [key, float(p.get("current_max", p.get("current", 0.0))), self.backend_solver(p)]

    def extras_todo(self, p: dict) -> list[str]:
        plan = self.plan(p)
        keys = self.part_keys(p, plan)
        return [part for part in requested_parts(plan) if self.extras.get(part, (None,))[0] != keys.get(part)]

    def done_extras(self, p: dict | None = None) -> dict[str, bool]:
        """Run tick of the Analyses tab -> its parts are done for the current inputs."""
        p = self.params() if p is None else p
        a = self.analysis_values()
        plan = self.plan(p)
        keys = self.part_keys(p, plan)
        ok = lambda part: part in keys and self.extras.get(part, (None,))[0] == keys[part]
        ts_part = "angle_sweep" if plan.get("angle_sweep") else "fluxmap"
        out = {"run_fluxmap": bool(a.get("run_fluxmap")) and ok("fluxmap"),
               "run_torque_speed": bool(a.get("run_torque_speed")) and ok(ts_part),
               "run_demag": bool(a.get("run_demag")) and ok("demag") and (not plan.get("demag_map") or ok("demag_map")),
               "run_mech": bool(a.get("run_mech")) and self.model is not None}
        return out

    def start_extras(self, p: dict) -> None:
        """An extras job starts: its part keys are those of the inputs now (changed during the run: not done)."""
        self._extras_keys = self.part_keys(p)

    def store_extras(self, ex: Extras3d, p: dict) -> None:
        keys = self._extras_keys if self._extras_keys is not None else self.part_keys(p)
        self._extras_keys = None
        for part in ("fluxmap", "angle_sweep", "demag", "demag_map"):
            value = getattr(ex, part)
            if value is not None:
                self.extras[part] = (keys.get(part), value)
                self.extras_models[part] = ex.model
                if part in ex.seconds:
                    self.extras_seconds[part] = ex.seconds[part]
                else:
                    self.extras_seconds.pop(part, None)

    def extras_object(self) -> Extras3d | None:
        """The stored parts as one :class:`Extras3d` (None: none)."""
        if not self.extras:
            return None
        ex = Extras3d(model=self.extras_model, seconds=dict(self.extras_seconds), models=dict(self.extras_models))
        for part, (_k, value) in self.extras.items():
            setattr(ex, part, value)
        return ex

    def extras_line(self) -> str:
        """The stored parts of the further analyses for the status line ("" none)."""
        names = [EXTRA_NAMES[part] for part in EXTRA_NAMES if part in self.extras]
        return ", ".join(names) + " done" if names else ""

    def extras_basis(self):
        """Flux data of an earlier run for the short circuit (of the current inputs)."""
        ex = self.current_extras(self.params())[0]
        return None if ex is None else (ex.fluxmap or ex.angle_sweep)

    def current_extras(self, p: dict) -> tuple[Extras3d | None, list[str]]:
        """The stored parts of the further analyses that belong to the inputs ``p`` (their key matches – ticked or
        not) as one :class:`Extras3d` (None: none) and the parts left out (stale)."""
        plan = self.plan(p)
        keys = self.part_keys(p, plan)
        a = self.analysis_values()
        ex, stale = None, []
        for part, (key, value) in self.extras.items():
            if part in requested_parts(plan):
                ok = key == keys.get(part)
            else:
                ok = any(key == self.part_keys(p, plan3d(a | o)).get(part) for o in EXTRA_TICKS.get(part, ()))
            if not ok:
                stale.append(part)
                continue
            if ex is None:
                ex = Extras3d(model="", seconds={}, models={})
            setattr(ex, part, value)
            if part in self.extras_seconds:
                ex.seconds[part] = self.extras_seconds[part]
            if self.extras_models.get(part):
                ex.models[part] = self.extras_models[part]
        if ex is not None:
            ex.model = " / ".join(dict.fromkeys(m for m in ex.models.values() if m))
        return ex, stale

    def current_studies(self, p: dict) -> tuple[dict, dict, list[str]]:
        """``(results, summaries, stale names)``: the stored studies (``results``: (study, solver) -> result) that
        belong to the inputs ``p`` – the others are left out. The results are evaluated at the speed of ``p`` (the
        field solutions do not depend on it)."""
        results, stale = {}, []
        for (study, solver), r in self.results_by_study.items():
            if self.result_current(study, solver, r.params, len(r.angles), p):
                results[(study, solver)] = r
            else:
                stale.append(study)
        sums: dict = {}
        for (study, solver), r in results.items():
            if "speed" in p:
                r.params["speed"] = float(p["speed"])
            sums.setdefault(study, {})[solver] = r.summary()
        return results, sums, [STUDY_NAMES.get(s, s) for s in dict.fromkeys(stale)]

    def stale_names(self, p: dict | None = None) -> list[str]:
        """Names of the stored results left out because their inputs or settings changed."""
        p = self.params() if p is None else p
        return self.current_studies(p)[2] + [EXTRA_NAMES.get(x, x) for x in self.current_extras(p)[1]]

    def extras_text(self, p: dict) -> list[str]:
        """Lines of the Analyses tab for the further analyses (counts of the field solutions)."""
        a = self.analysis_values()
        plan = self.plan(p)
        out = []
        todo = self.extras_todo(p)
        solver = self.backend_solver(p)
        names = {"fluxmap": "Flux maps", "angle_sweep": "Current angle sweep", "demag": "Demagnetisation check",
                 "demag_map": "Demagnetisation map"}
        for part in requested_parts(plan):
            n = self.part_solutions(part, plan, p)
            state = "done" if part not in todo else f"{n} {MODEL_TEXT.get(solver, solver)}"
            out.append(f"{names[part]}: {state}")
        if a.get("run_torque_speed"):
            out.append("Torque–speed estimate: evaluated live from the " +
                       ("current angle sweep" if plan.get("angle_sweep") else "flux maps"))
        if a.get("run_mech"):
            out.append("Mechanics: centrifugal stresses of the rotor, evaluated live (axisymmetric, Lamé)")
        return out

    def mechanics_eval(self, p: dict):
        a = self.analysis_values()
        if not a.get("run_mech"):
            return None, None, ""
        try:
            mr = self.mechanics(p)
            ev = mr.evaluate(float(a.get("mech_overspeed", 1.2)) * float(a.get("n_max", 10000.0)))
        except Exception as e:  # noqa: BLE001 – shown in the table
            return None, None, f"Mechanics: {e}"
        return mr, ev, ""

    def results_context(self) -> dict:
        """Everything the Results view shows for the stored results that belong to the current inputs (live
        evaluations with the current inputs: R_s, speed, voltage limit, coercivity, yield strength, overspeed – as the
        radial-flux results); stale ones are left out and named (``"stale"``, the stale notice)."""
        now = p = self.params()
        a = self.analysis_values()
        results, sums, stale = self.current_studies(now)
        ex, ex_stale = self.current_extras(now)
        stale += [EXTRA_NAMES.get(x, x) for x in ex_stale]
        plan = self.plan(p)
        live = self.live(now)
        ts, ts_err = (None, "")
        if a.get("run_torque_speed"):
            ts, ts_err = torque_speed_of(ex, plan, live)
        dev = None
        if ex is not None and ex.demag is not None:
            try:
                dev = demag_evaluation(ex, now, a)
            except Exception as e:  # noqa: BLE001 – shown in the table
                self._demag_error = f"Demagnetisation: {e}"
        mr, mev, merr = self.mechanics_eval(now)
        notes = {}
        if merr:
            notes.setdefault("Mechanics – centrifugal load", []).append(merr)
        if getattr(self, "_demag_error", ""):
            notes.setdefault("Demagnetisation check", []).append(self._demag_error)
            self._demag_error = ""
        return {"params": p, "pole_pairs": self.pole_pairs(p), "copper": self.copper(now), "summaries": sums,
                "extras": ex, "torque_speed": ts, "torque_speed_error": ts_err, "demag_eval": dev, "mech": mr,
                "mech_eval": mev, "model": self.model_rows(p), "masses": self.machine_masses(p),
                "rotation_extra": self.rotation_rows(p) if "rotation" in sums else [], "section_notes": notes,
                "elapsed": sum(float(s.get("seconds", 0.0)) for d in sums.values() for s in d.values())
                + (sum(ex.seconds.values()) if ex is not None else 0.0),
                "results": results, "stale": stale, "n_max": live["n_max"]}

    def demag_copies(self, p: dict) -> tuple[int, float, str]:
        """The whole machine from the magnet sample points of the demagnetisation check: (copies, angle between them
        [deg], description) – the modelled sector of the AFM, the pole pair of phase A of the TFM (its ring)."""
        try:
            if self.is_tfm:
                n = int(p["p"])
                return n, 360.0 / n, f"the {n} pole pairs of the ring of phase A"
            from .afm.geometry import build_afm

            m = build_afm(p)
            return (1, 0.0, "") if m.full else (m.repeats, m.sector_deg, f"{m.repeats} sectors of {m.sector_deg:g}°")
        except Exception:  # noqa: BLE001 – no copies, the modelled part only
            return 1, 0.0, ""

    # ------------------------------------------------------------------ project file
    def stored_results(self) -> dict:
        """All stored results, current or not, for the results part of the project file
        (:attr:`torqueforge.project.Project.machine_results`): the studies with their curves and fields, the inputs
        they belong to and the parts of the further analyses with their keys; {} without results."""
        if not self.results_by_study and not self.extras:
            return {}
        return {"params": None if self._run_params is None else dict(self._run_params),
                "studies": [(study, solver, r) for (study, solver), r in self.results_by_study.items()],
                "extras": {part: {"key": key, "value": value, "model": self.extras_models.get(part, ""),
                                  "seconds": self.extras_seconds.get(part)}
                           for part, (key, value) in self.extras.items()}}

    def apply_stored_results(self, stored: dict | None) -> list[str]:
        """Take over :meth:`stored_results` in place of the results so far; returns the names of the parts that are
        not what they should be (left out: run again)."""
        self._init_results()
        stored = stored if isinstance(stored, dict) else {}
        failed = []
        if isinstance(stored.get("params"), dict):
            self._run_params = stored["params"]
        for study, solver, r in stored.get("studies") or ():
            try:
                if study not in {s for s, *_ in self.STUDIES} or solver not in SOLVER_LABEL \
                        or not isinstance(r, self.result_class):
                    raise ValueError("not a result of this machine class")
                r.summary()
            except Exception:  # noqa: BLE001 – e.g. fields of another version: the study runs again
                failed.append(STUDY_NAMES.get(study, str(study)))
                continue
            self.results_by_study[(study, solver)] = r
        for part, d in dict(stored.get("extras") or {}).items():
            if part not in EXTRA_NAMES or not isinstance(d, dict) \
                    or type(d.get("value")).__name__ not in EXTRA_CLASSES[part]:
                failed.append(EXTRA_NAMES.get(part, str(part)))
                continue
            self.extras[part] = (d.get("key"), d["value"])
            if d.get("model"):
                self.extras_models[part] = str(d["model"])
            if d.get("seconds") is not None:
                self.extras_seconds[part] = float(d["seconds"])
        return failed

    def results_state(self) -> list[int]:
        """A number per stored result that changes when the result is replaced (unsaved changes): the same object keeps
        its number."""
        seen = self.__dict__.setdefault("_serials", {})  # id -> (object, number); kept, so its id stays its own
        now = [*self.results_by_study.values(), *(value for _k, value in self.extras.values())]
        serials = {}
        for x in now:
            if id(x) not in seen:
                self._last_serial = getattr(self, "_last_serial", 0) + 1
            serials[id(x)] = seen.get(id(x)) or (x, self._last_serial)
        self._serials = serials
        return [serials[id(x)][1] for x in now]

    @staticmethod
    def stored_params(p: dict) -> dict:
        """Machine parameters read from a project file."""
        return dict(p)
