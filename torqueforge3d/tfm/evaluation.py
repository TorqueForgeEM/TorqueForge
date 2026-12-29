"""The transverse-flux machine without UI: its parameters from the inputs, the phase resistance, the jobs of a run, which
results belong to the inputs, the rows of the results table (moved out of :mod:`.gui_tfm`, which uses it too)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from torqueforge3d.afm.study import AfmStudyResult
from torqueforge3d.evaluation3d import LIVE_3D_KEYS, Evaluation3d
from torqueforge3d.report3d import _f

from .geometry import build_tfm
from .params import (
    ANALYSIS_PARAMS,
    CORE_LABEL,
    MAIN_PARAMS,
    PAPER,
    PAPER_TABLE,
    ROTOR_PARAMS,
    STATOR_PARAMS,
    TEMPLATES,
    check,
    coil_area,
    coils_per_phase,
    default_params,
)

PROJECT_KEY = "tfm"  # inputs key of the TFM state in the project file
SIDE_SHORT = {"inner": "IS", "outer": "OS"}
CORE_SHORT = {"ui": "UI", "u": "U", "cp": "CP", "z": "Z", "e": "E", "td": "TD"}
ROTOR_NAME = {"sm": "surface-magnet rotor (SM)", "fc": "flux-concentrating rotor (FC)"}
# the analyses: study, its tick in the Analyses tab, its style key (badge, colour) and positions key (as the AFM; the
# single position: the TFM's own card)
STUDIES = (("static", "run_static", "static", None), ("rotation", "run_rotation", "rotation", "steps_per_60"),
           ("no_load", "run_open_circuit", "open_circuit", "oc_steps_per_60"))
RUN_KEYS = tuple(run for _s, run, _st, _n in STUDIES if run != "run_static")  # the TorqueForge cards
# the TorqueForge Materials groups, Calibration boxes and rows that apply
MATERIAL_GROUPS = ("stator_lamination", "stator_winding", "air_gap", "rotor_lamination", "magnets")
HIDDEN_ROWS = ("magnetization", "mech_magnet", "mech_yield", "mech_E_iron", "magnet_seg_width", "magnet_seg_axial")
NOT_RESULT_KEYS = ("run_static", "run_rotation", "run_open_circuit", "steps_per_60", "oc_steps_per_60", "positions",
                   "connection", "rs_mode", "r_phase", "cu_temp", "cal_rs", "winding_conductor", "mesh3d_quality",
                   "speed", "template", "theta_el", "rotor_angle", "parallel_paths", "u_dc", "Zp", "current_max",
                   "angle_ref", "phase_angle",  # (the current angle: γ, resolved)
                   *LIVE_3D_KEYS)  # (loss data, speed, coercivity, processes: evaluated live or unused)
# axial dimensions of the cores and the rotor (scaled with the phase length when the core changes)
AXIAL_KEYS = ("b_leg", "b_tip", "c_back", "b_mid", "L_I", "L_I_top", "t_wall", "l_claw", "t_disc", "l_m", "z_m",
              "l_mid", "rotor_split")
TFM_N_MAX = 300.0  # [rpm] maximum speed of the default operating point (10 × the default speed)

# the inputs of the TFM by step: stator (main dimensions, cores), rotor (pole pairs, magnets), 3D model
STATOR_FORM_PARAMS = tuple(q for q in MAIN_PARAMS if q.key != "p") + STATOR_PARAMS
ROTOR_FORM_PARAMS = tuple(q for q in MAIN_PARAMS if q.key == "p") + ROTOR_PARAMS
# the model card: the 3D mesh and the symmetry (the GUI always solves with the B–H curves: no "nonlinear" row)
SOLVER_PARAMS = tuple(q for q in ANALYSIS_PARAMS if q.key not in ("positions", "nonlinear"))


def result_inputs(p: dict) -> dict:
    """The parameters a field solution depends on."""
    return {k: v for k, v in p.items() if k not in NOT_RESULT_KEYS}


def shared_values(sec: dict) -> dict:
    """The TFM parameters among the shared TorqueForge inputs ``sec`` (:func:`torqueforge3d.evaluation3d.
    shared_sections`): materials, calibration, temperatures, phase resistance, winding (turns of the hoop coil, fill
    factor), operating point (current, current angle, speed), rotor position (FEMM settings) and the ticked analyses.
    A current angle relative to phase A: γ = φ − 90° − θ_el (phase A on the d-axis at θ = 0; resolved with the pole
    pairs by :func:`assemble`)."""
    wnd, exc, spd, st, ana = (sec[k] for k in ("winding", "excitation", "operating", "femm", "analyses"))
    out = sec["materials"] | sec["temperature"] | sec["resistance"]
    gamma = float(exc["current_angle"]) if exc.get("angle_ref", "dq") == "dq" else float(exc["phase_angle"]) - 90.0
    out |= {"angle_ref": exc.get("angle_ref", "dq"), "phase_angle": float(exc.get("phase_angle", 0.0)),
            "turns": int(wnd["turns_per_coil"]), "parallel_paths": int(wnd["parallel_paths"]),
            "fill_factor": float(wnd["cu_fill"]), "connection": wnd["connection"],
            "current": float(exc["current_peak"]), "gamma": (gamma + 180.0) % 360.0 - 180.0,
            "current_max": float(exc.get("current_max", exc["current_peak"])),
            "speed": float(spd["speed_rpm"]), "u_dc": float(spd["u_dc"]), "rotor_angle": float(st["rotor_angle"]),
            **{k: bool(ana.get(k, False)) for k in RUN_KEYS}, "steps_per_60": int(ana.get("steps_per_60", 4)),
            "oc_steps_per_60": int(ana.get("oc_steps_per_60", 4))}
    return out


def shared_updates(values: dict) -> list[tuple[str, dict]]:
    """TFM parameters (``turns``, ``fill_factor``, ``current``, ``gamma``, ``speed``, ``theta_el``, ``positions``,
    material values …) as values of the shared TorqueForge inputs: ``(section, values)`` in the order they are set
    (keys a section does not have: ignored)."""
    v = dict(values)
    out = [(s, v) for s in ("materials", "calibration", "temperature", "resistance")]
    if "turns" in v:
        out.append(("winding", {"turns_per_coil": int(v["turns"])}))
    if "fill_factor" in v:
        out.append(("winding", {"cu_fill": float(v["fill_factor"])}))
    if "current" in v:
        out.append(("excitation", {"current_drive": "current", "current_peak": float(v["current"])}))
    if "current_max" in v:
        out.append(("excitation", {"current_max": float(v["current_max"])}))
    if "gamma" in v:
        out.append(("excitation", {"angle_ref": "dq", "current_angle": float(v["gamma"])}))
    if "speed" in v:
        out.append(("operating", {"speed_rpm": float(v["speed"])}))
    if "theta_el" in v and "p" in v:
        out.append(("femm", {"rotor_angle": float(v["theta_el"]) / int(v["p"])}))
    if "positions" in v:
        n = max(1, round(int(v["positions"]) / 3))
        out.append(("analyses", {"steps_per_60": n, "oc_steps_per_60": n}))
    return out


def operating_defaults() -> list[tuple[str, dict]]:
    """The operating point and winding of a slow direct drive (the TFM defaults: 50 turns, fill 0.6, Î = Î_max = 15 A,
    30 rpm, n_max 300 rpm, 12 positions per 180° el.) as :func:`shared_updates` – instead of those of the radial-flux
    default machine (3000 rpm: 2 kHz at p = 40, induced voltage above the voltage limit)."""
    d = default_params()
    return [*shared_updates({k: d[k] for k in ("turns", "fill_factor", "current", "gamma", "speed", "positions")}
                            | {"current_max": d["current"]}), ("operating", {"n_max": TFM_N_MAX})]


def core_change(core: str, stator_side: str, own: dict) -> dict:
    """The stator and rotor dimensions after the change to another ``core``: its defaults, the main dimensions of
    ``own`` kept."""
    keep = {q.key for q in MAIN_PARAMS}
    d0 = default_params(core, stator_side)
    # the axial dimensions of the new core's defaults belong to its own phase length (E-core: 40 mm): scaled
    # to the phase length kept, so that the coil window keeps its share (not a 2 mm coil)
    k = float(own.get("L_ph", d0["L_ph"])) / float(d0["L_ph"])
    if abs(k - 1.0) > 1e-9:
        d0 |= {key: round(float(d0[key]) * k, 2) for key in AXIAL_KEYS if float(d0.get(key, 0) or 0) > 0}
    d = d0 | {k_: v for k_, v in own.items() if k_ in keep}
    if core in ("cp", "td", "z"):
        d["l_m"] = d["L_ph"]
    return d


def reference_machine(key: str, fitted: bool = True) -> dict:
    """All parameters of a reference machine of Kaiser et al. (2023) (:data:`.params.TEMPLATES`); ``fitted``: with the
    inner dimensions fitted to its published results."""
    if fitted:
        from .reference_machines import fitted_template as machine
    else:
        from .params import template as machine
    return machine(key) | {"theta_el": 0.0}


def assemble(own: dict, sec: dict, template: str | None = None) -> dict:
    """All TFM parameters: the machine's own inputs and the shared ones; ``template``: the reference machine they
    are."""
    p = default_params(own["core"], own["stator_side"]) | shared_values(sec) | own
    p["theta_el"] = float(p.get("rotor_angle", 0.0)) * int(p["p"])
    if p.get("angle_ref", "dq") != "dq":  # φ relative to phase A at the rotor position θ: γ = φ − 90° − θ_el
        p["gamma"] = (float(p["phase_angle"]) - 90.0 - p["theta_el"] + 180.0) % 360.0 - 180.0
    p["nonlinear"] = True  # (the B–H curves always)
    p["positions"] = 3 * int(p.get("steps_per_60", 4))
    if template:
        p["template"] = template
    return p


def studies(p: dict) -> list[tuple[str, int | None]]:
    """The ticked analyses: (study, rotor positions over half an electrical period; None for the single position)."""
    return [(s, None if n is None else 3 * int(p[n])) for s, run, _st, n in STUDIES if p.get(run)]


@dataclass
class TfmResult(AfmStudyResult):
    """A TFM rotation in the form of the AFM results (so that the AFM Results view shows it): the solved positions
    over half an electrical period, torque of the three-phase machine, ψ_abc, currents, the 3D fields; ``tfm`` the
    :class:`.study.TfmStudyResult` (metrics)."""

    tfm: object = None

    @staticmethod
    def of(res, study: str) -> TfmResult:
        p = int(res.params["p"])
        n = int(res.info["positions"])
        k3 = len(res.theta) // 3
        cur = np.array([np.roll(res.current, k * k3)[:n] for k in range(3)]).T
        d, q = res.psi_dq
        gap = {}
        if res.gap:
            gap = {"x_mm": np.asarray(res.gap["u_mm"]), "b_z": [np.asarray(res.gap["b_r"])],
                   "title": "Air-gap field B_r (first position, a magnet row)", "ylabel": "B_r [T]",
                   "xlabel": "u = r_δ θ [mm]"}
        params = dict(res.params) | {"Zp": p}
        return TfmResult("fem3d", study, np.asarray(res.theta[:n]) / p, np.asarray(res.torque[:n]),
                            np.asarray(res.psi_abc[:, :n]).T, np.column_stack([d[:n], q[:n]]), cur, params,
                            float(res.seconds), gap, dict(res.info), None, res.fields3d, res)

    @staticmethod
    def of_static(d: dict) -> TfmResult:
        """The single position (:func:`.study.run_static`): one position of the three-phase machine."""
        p = int(d["params"]["p"])
        th = math.radians(float(d["theta_el"]))
        psi = np.asarray(d["psi_abc"], float)
        a = th - 2 * math.pi * np.arange(3) / 3
        psi_d, psi_q = 2 / 3 * float(np.sum(psi * np.cos(a))), -2 / 3 * float(np.sum(psi * np.sin(a)))
        g = d.get("gap") or {}
        gap = {"x_mm": np.asarray(g["u_mm"]), "b_z": [np.asarray(g["b_r"])], "ylabel": "B_r [T]",
               "title": "Air-gap field B_r (phase A, a magnet row)", "xlabel": "u = r_δ θ [mm]"} if g else {}
        params = dict(d["params"]) | {"Zp": p}
        return TfmResult("fem3d", "static", np.array([float(d["theta_el"]) / p]), np.array([d["torque_nm"]]),
                            psi[None, :], np.array([[psi_d, psi_q]]), np.asarray(d["currents"], float)[None, :],
                            params, float(d["seconds"]), gap, {"torque_phases": d["torque_phases"]}, None,
                            d.get("fields3d"), None)


def mean_turn_length(p: dict) -> float:
    """Mean turn length of the hoop coil [mm]."""
    from .geometry import coil_mean_length

    return coil_mean_length(p) * 1e3


class TfmEvaluation(Evaluation3d):
    """The transverse-flux part of :class:`torqueforge3d.evaluation3d.Evaluation3d`."""

    STUDIES = STUDIES
    result_class = TfmResult
    is_tfm = True

    ticked_studies = staticmethod(studies)
    result_key = staticmethod(result_inputs)

    @staticmethod
    def build(p: dict) -> tuple:
        """``(model, errors)`` of the parameters (invalid ones: no model)."""
        errors = check(p)
        if errors:
            return None, errors
        try:
            return build_tfm(p, theta_el=float(p["theta_el"]), half=False), []
        except Exception as e:  # noqa: BLE001 – any invalid input combination is shown, not raised
            return None, [str(e)]

    @staticmethod
    def stored_params(p: dict) -> dict:
        return dict(p)

    # ------------------------------------------------------------------ jobs of a run
    def job(self, study: str, solver: str, positions, p: dict) -> dict:
        """The job of :func:`.worker.run_job` for an entry of :meth:`pending_jobs`."""
        if study == "extras":
            return self.extras_job(p, solver, positions)
        return {"kind": study, "params": p, "positions": positions, "field": True, "theta_el": float(p["theta_el"])}

    def wrap_result(self, study: str, result):
        return TfmResult.of_static(result) if study == "static" else TfmResult.of(result, study)

    # ------------------------------------------------------------------ runs
    def new_client(self):
        from .worker import Tfm3dClient

        return Tfm3dClient()

    def _run_job(self, job: dict, say, should_stop):
        from .worker import run_job

        try:
            return run_job(job, lambda *message: say(self._progress_text(message)), should_stop)
        except InterruptedError:
            return None

    @staticmethod
    def _progress_text(message):
        from torqueforge3d.progress import StepText

        done, total, text = message
        return StepText(f"{done}/{total} · {text}", done, total) if total else text

    # ------------------------------------------------------------------ results
    @staticmethod
    def _label(p: dict) -> str:
        return f"{SIDE_SHORT[p['stator_side']]}-{CORE_SHORT[p['core']]}-TFM"

    def copper(self, p: dict | None = None) -> dict:
        """Phase resistance R_s (estimated from the hoop coil or manual, Windings tab): ``{"R_s", "info", "error"}``."""
        from torqueforge.femm.copper import copper_resistivity

        p = self.params() if p is None else p
        out = {"R_s": float(p.get("r_phase", 0.05)), "info": "", "error": ""}
        try:
            k_r = float(p.get("cal_rs", 1.0))
            if p.get("rs_mode", "estimate") == "estimate":
                n_c = int(p["turns"])
                k_c = coils_per_phase(p)  # (E-core: two coils in series)
                a_cu = float(p["fill_factor"]) * coil_area(p) / n_c
                if a_cu <= 0:
                    raise ValueError("no room for the coil")
                l_t = mean_turn_length(p)
                rho = copper_resistivity(float(p.get("cu_temp", 100.0)), p.get("winding_conductor", "copper"))
                out["R_s"] = k_c * rho * n_c * l_t * 1e-3 / (a_cu * 1e-6) * k_r
                cal = f" (× k<sub>R</sub> = {k_r:g})" if k_r != 1.0 else ""
                out["info"] = (f"R<sub>s</sub> ≈ <b>{out['R_s'] * 1e3:.1f} mΩ</b>{cal} per phase at "
                               f"{float(p.get('cu_temp', 100.0)):g} °C ({n_c} turns of the hoop coil"
                               f"{' – two coils in series' if k_c > 1 else ''}, wire "
                               f"{a_cu:.2f} mm², mean turn {l_t:.0f} mm)")
            else:
                out["R_s"] *= k_r
                out["info"] = f"R<sub>s</sub> = <b>{out['R_s'] * 1e3:.1f} mΩ</b> (manual)"
        except Exception as e:  # noqa: BLE001 – shown in the Windings tab
            out["error"] = str(e)
        return out

    def study_card_lines(self, p: dict) -> dict[str, tuple[str, int]]:
        """The summary line of the cards of single position, rotation and open circuit – each as if ticked, in the
        words of the radial-flux cards ("… = N solutions") – and its number of 3D solutions."""
        out = {}
        try:
            out["static"] = (f"θ = {float(p['theta_el']):g}° el. · the three phases · 3D = 3 solutions", 3)
            n = 3 * int(p["steps_per_60"])
            out["rotation"] = (f"{n} positions over ½ period (+1 no-load position) · 3D = {n + 1} solutions", n + 1)
            n = 3 * int(p["oc_steps_per_60"])
            out["open_circuit"] = (f"{n} positions over ½ period · no stator current · 3D = {n} solutions", n)
        except (KeyError, TypeError, ValueError):  # inputs being filled in
            pass
        return out

    def result_current(self, study: str, solver: str, r_params: dict, n_positions: int, p: dict) -> bool:
        """A result of ``study`` solved with the inputs ``r_params`` at ``n_positions`` rotor positions belongs to
        the inputs ``p``."""
        if study == "static":  # the single position: also the rotor position
            return (abs(float(r_params.get("theta_el", 0.0)) - float(p["theta_el"])) < 1e-9
                    and result_inputs(r_params) == result_inputs(p))
        n = dict(studies(p)).get(study)
        return (n is None or n_positions == n) and result_inputs(r_params) == result_inputs(p)

    def rotation_rows(self, p: dict) -> list:
        """Rows of the rotation (load): no-load flux linkage of one phase, shear stress, the energy check and – for a
        reference machine – the values of Table II."""
        rot = self.results_by_study.get(("rotation", "fem3d"))
        cu = self.copper(p)
        out = []
        if rot is None or rot.tfm is None or cu["error"]:
            return out
        res = rot.tfm
        res.params["speed"] = float(p["speed"])
        m = res.metrics(r_phase=cu["R_s"])
        out.append(("ψ_PM, one phase (peak, no load at θ = 0)", _f(1e3 * m["psi_pm_peak"]), "mWb"))
        out.append(("Shear stress σ in the air gap", _f(m["sigma_knm2"]), "kN/m²"))
        w_el, w_mech = res.energy_balance()
        out.append(("Energy check of one phase per period: ∮ i dψ / ∮ T₁ dθ", f"{_f(w_el)} / {_f(w_mech)}", "J"))
        key = res.params.get("template")
        if key in PAPER_TABLE:
            t = PAPER_TABLE[key]

            def dev(a, b):
                return f"{a:.3g} vs {b:.3g} ({(a / b - 1) * 100:+.1f} %)"

            out.append((f"Table II ({PAPER}): torque", dev(m["torque"], t["T"]), "Nm"))
            out.append(("Table II: ripple [%] · power factor", (f"{dev(m['ripple_pct'], t['ripple'])} · "
                                                              f"{dev(m['power_factor'], t['pf'])}"), ""))
            out.append(("Table II: copper loss [W] · efficiency [%]", (f"{dev(m['p_cu'], t['P_cu'])} · "
                                                                     f"{dev(m['efficiency_pct'], t['eta'])}"), ""))
            out.append(("Table II: active mass [kg] · torque density [Nm/kg]",
                        f"{dev(m['m_active'], t['m_act'])} · {dev(m['torque_density'], t['tau'])}", ""))
        return out

    @staticmethod
    def backend_solver(p: dict) -> str:
        return "fem3d"

    def extras_base_key(self, p: dict) -> list:
        """The key of the further analyses (:meth:`Evaluation3d.extras_base_key`: without the operating point, with
        the drive limit Î_max) plus the rotor position: the result key of the TFM leaves it out (the rotations do not
        depend on it), the maps and the sweep are solved at the rotor position of the inputs."""
        return super().extras_base_key(p) + [float(p.get("theta_el", 0.0))]

    @staticmethod
    def pole_pairs(p: dict) -> int:
        return int(p["p"])

    def part_solutions(self, part: str, plan: dict, p: dict) -> int:
        """3D solutions of one phase of a part."""
        steps = int(plan.get("map_steps_per_60", 6))
        per = 3 if plan.get("map_span_el", 0.0) <= 0 else 3 * steps
        if part == "fluxmap":
            if plan.get("map_grid", "polar") == "polar":
                pts = 1 + (len(plan["current_fractions"]) - 1) * len(plan["map_gammas"])
            else:
                pts = len(plan["id_fractions"]) * len(plan["iq_fractions"])
            return pts * per
        if part == "angle_sweep":
            return 3 * (len(plan["gammas"]) + 1)
        n = 3 * max(1, math.ceil(int(plan["demag_settings"].get("positions", 6)) / 3))
        if part == "demag":
            return (2 + int(bool(plan["demag_settings"].get("short_circuit")))) * n + 3
        return (1 + (len(plan["demag_map_fractions"]) - 1) * len(plan["demag_map_gammas"])) * n

    def model_rows(self, p: dict) -> list:
        rows = [("Machine class", "Transverse flux", ""),
                ("Topology", f"{self._label(p)} ({CORE_LABEL[p['core']]}, {ROTOR_NAME[p.get('rotor_type', 'sm')]})",
                 ""),
                ("Pole pairs p", f"{int(p['p'])}", ""),
                ("Field model", "3D (NGSolve): one phase and one pole pair, three phases by superposition", ""),
                ("Phase current Î", f"{float(p['current']):g}", "A"),
                ("Current angle γ (from the q-axis)", f"{float(p.get('gamma', 0.0)):.4g}", "° el."),
                ("Turns of the hoop coil N", f"{int(p['turns'])}", ""),
                ("Speed", f"{float(p['speed']):g}", "rpm"),
                ("Rotor position", f"{float(p.get('theta_el', 0.0)):g}", "° el.")]
        if p.get("template"):
            rows.append(("Reference machine", dict(TEMPLATES)[p["template"]], ""))
        return rows

    @staticmethod
    def machine_masses(p: dict) -> dict:
        from .geometry import masses

        try:
            ms = masses(p)
        except Exception:  # noqa: BLE001 – masses of an odd shape: left out
            return {}
        return {"Stator cores (3 phases)": 3 * ms["stator"], "Rotor iron (3 phases)": 3 * ms["rotor"],
                "Magnets (3 phases)": 3 * ms["magnet"], "Copper (3 phases)": 3 * ms["copper"]}

    @staticmethod
    def mechanics(p: dict):
        from .points import tfm_mechanics

        return tfm_mechanics(p)
