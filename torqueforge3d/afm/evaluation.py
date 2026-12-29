"""The axial-flux machine without UI: its parameters from the inputs, the phase resistance, the jobs of a run, which
results belong to the inputs, the rows of the results table (moved out of :mod:`.gui_afm`, which uses it too)."""

from __future__ import annotations

from ..evaluation3d import LIVE_3D_KEYS, Evaluation3d
from ..report3d import SOLVER_LABEL
from .geometry import band, build_afm, phase_axes
from .params import TOPOLOGY_LABEL, check, coil_width, default_params, with_mesh_preset
from .positions import position_maps, solved_positions
from .study import AfmStudyResult, hybrid_reference

PROJECT_KEY = "afm"  # inputs key of the AFM state in the project file

# the analyses of the AFM: study, its tick in the Analyses tab, its style key (badge, colour) and positions key
STUDIES = (("static", "run_static", "static", None), ("rotation", "run_rotation", "rotation", "steps_per_60"),
           ("no_load", "run_open_circuit", "open_circuit", "oc_steps_per_60"))

GAP_POINTS = 200  # points of the air-gap field curve

# Solver tab mesh quality -> mesh of the slices
SLICE_MESH = {"coarse": "coarse", "normal": "normal", "fine": "fine", "very_fine": "fine", "femm_auto": "normal"}

# inputs that do not change a result (stale check): which analyses / models run and how many processes
# (the preset: its values are the inputs; loss data, speed, coercivity, processes: evaluated live or unused; the fill
# factor: only the resistance and the masses, both from the current inputs)
NOT_RESULT_KEYS = ("solver", "instances", "headless", "run_static", "run_rotation", "run_open_circuit", "steps_per_60",
                   "oc_steps_per_60", "study", "positions", "u_dc", "connection", "rs_mode", "r_phase", "cu_temp",
                   "cal_rs", "winding_conductor", "mesh3d_quality", "current_max", "fill_factor", *LIVE_3D_KEYS)

# the Materials groups that apply, and the rows of the shared inputs that do not
MATERIAL_GROUPS = ("stator_lamination", "stator_winding", "slot_opening", "air_gap", "rotor_lamination", "magnets",
                   "magnet_gaps")
HIDDEN_ROWS = ("magnetization", "mech_magnet", "magnet_seg_width", "magnet_seg_axial")
# AFM parameter -> (section of the shared inputs, key there)
SHARED_KEYS = {"turns": ("winding", "turns_per_coil"), "parallel_paths": ("winding", "parallel_paths"),
               "fill_factor": ("winding", "cu_fill"), "current": ("excitation", "current_peak"),
               "current_max": ("excitation", "current_max"), "speed": ("operating", "speed_rpm"),
               "rotor_angle": ("femm", "rotor_angle")}


def result_inputs(p: dict) -> dict:
    """The parameters a field solution depends on."""
    return {k: v for k, v in p.items() if k not in NOT_RESULT_KEYS}


def gamma_from_phase(p: dict, phi: float) -> float:
    """Current angle γ [° el.] from the q-axis of a current given by its angle φ relative to phase A (the convention
    of :func:`torqueforge.femm.model.with_phase_angle`), at the rotor position of ``p``."""
    from .shapes import tooth_coils

    zp = int(p["Zp"])
    axis_a = phase_axes(tooth_coils(p), zp)[0]
    d_axis = zp * (float(p.get("rotor_angle", 0.0)) + 90.0 / zp)
    return (phi - 90.0 - (d_axis - axis_a) + 180.0) % 360.0 - 180.0


def shared_values(sec: dict) -> dict:
    """The AFM parameters among the shared TorqueForge inputs ``sec`` (:func:`torqueforge3d.evaluation3d.
    shared_sections`): materials, calibration, temperatures, phase resistance, winding, operating point, FEMM settings
    and the ticked analyses (the single position is an input of the AFM itself). The current angle is resolved by
    :func:`assemble` (it needs the geometry)."""
    wnd, exc, spd, st, ana = (sec[k] for k in ("winding", "excitation", "operating", "femm", "analyses"))
    out = sec["materials"] | sec["temperature"] | sec["resistance"]
    out |= {"turns": int(wnd["turns_per_coil"]), "parallel_paths": int(wnd["parallel_paths"]),
            "fill_factor": float(wnd["cu_fill"]), "connection": wnd["connection"],
            "current": float(exc["current_peak"]), "angle_ref": exc["angle_ref"],
            "current_max": float(exc.get("current_max", exc["current_peak"])),
            "current_angle": float(exc["current_angle"]), "phase_angle": float(exc["phase_angle"]),
            "speed": float(spd["speed_rpm"]), "u_dc": float(spd["u_dc"]),
            "rotor_angle": float(st["rotor_angle"]), "slice_mesh": SLICE_MESH.get(st["mesh"], "normal"),
            "precision": float(st["precision"]), "min_angle": float(st["min_angle"]),
            "field_solver": st["field_solver"],
            "headless": st["run_mode"] == "headless", "instances": int(sec["instances"]),
            **{k: ana[k] for k in ("run_rotation", "steps_per_60", "run_open_circuit", "oc_steps_per_60")}}
    return out


def shared_updates(values: dict) -> list[tuple[str, dict]]:
    """AFM parameters (``turns``, ``current``, ``gamma``, ``study`` …, material values) as values of the shared
    TorqueForge inputs: ``(section, values)`` in the order they are set (keys a section does not have: ignored)."""
    v = dict(values)
    out = [(s, v) for s in ("materials", "winding", "excitation", "operating", "femm", "analyses", "calibration",
                            "temperature", "resistance")]
    out += [(s, {target: v[key]}) for key, (s, target) in SHARED_KEYS.items() if key in v]
    if "current" in v:
        out.append(("excitation", {"current_drive": "current"}))
    if "gamma" in v:
        out.append(("excitation", {"angle_ref": "dq", "current_angle": float(v["gamma"])}))
    if "slice_mesh" in v:
        out.append(("femm", {"mesh": v["slice_mesh"]}))
    if "instances" in v:
        out.append(("femm", {"instances_mode": "manual", "instances": int(v["instances"])}))
    if "study" in v:  # one analysis (the single position: an input of the AFM)
        out.append(("analyses", {run: v["study"] == s for s, run, _st, _n in STUDIES if run != "run_static"}))
    if "positions" in v:  # positions over half an electrical period
        n = max(2, round(int(v["positions"]) / 3))
        out.append(("analyses", {"steps_per_60": n, "oc_steps_per_60": n}))
    return out


def assemble(own: dict, sec: dict) -> dict:
    """All AFM parameters: the machine's own inputs and the shared ones, the current angle γ resolved from φ when the
    current is given relative to phase A."""
    p = default_params(own["topology"]) | shared_values(sec) | own
    if p.get("angle_ref") == "phase_a":
        try:
            p["gamma"] = gamma_from_phase(p, float(p["phase_angle"]))
        except (KeyError, ValueError, ZeroDivisionError):
            p["gamma"] = 0.0
    else:
        p["gamma"] = float(p.get("current_angle", 0.0))
    return p


def studies(p: dict) -> list[tuple[str, int | None]]:
    """The ticked analyses: (study, rotor positions over half an electrical period; None for static)."""
    return [(s, None if n is None else 3 * int(p[n])) for s, run, _st, n in STUDIES if p.get(run)]


def solvers(p: dict) -> list[str]:
    """The models run for every analysis (the hybrid model also stores its 2.5D part as the 2.5D result)."""
    solver = p.get("solver", "slices")
    if solver == "both":
        return ["slices", "fem3d"]
    return [solver] if solver in ("fem3d", "hybrid") else ["slices"]


def mean_turn_length(p: dict) -> float:
    """Length of the centre line of a tooth coil [mm] (coil sides along the slots, end turns around the tooth)."""
    from . import shapes

    q = int(p["N_slot"])
    pitch = 360.0 / q
    w, c = coil_width(p), float(p["coil_clearance"]) / 2
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    if shapes.stator_generic(p):  # the tooth outline offset by half the coil width
        o = shapes.tooth_options(p)
        a = shapes.slot_angles(p, 2)
        _tooth, mid_line = shapes.tooth_shape(p, a[0], a[1], float(p["b_s"]), o["fillet"], r_i, r_o, coil=w / 2)
        return mid_line.exterior.length
    return band(0.0, c + w / 2, pitch, c + w / 2, r_i - w / 2, r_o + w / 2).exterior.length


class AfmEvaluation(Evaluation3d):
    """The axial-flux part of :class:`torqueforge3d.evaluation3d.Evaluation3d`."""

    STUDIES = STUDIES
    result_class = AfmStudyResult

    ticked_studies = staticmethod(studies)
    field_models = staticmethod(solvers)
    result_key = staticmethod(result_inputs)

    @staticmethod
    def build(p: dict) -> tuple:
        """``(model, errors)`` of the parameters (invalid ones: no model)."""
        errors = check(p)
        if errors:
            return None, errors
        try:
            return build_afm(p), []
        except Exception as e:  # noqa: BLE001 – any invalid input combination is shown, not raised
            return None, [str(e)]

    @staticmethod
    def stored_params(p: dict) -> dict:
        return default_params(p.get("topology")) | with_mesh_preset(p)

    # ------------------------------------------------------------------ jobs of a run
    def job(self, study: str, solver: str, positions, p: dict) -> dict:
        """The job of :func:`.worker.run_job` (3D, further analyses) for an entry of :meth:`pending_jobs`."""
        if study == "extras":
            return self.extras_job(p, solver, positions)
        return {"params": p, "study": study, "positions": positions, "gap_points": GAP_POINTS,
                "mesh3d": float(p["mesh3d"]), "field": True}

    @staticmethod
    def reference_job(p: dict, study: str, part25) -> dict:
        """The 3D reference positions of the hybrid model after its 2.5D part ``part25``."""
        return {"params": p, "study": study,
                "angles": [float(part25.angles[i]) for i in hybrid_reference(len(part25.angles))],
                "gap_points": 0, "mesh3d": float(p["mesh3d"]), "field": True}

    # ------------------------------------------------------------------ runs
    def new_client(self):
        from .worker import Afm3dClient

        return Afm3dClient()

    def _solve(self, study, solver, n, job, p, client, say, token, store):
        if study == "extras":  # (2.5D only: FEMM is stopped between its solutions, no child process)
            return self._solve_3d(job, None if solver == "slices" else client, say, token)
        if solver == "fem3d":
            return self._solve_3d(job, client, say, token)
        from .study import combine_hybrid, run_study

        part25 = run_study(p, "slices", study, positions=n, progress=say, should_stop=lambda: token.cancelled,
                           gap_points=GAP_POINTS, field=True)
        if token.cancelled or solver == "slices":
            return part25
        store(study, "slices", part25)
        say("3D reference positions")
        ref = self._solve_3d(self.reference_job(p, study, part25), client, say, token)
        return None if token.cancelled or ref is None else combine_hybrid(part25, ref)

    def _run_job(self, job: dict, say, should_stop):
        from .worker import run_job

        try:
            return run_job(job, say, should_stop)
        except InterruptedError:
            return None

    # ------------------------------------------------------------------ results
    def copper(self, p: dict | None = None) -> dict:
        """Phase resistance R_s (estimated from the coils or manual, Windings tab): ``{"R_s", "info", "error"}``."""
        from torqueforge.femm.copper import copper_resistivity

        p = self.params() if p is None else p
        out = {"R_s": float(p.get("r_phase", 0.05)), "info": "", "error": ""}
        try:
            k_r = float(p.get("cal_rs", 1.0))
            if p.get("rs_mode", "estimate") == "estimate":
                m = self.model if self.model is not None else build_afm(p)
                n_c, a = int(p["turns"]), int(p["parallel_paths"])
                a_cu = float(p["fill_factor"]) * coil_width(p) * float(p["h_s"]) / n_c
                l_t = mean_turn_length(p)
                rho = copper_resistivity(float(p.get("cu_temp", 100.0)), p.get("winding_conductor", "copper"))
                r_coil = rho * n_c * l_t * 1e-3 / (a_cu * 1e-6)
                out["R_s"] = m.coils_per_phase * r_coil / a**2 * k_r
                cal = f" (× k<sub>R</sub> = {k_r:g})" if k_r != 1.0 else ""
                out["info"] = (f"R<sub>s</sub> ≈ <b>{out['R_s'] * 1e3:.1f} mΩ</b>{cal} per phase at "
                               f"{float(p.get('cu_temp', 100.0)):g} °C ({m.coils_per_phase * n_c / a:g} series turns, wire "
                               f"{a_cu:.2f} mm², mean turn {l_t:.0f} mm of the tooth coil incl. its end turns)")
            else:
                out["R_s"] *= k_r
                out["info"] = f"R<sub>s</sub> = <b>{out['R_s'] * 1e3:.1f} mΩ</b> (manual)"
        except Exception as e:  # noqa: BLE001 – shown in the Windings tab
            out["error"] = str(e)
        return out

    def study_card_lines(self, p: dict) -> dict[str, tuple[str, int]]:
        """The summary line of the cards of single position, rotation and open circuit – each as if ticked, in the
        words of the radial-flux cards ("… = N solutions") – and its number of solutions."""
        card = {"static": "static", "rotation": "rotation", "no_load": "open_circuit"}
        sv = solvers(p)
        ns = int(p.get("n_slices", 1))
        model = {"slices": f"2.5D, {ns} slices", "fem3d": "3D", "hybrid": f"hybrid (2.5D, {ns} slices + 3D)"}
        out = {}
        for study, _run, _style, nkey in STUDIES:
            try:
                pos = 1 if nkey is None else 3 * int(p[nkey])
                n_sym = len(solved_positions(position_maps(p, pos))) if pos > 1 and p.get("winding_symmetry", True) \
                    else pos
            except Exception:  # noqa: BLE001 – inputs being filled in
                out[card[study]] = ("", 0)
                continue
            what = "Rotor position of the Solver tab" if nkey is None else f"{pos} positions over ½ period"
            if n_sym < pos:
                what += f" ({n_sym} solved, winding symmetry)"
            counts, total = [], 0
            for solver in sv:
                if solver in ("slices", "hybrid"):
                    counts.append(f"{n_sym * ns} FEMM problems")
                    total += n_sym * ns
                if solver in ("fem3d", "hybrid"):
                    k = len(hybrid_reference(pos)) if solver == "hybrid" else n_sym
                    counts.append(f"{k} 3D solution{'s' if k != 1 else ''}")
                    total += k
            models = " + ".join(model[m] for m in sv)
            out[card[study]] = (f"{what} · {models} = {' + '.join(counts)}", total)
        return out

    def result_current(self, study: str, solver: str, r_params: dict, n_positions: int, p: dict) -> bool:
        """A result of ``study`` solved with the inputs ``r_params`` at ``n_positions`` rotor positions belongs to
        the inputs ``p``."""
        n = dict(studies(p)).get(study)
        same_positions = study == "static" or n is None or n_positions == n
        return same_positions and result_inputs(r_params) == result_inputs(p)

    @staticmethod
    def backend_solver(p: dict) -> str:
        """The field model of flux maps, sweep and demagnetisation: the model of the card (Both: the 3D model)."""
        s = p.get("solver", "slices")
        return "fem3d" if s == "both" else s if s in ("slices", "fem3d", "hybrid") else "slices"

    @staticmethod
    def pole_pairs(p: dict) -> int:
        return int(p["Zp"])

    def part_solutions(self, part: str, plan: dict, p: dict) -> int:
        """Rotor positions solved by a part (2.5D: each with all slices)."""
        from .points import AfmBackend

        b = AfmBackend(p, self.backend_solver(p))
        if part == "fluxmap":
            from ..analyses3d import map_mode

            angles, maps = b.positions(map_mode(plan))
            npos = len({m.source for m in maps}) if maps is not None else len(angles)
            if plan.get("map_grid", "polar") == "polar":
                pts = 1 + (len(plan["current_fractions"]) - 1) * len(plan["map_gammas"])
            else:
                pts = len(plan["id_fractions"]) * len(plan["iq_fractions"])
            return pts * npos  # (hybrid: plus the 3D reference positions of every point)
        if part == "angle_sweep":
            return len(plan["gammas"]) + 1
        n = int(plan["demag_settings"].get("positions", 6))
        if part == "demag":
            ds = plan["demag_settings"]
            return (2 + int(bool(ds.get("short_circuit")))) * n + 1
        return (1 + (len(plan["demag_map_fractions"]) - 1) * len(plan["demag_map_gammas"])) * n

    def model_rows(self, p: dict) -> list:
        m = self.model
        rows = [("Machine class", "Axial flux", ""), ("Topology", TOPOLOGY_LABEL.get(p.get("topology"), ""), ""),
                ("Slots / poles", f"{int(p['N_slot'])} / {2 * int(p['Zp'])}", "")]
        if m is not None:
            rows.append(("Modelled section", m.symmetry.description, ""))
        models = " / ".join(SOLVER_LABEL[s] for s in solvers(p))
        rows += [("Field model (rotation, open circuit, single position)", models, ""),
                 ("Field model (flux maps, sweep, demagnetisation)", SOLVER_LABEL[self.backend_solver(p)], ""),
                 ("Phase current Î", f"{float(p['current']):g}", "A"),
                 ("Current angle γ (from the q-axis)", f"{float(p.get('gamma', 0.0)):.4g}", "° el."),
                 ("Turns per coil / parallel paths a", f"{int(p['turns'])} / {int(p['parallel_paths'])}", ""),
                 ("Speed", f"{float(p['speed']):g}", "rpm"),
                 ("Rotor position", f"{float(p.get('rotor_angle', 0.0)):g}", "° mech.")]
        if m is not None:
            rows.insert(6, ("Series turns per phase N_s", f"{m.series_turns:g}", ""))
            r_in, r_out = m.envelope
            rows.insert(4, ("Outer / inner diameter over the end turns", f"{2 * r_out:.4g} / {2 * r_in:.4g}", "mm"))
            rows.insert(5, ("Axial length of the discs (stack)", f"{m.stack_length:.4g}", "mm"))
        return rows

    @staticmethod
    def machine_masses(p: dict) -> dict:
        from .geometry import masses

        try:
            return masses(p)
        except Exception:  # noqa: BLE001 – masses of an invalid model: left out
            return {}

    @staticmethod
    def rotation_rows(p: dict) -> list:
        return []

    @staticmethod
    def mechanics(p: dict):
        from .points import afm_mechanics

        return afm_mechanics(p)
