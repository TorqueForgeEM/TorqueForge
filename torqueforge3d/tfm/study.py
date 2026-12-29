"""Studies of a TFM: one phase solved in 3D, the three-phase machine by superposition.

Single phase along the trajectory
---------------------------------
The phase current follows the rotor: i(θ) = −Î sin(θ + γ) (θ electrical, θ = 0 the d-axis of the phase – maximum
no-load flux linkage; γ from the q-axis, i_d = −Î sin γ, i_q = Î cos γ). At n positions over half an electrical period
the phase is solved in 3D with the current of that position: torque T₁(θ) and flux linkage ψ₁(θ). The other half
period is exact by symmetry: the rotor turned by τ (180° el.) reverses every magnet, the current is reversed too, so
the field reverses: T₁(θ + 180°) = T₁(θ), ψ₁(θ + 180°) = −ψ₁(θ) (B–H curves are odd).

Three phases
------------
Phase k (k = 0, 1, 2) is the same ring shifted by k·120° el. (2kτ/3 mechanically), fed with i_k(θ) = i(θ − k·120°):
it is in the state of phase 0 at θ − k·120°. With magnetically independent phases (the axial distance between the
rings) the machine is exactly the superposition T(θ) = Σ_k T₁(θ − k·120°), ψ_k(θ) = ψ₁(θ − k·120°) – no
interpolation, as the shifted positions are solved positions (n a multiple of 3).

Open circuit: half the positions
--------------------------------
Without current the stator of UI, U, CP and E cores is mirror-symmetric about the centre plane of its core (u = 0): the
mirror image of the rotor at θ is the rotor at 180° − θ (the magnets mirrored and reversed, as by the turn of one
pitch), so the field at 180° − θ is the mirror image of the field at θ – T₀(180° − θ) = −T₀(θ), ψ₀(180° − θ) =
−ψ₀(θ). Only the positions 0 … 90° are solved, the others follow exactly (their 3D fields mirrored,
:func:`.fem3d.mirrored_field`). Not for the Z-core (its diagonal back is not mirror-symmetric).

Parallel positions
------------------
The positions are independent solutions: with several processes (:mod:`torqueforge3d.afm.parallel` – the number from
the free memory and the processors, parameter ``processes3d``, 0 automatic) they are solved at once, the threads split
between them – the same results, a higher throughput (the factorisations are limited by the memory
bandwidth). Tasks at the same position with different currents share the mesh and the set-up.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import coil_mean_length, masses
from .params import active_length, current_density, pole_pitch


@dataclass
class TfmStudyResult:
    params: dict
    theta: np.ndarray  # electrical angle over one period [deg]
    current: np.ndarray  # phase current of phase 0 [A]
    torque1: np.ndarray  # torque of one phase [Nm]
    psi1: np.ndarray  # flux linkage of one phase [Wb]
    torque: np.ndarray  # torque of the three-phase machine [Nm]
    psi_abc: np.ndarray  # (3, n) [Wb]
    seconds: float = 0.0
    info: dict = field(default_factory=dict)
    fields3d: list | None = None  # per solved position (half period) the dict of ``TfmSolution.element_field``
    gap: dict | None = None  # air-gap field at the first position (``TfmSolution.gap_field``)

    @property
    def psi_dq(self) -> tuple[np.ndarray, np.ndarray]:
        th = np.radians(self.theta)
        d = np.zeros_like(th)
        q = np.zeros_like(th)
        for k in range(3):
            a = th - 2 * math.pi * k / 3
            d += 2 / 3 * self.psi_abc[k] * np.cos(a)
            q -= 2 / 3 * self.psi_abc[k] * np.sin(a)
        return d, q

    def energy_balance(self) -> tuple[float, float]:
        """(∮ i dψ, ∮ T₁ dθ_mech) of one phase over an electrical period [J]: equal for the exact solution (the field
        energy returns to its start, no losses) – a check of the torque (Maxwell stress) against the flux linkage.
        Trapezoidal sums over the solved positions."""
        i = self.current
        s = self.psi1
        n = len(i)
        w_el = sum(0.5 * (i[k] + i[(k + 1) % n]) * (s[(k + 1) % n] - s[k]) for k in range(n))
        w_mech = float(np.mean(self.torque1)) * 2 * math.pi / int(self.params["p"])
        return float(w_el), w_mech

    def metrics(self, r_phase: float | None = None) -> dict:
        """Mean values and the operating point of the three-phase machine (copper loss with the coil temperature,
        no iron loss); ``r_phase`` [Ω]: the phase resistance to use (default :func:`phase_resistance`)."""
        p = self.params
        cur = float(self.info["current"])
        gamma = math.radians(float(self.info["gamma"]))
        i_d, i_q = -cur * math.sin(gamma), cur * math.cos(gamma)
        pd, pq = self.psi_dq
        psi_d, psi_q = float(pd.mean()), float(pq.mean())
        t_mean = float(self.torque.mean())
        ripple = float((self.torque.max() - self.torque.min()) / abs(t_mean) * 100) if t_mean else float("nan")
        speed = float(p.get("speed", 30.0))
        w_m = speed * 2 * math.pi / 60
        w_e = w_m * int(p["p"])
        r_ph = phase_resistance(p) if r_phase is None else float(r_phase)
        u_d = r_ph * i_d - w_e * psi_q
        u_q = r_ph * i_q + w_e * psi_d
        pf = math.cos(math.atan2(u_q, u_d) - math.atan2(i_q, i_d)) if cur else float("nan")
        p_mech = t_mean * w_m
        p_cu = 1.5 * r_ph * cur * cur
        eta = p_mech / (p_mech + p_cu) * 100 if p_mech > 0 else float("nan")
        ms = masses(p)
        m_act = 3 * ms["total"]
        r_g = 0.5 * float(p["D_g"]) * 1e-3
        sigma = t_mean / (2 * math.pi * r_g * r_g * 3 * float(p["L_ph"]) * 1e-3) / 1e3
        return {"torque": t_mean, "ripple_pct": ripple, "torque_phase_peak": float(np.abs(self.torque1).max()),
                "psi_d": psi_d, "psi_q": psi_q, "psi_pm_peak": float(self.info.get("psi_pm", float("nan"))),
                "i_d": i_d, "i_q": i_q, "j_rms": current_density(p, cur), "r_phase": r_ph, "u_d": u_d, "u_q": u_q,
                "power_factor": pf, "p_mech": p_mech, "p_cu": p_cu, "efficiency_pct": eta, "m_active": m_act,
                "m_magnet": 3 * ms["magnet"], "torque_density": t_mean / m_act, "torque_per_pm": t_mean / (3 * ms["magnet"]),
                "sigma_knm2": sigma, "l_act": active_length(p), "tau_mm": pole_pitch(p)}


def phase_resistance(p: dict) -> float:
    """Resistance of one phase [Ω] (copper at ``cu_temp``)."""
    from .params import coil_area, coils_per_phase

    rho = 1.72e-8 * (1 + 0.00393 * (float(p.get("cu_temp", 20.0)) - 20.0))
    n = int(p["turns"])
    return coils_per_phase(p) * rho * n * n * coil_mean_length(p) / (float(p["fill_factor"]) * coil_area(p) * 1e-6)


def angles(positions: int) -> np.ndarray:
    if isinstance(positions, bool) or int(positions) != positions or int(positions) < 3:
        raise ValueError(f"The rotor positions over half a period must be a whole number ≥ 3 (got {positions!r}).")
    n = int(positions)
    if n % 3:
        raise ValueError("The rotor positions over half a period must be a multiple of 3.")
    return np.arange(n) * 180.0 / n


def validate(p: dict) -> None:
    """ValueError for a parameter set a script got wrong: unknown keys (typos), values out of range or misspelt
    choices, an impossible geometry (:func:`.params.check`) – never silently another machine."""
    from torqueforge3d.paramcheck import unknown_key_errors

    from .params import ALL_PARAMS, check

    err = unknown_key_errors(p, ALL_PARAMS) + check(p)
    if err:
        raise ValueError("Invalid input: " + " ".join(err))


def place_task(p: dict, theta_el: float, solve_kw: dict, *, keep: bool = False):
    """Model and mesh of a rotor position for the tasks (``keep``: for several currents)."""
    from .fem3d import model_and_mesh

    m, mesh = model_and_mesh(p, float(theta_el), **{k: v for k, v in solve_kw.items()
                                                    if k in ("half", "h", "dr_max", "gap_layers")})
    mesh.keep = keep
    return m, mesh


def solve_task(p: dict, theta_el: float, current: float, nonlinear, solve_kw: dict, field: bool, gap,
               placed=None) -> dict:
    """One position (also in a worker process): torque, ψ, with ``field`` the element field, with ``gap`` (None: no,
    True: the default row, a number: that z [mm]) the air-gap field."""
    from .fem3d import solve_position

    sol = solve_position(p, float(theta_el), float(current), nonlinear=nonlinear, placed=placed, **solve_kw)
    out = {"torque": sol.torque(), "psi": sol.flux_linkage(), "ndof": sol.ndof, "prisms": sol.mesh.n_prisms,
           "field": sol.element_field() if field else None, "gap": None,
           "fallback": bool(sol.model.info.get("fallback"))}
    if gap is not None:
        out["gap"] = sol.gap_field() if gap is True else sol.gap_field(z=float(gap)) | {"z": float(gap)}
    return out


def _prisms(p: dict, solve_kw: dict) -> int:
    """Prisms of the 3D mesh of ``p`` (the 2D overlay at θ = 0 times the prism layers) – for the number of processes."""
    from .fem3d import mesh_settings, overlay_mesh, radial_levels
    from .geometry import build_tfm

    ms = mesh_settings(p) | {k: v for k, v in solve_kw.items() if k in ("h", "dr_max", "gap_layers")}
    m = build_tfm(p, theta_el=0.0, half=solve_kw.get("half"))
    return len(overlay_mesh(m, ms["h"]).tris) * (len(radial_levels(m, ms["dr_max"], ms["gap_layers"])[0]) - 1)


def run_tasks(p: dict, tasks: list[tuple], *, solve_kw: dict, progress=None, should_stop=None, label=None,
              task=None) -> list:
    """Solve the ``tasks`` (θ, current, field, gap) – in parallel processes where it pays (module docstring); the
    results in the order of the tasks. ``label(k, result)``: progress text. ``task``: the function of one task,
    ``task(p, θ, current, nonlinear, solve_kw, *rest, placed=…)`` with the rest of the task tuple (default
    :func:`solve_task`). The currents at one rotor position are solved on one mesh."""
    task = task or solve_task
    from torqueforge3d.afm import parallel

    n = len(tasks)
    keys = [t[0] for t in tasks]
    nonlinear = solve_kw.pop("nonlinear", None)
    req = int(p.get("processes3d", 0) or 0)
    w = 1 if n <= 1 or req == 1 else parallel.workers(n, _prisms(p, solve_kw) if req <= 0 else 0, req, keys)
    out: list = [None] * n

    count = 0

    def done(k, res):
        nonlocal count
        out[k] = res
        count += 1
        if progress:
            progress(count, n, label(k, res) if label else f"position {k + 1} of {n}")

    if not parallel.run(w, keys, place_task, [(p, a, solve_kw) for a in keys], task,
                        [(p, a, i, nonlinear, solve_kw, *rest) for a, i, *rest in tasks], done=done,
                        should_stop=should_stop):
        raise InterruptedError("stopped")
    return _consistent(p, tasks, out, solve_kw, nonlinear, task)


def _consistent(p: dict, tasks, out: list, solve_kw: dict, nonlinear, task=None) -> list:
    """If the exact profiles folded the mesh at some positions (these fell back to stepped profiles), the other
    positions again with stepped profiles – one model for all positions (no artificial ripple)."""
    if not any(r.get("fallback") for r in out) or all(r.get("fallback") for r in out):
        return out
    task = task or solve_task
    q = dict(p, exact_profiles=False)
    return [r if r.get("fallback") else task(q, a, i, nonlinear, solve_kw, *rest) | {"fallback": True}
            for r, (a, i, *rest) in zip(out, tasks, strict=True)]


def run_rotation(p: dict, *, current: float | None = None, gamma: float | None = None, positions: int | None = None,
                 nonlinear: bool | None = None, progress=None, should_stop=None, psi_pm: bool = True,
                 field: bool = False, **solve_kw) -> TfmStudyResult:
    """Rotation of one phase with the current following the rotor, the three-phase machine by superposition (module
    docstring). ``psi_pm``: also the no-load flux linkage at θ = 0 (one more solution); ``field``: keep the flux
    density of every solved position (3D field view) and the air-gap field of the first one."""
    validate(p)
    t0 = time.time()
    cur = float(p.get("current", 0.0) if current is None else current)
    gam = float(p.get("gamma", 0.0) if gamma is None else gamma)
    th = angles(positions if positions is not None else p.get("positions", 12))
    n = len(th)
    ii = np.array([-cur * math.sin(math.radians(a + gam)) for a in th])
    # open circuit: the positions beyond 90° are the mirror images of those before (module docstring)
    mirror = cur == 0.0 and p["core"] in ("ui", "u", "cp", "td", "e") and bool(p.get("open_circuit_mirror", True))
    solved = list(range(n // 2 + 1)) if mirror else list(range(n))
    tasks = [(float(th[j]), float(ii[j]), field, True if (field and j == 0) else None) for j in solved]
    if psi_pm:
        tasks.append((0.0, 0.0, False, None))
    ns = len(solved)

    def label(k, r):
        if k >= ns:
            return f"no-load flux linkage at θ = 0: ψ = {r['psi']:.5f} Wb"
        return f"θ = {th[solved[k]]:.1f}° el.: T₁ = {r['torque']:.3f} Nm, ψ₁ = {r['psi']:.5f} Wb"

    res_t = run_tasks(p, tasks, solve_kw=dict(solve_kw, nonlinear=nonlinear), progress=progress,
                      should_stop=should_stop, label=label)
    by = dict(zip(solved, res_t[:ns], strict=True))
    t1, s1, fields = np.zeros(n), np.zeros(n), [None] * n
    for j in range(n):
        if j in by:
            t1[j], s1[j], fields[j] = by[j]["torque"], by[j]["psi"], by[j]["field"]
        else:  # the mirror image of the position 180° − θ_j = θ_(n − j)
            from .fem3d import mirrored_field

            r = by[n - j]
            t1[j], s1[j] = -r["torque"], -r["psi"]
            fields[j] = mirrored_field(r["field"], float(th[j])) if field else None
    info = {"current": cur, "gamma": gam, "positions": n, "solved_positions": ns}
    if psi_pm:
        info["psi_pm"] = res_t[ns]["psi"]
    res = superpose(p, th, ii, t1, s1, info, time.time() - t0)
    res.fields3d = fields if field else None
    res.gap = by[0]["gap"] if field else None
    return res


def run_static(p: dict, *, theta_el: float | None = None, progress=None, field: bool = False, **solve_kw) -> dict:
    """The three-phase machine at one rotor position θ (``theta_el``, default ``p["theta_el"]``) with the currents of
    the trajectory: phase k is phase 0 at θ − k·120° with i(θ − k·120°) = −Î sin(θ − k·120° + γ) – three solutions
    of one phase, exact for magnetically independent phases. Torque of the machine and of every phase, ψ_abc,
    currents; ``field``: the flux density of phase A (3D field view) and its air-gap field (a magnet row)."""
    from .params import magnet_row_centre

    validate(p)
    t0 = time.time()
    th = float(p.get("theta_el", 0.0) if theta_el is None else theta_el)
    cur, gam = float(p.get("current", 0.0)), float(p.get("gamma", 0.0))
    ang = [th - 120.0 * k for k in range(3)]
    ii = [-cur * math.sin(math.radians(a + gam)) for a in ang]
    z = magnet_row_centre(p) if p["core"] in ("ui", "u", "e") else 0.0
    tasks = [(ang[k], ii[k], field and k == 0, -z if k == 0 else None) for k in range(3)]
    res = run_tasks(p, tasks, solve_kw=dict(solve_kw), progress=progress,
                    label=lambda k, r: f"phase {'abc'[k]} at θ = {ang[k]:g}° el.: T = {r['torque']:.3f} Nm, "
                                       f"ψ = {r['psi']:.5f} Wb")
    torques = [r["torque"] for r in res]
    psi = [r["psi"] for r in res]
    out = {"gap": res[0]["gap"], "fields3d": [res[0]["field"]] if field else None, "ndof": res[0]["ndof"],
           "prisms": res[0]["prisms"]}
    return out | {"theta_el": th, "torque_nm": float(sum(torques)), "torque_phases": torques, "psi_abc": psi,
                  "currents": ii, "psi_wb": psi[0], "params": dict(p), "seconds": time.time() - t0}


def superpose(p: dict, th_half, i_half, t_half, psi_half, info: dict, seconds: float = 0.0) -> TfmStudyResult:
    """The full period from half of it (symmetry) and the three phases (shifted copies)."""
    th = np.concatenate([th_half, np.asarray(th_half) + 180.0])
    cur = np.concatenate([i_half, -np.asarray(i_half)])
    t1 = np.concatenate([t_half, t_half])
    s1 = np.concatenate([psi_half, -np.asarray(psi_half)])
    n2 = len(th)
    k3 = n2 // 3
    torque = sum(np.roll(t1, k * k3) for k in range(3))
    psi = np.array([np.roll(s1, k * k3) for k in range(3)])
    return TfmStudyResult(dict(p), th, cur, t1, s1, torque, psi, seconds, dict(info))


def compare_paper(res: TfmStudyResult) -> list[tuple[str, float, float]]:
    """(quantity, model, Table II) of a reference machine (``params["template"]``)."""
    from .params import PAPER_TABLE

    key = res.params.get("template")
    if key not in PAPER_TABLE:
        return []
    t = PAPER_TABLE[key]
    m = res.metrics()
    return [("torque [Nm]", m["torque"], t["T"]), ("ripple [%]", m["ripple_pct"], t["ripple"]),
            ("torque density [Nm/kg]", m["torque_density"], t["tau"]), ("T / m_PM [Nm/kg]", m["torque_per_pm"], t["T_mpm"]),
            ("copper loss [W]", m["p_cu"], t["P_cu"]), ("efficiency [%]", m["efficiency_pct"], t["eta"]),
            ("power factor", m["power_factor"], t["pf"]), ("active mass [kg]", m["m_active"], t["m_act"]),
            ("σ [kN/m²]", m["sigma_knm2"], t["sigma"]), ("l_act [mm]", m["l_act"], t["l_act"])]
