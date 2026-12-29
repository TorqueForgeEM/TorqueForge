"""Analyses of the 3D machine classes (axial and transverse flux) that need no iron losses – the radial-flux analyses
of TorqueForge on the AFM / TFM models:

* **flux maps** ψ_d(i_d, i_q), ψ_q(i_d, i_q) and the torque on a polar (Î × γ) or Cartesian (i_d × i_q) grid, at the
  rotor position of the FEMM tab or averaged over a rotation – MTPA, L_d / L_q, the characteristic current;
* the **current angle sweep** at Î (the fast basis of the torque–speed estimate);
* the **torque–speed estimate** (evaluated live from the flux maps or the sweep, current and voltage limit, R_s);
* the **demagnetisation check** – no load, overcurrent −k_OC·Î, the peak of a three-phase short circuit (flux maps,
  linear model or a manual factor) and the demagnetisation map over the d-q plane;
* the **centrifugal stresses** of the rotor (:func:`rotor_mechanics`).

The flux and torque data go into the classes of :mod:`torqueforge.femm.fluxmap`, the demagnetisation data into those of
:mod:`torqueforge.femm.demag` – the radial-flux evaluation, plots and short-circuit model work on them unchanged. The
field solutions come from a *backend* of the machine class (:mod:`torqueforge3d.afm.points`,
:mod:`torqueforge3d.tfm.points`): ``backend.solve(points, mode, hpar=…)`` solves current vectors (Î, γ) fixed in the
rotor frame (the currents follow the rotor) at the positions of ``mode``:

* ``{"kind": "fixed"}`` – the rotor position of the inputs;
* ``{"kind": "rotation", "span_el": 60 | 360, "steps_per_60": n}`` – averaged over a rotation;
* ``{"kind": "demag", "positions": n}`` – the positions of the demagnetisation check.

Demagnetisation without element correspondence
----------------------------------------------
The AFM (2.5D slices and 3D) and the TFM mesh every rotor position anew, so the magnet elements differ from position to
position. H along the magnetisation, H_∥ = B·m̂/(μ0·μr) − H_c (linear magnets, as in FEMM), is therefore evaluated at
fixed sample points of the magnets in the rotor frame (a regular grid in every magnet, weighted with its volume): the
same points at every position, so the minimum over the positions and the demagnetised volume share are those of the
radial-flux check.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .progress import prefixed

MU0 = 4e-7 * math.pi
# the analyses of the Analyses tab (run tick) that the 3D machine classes add to rotation and open circuit
EXTRA_RUNS = (("fluxmap", "run_fluxmap"), ("torque_speed", "run_torque_speed"), ("demag", "run_demag"),
              ("mechanics", "run_mech"))
EXTRA_RUN_KEYS = tuple(run for _k, run in EXTRA_RUNS)
# the parts solved with the field model (the torque–speed estimate and the mechanics are evaluated live)
PARTS = ("fluxmap", "angle_sweep", "demag", "demag_map")
PART_TITLES = {"fluxmap": "flux maps", "angle_sweep": "current angle sweep", "demag": "demagnetisation check",
               "demag_map": "demagnetisation map"}


# ---------------------------------------------------------------------------------------------------- results
@dataclass
class PointResult:
    """One current vector (Î, γ) fixed in the rotor frame, solved at the positions of a mode."""

    current: float
    gamma: float  # [deg] from the q-axis
    torque: float  # mean over the positions [Nm]
    psi_d: float  # mean [Wb]
    psi_q: float
    psi_abc: np.ndarray  # (3,) at the first position [Wb]
    positions: int = 1
    hpar: np.ndarray | None = None  # (positions, samples) H along the magnetisation [A/m] (NaN: not in a magnet)
    torque_pos: np.ndarray | None = None  # (positions,) [Nm]
    dq_pos: np.ndarray | None = None  # (positions, 2) ψ_d, ψ_q [Wb]

    @property
    def i_d(self) -> float:
        return -self.current * math.sin(math.radians(self.gamma))

    @property
    def i_q(self) -> float:
        return self.current * math.cos(math.radians(self.gamma))


@dataclass
class MagnetSamples:
    """Sample points of the magnets in the rotor frame (see the module docstring): ``element_centroids`` (M, 2 | 3)
    [mm] (the name of the radial-flux mesh, for :class:`torqueforge.femm.demag.DemagResult`), ``volumes`` (M,) [mm³]
    and ``piece`` (M,) the magnet of every point."""

    element_centroids: np.ndarray
    volumes: np.ndarray
    piece: np.ndarray
    description: str = ""


@dataclass
class Extras3d:
    """The parts solved for one set of inputs (each with the key of its settings, see :func:`part_keys`)."""

    fluxmap: object | None = None  # PolarFluxMap | FluxMapResult
    angle_sweep: object | None = None  # CurrentAngleSweep
    demag: object | None = None  # torqueforge.femm.demag.DemagResult
    demag_map: object | None = None  # DemagMap
    seconds: dict = field(default_factory=dict)  # part -> solver time [s]
    notes: dict = field(default_factory=dict)  # part -> [notes]
    model: str = ""  # the field model ("2.5D (FEMM)", "3D (NGSolve)", …)
    models: dict = field(default_factory=dict)  # part -> its field model (stored parts of several runs)


def pole_model(pole_pairs: int) -> SimpleNamespace:
    """The stand-in of the radial-flux ``FemmModel`` that the flux-map classes need (the pole pairs only)."""
    return SimpleNamespace(pole_pairs=int(pole_pairs))


# ---------------------------------------------------------------------------------------------------- the plan
def plan3d(analyses: dict) -> dict:
    """The resolved plan of the Analyses tab (:func:`torqueforge.femm.settings.analysis_plan`) for a 3D machine class:
    a permanent-magnet machine without field winding, no efficiency map (needs iron losses). The demagnetisation: the
    check (its load cases, the own current point, the d-q map) – the critical current is not re-solved here (a 3D
    solution per refinement step), it is the linear estimate between the solutions of the check (labelled so)."""
    from torqueforge.femm.settings import analysis_plan

    v = dict(analyses) | {"type_id": "spmsm", "run_effmap": False, "half_wave": False, "sixth_period": True,
                          "demag_scmap": False, "run_demag_crit": False}
    return analysis_plan(v)


def requested_parts(plan: dict) -> list[str]:
    """The field-model parts of the plan, in the order they run (the short circuit may use the flux maps)."""
    out = []
    if plan.get("fluxmap"):
        out.append("fluxmap")
    if plan.get("angle_sweep"):
        out.append("angle_sweep")
    if plan.get("demag"):
        out.append("demag")
    if plan.get("demag_map"):
        out.append("demag_map")
    return out


def _round(a) -> list:
    return [round(float(x), 9) for x in np.ravel(a)]


def part_keys(plan: dict, live: dict) -> dict:
    """The settings every part depends on beyond the machine inputs (a changed key: the part runs again). ``live``:
    the inputs of the short circuit (u_dc, connection, R_s, n_max)."""
    fm = None
    if plan.get("fluxmap"):
        grid = plan.get("map_grid", "polar")
        axes = ((_round(plan["current_fractions"]), _round(plan["map_gammas"])) if grid == "polar"
                else (_round(plan["id_fractions"]), _round(plan["iq_fractions"])))
        fm = (grid, axes, float(plan.get("map_span_el", 0.0)), int(plan.get("map_steps_per_60", 6)))
    out = {"fluxmap": fm, "angle_sweep": _round(plan["gammas"]) if plan.get("angle_sweep") else None}
    ds = plan.get("demag_settings", {})
    if plan.get("demag"):
        sc = dict(ds) if ds.get("short_circuit") else {"short_circuit": False}
        out["demag"] = (sorted((k, str(v)) for k, v in ds.items()), sorted((k, str(v)) for k, v in sc.items()),
                        sorted((k, str(v)) for k, v in live.items()) if ds.get("short_circuit") else None)
    else:
        out["demag"] = None
    out["demag_map"] = ((_round(plan["demag_map_fractions"]), _round(plan["demag_map_gammas"]),
                         int(ds.get("positions", 6))) if plan.get("demag_map") else None)
    return out


# ---------------------------------------------------------------------------------------------------- run
def run_extras(backend, plan: dict, parts: list[str], *, current: float, live: dict, basis=None, progress=None,
               should_stop=None) -> Extras3d:
    """Solve the ``parts`` of ``plan`` with the field ``backend``. ``current``: the drive limit Î_max [A] (Operating Point tab, Drive Limits);
    ``live``: inputs of the short circuit (``u_dc``, ``connection``, ``r_phase``, ``n_max``, ``temp`` magnet
    temperature); ``basis``: flux maps or sweep of an earlier run for the short circuit."""
    say = progress or (lambda _t: None)
    out = Extras3d(model=getattr(backend, "label", ""))
    i_rated = float(current)
    if i_rated <= 0 and any(k in parts for k in ("fluxmap", "angle_sweep", "demag", "demag_map")):
        raise ValueError("The flux maps, the current angle sweep and the demagnetisation check need a current Î_max > "
                         "0 (Drive Limits in the Operating Point tab).")

    def stopped() -> bool:
        return bool(should_stop and should_stop())

    for part in parts:
        if stopped():
            break
        t0 = time.time()
        say(f"{PART_TITLES[part]} – starting")
        prog = (lambda t, part=part: say(prefixed(f"{PART_TITLES[part]}: ", t, part)))
        if part == "fluxmap":
            out.fluxmap = flux_map(backend, plan, i_rated, progress=prog, should_stop=should_stop)
        elif part == "angle_sweep":
            out.angle_sweep = angle_sweep(backend, plan, i_rated, progress=prog, should_stop=should_stop)
        elif part == "demag":
            b = out.fluxmap or out.angle_sweep or basis
            out.demag = demag_check(backend, plan, i_rated, live, basis=b, progress=prog, should_stop=should_stop)
        elif part == "demag_map":
            out.demag_map = demag_map(backend, plan, i_rated, live, progress=prog, should_stop=should_stop)
        out.seconds[part] = time.time() - t0
    return out


def _check(res: list, n: int) -> list:
    if len(res) < n:
        raise InterruptedError("stopped")
    return res


def map_mode(plan: dict) -> dict:
    span = float(plan.get("map_span_el", 0.0))
    if span <= 0:
        return {"kind": "fixed"}
    return {"kind": "rotation", "span_el": span, "steps_per_60": int(plan.get("map_steps_per_60", 6))}


def flux_map(backend, plan: dict, i_rated: float, progress=None, should_stop=None):
    """The flux map of the plan (polar or Cartesian grid) as :class:`~torqueforge.femm.fluxmap.PolarFluxMap` /
    :class:`~torqueforge.femm.fluxmap.FluxMapResult`."""
    from torqueforge.femm.fluxmap import FluxMapResult, PolarFluxMap

    t0 = time.time()
    mode = map_mode(plan)
    span = float(plan.get("map_span_el", 0.0))
    grid = plan.get("map_grid", "polar")
    model = pole_model(backend.pole_pairs)
    if grid == "polar":
        currents = i_rated * np.asarray(plan["current_fractions"], dtype=float)
        gammas = np.asarray(plan["map_gammas"], dtype=float)
        pts = [(0.0, 0.0)] + [(float(c), float(g)) for c in currents[1:] for g in gammas]
        res = _check(backend.solve(pts, mode, progress=progress, should_stop=should_stop), len(pts))
        ni, ng = len(currents), len(gammas)
        psd, psq, tq = np.zeros((ni, ng)), np.zeros((ni, ng)), np.zeros((ni, ng))
        pabc = np.zeros((ni, ng, 3))
        psd[0], psq[0], tq[0], pabc[0] = res[0].psi_d, res[0].psi_q, res[0].torque, res[0].psi_abc
        for k, r in enumerate(res[1:]):
            a, b = divmod(k, ng)
            psd[a + 1, b], psq[a + 1, b], tq[a + 1, b], pabc[a + 1, b] = r.psi_d, r.psi_q, r.torque, r.psi_abc
        return PolarFluxMap(model=model, rotor_angle_mech=backend.rotor_angle, current_unit="A", currents=currents,
                            gammas=gammas, psi_d=psd, psi_q=psq, torque=tq, psi_abc=pabc,
                            flux_linkage_per_turn=False, solve_seconds=time.time() - t0, i_rated=i_rated,
                            rotor_span_el=backend.span_of(mode) if span > 0 else 0.0)
    i_d = i_rated * np.asarray(plan["id_fractions"], dtype=float)
    i_q = i_rated * np.asarray(plan["iq_fractions"], dtype=float)
    pts = [(float(math.hypot(d, q)), float(math.degrees(math.atan2(-d, q)))) for d in i_d for q in i_q]
    res = _check(backend.solve(pts, mode, progress=progress, should_stop=should_stop), len(pts))
    shape = (len(i_d), len(i_q))
    return FluxMapResult(model=model, rotor_angle_mech=backend.rotor_angle, current_unit="A", i_d=i_d, i_q=i_q,
                         psi_d=np.array([r.psi_d for r in res]).reshape(shape),
                         psi_q=np.array([r.psi_q for r in res]).reshape(shape),
                         torque=np.array([r.torque for r in res]).reshape(shape),
                         psi_abc=np.array([r.psi_abc for r in res]).reshape(*shape, 3), flux_linkage_per_turn=False,
                         solve_seconds=time.time() - t0, i_rated=i_rated,
                         rotor_span_el=backend.span_of(mode) if span > 0 else 0.0)


def angle_sweep(backend, plan: dict, i_rated: float, progress=None, should_stop=None):
    """The current angle sweep at Î plus the no-load point (rotor position of the inputs)."""
    from torqueforge.femm.fluxmap import CurrentAngleSweep

    t0 = time.time()
    gammas = np.asarray(plan["gammas"], dtype=float)
    pts = [(0.0, 0.0)] + [(i_rated, float(g)) for g in gammas]
    res = _check(backend.solve(pts, {"kind": "fixed"}, progress=progress, should_stop=should_stop), len(pts))
    r0, rs = res[0], res[1:]
    return CurrentAngleSweep(model=pole_model(backend.pole_pairs), rotor_angle_mech=backend.rotor_angle,
                             current_unit="A", gammas=gammas, psi_d=np.array([r.psi_d for r in rs]),
                             psi_q=np.array([r.psi_q for r in rs]), torque=np.array([r.torque for r in rs]),
                             psi_abc=np.array([r.psi_abc for r in rs]), psi_d0=float(r0.psi_d),
                             psi_q0=float(r0.psi_q), torque0=float(r0.torque), flux_linkage_per_turn=False,
                             solve_seconds=time.time() - t0, i_rated=i_rated)


# ---------------------------------------------------------------------------------------------------- demagnetisation
def _demag_mode(plan: dict, n: int | None = None) -> dict:
    return {"kind": "demag", "positions": int(n or plan["demag_settings"].get("positions", 6))}


def _case(name: str, r: PointResult):
    from torqueforge.femm.demag import DemagCase

    return DemagCase(name=name, i_d=r.i_d, i_q=r.i_q, hpar=np.asarray(r.hpar, dtype=float), psi_d=r.psi_d,
                     psi_q=r.psi_q, torque=r.torque)


def demag_check(backend, plan: dict, i_rated: float, live: dict, basis=None, progress=None, should_stop=None):
    """No load, overcurrent and a q-axis solution, then the short-circuit peak and its solution (as the radial-flux
    check, :func:`torqueforge.femm.runner._run_demag`)."""
    from torqueforge.femm.demag import DemagResult
    from torqueforge.femm.short_circuit import prefault_point, short_circuit

    p = plan["demag_settings"]
    mode = _demag_mode(plan)
    k_oc = float(p["k_oc"])
    pts = [(0.0, 0.0), (k_oc * i_rated, 90.0)]
    if p.get("own"):  # the own current point (Î, γ)
        pts.append((float(p.get("own_current", 0.0)), float(p.get("own_gamma", 90.0))))
    res = _check(backend.solve(pts, mode, hpar=True, progress=progress, should_stop=should_stop), len(pts))
    (qax,) = _check(backend.solve([(i_rated, 0.0)], _demag_mode(plan, 1), progress=progress,
                                  should_stop=should_stop), 1)
    noload, oc = _case("noload", res[0]), _case("overcurrent", res[1])
    qcase = _case("q_axis", qax)
    cases = {"noload": noload, "overcurrent": oc}
    if p.get("own"):
        cases["own"] = _case("own", res[2])
    notes: list[str] = []
    checks = tuple(c for c in ("overcurrent", "short_circuit", "own") if p.get(c))
    sc = None
    if p.get("short_circuit"):
        own = (noload.psi_d, (oc.psi_d - noload.psi_d) / (-k_oc * i_rated), qcase.psi_q / i_rated)
        method, basis, linear, src, msg = _sc_model(p["method"], basis, own, i_rated)
        notes += msg
        pre = prefault_point(p["prefault"], basis, i_rated, float(p.get("current", 0.0)), float(p.get("gamma", 0.0)),
                             linear)
        speed, speed_note = _sc_speed(p, live, basis, linear, i_rated, backend.pole_pairs)
        if progress:
            progress(f"short-circuit transient at {speed:.0f} rpm")
        sc = short_circuit(method, speed_rpm=speed, pole_pairs=backend.pole_pairs,
                           r_phase=float(live.get("r_phase", 0.0)), i_rated=i_rated, prefault=pre,
                           maps=basis if method == "maps" else None, linear=linear, k_manual=float(p.get("k_sc", 2.0)))
        sc.notes.insert(0, speed_note)
        if method == "linear":
            sc.notes.insert(0, f"Linear parameters from {src}.")
        cur, g = math.hypot(sc.peak_id, sc.peak_iq), math.degrees(math.atan2(-sc.peak_id, sc.peak_iq))
        (rsc,) = _check(backend.solve([(cur, g)], mode, hpar=True, progress=progress, should_stop=should_stop), 1)
        cases["short_circuit"] = _case("short_circuit", rsc)
    cases["q_axis"] = qcase
    ms = backend.magnet_samples()
    hc, mu_r = backend.magnet_data()
    notes.append(f"H along the magnetisation at {len(ms.volumes)} sample points of the magnets in the rotor frame "
                 f"({ms.description}); every rotor position is meshed anew.")
    return DemagResult(base=ms, elements=np.arange(len(ms.volumes)), areas=np.asarray(ms.volumes, dtype=float),
                       piece=np.asarray(ms.piece, dtype=int), rotor_angles=backend.demag_angles(mode["positions"]),
                       temp=float(live.get("temp", 20.0)), mu_r=mu_r, hc=hc, i_rated=i_rated, current_unit="A",
                       cases=cases, short_circuit=sc, checks=checks, k_oc=k_oc, notes=notes)


def demag_map(backend, plan: dict, i_rated: float, live: dict, progress=None, should_stop=None):
    """Demagnetisation over the d-q plane: the current vectors of a polar grid over the positions of the check."""
    from torqueforge.femm.demag import DemagMap

    currents = i_rated * np.asarray(plan["demag_map_fractions"], dtype=float)
    gammas = np.asarray(plan["demag_map_gammas"], dtype=float)
    pts = [(0.0, 0.0)] + [(float(c), float(g)) for c in currents[1:] for g in gammas]
    res = _check(backend.solve(pts, _demag_mode(plan), hpar=True, progress=progress, should_stop=should_stop),
                 len(pts))
    m = res[0].hpar.shape[1]
    hmin = np.zeros((len(currents), len(gammas), m), dtype=np.float32)
    hmin[0, :] = _hmin(res[0].hpar)
    for k, r in enumerate(res[1:]):
        a, b = divmod(k, len(gammas))
        hmin[a + 1, b] = _hmin(r.hpar)
    return DemagMap(currents=currents, gammas=gammas, hpar_min=hmin, i_rated=i_rated, current_unit="A",
                    temp=float(live.get("temp", 20.0)))


def _hmin(h: np.ndarray) -> np.ndarray:
    """H_∥ of every sample point at its worst position (NaN positions – outside a magnet there – left out)."""
    h = np.asarray(h, dtype=float)
    with np.errstate(all="ignore"):
        out = np.nanmin(np.where(np.isnan(h), np.inf, h), axis=0)
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


def _sc_model(want: str, basis, own_linear, i_rated: float):
    """As :func:`torqueforge.femm.runner._sc_model` (absolute currents only)."""
    from torqueforge.femm.short_circuit import linear_parameters

    notes = []
    from torqueforge.femm.fluxmap import is_flux_map

    maps_ok = is_flux_map(basis)  # (a current angle sweep is not a flux map)
    method = want
    if method == "auto":
        method = "maps" if maps_ok else "linear"
    if method == "maps" and not maps_ok:
        notes.append("Short circuit: no flux maps for these inputs – the linear model is used (tick 'Flux map "
                     "generation' or a torque–speed method with flux maps for the flux-map simulation).")
        method = "linear"
    linear, src = None, ""
    if basis is not None:
        linear = linear_parameters(basis, i_rated)
        src = "flux maps" if maps_ok else "current angle sweep"
    elif own_linear is not None:
        linear = own_linear
        src = "the demagnetisation solutions (no load, −k_OC·Î, i_q = Î)"
    if method == "linear" and linear is None:
        raise ValueError("Short circuit: no flux data for the linear model.")
    return method, basis, linear, src, notes


def _sc_speed(p: dict, live: dict, basis, linear, i_rated: float, pole_pairs: int) -> tuple[float, str]:
    """As :func:`torqueforge.femm.runner._sc_speed`."""
    from torqueforge.femm.short_circuit import base_speed, flux_at, prefault_point
    from torqueforge.winding import phase_voltage_limit

    n_max = float(live.get("n_max", 10000.0))
    if p.get("speed_mode", "base") == "manual":
        n = float(p.get("speed", 3000.0))
        return n, f"Short circuit at the manual speed {n:.0f} rpm."
    i_mtpa = prefault_point("mtpa", basis, i_rated, linear=linear)
    v_max = phase_voltage_limit(float(live.get("u_dc", 400.0)), live.get("connection", "star"))
    n_b = base_speed(flux_at(basis, linear, *i_mtpa), i_mtpa, float(live.get("r_phase", 0.0)), v_max, pole_pairs)
    if not n_b > 0:
        return n_max, (f"Short circuit at n_max = {n_max:.0f} rpm: the voltage limit ({v_max:.0f} V) does not even "
                       "carry Î at standstill.")
    if n_b > n_max:
        return n_max, f"Short circuit at n_max = {n_max:.0f} rpm (the base speed {n_b:.0f} rpm lies above the range)."
    return n_b, (f"Short circuit at the base speed {n_b:.0f} rpm (MTPA at Î = {i_rated:g} A reaches the voltage limit "
                 f"{v_max:.0f} V).")


# ---------------------------------------------------------------------------------------------------- live evaluations
_TORQUE_SPEED: list = []  # [basis, values, result]: the last estimates (seconds each; asked for at every redraw)


def torque_speed_of(extras: Extras3d | None, plan: dict, live: dict):
    """The torque–speed estimate from the sweep (fast) or the flux maps: ``(TorqueSpeedResult | None, error)``."""
    from torqueforge.femm.fluxmap import torque_speed

    if extras is None:
        return None, ""
    basis = extras.angle_sweep if plan.get("angle_sweep") else extras.fluxmap
    basis = basis or extras.angle_sweep or extras.fluxmap
    if basis is None:
        return None, ""
    key = {k: live.get(k) for k in ("u_dc", "r_phase", "n_max", "connection", "strategy", "model_note")}
    for b, k, ts in _TORQUE_SPEED:
        if b is basis and k == key:
            return ts, ""
    try:
        ts = torque_speed(basis, float(live["u_dc"]), float(live.get("r_phase", 0.0)), float(live["n_max"]),
                          connection=live.get("connection", "star"), strategy=live.get("strategy", "mtpa"))
    except Exception as e:  # noqa: BLE001 – shown in the table
        return None, f"Torque–speed: {e}"
    ts.notes = [n.replace("2D model without end-winding leakage", live.get("model_note", "3D model"))
                for n in ts.notes]
    _TORQUE_SPEED.append((basis, key, ts))
    del _TORQUE_SPEED[:-3]
    return ts, ""


def demag_evaluation(extras: Extras3d | None, materials: dict, analyses: dict):
    """Margins and critical currents with the coercivity data of the Materials tab (live)."""
    if extras is None or extras.demag is None:
        return None
    from torqueforge.femm.demag import evaluate_demag
    from torqueforge.femm.settings import magnet_demag_data

    return evaluate_demag(extras.demag, magnet_demag_data(materials), float(analyses.get("demag_tol", 1.0)) / 100.0,
                          dmap=extras.demag_map)


# ---------------------------------------------------------------------------------------------------- sample points
def grid_points(poly, n_target: int = 400) -> tuple[np.ndarray, float]:
    """Cell centres of a square grid inside the polygon (about ``n_target`` of them) and the cell area."""
    import shapely

    if poly.is_empty or poly.area <= 0:
        return np.zeros((0, 2)), 0.0
    h = math.sqrt(poly.area / max(n_target, 1))
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0 + h / 2, x1, h)
    ys = np.arange(y0 + h / 2, y1, h)
    if not len(xs) or not len(ys):
        c = poly.representative_point()
        return np.array([[c.x, c.y]]), float(poly.area)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    inside = shapely.contains_xy(poly, xx.ravel(), yy.ravel())
    pts = np.column_stack([xx.ravel()[inside], yy.ravel()[inside]])
    if not len(pts):
        c = poly.representative_point()
        return np.array([[c.x, c.y]]), float(poly.area)
    return pts, float(poly.area) / len(pts)  # the cells carry the exact area of the magnet


# ---------------------------------------------------------------------------------------------------- mechanics
@dataclass
class RingPart:
    """An annulus of the rotor (plane stress, axisymmetric): radii [mm], material and the load of the magnets on it."""

    name: str
    r_in: float
    r_out: float
    E: float  # [Pa]
    nu: float
    rho: float  # density incl. smeared masses carried by body forces [kg/m³]
    rho_own: float  # density of the part itself [kg/m³]
    # magnets held by a surface of the ring: (surface "in" | "out", mass per unit area of that surface at 1 m radius of
    # their centre: ρ_m·h_m·α·r_c/r_s [kg/m²], centre radius r_c [mm]); the pressure is q = m·ω²·r_c
    surface_load: tuple | None = None


@dataclass
class MechRotor:
    """Centrifugal stresses of the rotor of a 3D machine class, linear elastic, ∝ ω² (solved at 1 rad/s)."""

    kind: str  # "disc" (AFM) | "ring" (TFM)
    parts: list  # RingPart
    yield_strength: float  # [Pa]
    air_gap: float  # [mm]
    gap_radius: float  # radius of the rotor surface at the air gap [mm] (radial growth there)
    gap_radial: bool  # the air gap is radial (TFM): the growth closes it; AFM: axial gap, growth along it
    bond: list = field(default_factory=list)  # (name, kind "shear" | "tension", stress at 1 rad/s [Pa], where)
    notes: list = field(default_factory=list)
    label: str = ""
    outer: bool = False  # the rotor outside the stator (TFM with inner stator): its growth opens the air gap

    def profile(self, part: RingPart, speed_rpm: float, n: int = 81) -> dict:
        """σ_r, σ_θ, von Mises [Pa] and u_r [m] over the radius of ``part`` at ``speed_rpm``."""
        w2 = (speed_rpm * math.pi / 30.0) ** 2
        r = np.linspace(part.r_in, part.r_out, n) * 1e-3
        a, b, nu = part.r_in * 1e-3, part.r_out * 1e-3, part.nu
        s_a, s_b = 0.0, 0.0
        if part.surface_load is not None:
            side, m, rc = part.surface_load
            q = m * w2 * rc * 1e-3  # [Pa]
            if side == "in":  # magnets inside the ring (outer rotor): they press on its inner surface
                s_a = -q
            else:  # magnets on the outer surface (inner rotor): their bond pulls the surface outwards
                s_b = q
        k_r, k_t = (3 + nu) / 8 * part.rho * w2, (1 + 3 * nu) / 8 * part.rho * w2
        # σ_r = A + B/r² − k_r r², σ_r(a) = s_a, σ_r(b) = s_b
        bb = (s_a - s_b + k_r * (a * a - b * b)) / (1 / (a * a) - 1 / (b * b))
        aa = s_b - bb / (b * b) + k_r * b * b
        sr = aa + bb / r**2 - k_r * r**2
        st = aa - bb / r**2 - k_t * r**2
        vm = np.sqrt(sr**2 - sr * st + st**2)
        u = r / part.E * (st - nu * sr)
        return {"r": r * 1e3, "sigma_r": sr, "sigma_t": st, "von_mises": vm, "u": u}

    def evaluate(self, speed_rpm: float) -> dict:
        """Key figures at ``speed_rpm``: per part the highest von Mises stress and its radius, the safety factor and the
        speed at which the lamination yields (stresses ∝ n²), the radial growth at the air gap, the bond stresses."""
        out = {"speed_rpm": float(speed_rpm), "parts": {}, "yield": self.yield_strength}
        worst = 0.0
        growth = 0.0
        for part in self.parts:
            pr = self.profile(part, speed_rpm)
            k = int(np.argmax(pr["von_mises"]))
            out["parts"][part.name] = {"max": float(pr["von_mises"][k]), "radius": float(pr["r"][k]),
                                       "hoop_max": float(np.max(pr["sigma_t"])), "radial_max": float(np.max(pr["sigma_r"])),
                                       "profile": pr}
            worst = max(worst, float(pr["von_mises"][k]))
            if part.r_in - 1e-6 <= self.gap_radius <= part.r_out + 1e-6:
                growth = float(np.interp(self.gap_radius, pr["r"], pr["u"]))
        w2 = (speed_rpm * math.pi / 30.0) ** 2
        out["max"] = worst
        out["safety"] = self.yield_strength / worst if worst > 0 else math.inf
        out["yield_speed"] = speed_rpm * math.sqrt(out["safety"]) if worst > 0 else math.inf
        out["growth"] = growth  # [m]
        out["growth_gap_pct"] = 100 * growth * 1e3 / self.air_gap if self.air_gap > 0 else math.nan
        out["bond"] = [(name, kind, s1 * w2, where) for name, kind, s1, where in self.bond]
        return out


def ring_parts_check(parts: list) -> None:
    for p in parts:
        if not p.r_out > p.r_in > 0:
            raise ValueError(f"Mechanics: {p.name} has no radial extent ({p.r_in:.2f} … {p.r_out:.2f} mm).")
