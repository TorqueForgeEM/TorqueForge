"""Analyses of an axial-flux machine with the 2.5D (FEMM slices) and the 3D (NGSolve) model.

* ``static`` – one rotor position at the operating point (Î, γ);
* ``rotation`` – rotor positions over half an electrical period (180° el.; the other half follows from the
  anti-periodicity), currents following the rotor: mean torque, torque ripple, flux linkages, back EMF at load;
* ``no_load`` – the same without current: magnet flux linkage, back EMF, cogging torque.

Back EMF e = dψ/dt from the flux linkage over the full electrical period (spectral derivative).

Rotations solve only the positions that the symmetry of the winding does not give (:mod:`.positions`, exact – a
third of them for the usual windings); parameter ``winding_symmetry`` (default on).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..progress import StepText, prefixed
from .geometry import build_afm, operating_currents


@dataclass
class AfmStudyResult:
    solver: str  # "slices" | "fem3d" | "hybrid"
    study: str
    angles: np.ndarray  # rotor positions [deg mech.]
    torque: np.ndarray  # [Nm]
    psi: np.ndarray  # (n, 3) [Wb]
    psi_dq: np.ndarray  # (n, 2) [Wb]
    currents: np.ndarray  # (n, 3) [A]
    params: dict
    seconds: float = 0.0
    gap: dict = field(default_factory=dict)  # air-gap field at the first position: x [mm], B_z per gap
    info: dict = field(default_factory=dict)
    fields: dict | None = None  # 2.5D field pictures (``field=True``): see :func:`slice_fields`
    fields3d: list | None = None  # 3D (``field=True``): per rotor position the dict of ``AfmSolution.element_field``

    @property
    def p(self) -> int:
        return int(self.params["Zp"])

    def full_period(self) -> tuple[np.ndarray, np.ndarray]:
        """Electrical angle [deg] and ψ_abc over a full period (from half a period by anti-periodicity)."""
        th = self.p * (self.angles - self.angles[0])
        if len(th) < 2:
            return th, self.psi
        return np.r_[th, th + 180.0], np.vstack([self.psi, -self.psi])

    def back_emf(self) -> tuple[np.ndarray, np.ndarray]:
        """Electrical angle [deg] and e_abc [V] at the speed of the parameters (full period, spectral derivative)."""
        th, psi = self.full_period()
        n = len(th)
        if n < 4:
            return th, np.zeros_like(psi)
        omega_el = self.p * float(self.params.get("speed", 1000.0)) * 2 * np.pi / 60  # [rad/s el.]
        k = np.fft.rfftfreq(n, d=1.0 / n)  # harmonic order per electrical period
        spec = np.fft.rfft(psi, axis=0)
        e = np.fft.irfft(1j * k[:, None] * spec, n=n, axis=0) * omega_el
        return th, e

    def summary(self) -> dict:
        """Key figures as plain floats / ints / strings (JSON-safe)."""
        out = self._summary()
        return {k: (v if isinstance(v, str) else int(v) if isinstance(v, int | np.integer) else float(v))
                for k, v in out.items()}

    def _summary(self) -> dict:
        t = self.torque
        out = {"solver": self.solver, "study": self.study, "positions": len(t), "torque_mean": float(np.mean(t)),
               "torque_ripple_pp": float(np.ptp(t)) if len(t) > 1 else 0.0, "psi_d": float(np.mean(self.psi_dq[:, 0])),
               "psi_q": float(np.mean(self.psi_dq[:, 1])), "seconds": self.seconds,
               "torque_min": float(np.min(t)), "torque_max": float(np.max(t)),
               "speed": float(self.params.get("speed", 1000.0))}
        cur = np.asarray(self.currents, dtype=float)
        if len(cur) and self.study != "no_load":  # the current vector of the operating point (as solved)
            out["current"] = float(self.params.get("current", 0.0))
            g = math.radians(float(self.params.get("gamma", 0.0)))
            out["i_d"], out["i_q"] = -out["current"] * math.sin(g), out["current"] * math.cos(g)
        if len(t) > 1:
            if self.study != "no_load":
                out["torque_ripple_pct"] = 100 * out["torque_ripple_pp"] / max(abs(out["torque_mean"]), 1e-9)
            else:
                out["cogging_pp"] = out["torque_ripple_pp"]
            _, e = self.back_emf()
            out["emf_peak"] = float(np.max(np.abs(e[:, 0])))
            if "N_slot" in self.params:
                out["positions_per_cogging_period"] = len(t) * cogging_period_el(self.params) / 180.0
            spec = np.abs(np.fft.rfft(e[:, 0])) * 2 / len(e)
            out["emf_fundamental"] = float(spec[1]) if len(spec) > 1 else 0.0
            out["emf_thd_pct"] = float(100 * np.sqrt(np.sum(spec[2:] ** 2)) / max(spec[1], 1e-12)) if len(spec) > 2 \
                else 0.0
            line = np.abs(np.fft.rfft(e[:, 0] - e[:, 1])) * 2 / len(e)
            out["emf_line_fundamental"] = float(line[1]) if len(line) > 1 else 0.0
            if len(spec) > 3 and spec[1] > 0:
                top = sorted(range(2, len(spec)), key=lambda k: -spec[k])[:3]
                out["emf_harmonics"] = ", ".join(f"{k}: {100 * spec[k] / spec[1]:.1f}" for k in sorted(top))
            _, psi = self.full_period()
            ps = np.abs(np.fft.rfft(psi[:, 0])) * 2 / len(psi)
            out["psi_fundamental"] = float(ps[1]) if len(ps) > 1 else 0.0
        hyb = self.info.get("hybrid")
        if hyb:  # the 3D correction of the hybrid model
            out["hybrid_torque_factor"] = float(hyb["torque_factor"])
            out["hybrid_delta_psi_d"] = float(hyb["delta_psi_d"])
            out["hybrid_delta_psi_q"] = float(hyb["delta_psi_q"])
            out["hybrid_reference"] = " ".join(f"{a:g}" for a in hyb["reference_angles"])
        if len(t) > 1 and "positions_solved" in self.info:
            out["positions_solved"] = int(self.info["positions_solved"])
        return out


def cogging_period_el(p: dict) -> float:
    """Period of the cogging torque [deg el.]: 360° mech. / lcm(Q, 2p), times p. Rotations should resolve it with
    several positions per period, else the torque ripple is aliased."""
    import math

    q, zp = int(p["N_slot"]), int(p["Zp"])
    return zp * 360.0 / math.lcm(q, 2 * zp)


def study_angles(p: dict, study: str, positions: int | None = None) -> np.ndarray:
    """Rotor positions [deg mech.]: one for ``static``, else ``positions`` over 180° el. (end point excluded)."""
    a0 = float(p.get("rotor_angle", 0.0))
    if study == "static":
        return np.array([a0])
    n = int(positions or p.get("positions", 36))
    return a0 + np.arange(n) * (180.0 / int(p["Zp"])) / n


SOLVERS = ("slices", "fem3d", "hybrid")
STUDIES = ("static", "rotation", "no_load")


def study_args(p: dict, solver: str | None, study: str | None, positions: int | None) -> tuple[str, str]:
    """The model and the analysis of :func:`run_study` (default: ``p["solver"]``, ``p["study"]``), checked together
    with the parameters: a misspelt name or key is an error, never silently another analysis."""
    from torqueforge3d.paramcheck import unknown_key_errors

    from .params import ALL_PARAMS, check

    solver = solver or p.get("solver", "slices")
    study = study or p.get("study", "static")
    err = []
    if solver == "both":
        err.append("solver 'both' compares two models: call run_study once with 'slices' and once with 'fem3d'.")
    elif solver not in SOLVERS:
        err.append(f"Unknown solver '{solver}' – one of {', '.join(repr(s) for s in SOLVERS)}.")
    if study not in STUDIES:
        err.append(f"Unknown study '{study}' – one of {', '.join(repr(s) for s in STUDIES)}.")
    if positions is not None and (isinstance(positions, bool) or int(positions) != positions or int(positions) < 2):
        err.append(f"positions must be a whole number ≥ 2 (got {positions!r}).")
    err += unknown_key_errors(p, ALL_PARAMS) + check(p)
    if err:
        raise ValueError("Invalid input: " + " ".join(err))
    return solver, study


def run_study(p: dict, solver: str | None = None, study: str | None = None, *, positions: int | None = None,
              progress=None, should_stop=None, gap_points: int = 0, mesh3d: float | None = None,
              field: bool = False, symmetry: bool | None = None) -> AfmStudyResult:
    """Run one analysis (``solver`` "slices" or "fem3d"; default from the parameters). ``field``: the 2.5D slices
    keep B and A for the field pictures (:attr:`AfmStudyResult.fields`), the 3D model B per prism
    (:attr:`AfmStudyResult.fields3d`). ``symmetry`` (default: the parameter ``winding_symmetry``, on): solve only the
    positions that the winding symmetry does not give (:mod:`.positions`)."""
    from .positions import Map, position_maps, solved_positions

    solver, study = study_args(p, solver, study, positions)
    angles = study_angles(p, study, positions)
    current = 0.0 if study == "no_load" else None
    t0 = time.time()
    say = progress or (lambda _m: None)
    gap = {}
    info = {}
    use_sym = bool(p.get("winding_symmetry", True)) if symmetry is None else bool(symmetry)
    maps = position_maps(p, len(angles)) if use_sym and len(angles) > 1 else [Map(i) for i in range(len(angles))]
    solve = solved_positions(maps)
    fields = fields3d = res = None
    if solver == "slices":
        from .slices import solve_slices

        res = solve_slices(p, angles[solve], current=current, progress=say, should_stop=should_stop,
                           gap_points=gap_points, field=field)
        torque = [r.torque for r in res]
        psi = [r.psi for r in res]
        if res and gap_points:
            s = res[0].slices[len(res[0].slices) // 2]
            gap = {"x_mm": s.gap_x, "radius": s.radius, "b_z": [b[1] for b in s.gap_b], "b_theta": [b[0] for b in
                                                                                                 s.gap_b]}
        info["slices"] = len(res[0].slices) if res else 0
    elif solver == "fem3d":
        torque, psi, fields3d, gap = solve_positions_3d(p, angles[solve], current, mesh3d=mesh3d, field=field,
                                                        gap_points=gap_points, progress=say, should_stop=should_stop,
                                                        info=info)
    else:  # "hybrid" (study_args: nothing else)
        return run_hybrid(p, study, positions=positions, progress=progress, should_stop=should_stop,
                          gap_points=gap_points, mesh3d=mesh3d, field=field, symmetry=symmetry)
    # every position: solved, or from the winding symmetry (up to the first one whose source is missing – Stop)
    row = {idx: k for k, idx in enumerate(solve[:len(torque)])}
    n = next((i for i, mp in enumerate(maps) if mp.source not in row), len(maps))
    info["positions_solved"] = sum(1 for i in range(n) if maps[i].source == i)
    torque_all, psi_all, dq_all, cur_all = [], [], [], []
    for i in range(n):
        mp = maps[i]
        m = build_afm(p, rotor_angle=float(angles[i]))
        m.currents = operating_currents(m, current)
        ps = mp.psi(psi[row[mp.source]])
        torque_all.append(torque[row[mp.source]])
        psi_all.append(ps)
        dq_all.append(m.dq(ps))
        cur_all.append(m.currents)
    angles = angles[:n]
    if res is not None and res and res[0].slices:  # the torque of every radial slice (its part of the total) [Nm]
        info["slice_radii"] = [float(s.radius) for s in res[0].slices]
        info["slice_torque"] = [[float(s.force_x * s.radius * 1e-3) for s in res[row[maps[i].source]].slices]
                                for i in range(n)]
    if res is not None and field:
        fields = slice_fields(p, [res[row[maps[i].source]] for i in range(n)], maps[:n], angles)
    if fields3d is not None:
        fields3d = [fields3d[row[maps[i].source]] if maps[i].source == i else
                    dict(fields3d[row[maps[i].source]], rotor_angle=float(angles[i]), turn_deg=maps[i].turn_deg,
                         field_sign=maps[i].field_sign) for i in range(n)]
    return AfmStudyResult(solver, study, np.asarray(angles), np.asarray(torque_all),
                          np.asarray(psi_all).reshape(-1, 3), np.asarray(dq_all).reshape(-1, 2),
                          np.asarray(cur_all).reshape(-1, 3), dict(p), time.time() - t0, gap, info, fields, fields3d)


def solve_positions_3d(p: dict, angles, current: float | None, *, mesh3d: float | None = None, field: bool = False,
                       gap_points: int = 0, progress=None, should_stop=None, info: dict | None = None,
                       processes: int | None = None):
    """3D solutions at the rotor positions ``angles`` [deg mech.]: torque [Nm] and ψ_abc [Wb] per position, the
    element fields (``field``) and the air-gap field of the first position (``gap_points``); ``info`` collects mesh
    and solver figures. Stops early if ``should_stop()``. Several positions are solved in parallel processes
    (:mod:`.parallel`; ``processes``: default the parameter ``processes3d``, 0 = automatic)."""
    from . import parallel

    say = progress or (lambda _m: None)
    info = {} if info is None else info
    n = len(angles)
    requested = int(p.get("processes3d", 0) if processes is None else processes)
    w = 1
    if n > 1 and requested != 1:
        from .fem3d import build_mesh

        m0 = build_afm(p, rotor_angle=float(angles[0]))
        w = parallel.workers(n, build_mesh(m0, h=mesh3d).n_prisms, requested)
    results: dict[int, dict] = {}
    if w <= 1:
        for k, ang in enumerate(angles):
            if should_stop and should_stop():
                break
            say(StepText(f"3D: position {k + 1}/{n} – meshing and solving", k, n))
            results[k] = parallel.solve_one(p, float(ang), current, mesh3d, field, gap_points if k == 0 else 0)
    else:
        import multiprocessing
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        say(f"3D: {n} positions in {w} processes – starting")
        with ProcessPoolExecutor(w, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=parallel.init_worker, initargs=(parallel.threads(w),)) as ex:
            todo = {ex.submit(parallel.solve_one, p, float(a), current, mesh3d, field, gap_points if k == 0 else 0): k
                    for k, a in enumerate(angles)}
            while todo:
                done, _ = wait(todo, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done:
                    results[todo.pop(f)] = f.result()
                if done:
                    say(StepText(f"3D: {len(results)}/{n} positions solved ({w} processes in parallel)", len(results), n))
                if should_stop and should_stop():
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
    k_done = next((k for k in range(n) if k not in results), n)  # the positions up to the first missing one
    rows = [results[k] for k in range(k_done)]
    if rows:
        info.setdefault("ndof", rows[0]["ndof"])
        info.setdefault("prisms", rows[0]["prisms"])
        info.setdefault("linear_solver", rows[0]["inverse"])
        info["newton_steps"] = info.get("newton_steps", 0) + sum(r["newton_steps"] for r in rows)
        info["processes"] = w
    fields3d = [r["field"] for r in rows] if field else None
    return [r["torque"] for r in rows], [r["psi"] for r in rows], fields3d, (rows[0]["gap"] if rows else {})


# ---------------------------------------------------------------------------------------------------- hybrid model
def hybrid_reference(n: int) -> list[int]:
    """Positions (indices into the n positions of a study) solved in 3D for the hybrid model: the first one and –
    with six or more positions – the one 30° el. later (half the 60° el. period of the winding symmetry: the two see
    different tooth / magnet alignments)."""
    return [0] if n < 6 else [0, round(n / 6)]


def run_hybrid(p: dict, study: str | None = None, *, positions: int | None = None, progress=None, should_stop=None,
               gap_points: int = 0, mesh3d: float | None = None, field: bool = False,
               symmetry: bool | None = None) -> AfmStudyResult:
    """The hybrid model: the 2.5D study (all positions) corrected with 3D solutions at the
    :func:`hybrid_reference` positions (:func:`combine_hybrid`). ``symmetry``: as :func:`run_study` (the 2.5D
    positions)."""
    say = progress or (lambda _m: None)
    s25 = run_study(p, "slices", study, positions=positions, progress=lambda t: say(prefixed("2.5D: ", t)),
                    should_stop=should_stop, gap_points=gap_points, field=field, symmetry=symmetry)
    if should_stop and should_stop():
        return s25
    ref = run_reference_3d(p, s25, progress=say, should_stop=should_stop, mesh3d=mesh3d, field=field)
    return combine_hybrid(s25, ref)


def run_reference_3d(p: dict, s25: AfmStudyResult, *, progress=None, should_stop=None, mesh3d: float | None = None,
                     field: bool = False) -> AfmStudyResult:
    """The 3D solutions of the hybrid model at the reference positions of the 2.5D study ``s25``."""
    angles = np.asarray(s25.angles)[hybrid_reference(len(s25.angles))]
    return reference_3d(p, s25.study, angles, progress=progress, should_stop=should_stop, mesh3d=mesh3d, field=field)


def reference_3d(p: dict, study: str, angles, *, progress=None, should_stop=None, mesh3d: float | None = None,
                 field: bool = False, gap_points: int = 0) -> AfmStudyResult:
    """3D solutions of ``study`` at the rotor positions ``angles`` [deg mech.] only (hybrid model)."""
    t0 = time.time()
    angles = np.asarray(angles, dtype=float)
    current = 0.0 if study == "no_load" else None
    info: dict = {}
    torque, psi, fields3d, gap = solve_positions_3d(p, angles, current, mesh3d=mesh3d, field=field,
                                                    gap_points=gap_points, progress=progress,
                                                    should_stop=should_stop, info=info)
    k = len(torque)
    dq, cur = [], []
    for i in range(k):
        m = build_afm(p, rotor_angle=float(angles[i]))
        m.currents = operating_currents(m, current)
        dq.append(m.dq(psi[i]))
        cur.append(m.currents)
    return AfmStudyResult("fem3d", study, angles[:k], np.asarray(torque), np.asarray(psi).reshape(-1, 3),
                          np.asarray(dq).reshape(-1, 2), np.asarray(cur).reshape(-1, 3), dict(p), time.time() - t0,
                          gap, info, None, fields3d)


def combine_hybrid(s25: AfmStudyResult, ref: AfmStudyResult) -> AfmStudyResult:
    """The 2.5D study corrected with the 3D solutions ``ref`` at some of its positions:

    * flux linkage: the difference 3D − 2.5D of ψ_d and ψ_q at the reference positions (mean) is added at every
      position (harmonics and ripple of ψ stay those of the 2.5D model);
    * torque: the 2.5D torque times the ratio T_3D / T_2.5D at the reference positions (sums); without current (no
      load: cogging) times the square of the ratio of |ψ_dq| (the cogging torque goes with B²).

    The correction is in ``info["hybrid"]``."""
    a25 = np.asarray(s25.angles)
    rows = [int(np.argmin(np.abs(a25 - a))) for a in ref.angles]
    d_dq = np.mean(np.asarray(ref.psi_dq) - np.asarray(s25.psi_dq)[rows], axis=0) if rows else np.zeros(2)
    t25, t3 = float(np.sum(np.asarray(s25.torque)[rows])), float(np.sum(ref.torque))
    f25 = float(np.sum(np.hypot(*np.asarray(s25.psi_dq)[rows].T))) if rows else 0.0
    f3 = float(np.sum(np.hypot(*np.asarray(ref.psi_dq).T))) if rows else 0.0
    k_flux = f3 / f25 if f25 > 0 else 1.0
    loaded = s25.study != "no_load" and abs(t25) > 1e-9
    k_t = t3 / t25 if loaded else k_flux ** 2
    p = s25.params
    psi, psi_dq = [], []
    for ang, ps in zip(a25, s25.psi, strict=True):
        m = build_afm(p, rotor_angle=float(ang))
        v = complex(*d_dq) * np.exp(1j * math.radians(m.d_axis_el))  # the dq correction as a space vector
        corr = np.array([(v * np.exp(-1j * math.radians(a))).real for a in m.phase_axes_el])
        psi.append(np.asarray(ps) + corr)
        psi_dq.append(m.dq(psi[-1]))
    info = dict(s25.info) | {"hybrid": {"reference_angles": [float(a) for a in ref.angles], "torque_factor": k_t,
                                        "torque_factor_from": "torque" if loaded else "flux squared",
                                        "flux_factor": k_flux, "delta_psi_d": float(d_dq[0]),
                                        "delta_psi_q": float(d_dq[1]), "seconds_3d": ref.seconds,
                                        "seconds_25d": s25.seconds, "ndof": ref.info.get("ndof"),
                                        "prisms": ref.info.get("prisms")}}
    return AfmStudyResult("hybrid", s25.study, a25, np.asarray(s25.torque) * k_t, np.asarray(psi).reshape(-1, 3),
                          np.asarray(psi_dq).reshape(-1, 2), np.asarray(s25.currents), dict(p),
                          s25.seconds + ref.seconds, s25.gap, info, s25.fields, ref.fields3d)


def slice_fields(p: dict, res: list, maps: list | None = None, angles=None) -> dict | None:
    """The field pictures of a 2.5D run: ``radii`` of the slices [mm], ``u`` (fraction of the sector length) and
    ``z`` [mm] of the grid, ``sector_deg``, ``angles`` of the rotor positions and ``data`` (positions, slices, 3, nz,
    nu) float16 with B_θ, B_z [T] and A [Wb/m] (x and y of the unrolled slice); ``meshes`` per position and slice the
    FEMM mesh (nodes [mm] in the unrolled slice, triangles) for the mesh display.

    ``res``: per position the solution it follows from; ``maps`` (:class:`.positions.Map`): how. A position from the
    winding symmetry gets the picture of its source turned by ``turn_deg`` (shifted along the slice) and multiplied by
    ``field_sign``; its mesh is the source's, shifted in the view by ``turns`` (per position: turn [deg], sign)."""
    from .slices import field_grid

    if not res or any(s.field is None for r in res for s in r.slices):
        return None
    m = build_afm(p, rotor_angle=float(res[0].rotor_angle))
    u, z = field_grid(m)
    sector = 360.0 if m.full else m.sector_deg
    anti = bool(m.antiperiodic and not m.full)
    maps = maps or [None] * len(res)
    data = []
    for r, mp in zip(res, maps, strict=True):
        d = np.stack([s.field for s in r.slices])
        if mp is not None and (mp.turn_deg or mp.field_sign != 1):
            d = turn_picture(d, mp.turn_deg / sector, mp.field_sign, anti)
        data.append(d)
    turns = [(float(mp.turn_deg), int(mp.field_sign)) if mp is not None else (0.0, 1) for mp in maps]
    return {"radii": np.array([s.radius for s in res[0].slices]), "u": u, "z": z, "sector_deg": sector,
            "angles": np.asarray(angles if angles is not None else [r.rotor_angle for r in res], dtype=float),
            "data": np.stack(data), "meshes": [[s.mesh for s in r.slices] for r in res], "turns": turns,
            "antiperiodic": anti}


def turn_picture(d: np.ndarray, shift: float, sign: int, antiperiodic: bool) -> np.ndarray:
    """Pictures (…, nu) over one sector (cell centres u = (j + ½)/nu) turned by ``shift`` sectors: the value at u is
    the original one at u − ``shift``, continued over the sector boundaries (anti-periodic: reversed in every other
    sector), times ``sign``; linear between the grid points."""
    nu = d.shape[-1]
    src = (np.arange(nu) + 0.5) / nu - shift
    x = src * nu - 0.5  # grid coordinate on the continued picture
    j0 = np.floor(x).astype(int)
    w = (x - j0).astype(np.float32)

    def at(j):
        k = np.floor_divide(j, nu)  # sector of grid point j of the continued picture
        s = np.where((k % 2 != 0) & antiperiodic, -1.0, 1.0).astype(np.float32)
        return d[..., np.mod(j, nu)].astype(np.float32) * s

    return (sign * ((1 - w) * at(j0) + w * at(j0 + 1))).astype(d.dtype)
