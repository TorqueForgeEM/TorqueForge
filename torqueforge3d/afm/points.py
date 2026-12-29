"""Current vectors of an axial-flux machine for the analyses of :mod:`torqueforge3d.analyses3d` (flux maps, current
angle sweep, demagnetisation): the backend :class:`AfmBackend` with the 2.5D slices, the 3D model or the hybrid of both.

A point is a current vector (Î, γ) fixed in the rotor frame – the phase currents follow the rotor
(:func:`.geometry.operating_currents`). It is solved at the rotor position of the inputs, over a rotation (mean values;
the winding symmetry of :mod:`.positions` gives two thirds of the positions of the usual windings exactly) or at the
positions of the demagnetisation check (one slot pitch, H along the magnetisation at sample points carried with the
rotor). The 3D positions of all points of a part run in one pool of processes (:mod:`.parallel`).

The model *Both* of the Analyses tab compares 2.5D and 3D for rotation and open circuit; these analyses use its 3D
model. The hybrid model corrects the 2.5D mean values of a rotation with 3D solutions at its reference positions (as the
hybrid rotation, :func:`.study.combine_hybrid`); at a single rotor position that correction makes it the 3D solution,
so the fixed-position maps and the demagnetisation check of the hybrid model are solved in 3D.
"""

from __future__ import annotations

import math

import numpy as np

from ..analyses3d import MU0, MagnetSamples, PointResult, grid_points
from ..progress import StepText, prefixed
from .geometry import MAGNET, build_afm, phase_axes

MODEL_LABEL = {"slices": "2.5D (FEMM slices)", "fem3d": "3D (NGSolve)", "hybrid": "hybrid (2.5D + 3D correction)"}
SAMPLES_PER_FACE = 300  # sample points per magnet face of the 3D model (× 3 through the thickness)
SAMPLES_PER_RECT = (24, 4)  # 2.5D: along the slice × through the magnet


class AfmBackend:
    def __init__(self, p: dict, solver: str | None = None):
        self.p = dict(p)
        s = solver or p.get("solver", "slices")
        self.solver = "fem3d" if s == "both" else s if s in MODEL_LABEL else "slices"
        self.label = MODEL_LABEL[self.solver]
        self.zp = int(p["Zp"])
        self.q = int(p["N_slot"])
        self.rotor_angle = float(p.get("rotor_angle", 0.0))
        from .shapes import tooth_coils

        self.axes = phase_axes(tooth_coils(self.p), self.zp)
        self._samples: dict = {}

    @property
    def pole_pairs(self) -> int:
        return self.zp

    # ------------------------------------------------------------------ positions
    def span_of(self, mode: dict) -> float:
        return float(mode.get("span_el", 0.0))

    def positions(self, mode: dict) -> tuple[np.ndarray, list | None]:
        """Rotor positions [deg mech.] of ``mode`` and the winding-symmetry maps (None: every position solved)."""
        from .positions import position_maps

        a0 = self.rotor_angle
        kind = mode["kind"]
        if kind == "fixed":
            return np.array([a0]), None
        if kind == "demag":
            return self.demag_angles(int(mode["positions"])), None
        span, steps = float(mode["span_el"]), int(mode["steps_per_60"])
        sym = bool(self.p.get("winding_symmetry", True))
        if span > 359:  # ψ_d, ψ_q and the torque repeat every half period: the mean over it is the mean over the period
            n = max(2, 3 * steps)
            maps = position_maps(self.p, n) if sym else None
        else:
            n = max(1, round(steps * span / 60.0))
            maps = position_maps(self.p, 3 * n)[:n] if sym and n > 1 else None
            if maps is not None and any(m.source >= n for m in maps):
                maps = None
        step = 180.0 / (3 * steps) if span > 359 else span / n
        return a0 + np.arange(n) * step / self.zp, maps

    def demag_angles(self, n: int) -> np.ndarray:
        """Positions of the demagnetisation check: n over one slot pitch [deg mech.]."""
        n = max(1, int(n))
        return self.rotor_angle + np.arange(n) * (360.0 / self.q) / n

    # ------------------------------------------------------------------ magnets
    def magnet_data(self) -> tuple[float, float]:
        from .materials import material_specs

        mag = material_specs(self.p)["Magnet"]
        return float(mag["Hc"]), float(mag["mu"])

    def magnet_samples(self) -> MagnetSamples:
        return self._probe_set()[1]

    def _probe_set(self):
        """``(probes, MagnetSamples)``: 3D – points (K, 3) [mm] at the rotor position of the inputs; 2.5D – per slice
        the points (K_s, 2) in the unrolled slice."""
        kind = "slices" if self.solver == "slices" else "fem3d"
        if kind in self._samples:
            return self._samples[kind]
        if kind == "slices":
            from .slices import build_slice, slice_radii

            m = build_afm(self.p, rotor_angle=self.rotor_angle)
            radii, dr = slice_radii(self.p, int(self.p.get("n_slices", 5)))
            per, cents, vols, piece = [], [], [], []
            k = 0
            nx, nz = SAMPLES_PER_RECT
            for r in radii:
                sm = build_slice(m, float(r), dr, "coarse")
                pts = []
                for x0, x1, z0, z1, _s in sm.magnets:
                    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
                    zs = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
                    xx, zz = np.meshgrid(xs, zs, indexing="ij")
                    q = np.column_stack([xx.ravel(), zz.ravel()])
                    pts.append(q)
                    vols.append(np.full(len(q), (x1 - x0) * (z1 - z0) / (nx * nz) * dr))
                    th = xx.ravel() / float(r)
                    cents.append(np.column_stack([r * np.cos(th), r * np.sin(th), zz.ravel()]))
                    piece.append(np.full(len(q), k))
                    k += 1
                per.append(np.vstack(pts) if pts else np.zeros((0, 2)))
            ms = MagnetSamples(np.vstack(cents) if cents else np.zeros((0, 3)),
                               np.concatenate(vols) if vols else np.zeros(0),
                               np.concatenate(piece) if piece else np.zeros(0, int),
                               f"{nx} × {nz} per magnet piece of each of the {len(radii)} slices")
            self._samples[kind] = ((self.rotor_angle, per), ms)
        else:
            m = build_afm(self.p, rotor_angle=self.rotor_angle)
            pts, vols, piece = [], [], []
            k = 0
            for la in m.layers:
                for f in la.faces:
                    if f.kind != MAGNET:
                        continue
                    xy, cell = grid_points(f.poly, SAMPLES_PER_FACE)
                    for j in range(3):
                        z = la.z0 + (j + 0.5) * la.thickness / 3
                        pts.append(np.column_stack([xy, np.full(len(xy), z)]))
                        vols.append(np.full(len(xy), cell * la.thickness / 3))
                        piece.append(np.full(len(xy), k))
                    k += 1
            p3 = np.vstack(pts) if pts else np.zeros((0, 3))
            ms = MagnetSamples(p3, np.concatenate(vols) if vols else np.zeros(0),
                               np.concatenate(piece) if piece else np.zeros(0, int),
                               f"about {SAMPLES_PER_FACE} × 3 per magnet piece of the modelled sector")
            self._samples[kind] = ((self.rotor_angle, p3), ms)
        return self._samples[kind]

    # ------------------------------------------------------------------ solve
    def _dq(self, psi, angle: float) -> tuple[float, float]:
        d_el = self.zp * (angle + 90.0 / self.zp)
        v = 2 / 3 * sum(x * np.exp(1j * math.radians(a)) for x, a in zip(psi, self.axes, strict=True))
        v *= np.exp(-1j * math.radians(d_el))
        return float(v.real), float(v.imag)

    def _point(self, cur: float, gam: float, angles, maps, solved: dict) -> PointResult:
        """Mean values over the positions; ``solved``: position index -> (torque, ψ_abc, H_∥ or None)."""
        from .positions import Map

        t, dd, qq, hs = [], [], [], []
        psi0 = None
        for i, a in enumerate(angles):
            mp = maps[i] if maps is not None else Map(i)
            tq, ps, h = solved[mp.source]
            psi = mp.psi(ps)
            psi0 = psi if psi0 is None else psi0
            d, q = self._dq(psi, float(a))
            t.append(tq)
            dd.append(d)
            qq.append(q)
            hs.append(h)
        hpar = np.vstack(hs) if hs and hs[0] is not None else None
        return PointResult(cur, gam, float(np.mean(t)), float(np.mean(dd)), float(np.mean(qq)), np.asarray(psi0),
                           len(angles), hpar, np.asarray(t, dtype=float), np.column_stack([dd, qq]))

    def solve(self, points: list, mode: dict, *, hpar: bool = False, progress=None,
              should_stop=None) -> list[PointResult]:
        angles, maps = self.positions(mode)
        if hpar:
            maps = None
        idx = sorted({m.source for m in maps}) if maps is not None else list(range(len(angles)))
        solver = self.solver
        if solver == "hybrid" and (hpar or len(angles) == 1):
            solver = "fem3d"  # (module docstring)
        if solver == "slices":
            return self._solve_slices(points, angles, maps, idx, hpar, progress, should_stop)
        if solver == "fem3d":
            return self._solve_3d(points, angles, maps, idx, hpar, progress, should_stop)
        return self._solve_hybrid(points, angles, maps, idx, progress, should_stop)

    def _solve_slices(self, points, angles, maps, idx, hpar, progress, should_stop) -> list[PointResult]:
        from .slices import solve_slices

        out = []
        probes = self._probe_set()[0] if hpar else None
        for k, (cur, gam) in enumerate(points):
            if should_stop and should_stop():
                break
            say = (lambda t, k=k: progress(f"point {k + 1}/{len(points)} (Î = {points[k][0]:.4g} A, γ = "
                                           f"{points[k][1]:.4g}°) – {t}")) if progress else None
            res = solve_slices(self.p, angles[idx], current=float(cur), gamma=float(gam), progress=say,
                               should_stop=should_stop, probes=probes)
            if len(res) < len(idx):
                break
            solved = {}
            for j, r in zip(idx, res, strict=True):
                h = np.concatenate([s.hpar for s in r.slices]) if hpar else None
                solved[j] = (r.torque, r.psi, h)
            out.append(self._point(float(cur), float(gam), angles, maps, solved))
        return out

    def _solve_3d(self, points, angles, maps, idx, hpar, progress, should_stop) -> list[PointResult]:
        probe = self._probe_set()[0] if hpar else None
        tasks = [(k, j) for k in range(len(points)) for j in idx]
        args = [(self.p, float(angles[j]), float(points[k][0]), float(points[k][1]), probe) for k, j in tasks]
        res = pool_3d(self.p, args, progress=progress, should_stop=should_stop,
                      label=lambda i, r: (f"point {tasks[i][0] + 1}/{len(points)}, position "
                                          f"{idx.index(tasks[i][1]) + 1}/{len(idx)}: T = {r['torque']:.3f} Nm"))
        out = []
        for k, (cur, gam) in enumerate(points):
            rows = {j: res[i] for i, (kk, j) in enumerate(tasks) if kk == k}
            if any(r is None for r in rows.values()):
                break
            solved = {j: (r["torque"], r["psi"], r["hpar"]) for j, r in rows.items()}
            out.append(self._point(float(cur), float(gam), angles, maps, solved))
        return out

    def _solve_hybrid(self, points, angles, maps, idx, progress, should_stop) -> list[PointResult]:
        """2.5D at every position, 3D at the reference positions of the hybrid model, per point the correction of
        :func:`.study.combine_hybrid` applied to the mean values."""
        from .study import hybrid_reference

        say = progress or (lambda _t: None)
        s25 = self._solve_slices(points, angles, maps, idx, False, lambda t: say(prefixed("2.5D ", t)), should_stop)
        if len(s25) < len(points):
            return s25
        refs = hybrid_reference(len(angles))
        tasks = [(k, j) for k in range(len(points)) for j in refs]
        args = [(self.p, float(angles[j]), float(points[k][0]), float(points[k][1]), None) for k, j in tasks]
        res = pool_3d(self.p, args, progress=lambda t: say(prefixed("3D reference: ", t)), should_stop=should_stop)
        out = []
        for k, (cur, _gam) in enumerate(points):
            rows = [(j, res[i]) for i, (kk, j) in enumerate(tasks) if kk == k]
            if any(r is None for _j, r in rows):
                break
            r = s25[k]  # its values at the reference positions: those of the 2.5D rotation there
            d3 = np.array([self._dq(x["psi"], float(angles[j])) for j, x in rows])
            d25 = np.array([r.dq_pos[j] for j, _x in rows])
            dd = np.mean(d3 - d25, axis=0)
            t3, t25 = sum(x["torque"] for _j, x in rows), float(sum(r.torque_pos[j] for j, _x in rows))
            f3, f25 = float(np.sum(np.hypot(*d3.T))), float(np.sum(np.hypot(*d25.T)))
            k_flux = f3 / f25 if f25 > 0 else 1.0
            k_t = t3 / t25 if cur > 0 and abs(t25) > 1e-9 else k_flux**2
            out.append(PointResult(r.current, r.gamma, r.torque * k_t, r.psi_d + float(dd[0]), r.psi_q + float(dd[1]),
                                   r.psi_abc, r.positions, None, r.torque_pos * k_t, r.dq_pos + dd))
        return out


# ---------------------------------------------------------------------------------------------------- 3D solutions
def place_3d(p: dict, angle: float, *, keep: bool = False):
    """The mesh of a rotor position for :func:`solve_3d_task` (``keep``: for several currents)."""
    from .fem3d import build_mesh

    mesh = build_mesh(build_afm(p, rotor_angle=float(angle)))  # (the mesh settings: preset or custom values)
    mesh.keep = keep
    return mesh


def solve_3d_task(p: dict, angle: float, current: float, gamma: float, probe, placed=None) -> dict:
    """One 3D position (also in a worker process): torque, ψ_abc and, with ``probe`` = (a0, points (K, 3) [mm] of the
    magnets at the rotor angle a0), H along the magnetisation at the points carried with the rotor. ``placed``: the mesh
    of the position (:func:`place_3d`)."""
    from .fem3d import solve3d
    from .geometry import operating_currents

    q = dict(p, gamma=float(gamma))
    m = build_afm(q, rotor_angle=float(angle))
    m.currents = operating_currents(m, float(current), float(gamma))
    sol = solve3d(m, placed or place_3d(p, angle))
    out = {"torque": sol.torque(), "psi": sol.flux_linkage(), "hpar": None}
    if probe is not None:
        out["hpar"] = magnet_h_3d(sol, float(probe[0]), np.asarray(probe[1]), float(angle))
    return out


def magnet_h_3d(sol, a0: float, pts: np.ndarray, angle: float) -> np.ndarray:
    """H_∥ = ±B_z/(μ0·μr) − H_c [A/m] at the magnet points ``pts`` (rotor angle ``a0``) turned to ``angle``: the point
    wrapped into the modelled sector (the field there is the field at the point times the (anti-)periodic sign, the
    magnet there has the same sign change: H_∥ is the same), below the mid-plane of a half model its mirror image (the
    same argument); the sign of the magnet from the mesh domain at the point. NaN outside the magnets."""
    from .materials import material_specs

    m, mesh = sol.model, sol.mesh
    mag = material_specs(m.params)["Magnet"]
    r = np.hypot(pts[:, 0], pts[:, 1])
    th = np.arctan2(pts[:, 1], pts[:, 0]) + math.radians(angle - a0)
    if not m.full:
        sec = math.radians(m.sector_deg)
        th = np.mod(th, sec)
    z = np.abs(pts[:, 2]) if mesh.mirror else pts[:, 2]
    signs = {n: (1.0 if n.endswith("u") else -1.0) for n in mesh.domains if n.startswith("magnet/")}
    cf = sol.ngmesh.MaterialCF(signs, default=0.0)
    mp = sol.ngmesh(r * np.cos(th) * 1e-3, r * np.sin(th) * 1e-3, z * 1e-3)
    s = np.asarray(cf(mp)).reshape(-1)
    bz = np.asarray(sol.B(mp)).reshape(-1, 3)[:, 2]
    return np.where(s != 0, s * bz / (MU0 * float(mag["mu"])) - float(mag["Hc"]), np.nan)


def pool_3d(p: dict, args: list, *, progress=None, should_stop=None, label=None) -> list:
    """:func:`solve_3d_task` for every argument tuple, in parallel processes where it pays (:mod:`.parallel`), the
    currents at one rotor position on one mesh; the results in the order of ``args`` (None where stopped)."""
    from . import parallel

    n = len(args)
    out: list = [None] * n
    if not n:
        return out
    say = progress or (lambda _t: None)
    req = int(p.get("processes3d", 0) or 0)
    keys = [a[1] for a in args]
    w = 1
    if n > 1 and req != 1:
        w = parallel.workers(n, place_3d(p, args[0][1]).n_prisms, req, keys)
    text = label or (lambda i, r: f"{i + 1}/{n}: T = {r['torque']:.3f} Nm")
    count = 0

    def done(i, res):
        nonlocal count
        out[i] = res
        count += 1
        say(StepText(f"3D {count}/{n}{f' ({w} processes)' if w > 1 else ''} – {text(i, res)}", count, n))

    parallel.run(w, keys, place_3d, [(a[0], a[1]) for a in args], solve_3d_task, args, done=done, should_stop=should_stop)
    return out


# ---------------------------------------------------------------------------------------------------- mechanics
def afm_mechanics(p: dict):
    """Centrifugal stresses of the rotor discs (:class:`torqueforge3d.analyses3d.MechRotor`): every rotor disc with
    back iron is an annulus r_i … r_o of the rotor (magnet overhang included) in plane stress, axisymmetric (Lamé,
    exact for the annulus); the magnets on its faces are segments that carry no hoop stress – their centrifugal force
    reaches the iron through the bond as a body force (density smeared: ρ_Fe + n·ρ_m·α_m·h_m/h_Fe). No hub: free inner
    and outer edge (a hub lowers the hoop stress at the bore – the free bore is conservative); no bending of a
    one-sided disc."""
    from torqueforge.femm.materials import magnet_density

    from ..analyses3d import MechRotor, RingPart, ring_parts_check
    from .shapes import rotor_radii

    rr_i, rr_o = rotor_radii(p)
    e_fe = float(p.get("mech_E_iron", 200.0)) * 1e9
    rho_fe = float(p.get("mech_rho_iron", 7650.0))
    rho_m = magnet_density(p)
    alpha, h_m = float(p["alpha_m"]), float(p["h_m"])
    parts, notes = [], []
    top = p["topology"]
    stator_ends = top == "multistack" and p.get("stack_ends", "rotors") == "stators"
    ends = top in ("sssr", "double_rotor", "multistack") and not stator_ends
    if ends:
        h_ry = float(p["h_ry"])
        parts.append(RingPart("Rotor back iron (end rotor)", rr_i, rr_o, e_fe, 0.29,
                              rho_fe + rho_m * alpha * h_m / h_ry, rho_fe))
    inner = top in ("double_stator", "multistack") and not (top == "multistack" and int(p.get("n_stators", 2)) < 2
                                                            and not stator_ends)
    if inner and p.get("rotor_core", "coreless") == "iron":
        h_rc = float(p.get("h_rc", 6.0))
        parts.append(RingPart("Rotor core (inner rotor)", rr_i, rr_o, e_fe, 0.29,
                              rho_fe + 2 * rho_m * alpha * h_m / h_rc, rho_fe))
    elif inner:
        notes.append("Coreless inner rotor: the through-magnets sit in a non-magnetic carrier that is not modelled – "
                     "its stresses are not assessed.")
    ring_parts_check(parts)
    # the bond of a magnet carries its centrifugal force ρ·h_m·ω²·r per unit area (largest at the outer edge)
    bond = [("Magnet bond on the disc face (shear, no retaining ring)", "shear", rho_m * h_m * 1e-3 * rr_o * 1e-3,
             f"at the outer edge r = {rr_o:g} mm")] if parts else []
    notes.append("Axisymmetric plane stress (Lamé), linear elastic, stresses ∝ n²: the rotor annulus without hub "
                 "(free edges – conservative at the bore), the magnets as mass carried through their bond (no hoop "
                 "stress in the segments), no bending of a one-sided disc.")
    notes.append("The air gaps are axial: the radial growth of the discs does not close them.")
    return MechRotor(kind="disc", parts=parts, yield_strength=float(p.get("mech_yield", 350.0)) * 1e6,
                     air_gap=float(p["g"]), gap_radius=rr_o, gap_radial=False, bond=bond, notes=notes,
                     label="rotor discs")
