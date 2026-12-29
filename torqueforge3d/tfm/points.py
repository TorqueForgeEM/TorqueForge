"""Current vectors of a transverse-flux machine for the analyses of :mod:`torqueforge3d.analyses3d` (flux maps,
current angle sweep, demagnetisation): the backend :class:`TfmBackend` on the 3D model of one phase.

A point is a current vector (Î, γ) fixed in the rotor frame: phase k carries i_k(θ) = −Î·sin(θ − k·120° + γ), the
trajectory of :mod:`.study`. With magnetically independent phases the three-phase machine is the superposition of
phase 0 at θ, θ − 120°, θ − 240° (exact, :func:`.study.superpose`):

* at the rotor position of the inputs: three solutions of phase 0 (as the single position, :func:`.study.run_static`);
* over a rotation: phase 0 over half an electrical period (a multiple of 3 positions), the other half by symmetry and
  the phases by superposition – the mean values over the period. The superposition needs the whole half period, so a
  map "averaged over 1/6 rotation" is averaged over the full period as well;
* the demagnetisation check: phase 0 over half an electrical period – every state a magnet of any of the three rings
  passes through (ring k is ring 0 at θ − k·120°; the second half reverses magnets and field, H_∥ unchanged). H along
  the magnetisation at sample points of the magnets of phase 0 carried with the rotor.
"""

from __future__ import annotations

import math

import numpy as np

from ..analyses3d import MU0, MagnetSamples, PointResult, grid_points
from ..progress import StepText
from .geometry import MAGNET, build_tfm

SAMPLES_PER_FACE = 300  # sample points per magnet face (u–z) and radial band (× 3 along the radius)


class TfmBackend:
    label = "3D (NGSolve), one phase – three by superposition"

    def __init__(self, p: dict):
        self.p = dict(p)
        self.zp = int(p["p"])
        self.theta0 = float(p.get("theta_el", 0.0))
        self.rotor_angle = self.theta0 / self.zp
        self._samples = None

    @property
    def pole_pairs(self) -> int:
        return self.zp

    def span_of(self, mode: dict) -> float:
        return 360.0  # (module docstring)

    @staticmethod
    def _n(steps: int) -> int:
        return 3 * max(1, int(steps))

    def _rotation_angles(self, mode: dict) -> np.ndarray:
        if mode["kind"] == "demag":
            n = 3 * max(1, math.ceil(int(mode["positions"]) / 3))
        else:
            n = self._n(int(mode["steps_per_60"]))
        return np.arange(n) * 180.0 / n

    def demag_angles(self, n: int) -> np.ndarray:
        return self._rotation_angles({"kind": "demag", "positions": n}) / self.zp

    # ------------------------------------------------------------------ magnets
    def magnet_data(self) -> tuple[float, float]:
        from torqueforge3d.afm.materials import material_specs

        mag = material_specs(self.p)["Magnet"]
        return float(mag["Hc"]), float(mag["mu"])

    def magnet_samples(self) -> MagnetSamples:
        return self._probe_set()[1]

    def _probe_set(self):
        """``((θ_ref, points (K, 3) as (r, u, z) [mm]), MagnetSamples)`` of the magnets of the model at θ = 0."""
        if self._samples is not None:
            return self._samples
        m = build_tfm(self.p, theta_el=0.0)
        pts, cents, vols, piece = [], [], [], []
        k = 0
        for la in m.layers:
            for f in la.faces:
                if f.kind != MAGNET:
                    continue
                uz, cell = grid_points(f.poly, SAMPLES_PER_FACE)
                dr = la.thickness / 3
                for j in range(3):
                    r = la.r0 + (j + 0.5) * dr
                    pts.append(np.column_stack([np.full(len(uz), r), uz]))
                    th = uz[:, 0] / m.r_g
                    cents.append(np.column_stack([r * np.cos(th), r * np.sin(th), uz[:, 1]]))
                    vols.append(np.full(len(uz), cell * r / m.r_g * dr))
                    piece.append(np.full(len(uz), k))
                k += 1
        p3 = np.vstack(pts) if pts else np.zeros((0, 3))
        ms = MagnetSamples(np.vstack(cents) if cents else np.zeros((0, 3)),
                           np.concatenate(vols) if vols else np.zeros(0),
                           np.concatenate(piece) if piece else np.zeros(0, int),
                           f"about {SAMPLES_PER_FACE} × 3 per magnet piece of the modelled pole pair of phase A")
        self._samples = ((0.0, p3), ms)
        return self._samples

    # ------------------------------------------------------------------ solve
    def solve(self, points: list, mode: dict, *, hpar: bool = False, progress=None,
              should_stop=None) -> list[PointResult]:
        from .study import run_tasks

        probe = self._probe_set()[0] if hpar else None
        if mode["kind"] == "fixed":
            th = [self.theta0 - 120.0 * k for k in range(3)]
        else:
            th = list(self._rotation_angles(mode))
        tasks, owner = [], []
        for k, (cur, gam) in enumerate(points):
            for j, a in enumerate(th):
                i = -float(cur) * math.sin(math.radians(a + float(gam)))
                tasks.append((float(a), i, probe))
                owner.append((k, j))
        say = progress or (lambda _t: None)
        res = run_tasks(self.p, tasks, solve_kw={}, should_stop=should_stop, task=solve_tfm_task,
                        progress=lambda done, total, text: say(StepText(f"3D {done}/{total} – {text}", done, total)),
                        label=lambda i, r: (f"point {owner[i][0] + 1}/{len(points)}, θ = {tasks[i][0]:g}° el.: "
                                            f"T₁ = {r['torque']:.3f} Nm"))
        out = []
        n = len(th)
        for k, (cur, gam) in enumerate(points):
            rows = res[k * n:(k + 1) * n]
            t1 = np.array([r["torque"] for r in rows])
            s1 = np.array([r["psi"] for r in rows])
            h = np.vstack([r["hpar"] for r in rows]) if hpar else None
            if mode["kind"] == "fixed":
                a = np.radians(self.theta0) - 2 * math.pi * np.arange(3) / 3
                d = 2 / 3 * float(np.sum(s1 * np.cos(a)))
                q = -2 / 3 * float(np.sum(s1 * np.sin(a)))
                out.append(PointResult(float(cur), float(gam), float(t1.sum()), d, q, s1, 1, h, np.array([t1.sum()]),
                                       np.array([[d, q]])))
                continue
            from .study import superpose

            ii = np.array([-float(cur) * math.sin(math.radians(a + float(gam))) for a in th])
            sr = superpose(self.p, np.asarray(th), ii, t1, s1, {})
            pd, pq = sr.psi_dq
            out.append(PointResult(float(cur), float(gam), float(np.mean(sr.torque)), float(np.mean(pd)),
                                   float(np.mean(pq)), sr.psi_abc[:, 0], len(sr.theta), h, np.asarray(sr.torque),
                                   np.column_stack([pd, pq])))
        return out


def solve_tfm_task(p: dict, theta_el: float, current: float, nonlinear, solve_kw: dict, probe, placed=None) -> dict:
    """One position of phase 0 (also in a worker process): torque, ψ and, with ``probe`` = (θ_ref, points (K, 3) as
    (r, u, z) [mm] of the magnets at θ_ref), H along the magnetisation at the points carried with the rotor."""
    from .fem3d import solve_position

    sol = solve_position(p, float(theta_el), float(current), nonlinear=nonlinear, placed=placed, **solve_kw)
    out = {"torque": sol.torque(), "psi": sol.flux_linkage(), "hpar": None,
           "fallback": bool(sol.model.info.get("fallback"))}
    if probe is not None:
        out["hpar"] = magnet_h_tfm(sol, float(probe[0]), np.asarray(probe[1]), float(theta_el))
    return out


def magnet_h_tfm(sol, theta_ref: float, pts: np.ndarray, theta_el: float) -> np.ndarray:
    """H_∥ = B·m̂/(μ0·μr) − H_c [A/m] at the magnet points (r, u, z) of the rotor at ``theta_ref`` moved to
    ``theta_el``: u + (θ − θ_ref)/180°·τ, wrapped into the pole pair (periodic); m̂ = ±e_r (SM) or ±e_θ (FC) from the
    mesh domain at the point. NaN outside the magnets."""
    from torqueforge3d.afm.materials import material_specs

    m = sol.model
    mag = material_specs(m.params)["Magnet"]
    r, u, z = pts[:, 0], pts[:, 1], pts[:, 2]
    u = m.u0 + np.mod(u + (theta_el - theta_ref) / 180.0 * m.tau - m.u0, m.u1 - m.u0)
    th = u / m.r_g
    x, y = r * np.cos(th), r * np.sin(th)
    radial = {"o": 1.0, "i": -1.0}
    tang = {"p": 1.0, "n": -1.0}
    doms = [d for d in sol.mesh.domains if d.startswith(f"{MAGNET}/")]
    cf_r = sol.ngmesh.MaterialCF({d: radial.get(d[-1], 0.0) for d in doms}, default=0.0)
    cf_t = sol.ngmesh.MaterialCF({d: tang.get(d[-1], 0.0) for d in doms}, default=0.0)
    mp = sol.ngmesh(x * 1e-3, y * 1e-3, z * 1e-3)
    sr, st = np.asarray(cf_r(mp)).reshape(-1), np.asarray(cf_t(mp)).reshape(-1)
    b = np.asarray(sol.B(mp)).reshape(-1, 3)
    b_r = b[:, 0] * np.cos(th) + b[:, 1] * np.sin(th)
    b_t = -b[:, 0] * np.sin(th) + b[:, 1] * np.cos(th)
    b_par = sr * b_r + st * b_t
    inside = (sr != 0) | (st != 0)
    return np.where(inside, b_par / (MU0 * float(mag["mu"])) - float(mag["Hc"]), np.nan)


# ---------------------------------------------------------------------------------------------------- mechanics
def tfm_mechanics(p: dict):
    """Centrifugal stresses of the rotor ring (:class:`torqueforge3d.analyses3d.MechRotor`), axisymmetric plane stress
    (Lamé, exact for the ring). Surface magnets (SM): segments without hoop stress, their centrifugal force a pressure
    on the ring – on its inner surface for an outer rotor (pressed against it), through the bond on its outer surface
    for an inner rotor (the bond in tension). Flux-concentrating rotor (FC): pole pieces and magnets alternate around
    the circumference without a back ring – a bonded ring with the properties of both by their volume shares."""
    from torqueforge.femm.materials import magnet_density

    from ..analyses3d import MechRotor, RingPart, ring_parts_check
    from .geometry import RIRON, build_tfm, masses

    m = build_tfm(p, theta_el=0.0, half=False)
    iron = [la for la in m.layers if any(f.kind == RIRON for f in la.faces)]
    mags = [la for la in m.layers if any(f.kind == MAGNET for f in la.faces)]
    e_fe = float(p.get("mech_E_iron", 200.0)) * 1e9
    rho_fe = float(p.get("mech_rho_iron", 7650.0))
    rho_m = magnet_density(p)
    outer_rotor = m.stator_inner  # the rotor outside the stator
    g = float(p["g"])
    r_gap = m.r_g + (g / 2 if outer_rotor else -g / 2)  # rotor surface at the air gap
    notes, bond = [], []
    ms = masses(p)
    l_r = float(p.get("L_r", 0) or 0) or float(p["L_ph"])
    if p.get("rotor_type", "sm") == "fc" or not iron or not mags:
        lay = iron + [la for la in mags if la not in iron]
        r0, r1 = min(la.r0 for la in lay), max(la.r1 for la in lay)
        vol = math.pi * (r1 * r1 - r0 * r0) * l_r * 1e-9  # one phase [m³]
        m_fe, m_m = ms["rotor"], ms["magnet"]
        v_fe, v_m = m_fe / rho_fe, m_m / rho_m
        share = min(1.0, (v_fe + v_m) / vol) if vol > 0 else 1.0
        e_eff = (v_fe * e_fe + v_m * 160e9) / max(v_fe + v_m, 1e-30) * share
        rho_eff = (m_fe + m_m) / vol if vol > 0 else rho_fe
        parts = [RingPart("Rotor ring (pole pieces + magnets, smeared)", r0, r1, e_eff, 0.28, rho_eff, rho_eff)]
        notes.append("Flux-concentrating rotor: no back ring – the ring of pole pieces and magnets holds together by its "
                     "bonds only; evaluated as a bonded ring with E and ρ smeared by the volume shares (a coarse "
                     "estimate – a retaining ring or hub is not modelled).")
    else:
        r0, r1 = min(la.r0 for la in iron), max(la.r1 for la in iron)
        rm0, rm1 = min(la.r0 for la in mags), max(la.r1 for la in mags)
        r_c = 0.5 * (rm0 + rm1)
        r_s = r0 if outer_rotor else r1  # the surface that carries the magnets
        m_area = ms["magnet"] / (2 * math.pi * r_s * 1e-3 * l_r * 1e-3)  # [kg/m²] of that surface
        parts = [RingPart("Rotor back ring", r0, r1, e_fe, 0.29, rho_fe, rho_fe,
                          surface_load=("in" if outer_rotor else "out", m_area, r_c))]
        q1 = m_area * r_c * 1e-3  # pressure at 1 rad/s [Pa]
        if outer_rotor:
            bond.append(("Magnets on the inner surface of the ring (pressed against it)", "pressure", q1,
                         f"r = {r_s:g} mm"))
        else:
            bond.append(("Magnet bond on the outer surface of the ring (tension, no retaining sleeve)", "tension", q1,
                         f"r = {r_s:g} mm"))
    ring_parts_check(parts)
    notes.append("Axisymmetric plane stress (Lamé), linear elastic, stresses ∝ n²; free axial ends, no hub or end "
                 "disc (the rotor support is not modelled).")
    return MechRotor(kind="ring", parts=parts, yield_strength=float(p.get("mech_yield", 350.0)) * 1e6, air_gap=g,
                     gap_radius=r_gap if parts[0].r_in <= r_gap <= parts[0].r_out else
                     (parts[0].r_in if outer_rotor else parts[0].r_out),
                     gap_radial=True, bond=bond, notes=notes, label="outer rotor" if outer_rotor else "inner rotor",
                     outer=outer_rotor)
