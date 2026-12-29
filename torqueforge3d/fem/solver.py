"""3D magnetostatics in the magnetic vector potential A (H(curl), Nédélec edge elements).

Energy functional (minimised with Newton; one step for linear materials)::

    W(A) = Σ_domains ∫ w(B) dV − ∫ H_c · B dV − ∫ J · A dV + ε/2 ∫ |A|² dV,   B = curl A

* w(B) = ½ ν |B|² (linear) or ∫₀^|B| H(b) db from the (homogenised) B–H curve; with ``anisotropic`` the laminated
  iron uses the in-plane curve for (B_x, B_y) and the series reluctivity ν_z along the stack;
* H_c along the magnetisation direction of the region (FEMM ``magdir``: degrees or a formula in ``theta``);
* J = J_z e_z in the coil sides (and field coils);
* boundaries: n × A = 0 on ``outer`` (A = 0 of the 2D model), ``ends`` (B · n = 0, flux parallel to the end
  planes: exactly the condition under which the extruded 3D model reproduces 2D) and on ``sym`` (B_z = 0 on the
  symmetry plane of an axially half model); the sector sides are periodic or anti-periodic like the 2D model;
* ``nograds`` H(curl) plus the small regularisation ε make the system definite.

Evaluation as in the 2D model (``torqueforge.femm.runner._torque_psi``):
flux linkage ψ = repeats · N_side / a · Σ ±∫_side A_z dV / A_side, torque from the AGE band (Arkkio):
T = repeats / (μ0 (r_o − r_i)) ∫_band r B_r B_θ dV (rotor outside the stator: the reaction).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import ngsolve as ngs
import numpy as np

from . import newton, pardiso
from .materials import MU0, NU0, Material3D, region_materials
from .mesh import MM, PrismMesh

PHASES = "ABC"


def _domain_regex(names) -> str:
    return "|".join(re.escape(n) for n in names)


def _material_cf(mesh, values: dict, default: float):
    """Piecewise constant coefficient per domain. ``mesh.MaterialCF`` matches its keys as regular expressions,
    so the region names (which contain "+", e.g. ``stator/Coil A+/3/z0``) are escaped."""
    return mesh.MaterialCF({"^" + re.escape(n) + "$": v for n, v in values.items()}, default=default)


def magdir_cf(magdir):
    """Magnetisation direction [deg] as a coefficient function (FEMM formulas: theta in degrees, x, y in mm)."""
    if isinstance(magdir, int | float):
        return ngs.CF(float(magdir))
    from torqueforge.femm.formula import evaluate

    theta = ngs.atan2(ngs.y, ngs.x) * (180 / math.pi)
    names = {"theta": theta, "x": ngs.x / MM, "y": ngs.y / MM, "r": ngs.sqrt(ngs.x**2 + ngs.y**2) / MM,
             "pi": math.pi}
    return evaluate(magdir, names, {"sin": ngs.sin, "cos": ngs.cos, "atan2": ngs.atan2, "sqrt": ngs.sqrt})


def _energy_spline(m: Material3D):
    """w(|B|) of a B–H material: integral of a piecewise linear H(B), continued with slope ν0."""
    b, h = np.asarray(m.b, float), np.asarray(m.h, float)
    keep = np.r_[True, np.diff(b) > 1e-9]
    b, h = b[keep], h[keep]
    ext = np.array([0.5, 1.0, 2.0, 5.0, 20.0])
    b = np.r_[b, b[-1] + ext]
    h = np.r_[h, h[-1] + NU0 * ext]
    return ngs.BSpline(2, [0.0, *b.tolist()], h.tolist()).Integrate()


@dataclass
class Solution:
    gfu: object
    mesh: object
    pmesh: PrismMesh
    model3d: object
    materials: dict
    newton_steps: int
    seconds: float
    ndof: int
    info: dict = field(default_factory=dict)

    @property
    def B(self):
        return ngs.curl(self.gfu)

    @property
    def axial_factor(self) -> float:
        """2 for an axially half model (the other half mirrored), else 1."""
        return 2.0 if self.model3d.axial.half else 1.0

    @property
    def repeats(self) -> float:
        return float(self.model3d.model2d.symmetry.repeats) * self.axial_factor

    def _integrate(self, cf, names) -> float:
        names = list(names)
        if not names:
            return 0.0
        with ngs.TaskManager():
            return float(ngs.Integrate(cf, self.mesh, definedon=self.mesh.Materials(_domain_regex(names))))

    def flux_linkage(self, end_conductors: bool = True) -> np.ndarray:
        """ψ_A, ψ_B, ψ_C [Wb] of the whole machine (as the 2D model: per coil side mean A_z × turns).

        In 3D the line integral of A is gauge-invariant only along a closed loop. Without end windings the coil
        sides continue straight through the end region to the end planes, where n × A = 0 closes the loop: the
        default (``end_conductors=True``) integrates A_z over that whole length – the flux linkage of the coil
        closed at the end planes, which equals the 2D value in the 2.5D setting. ``False`` integrates over the
        active length only; that open-loop value depends on the gauge of A and is kept for comparison only (with the
        regularised gauge ``solve(..., gauge="none")``; the tree gauge makes it equal to the closed-loop value)."""
        m2 = self.model3d.model2d
        az = ngs.CF((0, 0, 1)) * self.gfu
        psi = np.zeros(3)
        for r in self.model3d.regions:
            mat = r.material
            if not (mat.startswith("Coil ") and len(mat) > 6 and mat[5] in PHASES):
                continue
            if not r.active and not end_conductors:
                continue
            sign = 1.0 if mat[6] == "+" else -1.0
            area = r.polygon.area * MM**2
            psi[PHASES.index(mat[5])] += sign * self._integrate(az, [r.name]) / area
        return self.repeats * m2.turns_per_side * psi / m2.parallel_paths

    def field_flux_linkage(self) -> float | None:
        """Flux linkage of the whole field winding [Wb] (EESM/HESM), as ``runner._field_psi``."""
        fe = self.model3d.model2d.field_excitation
        if not fe:
            return None
        az = ngs.CF((0, 0, 1)) * self.gfu
        turns = float(fe.get("turns_per_pole", 1) or 1)
        total = 0.0
        for suffix in ("", "o"):
            area = fe.get("side_area_outer_mm2" if suffix else "side_area_mm2", 0.0) * MM**2
            if area <= 0:
                continue
            for sign in (1, -1):
                mat = f"Field {suffix}{'+' if sign > 0 else '-'}"
                names = [r.name for r in self.model3d.regions if r.material == mat]  # closed loop (see above)
                total += sign * self._integrate(az, names) / area
        return self.repeats * turns * total

    def torque(self) -> float:
        """Torque [Nm] on the rotor (Arkkio over every AGE band; a rotor outside its band: the reaction)."""
        b = self.B
        x, y = ngs.x, ngs.y
        r = ngs.sqrt(x * x + y * y)
        integrand = (x * b[0] + y * b[1]) * (-y * b[0] + x * b[1]) / r  # r·B_r·B_θ
        total = 0.0
        gaps2d = [g for g in self.model3d.layout.regions2d if g.part == "gap"]  # one per AGE, in order
        for age, g2 in zip(self.model3d.model2d.ages, gaps2d, strict=True):
            names = [g.name for g in self.model3d.regions if g.part == "gap" and g.source == (g2.index,)]
            val = self._integrate(integrand, names) / (MU0 * (age["r_out"] - age["r_in"]) * MM)
            total += (1.0 if age["rotor_inside"] else -1.0) * val
        return self.repeats * total

    def gap_field(self, n: int = 181, z_mm: float | None = None, age: int = 0, radius_mm: float | None = None) -> dict:
        """B_r, B_θ [T] on a circle in an AGE band (default its middle) over the modelled sector at ``z_mm``."""
        a = self.model3d.model2d.ages[age]
        rm = (radius_mm or (a["r_in"] + a["r_out"]) / 2) * MM
        th = np.radians(np.linspace(0.0, self.model3d.layout.sector_deg, n))
        th[0], th[-1] = th[0] + 1e-6, th[-1] - 1e-6
        z = (np.mean(self.model3d.axial.part_range("stator")) if z_mm is None else z_mm) * MM
        if self.model3d.axial.half and z_mm is None:
            z = self.model3d.axial.part_range("stator")[1] / 2 * MM
        pts = self.mesh(rm * np.cos(th), rm * np.sin(th), np.full(n, z))
        bv = np.array(self.B(pts))
        br = bv[:, 0] * np.cos(th) + bv[:, 1] * np.sin(th)
        bt = -bv[:, 0] * np.sin(th) + bv[:, 1] * np.cos(th)
        return {"angle_deg": np.degrees(th), "br": br, "bt": bt, "bz": bv[:, 2], "z_mm": z / MM}

    def summary(self) -> dict:
        out = {"torque_nm": self.torque(), "flux_linkage": self.flux_linkage().tolist(), "ndof": self.ndof,
               "newton_steps": self.newton_steps, "seconds": self.seconds}
        f = self.field_flux_linkage()
        if f is not None:
            out["field_flux_linkage"] = f
        return out


def solve(model3d, pmesh: PrismMesh, *, order: int = 0, nonlinear: bool = True, anisotropic: bool = False,
          current_scale: float = 1.0, inverse: str = "auto", tol: float = 1e-8, maxit: int = 30,
          regularisation: float | None = None, j_override: dict | None = None, gauge: str = "tree",
          verbose: bool = False) -> Solution:
    """Solve the magnetostatic problem on a prism mesh of ``model3d``.

    ``gauge`` "tree" (lowest order, direct solvers): the edge unknowns of a spanning tree fixed (:mod:`.gauge`) – the
    gradients removed, no regularisation needed (default 0); "none": the regularisation 1e-3 ν0 |A|² (default then)
    fixes them. The same B to ~1e-6."""
    t0 = time.time()
    mesh = ngs.Mesh(pmesh.ngmesh)
    mats = region_materials(model3d)
    if inverse == "auto":  # MKL Pardiso (parallel, direct); without it: direct up to a few 10^5 unknowns, then BDDC
        inverse = "pardiso" if pardiso.available() else "sparsecholesky" if pmesh.n_prisms < 250_000 else "bddc"
    tree = gauge == "tree" and order == 0 and inverse != "bddc"
    if regularisation is None:
        regularisation = 0.0 if tree else 1e-3
    dirichlet = "outer|ends|sym" if model3d.axial.half else "outer|ends"
    base = fes = ngs.HCurl(mesh, order=order, nograds=True, dirichlet=dirichlet)
    if pmesh.periodic:
        anti = model3d.model2d.symmetry.kind == "antiperiodic"
        fes = ngs.Periodic(fes, phase=[-1.0] if anti else None)
    u = fes.TrialFunction()
    b = ngs.curl(u)
    a = ngs.BilinearForm(fes, symmetric=True)

    # group the domains by material behaviour
    linear_nu: dict[str, float] = {}
    by_curve: dict[int, list] = {}
    curves: dict[int, Material3D] = {}
    for name, m in mats.items():
        if m.nonlinear and nonlinear:
            by_curve.setdefault(id(m.b), []).append(name)
            curves[id(m.b)] = m
        else:
            linear_nu[name] = m.nu
    if linear_nu:
        nu_cf = _material_cf(mesh, linear_nu, NU0)
        dom = _domain_regex(linear_nu)
        if anisotropic:
            nuz = _material_cf(mesh, {n: mats[n].nu_z for n in linear_nu}, NU0)
            a += ngs.Variation(0.5 * (nu_cf * (b[0] ** 2 + b[1] ** 2) + nuz * b[2] ** 2) * ngs.dx(dom))
        else:
            a += ngs.Variation(0.5 * nu_cf * b * b * ngs.dx(dom))
    parts = []
    for key, names in by_curve.items():
        m = curves[key]
        region = mesh.Materials(_domain_regex(names))
        parts.append(newton.IronPart(region, m.b, m.h, in_plane=anisotropic))
        if anisotropic:
            a += ngs.Variation(0.5 * m.nu_z * b[2] ** 2 * ngs.dx(definedon=region))
    # magnets: − H_c · B
    for name, m in mats.items():
        if m.hc:
            d = magdir_cf(m.magdir) * (math.pi / 180)
            a += ngs.Variation(-m.hc * (ngs.cos(d) * b[0] + ngs.sin(d) * b[1]) * ngs.dx(_domain_regex([name])))
    # currents: − J · A
    # current densities [A/m²]; ``j_override``: per FEMM material (e.g. the coil currents of a rotor position)
    jo = j_override or {}
    jz = {n: (jo.get(m.name, m.j)) * current_scale for n, m in mats.items() if m.j or m.name in jo}
    if jz:
        a += ngs.Variation(-_material_cf(mesh, jz, 0.0) * u[2] * ngs.dx(_domain_regex(jz)))
    if regularisation:
        a += ngs.Variation(0.5 * regularisation * NU0 * u * u * ngs.dx)

    problem = newton.Problem(fes, a, parts, [], dirichlet, base=base, tree=tree, inverse=inverse)
    gfu = ngs.GridFunction(fes)
    steps, _e0 = problem.solve([], gfu, tol=tol, maxit=maxit, verbose=verbose)
    n_tree = problem.tree_edges
    return Solution(gfu, mesh, pmesh, model3d, mats, steps, time.time() - t0, fes.ndof - n_tree,
                    {"order": order, "nonlinear": nonlinear, "anisotropic": anisotropic, "inverse": inverse,
                     "gauge": "tree" if n_tree else "none", "tree_edges": n_tree})
