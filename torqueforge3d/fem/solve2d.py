"""NGSolve 2D solver: the cross-section in A_z (H1), same materials as 3D.

It separates the comparison 3D ↔ FEMM into two steps: FEMM 2D ↔ NGSolve 2D (same physics, other code: material
and excitation transfer, mesh, AGE) and NGSolve 2D ↔ NGSolve 3D (same code: the 3D formulation itself).

Energy: W = Σ ∫ w(|B|) dA − ∫ H_c · B dA − ∫ J A_z dA, B = (∂A_z/∂y, −∂A_z/∂x); A_z = 0 on the outer boundary,
(anti-)periodic sector sides; flux linkage and torque per metre × stack length as in FEMM.
"""

from __future__ import annotations

import math
import time

import ngsolve as ngs
import numpy as np

from .materials import MU0, NU0, region_materials
from .mesh import MM, cross_section_mesh
from .solver import PHASES, _energy_spline, _material_cf, magdir_cf


def solve2d(model3d, *, mesh_scale: float = 1.0, order: int = 1, nonlinear: bool = True, current_scale: float = 1.0,
            band_layers: float = 2.0, tol: float = 1e-10, maxit: int = 40, gap_radius_mm: float | None = None,
            j_override: dict | None = None) -> dict:
    """Solve the cross-section of ``model3d`` (its active regions in the stator slice) in 2D."""
    t0 = time.time()
    layout = model3d.layout
    ngm, periodic = cross_section_mesh(layout, mesh_scale=mesh_scale, band_layers=band_layers)
    ngm.Scale(MM)
    # materials of the 2D regions: take the region of the middle slice that contains each 2D region
    mid = np.mean(model3d.axial.part_range("stator"))
    mats3 = region_materials(model3d)
    mat2: dict[str, object] = {}
    for r in model3d.regions:
        if r.z0 <= mid <= r.z1:
            for s in r.source:
                mat2[f"r{s}"] = (mats3[r.name], r)
    # boundary condition names of the 2D mesh: mark the outer boundary
    mesh = ngs.Mesh(ngm)
    fes = ngs.H1(mesh, order=order, dirichlet="outer")
    if periodic:
        anti = model3d.model2d.symmetry.kind == "antiperiodic"
        fes = ngs.Periodic(fes, phase=[-1.0] if anti else None)
    u = fes.TrialFunction()
    g = ngs.grad(u)
    b = ngs.CF((g[1], -g[0]))
    a = ngs.BilinearForm(fes, symmetric=True)
    eps = 1e-14
    linear, curves = {}, {}
    for name, (m, _r) in mat2.items():
        if m.nonlinear and nonlinear:
            curves.setdefault(id(m.b), (m, []))[1].append(name)
        else:
            linear[name] = m.nu
    if linear:
        a += ngs.Variation(0.5 * _material_cf(mesh, linear, NU0) * b * b * ngs.dx("|".join(linear)))
    for m, names in curves.values():
        w = _energy_spline(m)
        a += ngs.Variation(w(ngs.sqrt(eps + b * b)) * ngs.dx("|".join(names)))
    for name, (m, _r) in mat2.items():
        if m.hc:
            d = magdir_cf(m.magdir) * (math.pi / 180)
            a += ngs.Variation(-m.hc * (ngs.cos(d) * b[0] + ngs.sin(d) * b[1]) * ngs.dx(name))
    jo = j_override or {}
    jz = {n: (jo.get(r.material, m.j)) * current_scale for n, (m, r) in mat2.items()
          if m.j or r.material in jo}
    if jz:
        a += ngs.Variation(-_material_cf(mesh, jz, 0.0) * u * ngs.dx("|".join(jz)))
    gfu = ngs.GridFunction(fes)
    res, du = gfu.vec.CreateVector(), gfu.vec.CreateVector()
    e0 = None
    with ngs.TaskManager():
        for steps in range(1, maxit + 1):
            a.AssembleLinearization(gfu.vec)
            a.Apply(gfu.vec, res)
            du.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * res
            err = abs(ngs.InnerProduct(du, res))
            e0 = e0 or err or 1.0
            energy = a.Energy(gfu.vec)
            tau = 1.0
            gfu.vec.data -= du
            while a.Energy(gfu.vec) > energy + 1e-12 * abs(energy) and tau > 1e-3:
                tau /= 2
                gfu.vec.data += tau * du
            if err <= tol * e0 or err < 1e-24:
                break

    m2 = model3d.model2d
    depth = model3d.axial.stator_length * MM
    reps = float(m2.symmetry.repeats)
    psi = np.zeros(3)
    for name, (_m, r) in mat2.items():
        mat = r.material
        if r.active and mat.startswith("Coil ") and len(mat) > 6 and mat[5] in PHASES:
            sign = 1.0 if mat[6] == "+" else -1.0
            psi[PHASES.index(mat[5])] += sign * ngs.Integrate(gfu, mesh, definedon=mesh.Materials(name)) \
                / (r.polygon.area * MM**2)
    psi *= reps * m2.turns_per_side * depth / m2.parallel_paths
    x, y = ngs.x, ngs.y
    rr = ngs.sqrt(x * x + y * y)
    bb = ngs.CF((ngs.grad(gfu)[1], -ngs.grad(gfu)[0]))
    integrand = (x * bb[0] + y * bb[1]) * (-y * bb[0] + x * bb[1]) / rr
    torque = 0.0
    gaps2d = [g2 for g2 in layout.regions2d if g2.part == "gap"]
    for age, g2 in zip(m2.ages, gaps2d, strict=True):
        val = ngs.Integrate(integrand, mesh, definedon=mesh.Materials(f"r{g2.index}")) * depth
        torque += (1.0 if age["rotor_inside"] else -1.0) * val / (MU0 * (age["r_out"] - age["r_in"]) * MM)
    a0 = m2.ages[0]
    rm = (gap_radius_mm or (a0["r_in"] + a0["r_out"]) / 2) * MM
    th = np.radians(np.linspace(0.0, layout.sector_deg, 181))
    th[0], th[-1] = th[0] + 1e-6, th[-1] - 1e-6
    bv = np.array(bb(mesh(rm * np.cos(th), rm * np.sin(th))))
    return {"torque_nm": reps * torque, "flux_linkage": psi.tolist(), "ndof": fes.ndof, "seconds": time.time() - t0,
            "newton_steps": steps, "gap": {"angle_deg": np.degrees(th),
                                           "br": bv[:, 0] * np.cos(th) + bv[:, 1] * np.sin(th),
                                           "bt": -bv[:, 0] * np.sin(th) + bv[:, 1] * np.cos(th)},
            "gfu": gfu, "mesh": mesh}

