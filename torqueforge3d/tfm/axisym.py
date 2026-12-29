"""Axisymmetric 2D reference of a TFM model whose faces do not depend on θ (check of the 3D model).

If every face of every layer spans the whole sector (rings: iron rings, the hoop coil, radially magnetised magnet
rings), the 3D field is axisymmetric: B = curl(A_θ e_θ). The 2D problem in the (r, z) half plane, with A = A_θ (H1)

    B_r = −∂A/∂z,   B_z = ∂A/∂r + A/r,
    W(A) = ∫ [w(|B|) − H_c ê·B] 2πr dr dz − ∫ J A 2πr dr dz,   J = N i/(Δr Δz) in the coil,

has the same boundary conditions (A = 0 on the inner and outer cylinder and the axial ends: n × A = 0; the mid-plane
of a half model natural). The flux linkage is ψ = N/(Δr Δz) ∫_coil 2πr A dr dz. The 3D model of the same layers must
give the same ψ (and zero torque) up to the discretisation error – the TFM analogue of the 2.5D equivalence test of the
radial- and axial-flux models.
"""

from __future__ import annotations

import itertools

import ngsolve as ngs
import numpy as np
from netgen import occ

from torqueforge3d.afm.materials import bh_curve, material_specs
from torqueforge3d.fem.materials import NU0, homogenised_bh, initial_nu
from torqueforge3d.fem.solver import _energy_spline

from .geometry import COIL, MAGNET, RIRON, SIRON, Face, Layer, TfmModel

MM = 1e-3


def is_axisymmetric(m: TfmModel) -> bool:
    return all(abs(f.poly.bounds[0] - m.u0) < 1e-9 and abs(f.poly.bounds[2] - m.u1) < 1e-9 and
               abs(f.poly.area - (m.u1 - m.u0) * (f.poly.bounds[3] - f.poly.bounds[1])) < 1e-9
               for la in m.layers for f in la.faces)


def solve_axisym(m: TfmModel, current: float, *, nonlinear: bool = False, h: float = 0.4, order: int = 2) -> dict:
    """ψ [Wb] and the field energy of the axisymmetric problem of ``m`` (see the module docstring)."""
    if not is_axisymmetric(m):
        raise ValueError("The model depends on θ – no axisymmetric reference.")
    z0, z1 = m.z_min, m.z_max
    faces = []
    for la in m.layers:
        cuts = sorted({z0, z1, *[v for f in la.faces for v in (f.poly.bounds[1], f.poly.bounds[3])]})
        for a, b in itertools.pairwise(cuts):
            zc = 0.5 * (a + b)
            kind = "air"
            for f in la.faces:
                if f.poly.bounds[1] < zc < f.poly.bounds[3]:
                    kind = f"{MAGNET}{'+' if f.mag > 0 else '-'}" if f.kind == MAGNET else f.kind
            rect = occ.Rectangle((la.r1 - la.r0) * MM, (b - a) * MM).Face().Move(occ.Vec(la.r0 * MM, a * MM, 0))
            rect.faces.name = kind
            faces.append(rect)
    shape = occ.Glue(faces)
    tol = 1e-9

    def at(v, ref):
        return abs(v - ref * MM) < tol

    for e in shape.edges:
        x0, y0, x1, y1 = e.start.x, e.start.y, e.end.x, e.end.y
        on_mid = m.half and at(y0, 0.0) and at(y1, 0.0)
        on_box = (at(x0, m.r_min) and at(x1, m.r_min)) or (at(x0, m.r_max) and at(x1, m.r_max)) or                  (at(y0, z1) and at(y1, z1)) or (not m.half and at(y0, z0) and at(y1, z0))
        e.name = "mid" if on_mid else "dir" if on_box else "inner"
    mesh = ngs.Mesh(occ.OCCGeometry(shape, dim=2).GenerateMesh(maxh=h * MM))
    fes = ngs.H1(mesh, order=order, dirichlet="dir")
    u = fes.TrialFunction()
    r = ngs.x
    br = -ngs.grad(u)[1]
    bz = ngs.grad(u)[0] + u / r
    b2 = br * br + bz * bz
    w2pi = 2 * np.pi * r
    a = ngs.BilinearForm(fes, symmetric=True)
    specs = material_specs(m.params)
    mats = set(mesh.GetMaterials())
    air = [k for k in mats if k in ("air", COIL)]
    if air:
        a += ngs.Variation(0.5 * NU0 * b2 * w2pi * ngs.dx(definedon=mesh.Materials("|".join(air))))
    for sign, key in ((1, f"{MAGNET}+"), (-1, f"{MAGNET}-")):
        if key in mats:
            nu_m = NU0 / specs["Magnet"]["mu"]
            reg = mesh.Materials(key.replace("+", r"\+"))
            a += ngs.Variation((0.5 * nu_m * b2 - sign * specs["Magnet"]["Hc"] * br) * w2pi * ngs.dx(definedon=reg))
    for kind, spec_name in ((SIRON, "Stator iron"), (RIRON, "Rotor iron")):
        if kind not in mats:
            continue
        spec = specs[spec_name]
        curve = bh_curve(spec)
        fill = float(spec.get("lam_fill", 1.0))
        reg = mesh.Materials(kind)
        if curve is not None:
            bb, hh = homogenised_bh(curve[0], curve[1], fill)
            if nonlinear:
                w = _energy_spline(type("M", (), {"b": bb, "h": hh})())
                a += ngs.Variation(w(ngs.sqrt(1e-14 + b2)) * w2pi * ngs.dx(definedon=reg))
            else:
                a += ngs.Variation(0.5 * initial_nu(bb, hh) * b2 * w2pi * ngs.dx(definedon=reg))
        else:
            mu = fill * float(spec.get("mu", 1000.0)) + (1 - fill)
            a += ngs.Variation(0.5 * NU0 / mu * b2 * w2pi * ngs.dx(definedon=reg))
    c = m.coil
    area = (c["r1"] - c["r0"]) * (c["z1"] - c["z0"]) * MM * MM  # the whole coil (a half model: half of it meshed)
    n = int(m.params["turns"])
    if COIL in mats and current:
        a += ngs.Variation(-n * current / area * u * w2pi * ngs.dx(definedon=mesh.Materials(COIL)))
    gfu = ngs.GridFunction(fes)
    gfu.vec[:] = 0
    res, du = gfu.vec.CreateVector(), gfu.vec.CreateVector()
    with ngs.TaskManager():
        for _ in range(40):
            a.AssembleLinearization(gfu.vec)
            a.Apply(gfu.vec, res)
            du.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * res
            err = abs(ngs.InnerProduct(du, res))
            gfu.vec.data -= du
            if not nonlinear or err < 1e-22:
                break
    psi = n / area * ngs.Integrate(gfu * w2pi, mesh, definedon=mesh.Materials(COIL)) * (2 if m.half else 1)
    return {"psi": float(psi), "ndof": fes.ndof}


def ring_model(p: dict, *, half: bool = False) -> TfmModel:
    """A θ-invariant test machine from a U-core parameter set ``p``: the U-cores widened to full rings (a pot core
    around the hoop coil, its slot open towards the air gap), no I-cores, the two magnet rows as two full rings
    magnetised radially in opposite directions, the rotor back iron – all faces full rings."""
    from .geometry import build_tfm

    m0 = build_tfm(p, theta_el=0.0, half=False)
    u0, u1 = m0.u0, m0.u1
    layers = []
    for la in m0.layers:
        faces, rows = [], {}
        for f in la.faces:
            z0, z1 = f.poly.bounds[1], f.poly.bounds[3]
            if f.name == "I-core":
                continue
            if f.kind == MAGNET:
                rows.setdefault((round(z0, 9), round(z1, 9)), 1 if z0 < 0 else -1)
                continue
            faces.append(Face(_full(u0, u1, z0, z1), f.kind, 0, f.name))
        faces += [Face(_full(u0, u1, a, b), MAGNET, s, "magnet ring") for (a, b), s in rows.items()]
        layers.append(Layer(la.kind, la.r0, la.r1, _non_overlapping(faces)))
    m = TfmModel(dict(p), layers, m0.tau, m0.r_g, u0, u1, m0.z_max, 0.0, dict(m0.coil), False)
    if half:
        from shapely.geometry import box

        m.half = True
        clip = box(u0 - 1, 0.0, u1 + 1, m.z_max + 1)
        for la in m.layers:
            la.faces = [Face(f.poly.intersection(clip), f.kind, f.mag, f.name) for f in la.faces
                        if f.poly.intersection(clip).area > 1e-9]
    return m


def _full(u0, u1, z0, z1):
    from shapely.geometry import box

    return box(u0, z0, u1, z1)


def _non_overlapping(faces: list[Face]) -> list[Face]:
    out: list[Face] = []
    for f in faces:
        q = f.poly
        for g in out:
            q = q.difference(g.poly)
        if q.area > 1e-9 and q.geom_type == "Polygon":
            out.append(Face(q, f.kind, f.mag, f.name))
    return out

