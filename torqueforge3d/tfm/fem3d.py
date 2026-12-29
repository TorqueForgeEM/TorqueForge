"""3D magnetostatic model of one TFM phase (NGSolve, H(curl) vector potential on a radial prism stack).

Mesh
----
The faces of all radial layers (:mod:`.geometry`) lie on the cylinder surface (u, z), u = r_g·θ. They are glued with
OpenCASCADE into one planar arrangement (the overlay), meshed once in 2D – the two sector sides u0, u1 identified
periodically (a translation by 2τ in u, a rotation by 360°/p about the axis in 3D) – and extruded along the radius
through all layers: the points of the 2D mesh at the radius r of a level are (r cos θ, r sin θ, z), moved by the
level map of the radial profiles (:mod:`.morph`: chamfers, tapers, cut-outs and parallel-sided cores exact, the
prisms between two levels with straight flanks). Every prism gets the material of its layer's face. This is the axial-flux model (:mod:`torqueforge3d.afm.fem3d`) with the axes
exchanged: layers along r instead of z, faces on the cylinder instead of the plane.

Boundaries: ``rin``/``rout`` (inner and outer cylinder, beyond the air inside and outside the machine) and ``ends``
(the axial ends beyond the end air) with n × A = 0; ``side0``/``side1`` periodic; ``mid`` (z = 0 of a half model):
UI and U cores – the natural condition n × H = 0 (the flux crosses the mid-plane at right angles); claw pole – the
glide symmetry: the two halves of the mid-plane, u0 … u0 + τ and u0 + τ … u1, are periodic partners (a turn by one
pole pitch, A_t equal), so the half model is exact without any condition on B there.

Excitation – the hoop coil
--------------------------
The coil (r_c0 … r_c1, z_c0 … z_c1, full circumference) carries J = N·i/(Δr·Δz) e_θ. With T(r) = 1 for r ≤ r_c0,
linear to 0 at r_c1, 0 beyond, and the band indicator χ(z) of z_c0 … z_c1:  J = N·i/Δz · curl(T χ e_z) (only the
derivative of T in r enters; T χ e_z has no tangential jump across the band limits). The source is exactly
divergence-free and enters the energy functional as −N·i/Δz ∫ T χ B_z dV; the flux linkage ψ = N/Δz ∫ T χ B_z dV is
gauge-invariant – the flux through the turns, averaged over the coil cross-section (like the tooth coils of the AFM).

Evaluation
----------
* torque from the Maxwell stress in the air gap, averaged over its volume: T = ±p/(μ0 g) ∫_gap r B_r B_θ dV (+ for
  the rotor inside the gap);
* flux linkage ψ of the phase (above); the field per element for the 3D view.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from dataclasses import dataclass, field

import ngsolve as ngs
import numpy as np
import shapely
from netgen import meshing, occ
from shapely.geometry import box

from torqueforge3d.afm.fem3d import _corners, _edge_length
from torqueforge3d.afm.materials import bh_curve, material_specs
from torqueforge3d.fem import newton, pardiso
from torqueforge3d.fem.materials import MU0, NU0, homogenised_bh, initial_nu
from torqueforge3d.occ import EdgeCache

from .geometry import AIR, COIL, GAP, MAGNET, RIRON, SIRON, TfmModel
from .params import mesh3d_values

MM = 1e-3
TOL = 1e-6
# "full": the cross-section cut into bands at every z of a face corner (default); "side": only narrow side columns.
# "side" has 15–35 % fewer prisms (UI) but is less accurate per mesh setting – about the same accuracy per prism
# (IS-UI vs very fine: fine 1.9 % vs 1.0 % torque error) – so not a free speed-up; kept for experiments.
STRIPS = "full"
SIDE_STRIP = 0.08  # width of the side columns / pole pitch


# ------------------------------------------------------------------------------------------------ 2D overlay mesh
@dataclass
class Overlay:
    mesh2d: object
    pts: np.ndarray  # (n, 2) (u, z) [mm]
    tris: np.ndarray  # (t, 3) counter-clockwise in (u, z)
    entity: np.ndarray  # (n_layers, t): face of each layer containing the triangle, −1: background
    idents: list  # periodic point pairs (side0, side1), 0-based
    bnd: np.ndarray  # boundary edges of the 2D mesh
    bnd_kind: np.ndarray  # "side0" | "side1" | "zlo" | "zhi"
    glide: list = field(default_factory=list)  # glide pairs on z = 0 of a claw-pole half model: (u, 0) ~ (u + τ, 0)


def _polys(m: TfmModel) -> list:
    """The faces of all layers plus the domain cut into strips at every z of a face corner: the sector sides are then
    split at the same z on both sides (periodic partners), whichever faces touch them."""
    z0, z1 = m.z_min, m.z_max
    zs = {z0, z1}
    faces = {}
    for la in m.layers:
        for f in la.faces:
            faces.setdefault(f.poly.wkb, f.poly)
            for _u, z in f.poly.exterior.coords:
                if z0 + TOL < z < z1 - TOL:
                    zs.add(round(z, 9))
    zs = sorted(zs)
    if STRIPS == "side" and len(zs) > 2:
        # the domain as one background box plus narrow columns along the two sides split at every z (the sides get
        # the same points, without lines across the whole cross-section); the first band stays whole (glide split)
        dw = SIDE_STRIP * m.tau
        strips = [box(m.u0, zs[0], m.u1, zs[1]), box(m.u0 + dw, zs[1], m.u1 - dw, zs[-1])]
        for a, b in itertools.pairwise(zs[1:]):
            if b - a > TOL:
                strips += [box(m.u0, a, m.u0 + dw, b), box(m.u1 - dw, a, m.u1, b)]
    else:
        strips = [box(m.u0, a, m.u1, b) for a, b in itertools.pairwise(zs) if b - a > TOL]
    if m.glide:
        # the mid-plane z = 0 split into two halves u0 … u0 + τ and u0 + τ … u1 (glide partners), with the points of
        # both halves on both (the faces are glide-symmetric – this only guards against round-off)
        us = {m.u0 + m.tau}
        for pl in faces.values():
            for u, z in pl.exterior.coords:
                if abs(z - m.z_min) < TOL and m.u0 + TOL < u < m.u1 - TOL:
                    v = m.u0 + (u - m.u0) % m.tau
                    us |= {round(v, 9), round(v + m.tau, 9)}
        us = sorted(v for v in us if m.u0 + TOL < v < m.u1 - TOL)
        first = strips.pop(0)
        za, zb = first.bounds[1], first.bounds[3]
        strips = [box(a, za, b, zb) for a, b in itertools.pairwise([m.u0, *us, m.u1]) if b - a > TOL] + strips
    return strips + [pl for k, pl in faces.items()]


def _mesh2d(glued, h: float, h_min: float, u0: float, u1: float, glide: tuple | None = None):
    for k, f in enumerate(glued.faces):
        f.name = f"f{k}"
        per = sum(_edge_length(e) for e in f.edges)
        width = 2 * f.mass / max(per, 1e-9)
        f.maxh = min(h, max(0.8 * width, h_min))

    def on_side(e, u):
        return abs(e.start.x - u) < TOL and abs(e.end.x - u) < TOL

    def zkey(e):
        return tuple(sorted((round(e.start.y, 6), round(e.end.y, 6))))

    side1 = {zkey(e): e for e in glued.edges if on_side(e, u1)}
    trafo = occ.Translation(occ.Vec(u1 - u0, 0, 0))
    for e in glued.edges:
        if on_side(e, u0):
            other = side1.get(zkey(e))
            if other is None:
                raise ValueError(f"No periodic partner for the sector edge at z = {zkey(e)} mm.")
            e.Identify(other, "periodic", occ.IdentificationType.PERIODIC, trafo)
    if glide is not None:  # (z0, τ): the edges on z = z0 in u0 … u0 + τ with their partners shifted by τ
        z0, tau = glide

        def ukey(e, shift=0.0):
            return tuple(sorted((round(e.start.x + shift, 6), round(e.end.x + shift, 6))))

        bottom = [e for e in glued.edges if abs(e.start.y - z0) < TOL and abs(e.end.y - z0) < TOL]
        upper = {ukey(e): e for e in bottom if min(e.start.x, e.end.x) >= u0 + tau - TOL}
        g_trafo = occ.Translation(occ.Vec(tau, 0, 0))
        for e in bottom:
            if max(e.start.x, e.end.x) <= u0 + tau + TOL:
                other = upper.get(ukey(e, tau))
                if other is None:
                    raise ValueError(f"No glide partner for the mid-plane edge at u = {ukey(e)} mm.")
                e.Identify(other, "glide", occ.IdentificationType.PERIODIC, g_trafo)
    return occ.OCCGeometry(glued, dim=2).GenerateMesh(maxh=h)


def overlay_mesh(m: TfmModel, h: float = 0.8, h_min: float | None = None) -> Overlay:
    h_min = h if h_min is None else h_min
    polys = _polys(m)
    cache = EdgeCache(_corners(polys))
    glued = occ.Glue([cache.face(pl) for pl in polys])
    mesh2d = _mesh2d(glued, h, h_min, m.u0, m.u1, (m.z_min, m.tau) if m.glide else None)
    pts = np.array([[p[0], p[1]] for p in mesh2d.Points()])
    tris = np.array([[v.nr - 1 for v in el.vertices] for el in mesh2d.Elements2D()], dtype=np.int64)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    tris[cw] = tris[cw][:, [0, 2, 1]]
    cen = pts[tris].mean(axis=1)
    entity = np.full((len(m.layers), len(tris)), -1, dtype=np.int32)
    for li, la in enumerate(m.layers):
        for fi, f in enumerate(la.faces):
            entity[li, shapely.contains_xy(f.poly, cen[:, 0], cen[:, 1])] = fi
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = uniq[counts == 1]
    kind = []
    for i, j in bnd:
        (ui, zi), (uj, zj) = pts[i], pts[j]
        if abs(ui - m.u0) < TOL and abs(uj - m.u0) < TOL:
            kind.append("side0")
        elif abs(ui - m.u1) < TOL and abs(uj - m.u1) < TOL:
            kind.append("side1")
        elif abs(zi - m.z_min) < TOL and abs(zj - m.z_min) < TOL:
            kind.append("zlo")
        else:
            kind.append("zhi")
    idents, glide = [], []
    for p, q, nr in mesh2d.GetIdentifications():  # identification 1: the sector sides, 2: the glide (made after)
        pair = (int(getattr(p, "nr", p)) - 1, int(getattr(q, "nr", q)) - 1)
        (glide if int(nr) == 2 else idents).append(pair)
    return Overlay(mesh2d, pts, tris, entity, idents, bnd, np.array(kind), glide)


# ------------------------------------------------------------------------------------------------ prism mesh
def radial_levels(m: TfmModel, dr_max: float = 1.0, gap_layers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Radii of the prism levels [mm] and the layer of each prism layer."""
    rs, owner = [m.layers[0].r0], []
    for li, la in enumerate(m.layers):
        t = la.thickness
        mag = any(f.kind == MAGNET for f in la.faces)
        if la.kind == GAP:
            n = gap_layers
        elif mag:
            n = max(2, math.ceil(t / dr_max - 1e-9))
        elif la.kind == AIR:
            n = max(2, math.ceil(t / (2 * dr_max)))
        else:
            n = max(1, math.ceil(t / dr_max - 1e-9))
        if la.kind == AIR:  # graded: fine next to the machine
            w = np.geomspace(1.0, 3.0, n)
            w = w[::-1] if li == 0 else w
            cuts = la.r0 + np.cumsum(w) / w.sum() * t
        else:
            cuts = la.r0 + t * np.arange(1, n + 1) / n
        cuts[-1] = la.r1
        rs += list(cuts)
        owner += [li] * n
    return np.array(rs), np.array(owner)


def domain_name(m: TfmModel, li: int, e: int) -> str:
    la = m.layers[li]
    if e < 0:
        return f"{GAP if la.kind == GAP else AIR}/L{li}/bg"
    f = la.faces[e]
    if f.kind == MAGNET:  # o / i: along ±e_r, p / n: along ±e_θ (flux-concentrating rotor)
        return f"{MAGNET}/L{li}/{e}{({1: 'o', -1: 'i', 2: 'p', -2: 'n'})[f.mag]}"
    return f"{f.kind}/L{li}/{e}"


@dataclass
class TfmMesh:
    ngmesh: object
    overlay: Overlay
    levels: np.ndarray  # radii [mm]
    owner: np.ndarray
    domains: list[str]
    info: dict = field(default_factory=dict)
    dom_of: np.ndarray | None = None
    order: np.ndarray | None = None  # prism number k·triangles + t of every volume element, in mesh order
    u_levels: np.ndarray | None = None  # (levels, points) u of the 2D points on every level [mm] (radial profiles)
    z_levels: np.ndarray | None = None  # (levels, points) z of the 2D points on every level [mm]
    keep: bool = False  # more currents will be solved on this mesh: :func:`solve3d` keeps the problem set up (memory!)
    problem: tuple | None = field(default=None, repr=False)  # … here

    @property
    def n_prisms(self) -> int:
        return len(self.overlay.tris) * (len(self.levels) - 1)


def mesh_settings(p: dict) -> dict:
    v = mesh3d_values(p)
    return {"h": float(v["mesh3d"]), "gap_layers": int(v["mesh3d_gap_layers"]), "dr_max": float(v["mesh3d_dr"])}


def build_mesh(m: TfmModel, *, h: float | None = None, dr_max: float | None = None,
               gap_layers: int | None = None) -> TfmMesh:
    t0 = time.time()
    ms = mesh_settings(m.params)
    h = ms["h"] if h is None else h
    dr_max = ms["dr_max"] if dr_max is None else dr_max
    gap_layers = ms["gap_layers"] if gap_layers is None else gap_layers
    ov = overlay_mesh(m, h)
    t_2d = time.time() - t0
    levels, owner = radial_levels(m, dr_max, gap_layers)
    n2, nl = len(ov.pts), len(levels)
    names: dict[str, int] = {}
    dom_of = np.zeros((len(m.layers), len(ov.tris)), dtype=np.int32)
    for li in range(len(m.layers)):
        for e in np.unique(ov.entity[li]):
            d = names.setdefault(domain_name(m, li, int(e)), len(names) + 1)
            dom_of[li, ov.entity[li] == e] = d
    ng = meshing.Mesh(dim=3)
    # the points on every level: moved onto the radial profiles (morph.Morph – the faces' edges where they belong)
    u_lev = np.tile(ov.pts[:, 0], (nl, 1))
    z_lev = np.tile(ov.pts[:, 1], (nl, 1))
    mo = m.morph
    if not mo.identity:
        for k in range(nl):
            adj = {int(owner[j]) for j in (k - 1, k) if 0 <= j < len(owner)}
            u_lev[k], z_lev[k] = mo.apply(ov.pts[:, 0], ov.pts[:, 1], float(levels[k]), adj)
        check_levels(ov.tris, u_lev, z_lev, levels)
    th = (u_lev / m.r_g).ravel()
    r = np.repeat(levels, n2)
    xyz = np.column_stack([r * np.cos(th), r * np.sin(th), z_lev.ravel()]) * MM
    ng.AddPoints(np.ascontiguousarray(xyz))
    for name, d in names.items():
        ng.SetMaterial(d, name)
    blocks: dict[int, list] = {}
    which: dict[int, list] = {}
    nt = len(ov.tris)
    for k in range(nl - 1):
        bottom, top = ov.tris + k * n2, ov.tris + (k + 1) * n2
        doms = dom_of[owner[k]]
        for d in np.unique(doms):
            sel = doms == d
            blocks.setdefault(int(d), []).append(np.hstack([bottom[sel], top[sel]]))
            which.setdefault(int(d), []).append(k * nt + np.flatnonzero(sel))
    for d, b in blocks.items():
        ng.AddElements(dim=3, index=d, data=np.ascontiguousarray(np.vstack(b), dtype=np.int32), base=0)
    order = np.concatenate([np.concatenate(which[d]) for d in blocks])
    bc_names = ["rin", "rout", "ends", "side0", "side1"] + (["mid"] if m.half else [])
    for i, name in enumerate(bc_names, start=1):
        ng.Add(meshing.FaceDescriptor(bc=i, domin=1, domout=0, surfnr=i))
        ng.SetBCName(i - 1, name)
    fd = {name: i for i, name in enumerate(bc_names, start=1)}
    groups = {"side0": ["side0"], "side1": ["side1"], "ends": ["zhi"] + ([] if m.half else ["zlo"])}
    if m.half:
        groups["mid"] = ["zlo"]
    for name, kinds in groups.items():
        segs = ov.bnd[np.isin(ov.bnd_kind, kinds)]
        if not len(segs):
            continue
        quads = [np.column_stack([segs[:, 0] + k * n2, segs[:, 1] + k * n2, segs[:, 1] + (k + 1) * n2,
                                  segs[:, 0] + (k + 1) * n2]) for k in range(nl - 1)]
        ng.AddElements(dim=2, index=fd[name], data=np.ascontiguousarray(np.vstack(quads), dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["rin"], data=np.ascontiguousarray(ov.tris[:, ::-1], dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["rout"], data=np.ascontiguousarray(ov.tris + (nl - 1) * n2, dtype=np.int32),
                   base=0)
    for a, b in ov.idents:
        for k in range(nl):
            ng.AddPointIdentification(int(a + k * n2) + 1, int(b + k * n2) + 1, identnr=1,
                                      type=meshing.IdentificationType.PERIODIC)
    for a, b in ov.glide:  # claw-pole half model: the mid-plane halves are periodic partners (a turn by one pitch)
        for k in range(nl):
            ng.AddPointIdentification(int(a + k * n2) + 1, int(b + k * n2) + 1, identnr=2,
                                      type=meshing.IdentificationType.PERIODIC)
    return TfmMesh(ng, ov, levels, owner, list(names), {"seconds_2d": t_2d, "seconds": time.time() - t0,
                                                         "triangles_2d": nt, "layers": nl - 1, "prisms": nt * (nl - 1),
                                                         "h_mm": h, "gap_layers": gap_layers, "dr_max_mm": dr_max},
                   dom_of, order, u_lev, z_lev)


def check_levels(tris: np.ndarray, u_lev: np.ndarray, z_lev: np.ndarray, levels) -> None:
    """Every triangle of the 2D mesh keeps its orientation on every level (valid prisms)."""
    for k in range(len(levels)):
        u, z = u_lev[k][tris], z_lev[k][tris]
        area = (u[:, 1] - u[:, 0]) * (z[:, 2] - z[:, 0]) - (u[:, 2] - u[:, 0]) * (z[:, 1] - z[:, 0])
        if np.any(area <= 1e-10):
            raise ValueError(f"The mesh folds at r = {levels[k]:.3f} mm ({int(np.sum(area <= 1e-10))} triangles) – "
                             "a radial profile (chamfer, taper, cut-out) moves an edge onto its neighbour.")


# ------------------------------------------------------------------------------------------------ solution
def _rx(names) -> str:
    return "|".join("^" + re.escape(n) + "$" for n in names)


def _radius():
    return ngs.sqrt(ngs.x * ngs.x + ngs.y * ngs.y)


def coil_potential(m: TfmModel, mesh: TfmMesh, msh):
    """T χ of the hoop coil (see the module docstring): T(r) as a coefficient function, χ per element."""
    c = m.coil
    r = _radius()
    r0, r1 = c["r0"] * MM, c["r1"] * MM
    t_r = ngs.IfPos(r0 - r, 1.0, ngs.IfPos(r1 - r, (r1 - r) / (r1 - r0), 0.0))
    ov = mesh.overlay
    nt = len(ov.tris)
    zc = ov.pts[ov.tris, 1].mean(axis=1)
    in_z = np.zeros(nt)  # χ with the sign of the coil (E-core: two coils in series, opposite currents)
    for z0, z1, sign in c.get("coils", [(c["z0"], c["z1"], 1)]):
        in_z[(zc > z0) & (zc < z1)] = sign
    rmid = 0.5 * (mesh.levels[:-1] + mesh.levels[1:])
    in_r = rmid < c["r1"]
    prism = mesh.order
    val = in_z[prism % nt] * in_r[prism // nt]
    chi = ngs.GridFunction(ngs.L2(msh, order=0))
    chi.vec.FV().NumPy()[:] = val
    return t_r * chi


@dataclass
class TfmSolution:
    model: TfmModel
    mesh: TfmMesh
    ngmesh: object
    gfu: object
    tchi: object  # T χ of the coil
    current: float
    newton_steps: int
    seconds: float
    ndof: int
    info: dict = field(default_factory=dict)

    @property
    def B(self):
        return ngs.curl(self.gfu)

    @property
    def factor(self) -> int:
        """Copies of the model in the whole phase: p sectors, × 2 for a half model."""
        return self.model.pole_pairs * (2 if self.model.half else 1)

    def _int(self, cf, names=None) -> float:
        if names is None:
            return float(ngs.Integrate(cf, self.ngmesh))
        names = list(names)
        if not names:
            return 0.0
        with ngs.TaskManager():
            return float(ngs.Integrate(cf, self.ngmesh, definedon=self.ngmesh.Materials(_rx(names))))

    def torque(self) -> float:
        """Torque on the rotor [Nm] of the whole phase (Maxwell stress averaged over the air-gap volume)."""
        b = self.B
        x, y = ngs.x, ngs.y
        integrand = (x * b[0] + y * b[1]) * (-y * b[0] + x * b[1]) / _radius()  # r B_r B_θ
        g = float(self.model.params["g"]) * MM
        gi = self.model.gap_layer()
        names = [n for n in self.mesh.domains if n.startswith(f"{GAP}/L{gi}/")]
        sign = -1.0 if self.model.stator_inner else 1.0  # the rotor outside / inside the gap
        return sign * self._int(integrand, names) / (MU0 * g) * self.factor

    def flux_linkage(self) -> float:
        """Flux linkage of the phase [Wb] (N turns)."""
        c = self.model.coil
        dz = (c["z1"] - c["z0"]) * MM
        n = int(self.model.params["turns"])
        return n / dz * self._int(self.tchi * self.B[2]) * self.factor

    def energy(self) -> float:
        """Magnetic field energy W = ∫ w(B) dV of the whole phase [J] (linear materials: ½ ∫ B·H)."""
        return float(self.info.get("energy", float("nan")))

    def gap_field(self, n: int = 181, z: float | None = None) -> dict:
        """B_r, B_θ, B_z on the mid-gap circle at the axial position ``z`` [mm] (default: the centre of the magnet row
        −z, UI / U, or z = 0, CP) over the pole pair."""
        m = self.model
        from .params import magnet_row_centre

        if z is None:
            z = magnet_row_centre(m.params) if m.params["core"] in ("ui", "u") else 0.0
        zq, flip = (abs(z), z < 0) if m.half else (z, False)
        odd = m.antisymmetric  # E-core: B_r, B_θ even, B_z odd (else the reverse)
        u = np.linspace(m.u0 + 1e-6, m.u1 - 1e-6, n)
        uq = u
        if flip and m.glide:  # the glide image: (u, z) is (u − τ, −z) mirrored and turned by one pitch
            uq = m.u0 + (u - m.tau - m.u0) % (m.u1 - m.u0)
        th = uq / m.r_g
        r = m.r_g * MM
        pts = self.ngmesh(r * np.cos(th), r * np.sin(th), np.full(n, zq * MM))
        bv = np.array(self.B(pts))
        br = bv[:, 0] * np.cos(th) + bv[:, 1] * np.sin(th)
        bt = -bv[:, 0] * np.sin(th) + bv[:, 1] * np.cos(th)
        th = u / m.r_g
        bz = bv[:, 2]
        if flip and odd:
            bz = -bz
        elif flip:  # mirror image (+1 symmetry): B_r, B_θ odd, B_z even
            br, bt = -br, -bt
        return {"u_mm": u, "angle_el": u / m.tau * 180.0, "b_r": br, "b_theta": bt, "b_z": bz}

    def element_field(self) -> dict:
        """B of every prism (its mean) with the mesh, for the 3D field view."""
        msh, mesh = self.ngmesh, self.mesh
        nl, nt = len(mesh.levels) - 1, len(mesh.overlay.tris)
        out = np.zeros((nl * nt, 3), dtype=np.float32)
        with ngs.TaskManager():
            g = ngs.GridFunction(ngs.VectorL2(msh, order=0))
            g.Set(self.B)
        out[mesh.order] = np.asarray(g.vec.FV().NumPy()).reshape(3, msh.ne).T
        m = self.model
        u = mesh.u_levels if mesh.u_levels is not None else np.tile(mesh.overlay.pts[:, 0], (nl + 1, 1))
        zl = mesh.z_levels if mesh.z_levels is not None else np.broadcast_to(mesh.overlay.pts[:, 1], u.shape)
        th = u / m.r_g
        r = np.asarray(mesh.levels)[:, None]
        nodes = np.stack([r * np.cos(th), r * np.sin(th), zl], axis=-1)
        return {"pts": mesh.overlay.pts.astype(np.float32), "tris": mesh.overlay.tris.astype(np.int32),
                "levels": np.asarray(mesh.levels, dtype=np.float32), "owner": np.asarray(mesh.owner, dtype=np.int16),
                "dom": np.asarray(mesh.dom_of, dtype=np.int16), "domains": list(mesh.domains),
                "B": out.reshape(nl, nt, 3).astype(np.float16), "theta_el": float(m.theta_el),
                "r_g": float(m.r_g), "half": bool(m.half), "pole_pairs": m.pole_pairs,
                # for the 3D field view: the prism corners [mm] (levels × 2D points × xyz), the rotor position
                # [deg mech.], the mirror symmetry (B_z even) and the pole-pair copies around the axis
                "nodes": nodes.astype(np.float32), "rotor_angle": float(m.theta_el) / m.pole_pairs,
                "mirror": (-1 if m.antisymmetric else 1) if m.half else 0,
                "glide_deg": 180.0 / m.pole_pairs if m.glide else 0.0,
                "sector_deg": 360.0 / m.pole_pairs, "repeats": m.pole_pairs,
                "u_range": (float(m.u0), float(m.u1))}

    def summary(self) -> dict:
        return {"torque_nm": self.torque(), "psi_wb": self.flux_linkage(), "current_a": self.current,
                "ndof": self.ndof, "newton_steps": self.newton_steps, "seconds": self.seconds,
                "prisms": self.mesh.n_prisms}


def mirrored_field(f: dict, theta_el: float) -> dict:
    """The element field (:meth:`TfmSolution.element_field`) of a no-load position mirrored about the centre plane of
    the core (u → −u, y → −y): the field at the rotor position ``theta_el`` = 180° − θ (``study`` – open circuit).
    B is a pseudovector: (B_x, B_y, B_z) → (−B_x, B_y, −B_z); the triangles keep their orientation (two corners
    swapped); the components of the 3D view use the solved model (``model_theta``)."""
    out = dict(f)
    pts = np.array(f["pts"], dtype=np.float32, copy=True)
    pts[:, 0] *= -1
    nodes = np.array(f["nodes"], dtype=np.float32, copy=True)
    nodes[..., 1] *= -1
    b = np.array(f["B"], dtype=np.float32, copy=True)
    b[..., 0] *= -1
    b[..., 2] *= -1
    u0, u1 = f.get("u_range", (None, None))
    out.update({"pts": pts, "tris": np.asarray(f["tris"])[:, [0, 2, 1]].copy(), "nodes": nodes,
                "B": b.astype(np.float16), "theta_el": float(theta_el),
                "rotor_angle": float(theta_el) / int(f["pole_pairs"]),
                "model_theta": float(f.get("model_theta", f["theta_el"])), "mirrored": True})
    if u0 is not None:
        out["u_range"] = (-float(u1), -float(u0))
    return out


DIRICHLET = "rin|rout|ends"


def dirichlet(m: TfmModel) -> str:
    """n × A = 0 there: the inner and outer cylinder, the axial ends – and the mid-plane of an E-core half model."""
    return DIRICHLET + ("|mid" if m.antisymmetric else "")


def forms(m: TfmModel, mesh: TfmMesh, *, nonlinear: bool, regularisation: float = 0.0):
    """``(base, fes, a, iron, coil, T χ)``: the H(curl) space without and with its periodic identification, the quadratic
    energy (air, magnets, linear iron) as a form, the iron with B–H curves (:class:`.newton.IronPart`), the linear form of
    the coil source at 1 A and T χ of the coil."""
    with ngs.TaskManager():
        msh = ngs.Mesh(mesh.ngmesh)
        base = ngs.HCurl(msh, order=0, nograds=True, dirichlet=dirichlet(m))
        fes = ngs.Periodic(base)
    u = fes.TrialFunction()
    b = ngs.curl(u)
    a = ngs.BilinearForm(fes, symmetric=True)
    parts = []
    specs = material_specs(m.params)
    doms = mesh.domains
    kind = {k: [n for n in doms if n.split("/")[0] == k] for k in (AIR, GAP, COIL, MAGNET, RIRON, SIRON)}
    air = kind[AIR] + kind[GAP] + kind[COIL]
    if air:
        a += ngs.Variation(0.5 * NU0 * b * b * ngs.dx(definedon=msh.Materials(_rx(air))))
    mag = kind[MAGNET]
    if mag:
        nu_m = NU0 / specs["Magnet"]["mu"]
        a += ngs.Variation(0.5 * nu_m * b * b * ngs.dx(definedon=msh.Materials(_rx(mag))))
        hc = specs["Magnet"]["Hc"]
        r = _radius()
        b_r = (ngs.x * b[0] + ngs.y * b[1]) / r
        out = [n for n in mag if n.endswith("o")]
        inn = [n for n in mag if n.endswith("i")]
        if out:
            a += ngs.Variation(-hc * b_r * ngs.dx(definedon=msh.Materials(_rx(out))))
        if inn:
            a += ngs.Variation(hc * b_r * ngs.dx(definedon=msh.Materials(_rx(inn))))
        b_t = (-ngs.y * b[0] + ngs.x * b[1]) / r
        pos = [n for n in mag if n.endswith("p")]
        neg = [n for n in mag if n.endswith("n")]
        if pos:
            a += ngs.Variation(-hc * b_t * ngs.dx(definedon=msh.Materials(_rx(pos))))
        if neg:
            a += ngs.Variation(hc * b_t * ngs.dx(definedon=msh.Materials(_rx(neg))))
    for spec_name, names in (("Stator iron", kind[SIRON]), ("Rotor iron", kind[RIRON])):
        if not names:
            continue
        spec = specs[spec_name]
        curve = bh_curve(spec)
        fill = float(spec.get("lam_fill", 1.0))
        region = msh.Materials(_rx(names))
        if curve is not None:
            bb, hh = homogenised_bh(curve[0], curve[1], fill)
            if nonlinear:
                parts.append(newton.IronPart(region, bb, hh))
            else:
                a += ngs.Variation(0.5 * initial_nu(bb, hh) * b * b * ngs.dx(definedon=region))
        else:
            mu = fill * float(spec.get("mu", 1000.0)) + (1 - fill)
            a += ngs.Variation(0.5 * NU0 / mu * b * b * ngs.dx(definedon=region))
    tchi = coil_potential(m, mesh, msh)
    c = m.coil
    coil = ngs.LinearForm(fes)
    coil += -int(m.params["turns"]) / ((c["z1"] - c["z0"]) * MM) * tchi * ngs.curl(fes.TestFunction())[2] * ngs.dx
    if regularisation:
        a += ngs.Variation(0.5 * regularisation * NU0 * u * u * ngs.dx)
    return base, fes, a, parts, coil, tchi


def solve3d(m: TfmModel, mesh: TfmMesh | None = None, *, nonlinear: bool | None = None, current: float | None = None,
            tol: float = 1e-8, maxit: int = 40, verbose: bool = False, **mesh_kw) -> TfmSolution:
    """Solve the magnetostatic problem of one phase at the coil current ``current`` [A] (default ``p["current"]``,
    the instantaneous value). Tree gauge, damped Newton (:mod:`torqueforge3d.fem.newton`); MKL Pardiso if available,
    else NGSolve's sparse Cholesky. With ``mesh.keep`` further currents on the same mesh reuse the set-up."""
    t0 = time.time()
    mesh = mesh or build_mesh(m, **mesh_kw)
    nonlinear = bool(m.params.get("nonlinear", True)) if nonlinear is None else nonlinear
    current = float(m.params.get("current", 0.0)) if current is None else float(current)
    inverse = "pardiso" if pardiso.available() else "sparsecholesky"
    if mesh.problem is None or mesh.problem[0] != nonlinear:
        base, fes, a, parts, coil, tchi = forms(m, mesh, nonlinear=nonlinear)
        problem = newton.Problem(fes, a, parts, [coil], dirichlet(m), base=base, keep=mesh.keep, inverse=inverse)
        if mesh.keep and problem.reusable:
            mesh.problem = (nonlinear, problem, tchi)
    else:
        _nl, problem, tchi = mesh.problem
    gfu = ngs.GridFunction(problem.fes)
    steps, _e0 = problem.solve(current, gfu, tol=tol, maxit=maxit, verbose=verbose)
    return TfmSolution(m, mesh, problem.fes.mesh, gfu, tchi, current, steps, time.time() - t0, problem.ndof,
                       {"nonlinear": nonlinear, "inverse": inverse, "tree_edges": problem.tree_edges, **mesh.info})


def model_and_mesh(p: dict, theta_el: float, *, half: bool | None = None, **mesh_kw) -> tuple[TfmModel, TfmMesh]:
    """The model and its mesh at one rotor position. Should the exact radial profiles fold the mesh after all (a very
    coarse 2D mesh next to a steep flank – rare, see ``geometry.SHEAR_MAX``), the model with every r–z profile stepped
    (``exact_profiles`` False; ``m.info["fallback"]``)."""
    from .geometry import build_tfm

    m = build_tfm(p, theta_el=theta_el, half=half)
    try:
        return m, build_mesh(m, **mesh_kw)
    except ValueError as e:
        if not p.get("exact_profiles", True) or m.morph.identity or not str(e).startswith(("The mesh folds", "Edges")):
            raise
    m = build_tfm(dict(p, exact_profiles=False), theta_el=theta_el, half=half)
    m.info["fallback"] = True
    return m, build_mesh(m, **mesh_kw)


def solve_position(p: dict, theta_el: float, current: float, *, half: bool | None = None, placed=None,
                   **kw) -> TfmSolution:
    """Build, mesh and solve one rotor position (``placed``: its :func:`model_and_mesh`, if at hand)."""
    mesh_kw = {k: kw.pop(k) for k in ("h", "dr_max", "gap_layers") if k in kw}
    m, mesh = placed or model_and_mesh(p, theta_el, half=half, **mesh_kw)
    return solve3d(m, mesh, current=current, **kw)

