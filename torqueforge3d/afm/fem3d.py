"""3D magnetostatic model of an axial-flux machine (NGSolve, H(curl) vector potential on a prism mesh).

Mesh
----
All layers of the machine (:mod:`.geometry`) have different cross-sections (magnets, shoes, teeth and coils, back
irons). Their faces are built as OpenCASCADE faces with exact arcs, glued into one planar arrangement (the overlay)
and meshed once in 2D (sector sides identified periodically). The 2D mesh is extruded through all layers (prisms);
every prism gets the material of the face of its layer that contains its triangle. Boundaries: ``outer`` (the radial
ends of the domain, beyond the coil end turns) and ``ends`` (the axial ends, beyond the end air) with n × A = 0;
``side0``/``side1`` (anti-)periodic.

Excitation – tooth coils as closed rings
----------------------------------------
Each tooth coil is a ring around its tooth (coil sides in the slots, end turns beyond R_i and R_o). Its current
density is J = N·i/(a·h) · curl(T e_z), with a scalar T(x, y) that is 1 on the tooth, 0 outside the ring and harmonic
in the ring (2D Laplace problem): exactly divergence-free, the total current through any cut of the ring is N·i/a.
With ∫ J·A dV = N·i/(a·h) ∫ T B_z dV the coil enters the energy functional without its own field computation, and
its flux linkage ψ = N/(a·h) ∫ T B_z dV is gauge-invariant (the flux through the coil, averaged over its height and
weighted across the coil width).

Evaluation
----------
* torque on the rotors from the Maxwell stress in every air gap, averaged over the gap volume:
  T = ±1/(μ0 g) ∫_gap r B_θ B_z dV (+: rotor below the gap);
* flux linkage of the phases from the coils (above), d/q components; air-gap field on a circle.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import re
import time
from dataclasses import dataclass, field

import ngsolve as ngs
import numpy as np
import shapely
from netgen import meshing, occ

from torqueforge3d.fem import newton, pardiso
from torqueforge3d.fem.materials import MU0, NU0, homogenised_bh, initial_nu
from torqueforge3d.layout import node_key
from torqueforge3d.occ import EdgeCache

from .geometry import (
    AIR,
    COIL,
    END,
    GAP,
    MAG,
    MAGNET,
    RCORE,
    RIRON,
    RYOKE,
    SHOE,
    SIRON,
    TOOTH,
    AfmModel,
    annular_sector,
)
from .materials import bh_curve, material_specs

MM = 1e-3
CORNER_DEG = 3.0  # a polygon vertex turning by more than this is a corner of the CAD outline
ROTOR_LAYERS = (RYOKE, RCORE, MAG)


# ------------------------------------------------------------------------------------------------ 2D overlay mesh
def _corners(polys) -> set:
    out = set()
    for poly in polys:
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)[:-1]
            n = len(xy)
            for i in range(n):
                a, b, c = xy[i - 1], xy[i], xy[(i + 1) % n]
                u, v = b - a, c - b
                cr = u[0] * v[1] - u[1] * v[0]
                dot = u @ v
                if abs(math.degrees(math.atan2(cr, dot))) > CORNER_DEG:
                    out.add(node_key(b))
    return out


SNAP_MM = 0.05  # rotor corners closer than this to a stator corner are moved onto it (no sliver elements)


def _snap(fixed: list, moving: list, tol: float = SNAP_MM) -> list:
    """``moving`` polygons (the rotor, whose position is arbitrary) with their corners that come within ``tol`` of a
    corner of the ``fixed`` polygons (stator, domain) moved exactly onto it. A rotor edge ending 1e-4 mm beside a tooth
    corner otherwise grades the 2D mesh down to that distance: prisms with an aspect ratio of 1e4, singular matrix."""
    anchors = np.array(sorted(_corners(fixed)), dtype=float)
    if not len(anchors) or not moving:
        return moving
    moved = {}
    for k in _corners(moving):
        d = np.hypot(*(anchors - k).T)
        i = int(np.argmin(d))
        if 0.0 < d[i] < tol:
            moved[k] = tuple(anchors[i])
    if not moved:
        return moving

    def ring(c):
        xy = [moved.get(node_key(q), tuple(q)) for q in np.asarray(c.coords)]
        return [q for i, q in enumerate(xy) if i == 0 or q != xy[i - 1]]

    return [shapely.Polygon(ring(pl.exterior), [ring(h) for h in pl.interiors]) for pl in moving]


SLIVER_MM2 = 1e-3  # a glued face smaller than this is a numerical sliver, not a part of the machine
NUDGES_DEG = (0.0, 1e-3, -1e-3, 3e-3, -3e-3, 1e-2, -1e-2, 3e-2, -3e-2)  # rotor shifts tried [deg mech.]


def _has_sliver(glued) -> bool:
    """A long thin face of almost no area (two curves 1e-7 mm apart): the surface mesher fails on it. A face that is
    tiny in every direction (a few µm at a corner) is harmless."""
    for f in glued.faces:
        if f.mass < SLIVER_MM2 and sum(_edge_length(e) for e in f.edges) > 0.01:
            return True
    return False


def _glued(m: AfmModel):
    """All faces of all layers (rotor corners snapped onto stator corners) glued into one planar arrangement."""
    a_hi = 360.0 if m.full else m.sector_deg
    domain = annular_sector(m.r_min, m.r_max, 0.0, a_hi)
    fixed, moving = {domain.wkb: domain}, {}
    for la in m.layers:
        for f in la.faces:
            (moving if la.kind in ROTOR_LAYERS else fixed).setdefault(f.poly.wkb, f.poly)
    moving = [pl for k, pl in moving.items() if k not in fixed]
    polys = list(fixed.values()) + _snap(list(fixed.values()), moving)
    cache = EdgeCache(_corners(polys))
    return occ.Glue([cache.face(pl) for pl in polys])


def _on_ray(p, ang_deg: float, tol: float = 1e-6) -> bool:
    a = math.radians(ang_deg)
    return abs(-math.sin(a) * p[0] + math.cos(a) * p[1]) < tol and math.cos(a) * p[0] + math.sin(a) * p[1] > -tol


@dataclass
class Overlay:
    mesh2d: object  # netgen 2D mesh [mm]
    pts: np.ndarray  # (n, 2) [mm]
    tris: np.ndarray  # (t, 3) counter-clockwise
    entity: np.ndarray  # (n_layers, t): index of the face of each layer containing the triangle, -1: background
    periodic: bool
    idents: list  # periodic point pairs (0-based)
    bnd: np.ndarray  # boundary edges of the 2D mesh
    bnd_kind: np.ndarray  # "outer" | "side0" | "side1"
    model: object = None  # the model meshed (the rotor shifted by ``nudge_deg`` against a sliver face)
    nudge_deg: float = 0.0


def _mesh2d(glued, h: float, h_min: float, a_hi: float, periodic: bool):
    """Netgen 2D mesh of the glued faces: thin faces finer, the two sector sides identified periodically."""
    for k, f in enumerate(glued.faces):
        f.name = f"f{k}"
        per = sum(_edge_length(e) for e in f.edges)
        width = 2 * f.mass / max(per, 1e-9)
        f.maxh = min(h, max(0.8 * width, h_min))
    if periodic:
        def on_side(e, ang):
            return _on_ray((e.start.x, e.start.y), ang) and _on_ray((e.end.x, e.end.y), ang)

        def radii(e):
            return tuple(sorted((round(math.hypot(e.start.x, e.start.y), 6), round(math.hypot(e.end.x, e.end.y), 6))))

        side1 = {radii(e): e for e in glued.edges if on_side(e, a_hi)}
        trafo = occ.Rotation(occ.Axis((0, 0, 0), occ.Z), a_hi)
        for e in glued.edges:
            if on_side(e, 0.0):
                other = side1.get(radii(e))
                if other is None:
                    raise ValueError(f"No periodic partner for the sector edge at r = {radii(e)} mm.")
                e.Identify(other, "periodic", occ.IdentificationType.PERIODIC, trafo)
    return occ.OCCGeometry(glued, dim=2).GenerateMesh(maxh=h)


def overlay_mesh(m: AfmModel, h: float = 3.0, h_min: float | None = None) -> Overlay:
    """The 2D mesh of the overlay of all layers (see the module docstring). ``h_min`` < ``h``: thin faces get elements
    down to ``h_min`` across (default ``h``: none – Netgen resolves the faces anyway; finer changed ψ and torque by
    < 0.2 % at 3.7 times the cost).

    Slivers: where a rotor arc and the arcs of the stator layers on the same circle (R_i, R_o) are split at different
    corners, OCC may keep two curves 1e-7 mm apart instead of one – a face of ~1e-5 mm² that the surface mesher
    cannot mesh (at some rotor positions, e.g. 24 slots / 14 poles, 18 / 16). Then the rotor is shifted by a
    negligible angle (:data:`NUDGES_DEG`, ≤ 0.03° mech.) and glued again; the shift is kept in ``nudge_deg``."""
    from .geometry import build_afm

    h_min = h if h_min is None else h_min
    a_hi = 360.0 if m.full else m.sector_deg
    periodic = not m.full
    m0, error = m, None
    for nudge in NUDGES_DEG:
        m = m0 if nudge == 0.0 else build_afm(m0.params, rotor_angle=m0.rotor_angle + nudge)
        glued = _glued(m)
        if _has_sliver(glued):
            error = f"sliver face at rotor {m.rotor_angle:.4f}°"
            continue
        try:
            mesh2d = _mesh2d(glued, h, h_min, a_hi, periodic)
        except Exception as e:  # noqa: BLE001 – Netgen at an exact coincidence of rotor and stator: shift the rotor
            error = f"{type(e).__name__}: {e}"
            continue
        break
    else:
        raise RuntimeError(f"2D mesh of the overlay failed at every rotor shift up to ±{NUDGES_DEG[-1]}° ({error}).")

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
        if periodic and _on_ray(pts[i], 0.0) and _on_ray(pts[j], 0.0):
            kind.append("side0")
        elif periodic and _on_ray(pts[i], a_hi) and _on_ray(pts[j], a_hi):
            kind.append("side1")
        else:
            kind.append("outer")
    idents = [(int(p.nr) - 1, int(q.nr) - 1) for p, q, *_ in mesh2d.GetIdentifications()] if periodic else []
    return Overlay(mesh2d, pts, tris, entity, periodic, idents, bnd, np.array(kind), m, nudge)


def _edge_length(e) -> float:
    with contextlib.suppress(Exception):
        return float(e.mass)
    t0, t1 = e.parameter_interval
    ts = np.linspace(t0, t1, 9)
    ps = [e.Value(t) for t in ts]
    return float(sum(math.dist((p.x, p.y), (q.x, q.y)) for p, q in itertools.pairwise(ps)))


# ------------------------------------------------------------------------------------------------ prism mesh
def mirror_symmetry(m: AfmModel) -> int:
    """Axial mirror symmetry of the model about its mid-plane z = 0: +1 – the flux crosses the mid-plane at right
    angles (B_z even, B_r and B_θ odd: mirrored layers identical, the magnets magnetised the same way and the mirrored
    coils carrying the same current; yokeless stator, double stator with a coreless rotor), −1 – the flux runs along the
    mid-plane (B_z odd: magnets and coil currents reversed; double stator with a rotor core), 0 – none (single-sided
    machines). The coil currents enter through the coil signs only, so the result holds for every load."""
    layers = m.layers
    n = len(layers)
    signs = set()
    for i in range(n):
        a, b = layers[i], layers[n - 1 - i]
        if a.kind != b.kind or abs(a.z0 + b.z1) > 1e-6 or abs(a.z1 + b.z0) > 1e-6 or len(a.faces) != len(b.faces):
            return 0
        for fa, fb in zip(a.faces, b.faces, strict=True):
            if fa.kind != fb.kind or fa.poly.symmetric_difference(fb.poly).area > 1e-6 * max(fa.poly.area, 1e-9):
                return 0
            if fa.kind == MAGNET:
                signs.add(int(fa.mag * fb.mag))
    coils = {(c.layer, c.tooth): c for c in m.coils}
    for c in m.coils:
        other = coils.get((n - 1 - c.layer, c.tooth))
        if other is None or other.phase != c.phase:
            return 0
        signs.add(int(c.sign * other.sign))
    if len(signs) != 1:
        return 0
    return signs.pop()


def layer_levels(m: AfmModel, dz_max: float = 4.0, gap_layers: int = 2,
                 half: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """z of the prism layers [mm] and the AFM layer of each prism layer; ``half``: only z ≥ 0 (the mid-plane is a
    level)."""
    g = float(m.params["g"])
    zs, owner = [m.layers[0].z0], []
    for li, la in enumerate(m.layers):
        t = la.thickness
        if la.kind == GAP:
            n = gap_layers
        elif la.kind in (MAG, SHOE):
            n = max(1, math.ceil(t / min(dz_max, max(g, t / 2)) - 1e-9))
        elif la.kind == END:
            n = max(2, math.ceil(t / (2 * dz_max)))
        else:
            n = max(1, math.ceil(t / dz_max - 1e-9))
        if la.z0 < -1e-9 < 1e-9 < la.z1 and n % 2:  # the mid-plane inside: an even number, z = 0 is a level
            n += 1
        if la.kind == END:  # graded: fine next to the discs
            w = np.geomspace(1.0, 3.0, n)
            w = w[::-1] if li == 0 else w
            cuts = la.z0 + np.cumsum(w) / w.sum() * t
        else:
            cuts = la.z0 + t * np.arange(1, n + 1) / n
        cuts[-1] = la.z1
        zs += list(cuts)
        owner += [li] * n
    zs, owner = np.array(zs), np.array(owner)
    if half:
        k = int(np.searchsorted(zs, 0.0))
        if abs(zs[k] if k < len(zs) else 1.0) > 1e-9 and (k == 0 or abs(zs[k - 1]) > 1e-9):
            zs = np.insert(zs, k, 0.0)  # the mid-plane inside a layer (the coils of a yokeless stator): split it there
            owner = np.insert(owner, k - 1, owner[k - 1])
        k = int(np.argmin(np.abs(zs)))
        zs[k] = 0.0
        zs, owner = zs[k:], owner[k:]
    return zs, owner


def domain_name(m: AfmModel, li: int, e: int) -> str:
    la = m.layers[li]
    if e < 0:
        return f"{'gap' if la.kind == GAP else AIR}/L{li}/bg"
    f = la.faces[e]
    if f.kind in (COIL, TOOTH):
        return f"{f.kind}/L{li}/c{f.coil}"
    if f.kind == MAGNET:
        return f"magnet/L{li}/{e}{'u' if f.mag > 0 else 'd'}"
    return f"{f.kind}/L{li}/{e}"


@dataclass
class AfmMesh:
    ngmesh: object
    overlay: Overlay
    levels: np.ndarray
    owner: np.ndarray  # AFM layer of each prism layer
    domains: list[str]
    info: dict = field(default_factory=dict)
    dom_of: np.ndarray | None = None  # (n_layers, triangles) domain number (1-based index into ``domains``)
    order: np.ndarray | None = None  # prism number k·triangles + t of every volume element, in mesh order
    mirror: int = 0  # axial mirror symmetry used (+1 / −1, see :func:`mirror_symmetry`): only z ≥ 0 is meshed
    keep: bool = False  # more currents will be solved on this mesh: :func:`solve3d` keeps the problem set up (memory!)
    problem: tuple | None = field(default=None, repr=False)  # … here

    @property
    def n_prisms(self) -> int:
        return len(self.overlay.tris) * (len(self.levels) - 1)


def mesh_settings(p: dict) -> dict:
    """The mesh settings of the parameters ``p`` as arguments of :func:`build_mesh`: ``h`` (``mesh3d``),
    ``gap_layers`` (``mesh3d_gap_layers``), ``dz_max`` (``mesh3d_dz``); defaults where missing."""
    from .params import mesh3d_values

    v = mesh3d_values(p)
    return {"h": float(v["mesh3d"]), "gap_layers": int(v["mesh3d_gap_layers"]), "dz_max": float(v["mesh3d_dz"])}


def build_mesh(m: AfmModel, *, h: float | None = None, dz_max: float | None = None, gap_layers: int | None = None,
               mirror: bool | None = None) -> AfmMesh:
    """The prism mesh of ``m``: element size ``h`` in the cross-section [mm], ``gap_layers`` prism layers across each
    air gap, prisms at most ``dz_max`` high [mm] – each by default from the parameters of ``m``
    (:func:`mesh_settings`: 3 mm, 2, 4 mm unless set). ``mirror`` (default: the parameter ``axial_symmetry``, on):
    with an axial mirror symmetry (:func:`mirror_symmetry`) only the upper half z ≥ 0 is meshed, its mid-plane a
    boundary ``mid``."""
    t0 = time.time()
    ms = mesh_settings(m.params)
    h = ms["h"] if h is None else h
    dz_max = ms["dz_max"] if dz_max is None else dz_max
    gap_layers = ms["gap_layers"] if gap_layers is None else gap_layers
    ov = overlay_mesh(m, h)
    t_2d = time.time() - t0
    use = bool(m.params.get("axial_symmetry", True)) if mirror is None else bool(mirror)
    sym = mirror_symmetry(m) if use else 0
    levels, owner = layer_levels(m, dz_max, gap_layers, half=sym != 0)
    n2, nl = len(ov.pts), len(levels)
    names: dict[str, int] = {}
    dom_of = np.zeros((len(m.layers), ov.entity.shape[1]), dtype=np.int32)
    for li in range(len(m.layers)):
        for e in np.unique(ov.entity[li]):
            name = domain_name(ov.model or m, li, int(e))  # the faces of the model meshed (rotor nudged)
            d = names.setdefault(name, len(names) + 1)
            dom_of[li, ov.entity[li] == e] = d
    ng = meshing.Mesh(dim=3)
    xyz = np.column_stack([np.tile(ov.pts, (nl, 1)), np.repeat(levels, n2)]) * MM
    ng.AddPoints(np.ascontiguousarray(xyz))
    for name, d in names.items():
        ng.SetMaterial(d, name)
    blocks: dict[int, list] = {}
    which: dict[int, list] = {}  # prism numbers k·t + i in the same order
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
    bc_names = ["outer", "ends"] + (["side0", "side1"] if ov.periodic else []) + (["mid"] if sym else [])
    for i, name in enumerate(bc_names, start=1):
        ng.Add(meshing.FaceDescriptor(bc=i, domin=1, domout=0, surfnr=i))
        ng.SetBCName(i - 1, name)
    fd = {name: i for i, name in enumerate(bc_names, start=1)}
    for name in ("outer", "side0", "side1"):
        segs = ov.bnd[ov.bnd_kind == name]
        if not len(segs):
            continue
        quads = [np.column_stack([segs[:, 0] + k * n2, segs[:, 1] + k * n2, segs[:, 1] + (k + 1) * n2,
                                  segs[:, 0] + (k + 1) * n2]) for k in range(nl - 1)]
        ng.AddElements(dim=2, index=fd[name], data=np.ascontiguousarray(np.vstack(quads), dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["mid" if sym else "ends"], data=np.ascontiguousarray(ov.tris[:, ::-1],
                                                                                         dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["ends"], data=np.ascontiguousarray(ov.tris + (nl - 1) * n2, dtype=np.int32),
                   base=0)
    for p, q in ov.idents:
        for k in range(nl):
            ng.AddPointIdentification(int(p + k * n2) + 1, int(q + k * n2) + 1, identnr=1,
                                      type=meshing.IdentificationType.PERIODIC)
    return AfmMesh(ng, ov, levels, owner, list(names), {"seconds_2d": t_2d, "seconds": time.time() - t0,
                                                         "triangles_2d": len(ov.tris), "layers": nl - 1,
                                                         "rotor_nudge_deg": ov.nudge_deg, "mirror": sym,
                                                         "h_mm": h, "gap_layers": gap_layers, "dz_max_mm": dz_max},
                   dom_of, order, sym)


# ------------------------------------------------------------------------------------------------ solution
def _rx(names) -> str:
    return "|".join("^" + re.escape(n) + "$" for n in names)


def coil_potential(m: AfmModel, ov: Overlay) -> np.ndarray:
    """T at the 2D mesh points: 1 on the wound teeth, harmonic in the coil rings, 0 elsewhere. A ring cut at a side of
    the sector is solved as one ring across the periodic sides (T itself is periodic: the shape of the coil)."""
    li = m.coil_layers()[0]
    la = m.layers[li]
    ent = ov.entity[li]
    kinds = np.array([la.faces[e].kind if e >= 0 else AIR for e in ent])
    ring = kinds == COIL
    wound = {c.tooth for c in m.coils if c.layer == li}
    tooth = (kinds == TOOTH) & np.array([e >= 0 and la.faces[e].coil in wound for e in ent])
    n = len(ov.pts)
    rep = np.arange(n)  # the side-1 points of the periodic pairs onto their side-0 partners
    for a, b in ov.idents:
        rep[b] = rep[a]
    if len(ov.idents) and not _rings_touch_sides(ov, ring):
        rep = np.arange(n)  # (the plain machine: no ring at a side – exactly as before)
    t_rep = _coil_potential(ov.pts, ov.tris, rep[ov.tris], ring, tooth, n)
    return t_rep[rep]


def _rings_touch_sides(ov: Overlay, ring: np.ndarray) -> bool:
    side = np.zeros(len(ov.pts), bool)
    for a, b in ov.idents:
        side[a] = side[b] = True
    return bool(side[ov.tris[ring].ravel()].any())


def _coil_potential(pts: np.ndarray, tris_xy: np.ndarray, tris: np.ndarray, ring: np.ndarray, tooth: np.ndarray,
                    n: int) -> np.ndarray:
    """The Laplace problem of T: element geometry from ``tris_xy`` (point indices), unknowns ``tris`` (the same or
    with the periodic partners merged)."""
    in_ring = np.zeros(n, bool)
    in_ring[tris[ring].ravel()] = True
    fixed = np.zeros(n, bool)
    fixed[tris[~ring].ravel()] = True
    t_val = np.zeros(n)
    t_val[tris[tooth].ravel()] = 1.0
    free = in_ring & ~fixed
    # P1 stiffness of the ring triangles
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    tri = tris[ring]
    p = pts[tris_xy[ring]]  # (t, 3, 2)
    b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], axis=1)
    c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], axis=1)
    area = 0.5 * np.abs(b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area[:, None, None])
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()
    k = coo_matrix((ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    idx = np.flatnonzero(free)
    rhs = -k[idx] @ t_val
    t_val[idx] = spsolve(k[idx][:, idx].tocsc(), rhs)
    return t_val


@dataclass
class AfmSolution:
    model: AfmModel
    mesh: AfmMesh
    ngmesh: object  # ngsolve mesh
    gfu: object
    t3: object  # coil potential T (H1 on the 3D mesh)
    newton_steps: int
    seconds: float
    ndof: int
    info: dict = field(default_factory=dict)

    @property
    def B(self):
        return ngs.curl(self.gfu)

    def _int(self, cf, names) -> float:
        names = list(names)
        if not names:
            return 0.0
        with ngs.TaskManager():
            return float(ngs.Integrate(cf, self.ngmesh, definedon=self.ngmesh.Materials(_rx(names))))

    @property
    def half(self) -> bool:
        """Only the upper half (z ≥ 0) was solved (axial mirror symmetry)."""
        return bool(self.mesh.mirror)

    def gap_torques(self) -> list[float]:
        """Torque [Nm] on the rotor side of every air gap (whole machine). In a half model the gap below the mid-plane
        carries the same torque as its mirror image (r·B_θ·B_z and the side of the rotor both change sign)."""
        b = self.B
        x, y = ngs.x, ngs.y
        integrand = (x * b[1] - y * b[0]) * b[2]  # r·B_θ·B_z
        g = float(self.model.params["g"]) * MM
        layers = self.model.layers
        out = {}
        for li in self.model.gap_layers():
            if self.half and layers[li].z1 <= 1e-9:
                continue
            names = [n for n in self.mesh.domains if n.startswith(f"gap/L{li}/")]
            out[li] = layers[li].gap_rotor * self._int(integrand, names) / (MU0 * g) * self.model.repeats
        n = len(layers)
        return [out[li] if li in out else out[n - 1 - li] for li in self.model.gap_layers()]

    def torque(self) -> float:
        return float(sum(self.gap_torques()))

    def flux_linkage(self) -> np.ndarray:
        """ψ_A, ψ_B, ψ_C [Wb] of the whole machine."""
        m = self.model
        bz = self.B[2]
        h = m.coil_height * MM
        k = int(m.params["turns"]) / int(m.params["parallel_paths"]) / h
        psi = np.zeros(3)
        for c in m.coils:
            names = [f"{COIL}/L{c.layer}/c{c.tooth}", f"{TOOTH}/L{c.layer}/c{c.tooth}"]
            names = [n for n in names if n in self.mesh.domains]
            psi[c.phase] += c.sign * k * self._int(self.t3 * bz, names)
        # half model: the mirrored half links the same flux (B_z and the coil sign change together, or neither)
        return psi * m.repeats * (2 if self.half else 1)

    def gap_field(self, n: int = 181, radius: float | None = None, gap: int = 0) -> dict:
        m = self.model
        r = (radius or 0.5 * (float(m.params["R_i"]) + float(m.params["R_o"]))) * MM
        la = m.layers[m.gap_layers()[gap]]
        z = 0.5 * (la.z0 + la.z1) * MM
        s = self.mesh.mirror
        flip = self.half and z < 0
        z = -z if flip else z  # below the mid-plane: the mirror image (B_z · s, B_r and B_θ · −s)
        a_hi = 360.0 if m.full else m.sector_deg
        th = np.radians(np.linspace(0.0, a_hi, n))
        th[0], th[-1] = th[0] + 1e-6, th[-1] - 1e-6
        pts = self.ngmesh(r * np.cos(th), r * np.sin(th), np.full(n, z))
        bv = np.array(self.B(pts))
        bt = -bv[:, 0] * np.sin(th) + bv[:, 1] * np.cos(th)
        br = bv[:, 0] * np.cos(th) + bv[:, 1] * np.sin(th)
        bz = bv[:, 2]
        if flip:
            bt, br, bz = -s * bt, -s * br, s * bz
        return {"angle_deg": np.degrees(th), "x_mm": r / MM * th, "b_theta": bt, "b_z": bz, "b_r": br}

    def element_field(self) -> dict:
        """The flux density of every prism (its mean, constant for the lowest-order elements) with the mesh, for the
        3D field view (:mod:`.field3d`): ``pts`` (n, 2) and ``tris`` (t, 3) of the 2D mesh [mm], ``levels`` (L+1,) z
        of the prism layers [mm], ``owner`` (L,) AFM layer of each, ``dom`` (layers, t) domain number,
        ``domains`` names, ``B`` (L, t, 3) float16 [T] (B_x, B_y, B_z), ``rotor_angle`` [deg]."""
        msh, mesh = self.ngmesh, self.mesh
        nl, nt = len(mesh.levels) - 1, len(mesh.overlay.tris)
        out = np.zeros((nl * nt, 3), dtype=np.float32)
        with ngs.TaskManager():  # the mean of B over each element: its L2 projection onto the constants
            g = ngs.GridFunction(ngs.VectorL2(msh, order=0))
            g.Set(self.B)
        out[mesh.order] = np.asarray(g.vec.FV().NumPy()).reshape(3, msh.ne).T
        return {"pts": mesh.overlay.pts.astype(np.float32), "tris": mesh.overlay.tris.astype(np.int32),
                "levels": np.asarray(mesh.levels, dtype=np.float32), "owner": np.asarray(mesh.owner, dtype=np.int16),
                "dom": np.asarray(mesh.dom_of, dtype=np.int16), "domains": list(mesh.domains),
                "B": out.reshape(nl, nt, 3).astype(np.float16), "rotor_angle": float(self.model.rotor_angle),
                # for the display of the whole machine: the mirror symmetry and the sector copies
                "mirror": int(mesh.mirror), "sector_deg": 360.0 if self.model.full else float(self.model.sector_deg),
                "antiperiodic": bool(self.model.antiperiodic), "repeats": int(self.model.symmetry.repeats)}

    def summary(self) -> dict:
        psi = self.flux_linkage()
        return {"torque_nm": self.torque(), "gap_torques": self.gap_torques(), "psi": psi.tolist(),
                "psi_dq": self.model.dq(psi), "ndof": self.ndof, "newton_steps": self.newton_steps,
                "seconds": self.seconds, "prisms": self.mesh.n_prisms}


def _dirichlet(mesh: AfmMesh) -> str:
    """n × A = 0: the radial and axial ends; the mid-plane of a half model where B runs along it (s = −1) – where the
    flux crosses it (s = +1) the natural condition n × H = 0 holds."""
    return "outer|ends" + ("|mid" if mesh.mirror < 0 else "")


def forms(m: AfmModel, mesh: AfmMesh, *, nonlinear: bool, regularisation: float = 1e-3, order: int = 0):
    """The parts of the energy functional of the 3D problem: ``(base, fes, a, iron, coils, T)`` – the H(curl) space without
    and with its periodic identification, the quadratic energy (air, magnets, linear iron: a constant Hessian) as a form, the
    iron with B–H curves as a list of :class:`.newton.IronPart`, the linear forms of the coil sources at 1 A in phase A, B
    and C, and the coil potential T."""
    with ngs.TaskManager():
        msh = ngs.Mesh(mesh.ngmesh)
        base = fes = ngs.HCurl(msh, order=order, nograds=True, dirichlet=_dirichlet(mesh))
        if mesh.overlay.periodic:
            fes = ngs.Periodic(fes, phase=[-1.0] if m.antiperiodic else None)
    u = fes.TrialFunction()
    b = ngs.curl(u)
    a = ngs.BilinearForm(fes, symmetric=True)
    parts = []  # the iron with B–H curves
    specs = material_specs(m.params)
    doms = mesh.domains
    by_kind = {k: [n for n in doms if n.split("/")[0] == k] for k in (AIR, "gap", COIL, MAGNET, RIRON, SIRON, TOOTH)}
    air = by_kind[AIR] + by_kind["gap"] + by_kind[COIL]
    mag = by_kind[MAGNET]
    iron = {"Rotor iron": by_kind[RIRON], "Stator iron": by_kind[SIRON] + by_kind[TOOTH]}
    nu_m = NU0 / specs["Magnet"]["mu"]
    if air:
        a += ngs.Variation(0.5 * NU0 * b * b * ngs.dx(definedon=msh.Materials(_rx(air))))
    if mag:
        a += ngs.Variation(0.5 * nu_m * b * b * ngs.dx(definedon=msh.Materials(_rx(mag))))
        hc = specs["Magnet"]["Hc"]
        up = [n for n in mag if n.endswith("u")]
        dn = [n for n in mag if n.endswith("d")]
        if up:
            a += ngs.Variation(-hc * b[2] * ngs.dx(definedon=msh.Materials(_rx(up))))
        if dn:
            a += ngs.Variation(hc * b[2] * ngs.dx(definedon=msh.Materials(_rx(dn))))
    for name, names in iron.items():
        if not names:
            continue
        spec = specs[name]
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
    # coils: − N i/(a h) ∫ T B_z
    tvals = coil_potential(m, mesh.overlay)
    h1 = ngs.H1(msh, order=1)
    t3 = ngs.GridFunction(h1)
    t3.vec.FV().NumPy()[:] = np.tile(tvals, len(mesh.levels))
    h = m.coil_height * MM
    v = fes.TestFunction()
    coils = []
    for unit in np.eye(3):
        coef = {}
        for c in m.coils:
            k = m.coil_current(c, unit) / h
            for n in (f"{COIL}/L{c.layer}/c{c.tooth}", f"{TOOTH}/L{c.layer}/c{c.tooth}"):
                if n in doms and k:
                    coef[n] = k
        f = ngs.LinearForm(fes)
        if coef:
            kcf = msh.MaterialCF({"^" + re.escape(n) + "$": q for n, q in coef.items()}, default=0.0)
            f += -kcf * t3 * ngs.curl(v)[2] * ngs.dx(definedon=msh.Materials(_rx(coef)))
        coils.append(f)
    if regularisation:
        a += ngs.Variation(0.5 * regularisation * NU0 * u * u * ngs.dx)
    return base, fes, a, parts, coils, t3


def solve3d(m: AfmModel, mesh: AfmMesh | None = None, *, nonlinear: bool | None = None, currents=None,
            inverse: str = "auto", tol: float = 1e-8, maxit: int = 30, regularisation: float | None = None,
            gauge: str = "tree", order: int = 0, verbose: bool = False, **mesh_kw) -> AfmSolution:
    """Solve the 3D magnetostatic problem of ``m`` (currents: phase currents [A], default ``m.currents``).

    ``gauge`` "tree": the unknowns on a spanning tree of the edges fixed (:func:`.gauge.tree_dofs` – the gradients,
    which do not change B, are removed: a quarter fewer unknowns, three times faster factorisations); "none": all edges,
    only the small ``regularisation`` term (1e-3 ν0 |A|², the default without the tree) fixes the gradients. Both give
    the same B (to ~1e-6); the tree gauge needs no regularisation (default 0: the exact magnetostatic problem).
    Linear solver ``inverse`` "auto": MKL Pardiso if available (:mod:`.fem.pardiso`), else NGSolve's sparse Cholesky
    (BDDC above 3·10⁵ prisms). With ``mesh.keep`` further currents on the same mesh reuse the set-up."""
    t0 = time.time()
    mesh = mesh or build_mesh(m, **mesh_kw)
    nonlinear = bool(m.params.get("nonlinear", True)) if nonlinear is None else nonlinear
    currents = m.currents if currents is None else currents
    if inverse == "auto":
        inverse = "pardiso" if pardiso.available() else "sparsecholesky" if mesh.n_prisms < 300_000 else "bddc"
    tree = gauge == "tree" and inverse != "bddc" and order == 0  # (BDDC needs the regularised space)
    if regularisation is None:
        regularisation = 0.0 if tree else 1e-3
    key = (inverse, nonlinear, regularisation, order, tree)
    if mesh.problem is None or mesh.problem[0] != key:
        base, fes, a, parts, coils, t3 = forms(m, mesh, nonlinear=nonlinear, regularisation=regularisation, order=order)
        problem = newton.Problem(fes, a, parts, coils, _dirichlet(mesh), base=base, tree=tree, keep=mesh.keep, inverse=inverse)
        if mesh.keep and problem.reusable:
            mesh.problem = (key, problem, t3)
    else:
        _key, problem, t3 = mesh.problem
    fes = problem.fes
    gfu = ngs.GridFunction(fes)
    steps, e0 = problem.solve(currents, gfu, tol=tol, maxit=maxit, verbose=verbose)
    n_tree = problem.tree_edges
    return AfmSolution(m, mesh, fes.mesh, gfu, t3, steps, time.time() - t0, fes.ndof - n_tree,
                       {"nonlinear": nonlinear, "inverse": inverse, "gauge": "tree" if n_tree else "none",
                        "tree_edges": n_tree, "e0": e0, **mesh.info})
