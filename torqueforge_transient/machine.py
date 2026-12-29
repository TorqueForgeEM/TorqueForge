"""The 2D machine model of the transient solver: mesh with sliding air-gap bands, materials, coils, conductors.

Mesh
----
* The faces of the FEMM sketch (``torqueforge3d.layout.regions_2d`` – the same regions as the 3D models) are meshed
  by Netgen with the FEMM mesh sizes of their block labels, *without* the ring of the air-gap element (AGE). The
  two sector edges carry identical nodes (periodic identification).
* Every AGE ring (r_in … r_out) is split at its middle radius r_s into a rotor strip and a stator strip, each one
  layer of triangles built here (a "zipper" between the Netgen nodes of the AGE arc and a uniform grid on r_s).
  The rotor strip belongs to the rotor; the grid nodes of the rotor side and of the stator side are different
  nodes (no shared nodes between rotor and stator – as in FEMM, where the AGE couples them).
* **Motion**: the rotor stays in its own frame (the drawing, rotor at 0°). At rotor angle φ the rotor grid node at
  rotor-frame angle g sits at g + φ, which is a node of the stator grid (φ advances in whole grid steps): the two
  are identified – A_rotor = s^w·A_stator with s = −1 per crossing of an antiperiodic sector edge. The rotor-frame
  grid is offset by the start angle of the rotor (``FemmModel.rotor_angle_deg``), so any start angle works.
  This is exact (A_z is a scalar, invariant under the rotation of the frame; the magnetisation turns with the
  rotor) and needs no remeshing – the mesh, its matrices and the eddy-current history stay the same over all
  time steps.

Units: the node coordinates are kept in mm (as the FEMM results); the FE geometry is in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from torqueforge.femm.model import (
    FIELD_GROUPS,
    ROTOR_GROUP,
    ROTOR_GROUPS,
    SLEEVE_GROUP,
    STATOR_GROUP,
    FemmModel,
)

from .fe2d import NU0, Conductors, Curve, DofMap, ElementMaterials, Geometry, Identifier, dof_map

MM = 1e-3
GAP_ROTOR, GAP_STATOR = -1, -2  # region index of the strip elements


# ---------------------------------------------------------------------------------------------- data
@dataclass
class Band:
    """One sliding air-gap band (one AGE)."""

    age: int
    rotor_inside: bool
    r_in: float  # [mm] AGE arcs
    r_out: float
    r_s: float  # sliding radius
    n: int  # grid nodes per modelled sector
    dtheta: float  # grid step [deg mech.]
    offset: float  # rotor-frame angle of the first rotor grid node [deg]
    rotor_nodes: np.ndarray  # (n,) rotor grid nodes (rotor frame, angles offset + k·dtheta)
    stator_nodes: np.ndarray  # (n,) stator grid nodes (angles j·dtheta)
    rotor_strip: np.ndarray  # element indices
    stator_strip: np.ndarray


@dataclass
class Coils:
    """Stator coil sides and field coils per element."""

    phase: np.ndarray  # (M,) 0, 1, 2 for the coil-side elements of the stator, −1 else
    sign: np.ndarray  # (M,) ±1
    area_m2: np.ndarray  # (M,) nominal coil side area of the element's group (FEMM: ``CoilSide.area_mm2``)
    outer: np.ndarray  # (M,) bool: outer slots of a double-rotor stator
    field_j: np.ndarray  # (M,) source current density of the field coils at the set field current [A/m²]
    q_psi: np.ndarray  # (N, 3): ψ_k = repeats·depth·q_psi[:, k]·A; also the load of 1 A phase current (turns mode)
    field_psi: np.ndarray | None  # (N,) ψ_field = repeats·depth·field_psi·A (EESM), None without field winding
    turns: np.ndarray | None = None  # (M,) turns per element (None: the coil side's ``turns_per_side``)


@dataclass
class Machine:
    model: FemmModel
    nodes_mm: np.ndarray  # (N, 2) rotor nodes in the rotor frame (drawn, rotor at 0°)
    tri: np.ndarray  # (M, 3)
    groups: np.ndarray  # (M,) FEMM group numbers (strips: rotor air / stator air)
    region: np.ndarray  # (M,) index of the Region2D (strips: GAP_ROTOR / GAP_STATOR)
    material: np.ndarray  # (M,) FEMM material names
    geo: Geometry
    mats: ElementMaterials
    dirichlet: np.ndarray  # (N,) bool – A = 0 (outer boundary)
    root0: np.ndarray  # fixed identifications (sector edges, images): A_i = sign0_i·A_root0_i
    sign0: np.ndarray
    side_pairs: list  # (node on the θ edge, node on the 0 edge) of the sector edges
    bands: list[Band]
    coils: Coils
    rotor_element: np.ndarray  # (M,) bool – moves with the rotor
    sector_deg: float
    wrap_sign: float  # −1 antiperiodic sector, +1 periodic / full model
    repeats: int
    depth_m: float
    info: dict = field(default_factory=dict)
    winding: object = None  # :class:`~torqueforge_transient.ac_winding.ResolvedWinding` (resolved conductors)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes_mm)

    @property
    def n_elements(self) -> int:
        return len(self.tri)

    def dofs_at(self, rotor_angle_deg: float) -> DofMap:
        """Unknowns with the rotor at ``rotor_angle_deg`` [mech.]: the fixed identifications plus the coupling of
        the rotor grid of every band to the stator grid."""
        root, sign = self.root0, self.sign0
        m_rep = np.arange(len(root))
        m_sgn = np.ones(len(root))
        for band in self.bands:
            pos = (band.offset + rotor_angle_deg) / band.dtheta
            k0 = round(pos)
            if abs(pos - k0) > 1e-6:
                raise ValueError(f"Rotor angle {rotor_angle_deg:.6f}° is not on the sliding grid "
                                 f"({band.dtheta:.6f}° steps).")
            idx = k0 + np.arange(band.n)
            wraps = np.floor_divide(idx, band.n)
            target = band.stator_nodes[np.mod(idx, band.n)]
            s = np.where(wraps % 2 == 0, 1.0, self.wrap_sign) if self.wrap_sign < 0 else np.ones(band.n)
            r_root, r_sgn = root[band.rotor_nodes], sign[band.rotor_nodes]
            m_rep[r_root] = root[target]
            m_sgn[r_root] = r_sgn * s * sign[target]
        final = m_rep[root]
        fsgn = sign * m_sgn[root]
        return dof_map(final, fsgn, np.flatnonzero(self.dirichlet))


# ---------------------------------------------------------------------------------------------- mesh
def _on_ray(x: np.ndarray, y: np.ndarray, ang_deg: float, tol: float) -> np.ndarray:
    a = math.radians(ang_deg)
    return (np.abs(-math.sin(a) * x + math.cos(a) * y) < tol) & (math.cos(a) * x + math.sin(a) * y > -tol)


def _netgen_mesh(model: FemmModel, regs, mesh_scale: float, extra_corners: set | None = None):
    """Netgen mesh of the faces without the AGE rings: (nodes [mm], triangles, region index per triangle, outer
    nodes, periodic pairs (node on θ edge, node on 0 edge))."""
    from netgen import occ
    from shapely.geometry import Point
    from shapely.ops import unary_union

    from torqueforge3d.fem.mesh import _on_ray as on_ray_pt
    from torqueforge3d.layout import corner_nodes
    from torqueforge3d.occ import EdgeCache

    cache = EdgeCache(corner_nodes(model.sketch) | (extra_corners or set()))
    r_max = max(math.hypot(*p) for r in regs for p in r.polygon.exterior.coords)
    h_glob = r_max / 15
    faces = []
    for r in regs:
        if r.part == "gap":
            continue
        f = cache.face(r.polygon)
        f.name = f"r{r.index}"
        f.maxh = (r.mesh_size if r.mesh_size > 0 else h_glob) * mesh_scale
        faces.append(f)
    glued = occ.Glue(faces)
    theta = model.symmetry.angle_deg
    periodic = theta < 360.0 - 1e-9
    # the outline of the model (incl. the AGE rings, whose arcs are inside); a µm buffer closes the slivers between
    # the polygon chords of neighbouring faces, and edges on an AGE arc are never part of the outline
    outline = unary_union([r.polygon.buffer(1e-4) for r in regs]).buffer(-1e-4).boundary
    age_r = [float(a[k]) for a in model.ages for k in ("r_in", "r_out")]

    def on_age_arc(e) -> bool:
        pts = [(e.start.x, e.start.y), (e.end.x, e.end.y)]
        t0, t1 = e.parameter_interval
        p = e.Value((t0 + t1) / 2)
        pts.append((p.x, p.y))
        return any(all(abs(math.hypot(*q) - r) < 1e-6 * max(r, 1.0) for q in pts) for r in age_r)

    for e in glued.edges:
        t0, t1 = e.parameter_interval
        p = e.Value((t0 + t1) / 2)
        q = (p.x, p.y)
        if periodic and (on_ray_pt(q, 0.0) or on_ray_pt(q, theta)):
            e.name = "side"
        elif not on_age_arc(e) and outline.distance(Point(q)) < 5e-3:
            e.name = "outer"
        else:
            e.name = "interface"
    if periodic:
        def on_side(e, ang):
            return on_ray_pt((e.start.x, e.start.y), ang) and on_ray_pt((e.end.x, e.end.y), ang)

        def radii(e):
            return tuple(sorted((round(math.hypot(e.start.x, e.start.y), 6), round(math.hypot(e.end.x, e.end.y), 6))))

        side1 = {radii(e): e for e in glued.edges if on_side(e, theta)}
        trafo = occ.Rotation(occ.Axis((0, 0, 0), occ.Z), theta)
        for e in glued.edges:
            if on_side(e, 0.0):
                other = side1.get(radii(e))
                if other is None:
                    raise ValueError(f"No periodic partner for the sector edge at r = {radii(e)} mm.")
                e.Identify(other, "periodic", occ.IdentificationType.PERIODIC, trafo)
    ngm = occ.OCCGeometry(glued, dim=2).GenerateMesh(maxh=h_glob * mesh_scale)
    nodes = np.array([[p[0], p[1]] for p in ngm.Points()], dtype=float)
    tri, reg = [], []
    for el in ngm.Elements2D():
        tri.append([v.nr - 1 for v in el.vertices])
        reg.append(int(ngm.GetMaterial(el.index)[1:]))
    tri = np.array(tri, dtype=np.int64)
    outer = set()
    for seg in ngm.Elements1D():
        if ngm.GetBCName(seg.index - 1) == "outer":
            outer.update(v.nr - 1 for v in seg.vertices)
    pairs = []
    if periodic:
        for a, b, _nr in ngm.GetIdentifications():
            a, b = int(a.nr if hasattr(a, "nr") else a) - 1, int(b.nr if hasattr(b, "nr") else b) - 1
            if a == b:
                continue
            pa = nodes[a]
            on0_a = bool(_on_ray(pa[:1], pa[1:], 0.0, 1e-6)[0])
            pairs.append((b, a) if on0_a else (a, b))  # (node on the θ edge, node on the 0 edge)
    return nodes, tri, np.array(reg), np.array(sorted(outer), dtype=np.int64), pairs


def _zipper(lower: list, upper: list, xy: np.ndarray) -> list:
    """Triangles of the strip between two node chains, each ``[(node, angle), …]`` ascending in angle and spanning
    one sector (the last node of each chain is the image of its first one turned by the sector angle)."""
    out = []
    i = j = 0
    while i < len(lower) - 1 or j < len(upper) - 1:
        if j == len(upper) - 1 or (i < len(lower) - 1 and lower[i + 1][1] <= upper[j + 1][1]):
            t = [lower[i][0], lower[i + 1][0], upper[j][0]]
            i += 1
        else:
            t = [lower[i][0], upper[j + 1][0], upper[j][0]]
            j += 1
        p = xy[t]
        det = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        out.append(t if det > 0 else [t[0], t[2], t[1]])
    return out


def _rot(xy: np.ndarray, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)


def _arc_spacing_deg(nodes: np.ndarray, ids: np.ndarray) -> float:
    ang = np.sort(np.degrees(np.arctan2(nodes[ids, 1], nodes[ids, 0])))
    d = np.diff(ang)
    d = d[d > 1e-9]
    return float(np.median(d)) if len(d) else 1.0


# ---------------------------------------------------------------------------------------------- build
def build_machine(model: FemmModel, step_deg: float, *, mesh_scale: float = 1.0, band_refine: float = 1.0,
                  winding=None, f1_hz: float = 0.0) -> Machine:
    """Mesh and data of ``model`` for a time step of ``step_deg`` mechanical degrees (the sliding grid divides it).
    ``winding``: a :class:`~torqueforge_transient.ac_winding.WindingDetail` – the slots are split into their
    conductors (``f1_hz``, the electrical frequency of the run, sets the mesh in the conductors)."""
    from torqueforge3d.fem.materials import material
    from torqueforge3d.layout import regions_2d

    regs = regions_2d(model)
    layout = None
    if winding is not None:
        from .ac_winding import resolve_slots

        regs, layout = resolve_slots(model, regs, winding, f1_hz)
    sym = model.symmetry
    theta = sym.angle_deg
    full = sym.kind == "full"
    wrap = -1.0 if sym.kind == "antiperiodic" else 1.0
    for attempt in range(4):  # Netgen may leave a face out (rarely, with many small faces): mesh again, finer
        nodes, tri, reg, outer, pairs = _netgen_mesh(model, regs, mesh_scale * 0.93**attempt,
                                                     layout.corners if layout else None)
        try:
            _check_areas(nodes, tri, reg, regs)
            break
        except ValueError:
            if attempt == 3:
                raise
    by_index = {r.index: r for r in regs}
    groups = np.array([by_index[k].group for k in reg], dtype=np.int64)
    rotor_el = np.isin(groups, ROTOR_GROUPS)
    r_node = np.hypot(nodes[:, 0], nodes[:, 1])
    xy = [nodes]
    n_total = len(nodes)
    images: list[tuple[int, int, float]] = []  # (image node, original node, sign): A_image = sign·A_original

    def new_nodes(pts: np.ndarray) -> np.ndarray:
        nonlocal n_total
        ids = np.arange(n_total, n_total + len(pts))
        xy.append(pts)
        n_total += len(pts)
        return ids

    strips_tri, strips_reg, strips_group = [], [], []
    bands = []
    rotor_nodes_set = set(np.unique(tri[rotor_el]).tolist())
    for ai, age in enumerate(model.ages):
        r_in, r_out = float(age["r_in"]), float(age["r_out"])
        r_s = 0.5 * (r_in + r_out)
        inside = bool(age["rotor_inside"])
        r_rot, r_sta = (r_in, r_out) if inside else (r_out, r_in)
        tol = 1e-6 * max(r_out, 1.0)
        arc_r = np.flatnonzero(np.abs(r_node - r_rot) < tol)
        arc_r = np.array([k for k in arc_r if k in rotor_nodes_set])
        arc_s = np.flatnonzero(np.abs(r_node - r_sta) < tol)
        arc_s = np.array([k for k in arc_s if k not in rotor_nodes_set])
        if len(arc_r) < 2 or len(arc_s) < 2:
            raise ValueError(f"Air-gap element {age.get('name', ai)}: the mesh has no nodes on its arcs.")
        target = min(_arc_spacing_deg(nodes, arc_r), _arc_spacing_deg(nodes, arc_s)) / band_refine
        k_sub = max(1, math.ceil(step_deg / target - 1e-9))
        dth = step_deg / k_sub
        n = round(theta / dth)
        if abs(n * dth - theta) > 1e-7 * theta:
            raise ValueError(f"The sector ({theta:g}°) is not a whole number of time steps ({step_deg:.6g}°).")
        offset = (-model.rotor_angle_deg) % dth
        if offset > dth - 1e-9:
            offset = 0.0
        grid_r = offset + dth * np.arange(n)
        grid_s = dth * np.arange(n)
        rot_ids = new_nodes(np.stack([r_s * np.cos(np.radians(grid_r)), r_s * np.sin(np.radians(grid_r))], axis=1))
        sta_ids = new_nodes(np.stack([r_s * np.cos(np.radians(grid_s)), r_s * np.sin(np.radians(grid_s))], axis=1))
        first_r = np.array([[r_s * math.cos(math.radians(offset)), r_s * math.sin(math.radians(offset))]])
        rot_img = int(new_nodes(_rot(first_r, theta))[0])  # first rotor grid node turned by the sector angle
        sta_img = int(new_nodes(_rot(np.array([[r_s, 0.0]]), theta))[0])
        images.extend([(rot_img, int(rot_ids[0]), wrap), (sta_img, int(sta_ids[0]), wrap)])
        chain_rg = [(int(k), float(a)) for k, a in zip(rot_ids, grid_r, strict=True)] + [(rot_img, offset + theta)]
        chain_sg = [(int(k), float(a)) for k, a in zip(sta_ids, grid_s, strict=True)] + [(sta_img, theta)]

        def arc_chain(ids):
            ang = np.degrees(np.arctan2(nodes[ids, 1], nodes[ids, 0]))
            ang = np.where(ang < -1e-9, ang + 360.0, ang)
            order = np.argsort(ang)
            ch = [(int(ids[k]), float(ang[k])) for k in order]
            if full:  # closed circle: image of the first node at +360°
                img = int(new_nodes(nodes[[ch[0][0]]])[0])
                images.append((img, ch[0][0], 1.0))
                ch.append((img, ch[0][1] + 360.0))
            else:
                ch[0] = (ch[0][0], 0.0)
                ch[-1] = (ch[-1][0], theta)
            return ch

        chain_ra, chain_sa = arc_chain(arc_r), arc_chain(arc_s)
        allxy = np.vstack(xy)
        t_rot = _zipper(chain_ra, chain_rg, allxy)
        t_sta = _zipper(chain_sg, chain_sa, allxy)
        m0 = len(tri) + sum(len(t) for t in strips_tri)
        strips_tri += [t_rot, t_sta]
        strips_reg += [[GAP_ROTOR] * len(t_rot), [GAP_STATOR] * len(t_sta)]
        strips_group += [[ROTOR_GROUP] * len(t_rot), [STATOR_GROUP] * len(t_sta)]
        bands.append(Band(ai, inside, r_in, r_out, r_s, n, dth, offset, rot_ids, sta_ids,
                          np.arange(m0, m0 + len(t_rot)), np.arange(m0 + len(t_rot), m0 + len(t_rot) + len(t_sta))))

    nodes_all = np.vstack(xy)
    tri_all = np.vstack([tri] + [np.array(t, dtype=np.int64) for t in strips_tri])
    reg_all = np.concatenate([reg] + [np.array(r) for r in strips_reg])
    grp_all = np.concatenate([groups] + [np.array(g) for g in strips_group])
    rotor_all = np.isin(grp_all, ROTOR_GROUPS)
    geo = Geometry(nodes_all * MM, tri_all)

    # fixed identifications: sector edges, images of the strips
    ident = Identifier(len(nodes_all))
    dirichlet = np.zeros(len(nodes_all), bool)
    dirichlet[outer] = True
    if wrap < 0:  # a node on the axis lies on both edges of an antiperiodic sector: A = −A = 0 there
        dirichlet[np.hypot(nodes_all[:, 0], nodes_all[:, 1]) < 1e-9] = True
    for a, b in pairs:
        try:
            ident.union(a, b, wrap)
        except ValueError:
            dirichlet[a] = dirichlet[b] = True
    for img, orig, s in images:
        ident.union(img, orig, s)
    root0, sign0 = ident.resolve()
    strip_nodes = np.unique(np.vstack([np.array(t, dtype=np.int64) for t in strips_tri]))
    if dirichlet[strip_nodes].any():
        raise ValueError("Mesh: nodes of the air-gap band lie on the outer boundary (A = 0) – the model outline "
                         "was not recognised.")

    # materials
    mat_names = np.array([by_index[k].material if k >= 0 else "Air" for k in reg_all], dtype=object)
    cache: dict[str, object] = {}
    nu = np.full(len(tri_all), NU0)
    curve_idx = np.full(len(tri_all), -1, dtype=np.int64)
    curves: list[Curve] = []
    curve_of: dict[int, int] = {}
    hc = np.zeros((len(tri_all), 2))
    cen_mm = geo.centroid / MM
    for name in np.unique(mat_names):
        spec = model.materials.get(name, {"library": "Air"}) if name != "Air" else {"library": "Air"}
        if name not in cache:
            cache[name] = material(spec)
        m = cache[name]
        sel = mat_names == name
        nu[sel] = m.nu
        if m.nonlinear:
            key = id(m.b)
            if key not in curve_of:
                curve_of[key] = len(curves)
                curves.append(Curve(m.b, m.h))
            curve_idx[sel] = curve_of[key]
    for k in np.unique(reg_all[reg_all >= 0]):
        r = by_index[int(k)]
        m = cache[r.material]
        if not m.hc:
            continue
        sel = reg_all == k
        d = np.radians(_magdir(r.magdir, cen_mm[sel]))
        hc[sel, 0] = m.hc * np.cos(d)
        hc[sel, 1] = m.hc * np.sin(d)
    mats = ElementMaterials(nu, curve_idx, curves, hc)

    resolved = None
    if layout is not None:
        from .ac_winding import build_resolved

        resolved = build_resolved(layout, winding, reg_all, geo.area)
        on_edge = dirichlet.copy()
        for a, b in pairs:
            on_edge[a] = on_edge[b] = True
        for el in resolved.slot_elements:
            if on_edge[tri_all[el]].any():
                raise ValueError("Resolved conductors: a slot touches a sector edge or the outer boundary.")
    coils = _coils(model, tri_all, grp_all, mat_names, geo, len(nodes_all), resolved)
    mach = Machine(model=model, nodes_mm=nodes_all, tri=tri_all, groups=grp_all, region=reg_all, material=mat_names,
                   geo=geo, mats=mats, dirichlet=dirichlet, root0=root0, sign0=sign0, side_pairs=pairs, bands=bands,
                   coils=coils, rotor_element=rotor_all, sector_deg=theta, wrap_sign=wrap, repeats=int(sym.repeats),
                   depth_m=model.depth_mm * MM,
                   info={"nodes": len(nodes_all), "elements": len(tri_all), "step_deg": step_deg,
                         "band_steps": [b.n for b in bands], "band_dtheta_deg": [b.dtheta for b in bands]},
                   winding=resolved)
    if resolved is not None:
        mach.info |= {"conductors": resolved.n, "conductor_elements": int((resolved.cond_of_element >= 0).sum()),
                      "conductor_mesh_mm": resolved.mesh_size_mm, "conductor_size_mm": resolved.conductor_size_mm}
    return mach


def _check_areas(nodes: np.ndarray, tri: np.ndarray, reg: np.ndarray, regs) -> None:
    """Every region is meshed completely (Netgen may leave a face out with a warning only)."""
    p = nodes[tri]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    per = np.bincount(reg, weights=area, minlength=max(r.index for r in regs) + 1)
    for r in regs:
        if r.part != "gap" and abs(per[r.index] - r.polygon.area) > 2e-2 * r.polygon.area + 1e-6:
            raise ValueError(f"Mesh: region {r.index} ({r.material}) has {per[r.index]:.4g} mm² of elements for "
                             f"{r.polygon.area:.4g} mm² – not meshed completely.")


def _magdir(magdir, cen_mm: np.ndarray) -> np.ndarray:
    """Magnetisation direction [deg] per element centroid (FEMM formulas in theta [deg], x, y, r [mm])."""
    if isinstance(magdir, int | float):
        return np.full(len(cen_mm), float(magdir))
    from torqueforge.femm.formula import evaluate

    x, y = cen_mm[:, 0], cen_mm[:, 1]
    names = {"theta": np.degrees(np.arctan2(y, x)), "x": x, "y": y, "r": np.hypot(x, y), "pi": math.pi}
    return np.broadcast_to(np.asarray(evaluate(magdir, names), dtype=float), (len(cen_mm),)).copy()


def _coils(model: FemmModel, tri, groups, mat_names, geo: Geometry, n_nodes: int, resolved=None) -> Coils:
    """Coil data per element. ``resolved``: the conductors of a resolved winding (each one turn ÷ strands, its own
    area) instead of the homogenised coil sides."""
    m = len(tri)
    phase = np.full(m, -1, dtype=np.int64)
    sign = np.zeros(m)
    area = np.ones(m)
    outer = np.zeros(m, bool)
    turns_el = np.full(m, float(model.turns_per_side))
    if resolved is None:
        areas = {cs.group: cs.area_mm2 * MM**2 for cs in model.coil_sides}
        for g, a in areas.items():
            sel = groups == g
            phase[sel] = (g % 10) // 2
            sign[sel] = 1.0 if g % 2 == 0 else -1.0
            area[sel] = a
            outer[sel] = g >= 20
    else:
        for j, el in enumerate(resolved.elements):
            phase[el] = resolved.phase[j]
            sign[el] = resolved.sign[j]
            area[el] = resolved.area[j]
            turns_el[el] = 1.0 / resolved.strands
            outer[el] = bool(resolved.slot[j][1])
    q = np.zeros((n_nodes, 3))
    coil = np.flatnonzero(phase >= 0)
    w = turns_el[coil] / model.parallel_paths * sign[coil] / area[coil] * geo.area[coil] / 3.0
    for k in range(3):
        sel = phase[coil] == k
        q[:, k] = np.bincount(tri[coil[sel]].ravel(), weights=np.repeat(w[sel], 3), minlength=n_nodes)
    field_j = np.zeros(m)
    for name, spec in model.materials.items():
        if name.startswith("Field "):
            field_j[mat_names == name] = float(spec.get("J", 0.0)) * 1e6
    fe = model.field_excitation
    field_psi = None
    if fe:
        turns_f = float(fe.get("turns_per_pole", 1) or 1)
        fp = np.zeros(n_nodes)
        for suffix, (g_pos, g_neg) in FIELD_GROUPS.items():
            if f"Field {suffix}+" not in model.materials:
                continue
            a_side = fe.get("side_area_outer_mm2" if suffix else "side_area_mm2", 0.0) * MM**2
            if a_side <= 0:
                continue
            for g, s in ((g_pos, 1.0), (g_neg, -1.0)):
                sel = np.flatnonzero(groups == g)
                wf = s * turns_f / a_side * geo.area[sel] / 3.0
                fp += np.bincount(tri[sel].ravel(), weights=np.repeat(wf, 3), minlength=n_nodes)
        field_psi = fp
    return Coils(phase, sign, area, outer, field_j, q, field_psi, turns_el)


# ---------------------------------------------------------------------------------------------- conductors
@dataclass(frozen=True)
class ConductorData:
    """Electrical conductivities of the eddy-current regions [S/m] (0: no eddy currents there)."""

    magnet: float = 0.0
    magnet_segments: int = 1  # equal segments across the width of every magnet piece (insulated)
    sleeve: float = 0.0
    wedge: float = 0.0
    shaft: float = 0.0
    solid_iron: bool = True  # stator / rotor iron of a solid material (database category "solid"): its σ
    copper: float = 0.0  # resolved stator conductors (needs a machine with ``winding``): eddy currents with σ

    @property
    def any(self) -> bool:
        return (self.magnet > 0 or self.sleeve > 0 or self.wedge > 0 or self.shaft > 0 or self.solid_iron
                or self.copper > 0)


KINDS = ("magnets", "sleeve", "wedges", "shaft", "rotor iron", "stator iron", "copper")


def solid_conductivity(spec: dict) -> float:
    """σ [S/m] of a steel spec of the database with category "solid" (else 0: laminated, no eddy currents)."""
    if "curve" not in spec:
        return 0.0
    from torqueforge import materials as matdb

    m = matdb.soft_materials().get(spec["curve"])
    if m is None or m.category != "solid":
        return 0.0
    return float(m.raw.get("conductivity_ms_m", 0.0) or 0.0) * 1e6


def build_conductors(mach: Machine, data: ConductorData) -> tuple[Conductors, dict]:
    """The insulated conductors of the machine: magnets (one per segment of every piece), wedges (one per piece),
    sleeve, shaft and solid iron (one per connected body; a ring of an antiperiodic sector has no constraint)."""
    from torqueforge.femm.magnet_losses import magnet_layout
    from torqueforge.femm.wedge import wedge_layout

    model = mach.model
    cen = mach.geo.centroid / MM
    el_l, sig_l, unk_l, sgn_l, kind_l = [], [], [], [], []
    n_unk = 0
    info: dict = {"pieces": {}}

    def add(elements, sigma, unknown, sign, kind):
        el_l.append(np.asarray(elements, dtype=np.int64))
        sig_l.append(np.full(len(elements), float(sigma)))
        unk_l.append(np.asarray(unknown, dtype=np.int64))
        sgn_l.append(np.asarray(sign, dtype=float))
        kind_l.append(np.full(len(elements), KINDS.index(kind), dtype=np.int64))

    groups = mach.groups.copy()
    groups[mach.region < 0] = -99  # strips are no part of any conductor
    if data.magnet > 0:
        lay = magnet_layout(model, groups, cen, mach.tri, mach.nodes_mm)
        if lay is not None:
            nc = max(1, int(data.magnet_segments))
            seg = lay.segments(nc)
            add(lay.elements, data.magnet, n_unk + seg, lay.sign, "magnets")
            info["magnet_layout"] = lay
            info["magnet_segments"] = nc
            info["pieces"]["magnets"] = lay.n_pieces * nc
            n_unk += lay.n_pieces * nc
    if data.wedge > 0:
        lay = wedge_layout(model, groups, cen, mach.tri, mach.nodes_mm)
        if lay is not None:
            add(lay.elements, data.wedge, n_unk + lay.piece, lay.sign, "wedges")
            info["wedge_layout"] = lay
            info["pieces"]["wedges"] = lay.n_pieces
            n_unk += lay.n_pieces
    bodies = []
    if data.sleeve > 0:
        bodies.append(("sleeve", np.flatnonzero(groups == SLEEVE_GROUP), data.sleeve))
    if data.shaft > 0:
        spec = model.materials.get("Shaft", {})
        if spec.get("library", "") != "Air":
            bodies.append(("shaft", np.flatnonzero(mach.material == "Shaft"), data.shaft))
    if data.solid_iron:
        for name, kind in (("Rotor iron", "rotor iron"), ("Stator iron", "stator iron")):
            s = solid_conductivity(model.materials.get(name, {}))
            if s > 0:
                bodies.append((kind, np.flatnonzero(mach.material == name), s))
    if data.copper > 0 and mach.winding is not None:
        wnd = mach.winding
        bundle = getattr(wnd, "bundle", None)  # bundled strands in parallel: one unknown per bundle
        key = np.arange(wnd.n) if bundle is None else np.where(bundle >= 0, bundle, -1 - np.arange(wnd.n))
        _u, own = np.unique(key, return_inverse=True)
        unknowns = n_unk + own
        for j, el in enumerate(wnd.elements):
            add(el, data.copper, np.full(len(el), unknowns[j]), np.ones(len(el)), "copper")
        info["copper_unknowns"] = unknowns
        info["pieces"]["copper"] = int(own.max()) + 1
        n_unk += int(own.max()) + 1
    for kind, elements, sigma in bodies:
        if not len(elements):
            continue
        for part, sign, ring in _bodies(mach, elements):
            constrained = not (ring and mach.wrap_sign < 0)
            unknown = np.full(len(part), n_unk if constrained else -1)
            add(part, sigma, unknown, sign, kind)
            info["pieces"][kind] = info["pieces"].get(kind, 0) + 1
            if constrained:
                n_unk += 1
    if not el_l:
        return Conductors.empty(), info
    cond = Conductors(np.concatenate(el_l), np.concatenate(sig_l), np.concatenate(unk_l), np.concatenate(sgn_l), n_unk,
                      np.concatenate(kind_l), KINDS)
    return cond, info


def _bodies(mach: Machine, elements: np.ndarray):
    """Connected bodies of an element set, joined across the sector edges: ``[(elements, sign, ring)]`` – ``sign``
    ±1 per element (the continuation over an antiperiodic edge enters with −1), ``ring``: the body closes around
    the axis."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    tri = mach.tri[elements]
    k = len(elements)
    rows = np.repeat(np.arange(k), 3)
    inc = coo_matrix((np.ones(3 * k), (rows, tri.ravel())), shape=(k, mach.n_nodes)).tocsr()
    adj = inc @ inc.T
    n_comp, comp = connected_components(adj, directed=False)
    node_comp = np.full(mach.n_nodes, -1)
    node_comp[tri.ravel()] = np.repeat(comp, 3)
    parent = list(range(n_comp))
    rel = [1.0] * n_comp  # sign of a component relative to its parent
    ring = [False] * n_comp

    def find(c):
        s = 1.0
        while parent[c] != c:
            s *= rel[c]
            c = parent[c]
        return c, s

    joined = set()
    for a, b in mach.side_pairs:  # node a on the θ edge continues as node b on the 0 edge
        ca, cb = int(node_comp[a]), int(node_comp[b])
        if ca < 0 or cb < 0 or (ca, cb) in joined:
            continue
        joined.add((ca, cb))
        ra, sa = find(ca)
        rb, sb = find(cb)
        if ra == rb:  # the body continues into itself across the edges: it closes around the axis
            ring[ra] = True
            continue
        parent[rb] = ra  # body b continues body a beyond the edge: its field enters with the wrap sign
        rel[rb] = sa * sb * mach.wrap_sign
    out = {}
    for c in range(n_comp):
        r, s = find(c)
        out.setdefault(r, []).append((c, s))
    result = []
    for r, members in out.items():
        idx = np.concatenate([np.flatnonzero(comp == c) for c, _ in members])
        sg = np.concatenate([np.full(np.sum(comp == c), s) for c, s in members])
        is_ring = ring[r] or mach.sector_deg >= 360.0 - 1e-9 and _encircles(mach, elements[idx])
        result.append((elements[idx], sg, is_ring))
    return result


def _encircles(mach: Machine, elements: np.ndarray) -> bool:
    ang = np.degrees(np.arctan2(mach.geo.centroid[elements, 1], mach.geo.centroid[elements, 0]))
    hist, _ = np.histogram(ang, bins=36, range=(-180, 180))
    return bool(np.all(hist > 0))
