"""Prism mesh of a 3D model: the cross-section meshed in 2D, extruded in z.

The machines are extrusions, so a prism mesh is much smaller than a tetrahedral one (the thin air gap needs small
elements only in the cross-section, not along the stack) and it is exactly z-invariant where the model is.

* 2D: the faces of the 2D regions (``Layout3D.regions2d``, incl. the AGE bands) built with the shared-edge CAD
  outlines (:class:`torqueforge3d.occ.EdgeCache`), glued, meshed by Netgen with the FEMM mesh sizes of the block
  labels. The two sector edges are identified periodically, so both carry the same nodes.
* z: levels at every end face of the axial layout; inside each slice graded layers (``dz_end`` at the stack ends,
  growing by ``growth`` up to ``dz_max``).
* Every prism gets the domain of the 3D region that contains its 2D region in that slice; domain names are the
  region names (``part/material/index/slice``). Boundaries: ``outer`` (outer surface of the model, A = 0 in 2D),
  ``ends`` (lowest and highest z; ``sym`` instead of the lowest one for an axially half model) and the sector sides
  ``side0`` / ``side1`` with periodic point identification.
* Units: metres (the model is in mm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from netgen import meshing, occ
from shapely.geometry import Point
from shapely.ops import unary_union

from torqueforge3d.layout import Layout3D
from torqueforge3d.occ import EdgeCache

MM = 1e-3


@dataclass
class PrismMesh:
    ngmesh: object  # netgen.meshing.Mesh (3D, metres)
    layout: Layout3D
    domains: list[str]  # domain names, index = netgen domain number - 1
    levels_mm: np.ndarray  # z of the layer interfaces [mm]
    n_points_2d: int
    n_triangles_2d: int
    sector_deg: float
    periodic: bool  # sector model (identified sides)
    info: dict = field(default_factory=dict)

    @property
    def n_prisms(self) -> int:
        return self.n_triangles_2d * (len(self.levels_mm) - 1)


def axial_levels(layout: Layout3D, dz_max: float, dz_end: float, growth: float = 1.3) -> np.ndarray:
    """z of the layer interfaces [mm]: every slice of the axial layout divided into graded layers, fine
    (``dz_end``) at interfaces where the model changes (stack ends) and at most ``dz_max`` inside."""
    ax = layout.axial
    z_lo, z_hi = ax.domain
    out = [z_lo]
    for z0, z1 in ax.slices():
        length = z1 - z0
        fine_lo = z0 > z_lo + 1e-9  # an interface inside the domain: fine layers there
        fine_hi = z1 < z_hi - 1e-9
        if not (fine_lo or fine_hi) or dz_end >= dz_max:
            n = max(1, math.ceil(length / dz_max - 1e-9))
            out += list(np.linspace(z0, z1, n + 1)[1:])
            continue
        # graded steps from the fine side(s): dz_end, dz_end*g, … capped at dz_max
        steps = []
        d = dz_end
        while d < dz_max and sum(steps) + d < (length / 2 if fine_lo and fine_hi else length):
            steps.append(d)
            d *= growth
        if fine_lo and fine_hi:
            middle = length - 2 * sum(steps)
            n_mid = max(1, math.ceil(middle / dz_max - 1e-9))
            seq = steps + [middle / n_mid] * n_mid + steps[::-1]
        elif fine_lo:
            rest = length - sum(steps)
            n_rest = max(1, math.ceil(rest / dz_max - 1e-9))
            seq = steps + [rest / n_rest] * n_rest
        else:
            rest = length - sum(steps)
            n_rest = max(1, math.ceil(rest / dz_max - 1e-9))
            seq = [rest / n_rest] * n_rest + steps[::-1]
        zs = z0 + np.cumsum(seq)
        zs[-1] = z1
        out += list(zs)
    return np.array(out)


def _on_ray(p, ang_deg: float, tol: float = 1e-6) -> bool:
    a = math.radians(ang_deg)
    return abs(-math.sin(a) * p[0] + math.cos(a) * p[1]) < tol and math.cos(a) * p[0] + math.sin(a) * p[1] > -tol


def cross_section_mesh(layout: Layout3D, *, mesh_scale: float = 1.0, maxh: float | None = None,
                       band_layers: float = 2.0):
    """2D Netgen mesh of the cross-section [mm]; material of every triangle ``r<index of Region2D>``. Raises
    :class:`MeshError` if Netgen fails or leaves a region unmeshed or overlapping (:func:`check_cross_section`)."""
    check_mesh_args(mesh_scale=mesh_scale, maxh=maxh, band_layers=band_layers)
    cache = EdgeCache(layout.corners)
    r_max = max(math.hypot(*p) for r in layout.regions2d for p in r.polygon.exterior.coords)
    h_glob = maxh if maxh is not None else r_max / 15
    faces = []
    for r in layout.regions2d:
        f = cache.face(r.polygon)
        f.name = f"r{r.index}"
        if r.part == "gap":  # the AGE band: band_layers elements across
            f.maxh = r.mesh_size / band_layers * mesh_scale
        elif r.mesh_size > 0:
            f.maxh = r.mesh_size * mesh_scale
        else:
            f.maxh = h_glob * mesh_scale
        faces.append(f)
    glued = occ.Glue(faces)
    theta = layout.sector_deg
    periodic = theta < 360.0 - 1e-9
    # boundary names of the 2D mesh: "outer" (outer surface), "side" (sector sides), "interface" (inside)
    outline = unary_union([r.polygon for r in layout.regions2d]).boundary
    for e in glued.edges:
        t0, t1 = e.parameter_interval
        p = e.Value((t0 + t1) / 2)
        q = (p.x, p.y)
        if periodic and (_on_ray(q, 0.0) or _on_ray(q, theta)):
            e.name = "side"
        elif outline.distance(Point(q)) < 5e-3:
            e.name = "outer"
        else:
            e.name = "interface"
    if periodic:
        def on_side(e, ang):
            return _on_ray((e.start.x, e.start.y), ang) and _on_ray((e.end.x, e.end.y), ang)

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
    geo = occ.OCCGeometry(glued, dim=2)
    try:
        mesh = geo.GenerateMesh(maxh=h_glob * mesh_scale)
    except Exception as e:  # netgen.libngpy NgException
        raise MeshError(f"Netgen could not mesh the cross-section: {e}") from e
    check_cross_section(layout, mesh)
    return mesh, periodic


class MeshError(RuntimeError):
    """The cross-section mesh is missing or incomplete (no result is computed on it)."""


def meshed_areas(mesh2d, n_regions: int) -> np.ndarray:
    """Area of the triangles of every 2D region [mm²] (index = ``Region2D.index``)."""
    pts = np.array([[p[0], p[1]] for p in mesh2d.Points()])
    tri, reg = [], []
    for el in mesh2d.Elements2D():
        tri.append([v.nr - 1 for v in el.vertices])
        reg.append(int(mesh2d.GetMaterial(el.index)[1:]))
    if not tri:
        return np.zeros(n_regions)
    tri = np.array(tri)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    return np.bincount(np.array(reg), weights=area, minlength=n_regions)


# meshed area of a region vs its outline: straight element edges on arcs differ by far less (≤ 1 % in all machine
# types; slivers of a few 0.01 mm² at a sector side a little more, hence the absolute part: 1e-5 of the
# cross-section); a face Netgen gave up on is empty, an overlapping one about twice its area
AREA_TOL = 0.03
AREA_TOL_ABS = 1e-5


def check_cross_section(layout: Layout3D, mesh2d) -> None:
    """Raise :class:`MeshError` if a region of the cross-section is not meshed or its triangles do not cover exactly
    its own area (Netgen reports a failed surface mesh only on the console and returns what it has)."""
    meshed = meshed_areas(mesh2d, max(r.index for r in layout.regions2d) + 1)
    tol_abs = AREA_TOL_ABS * sum(r.polygon.area for r in layout.regions2d) + 1e-9
    bad = []
    for r in layout.regions2d:
        area = r.polygon.area
        if abs(meshed[r.index] - area) > AREA_TOL * area + tol_abs:
            bad.append(f"{r.part} {r.material.lower()} near ({r.polygon.representative_point().x:.2f}, "
                       f"{r.polygon.representative_point().y:.2f}) mm: {meshed[r.index]:.4g} of {area:.4g} mm² meshed")
    if bad:
        more = f" and {len(bad) - 3} more" if len(bad) > 3 else ""
        raise MeshError("The cross-section mesh is incomplete: " + "; ".join(bad[:3]) + more
                        + ". No result is computed on it; a slightly different rotor angle or mesh_scale may mesh.")


def check_mesh_args(**kw) -> None:
    """ValueError for a mesh setting that is not a positive number (``growth``: ≥ 1; None = automatic)."""
    for key, v in kw.items():
        if v is None:
            continue
        try:
            ok = math.isfinite(float(v)) and (float(v) >= 1.0 if key == "growth" else float(v) > 0.0)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            need = "a number ≥ 1" if key == "growth" else "a positive number"
            raise ValueError(f"{key} must be {need} (got {v!r}).")


def build_prism_mesh(model3d, *, mesh_scale: float = 1.0, maxh: float | None = None, band_layers: float = 2.0,
                     dz_max: float | None = None, dz_end: float | None = None, growth: float = 1.3) -> PrismMesh:
    """Prism mesh of a :class:`torqueforge3d.Model3D` (see the module docstring)."""
    check_mesh_args(mesh_scale=mesh_scale, maxh=maxh, band_layers=band_layers, dz_max=dz_max, dz_end=dz_end,
                    growth=growth)
    layout = model3d.layout
    ax = layout.axial
    try:
        mesh2d, periodic = cross_section_mesh(layout, mesh_scale=mesh_scale, maxh=maxh, band_layers=band_layers)
    except MeshError as e:
        angle = getattr(getattr(model3d, "model2d", None), "rotor_angle_deg", 0.0)
        raise MeshError(f"Rotor at {angle:g}°: {e}" if angle else str(e)) from e

    # --- 2D data
    pts2 = np.array([[p[0], p[1]] for p in mesh2d.Points()])
    tris, tri_region = [], []
    for el in mesh2d.Elements2D():
        name = mesh2d.GetMaterial(el.index)
        tris.append([v.nr - 1 for v in el.vertices])
        tri_region.append(int(name[1:]))
    tris = np.array(tris, dtype=np.int64)
    tri_region = np.array(tri_region)
    # orientation: counter-clockwise triangles (positive prisms)
    a, b, c = pts2[tris[:, 0]], pts2[tris[:, 1]], pts2[tris[:, 2]]
    cw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    tris[cw] = tris[cw][:, [0, 2, 1]]
    # boundary edges of the 2D mesh: edges of exactly one triangle
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = uniq[counts == 1]
    theta = layout.sector_deg
    kind = []
    for i, j in bnd:
        if periodic and _on_ray(pts2[i], 0.0) and _on_ray(pts2[j], 0.0):
            kind.append("side0")
        elif periodic and _on_ray(pts2[i], theta) and _on_ray(pts2[j], theta):
            kind.append("side1")
        else:
            kind.append("outer")
    kind = np.array(kind)
    idents = [(int(p.nr) - 1, int(q.nr) - 1) for p, q, *_ in mesh2d.GetIdentifications()] if periodic else []

    # --- z levels
    r_max = float(np.max(np.hypot(pts2[:, 0], pts2[:, 1])))
    if dz_max is None:
        dz_max = r_max / 4
    if dz_end is None:
        dz_end = dz_max
    levels = axial_levels(layout, dz_max, dz_end, growth)
    nl = len(levels)
    n2 = len(pts2)

    # --- domains: (2D region, slice) -> 3D region
    domains = [r.name for r in layout.regions]
    dom_of: dict[tuple[int, int], int] = {}
    slices = ax.slices()
    for d, r in enumerate(layout.regions, start=1):
        s = slices.index((r.z0, r.z1))
        for src in r.source:
            dom_of[(src, s)] = d
    layer_slice = np.searchsorted(np.array([z1 for _, z1 in slices]), (levels[:-1] + levels[1:]) / 2)

    ng = meshing.Mesh(dim=3)
    xyz = np.column_stack([np.tile(pts2, (nl, 1)), np.repeat(levels, n2)]) * MM
    ng.AddPoints(np.ascontiguousarray(xyz))
    for d, name in enumerate(domains, start=1):
        ng.SetMaterial(d, name)
    prisms_by_dom: dict[int, list] = {}
    for k in range(nl - 1):
        s = int(layer_slice[k])
        bottom, top = tris + k * n2, tris + (k + 1) * n2
        doms = np.array([dom_of[(int(r), s)] for r in tri_region])
        for d in np.unique(doms):
            sel = doms == d
            prisms_by_dom.setdefault(int(d), []).append(np.hstack([bottom[sel], top[sel]]))
    for d, blocks in prisms_by_dom.items():
        ng.AddElements(dim=3, index=d, data=np.ascontiguousarray(np.vstack(blocks), dtype=np.int32), base=0)

    # --- boundaries
    bc_names = ["outer", "ends"] + (["side0", "side1"] if periodic else []) + (["sym"] if ax.half else [])
    for i, name in enumerate(bc_names, start=1):
        ng.Add(meshing.FaceDescriptor(bc=i, domin=1, domout=0, surfnr=i))
        ng.SetBCName(i - 1, name)
    fd = {name: i for i, name in enumerate(bc_names, start=1)}
    for name in ("outer", "side0", "side1"):
        segs = bnd[kind == name]
        if not len(segs):
            continue
        quads = [np.column_stack([segs[:, 0] + k * n2, segs[:, 1] + k * n2, segs[:, 1] + (k + 1) * n2,
                                  segs[:, 0] + (k + 1) * n2]) for k in range(nl - 1)]
        ng.AddElements(dim=2, index=fd[name], data=np.ascontiguousarray(np.vstack(quads), dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["sym" if ax.half else "ends"], data=np.ascontiguousarray(tris[:, ::-1],
                                                                                           dtype=np.int32), base=0)
    ng.AddElements(dim=2, index=fd["ends"], data=np.ascontiguousarray(tris + (nl - 1) * n2, dtype=np.int32), base=0)

    # --- periodic identification of the sector sides (every level)
    for p, q in idents:
        for k in range(nl):
            ng.AddPointIdentification(int(p + k * n2) + 1, int(q + k * n2) + 1, identnr=1,
                                      type=meshing.IdentificationType.PERIODIC)
    return PrismMesh(ng, layout, domains, levels, n2, len(tris), theta, periodic,
                     {"identified_pairs": len(idents), "dz_max": dz_max, "dz_end": dz_end})
