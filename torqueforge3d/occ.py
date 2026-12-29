"""CAD model of a :class:`~torqueforge3d.layout.Layout3D` with OpenCASCADE (``netgen.occ``, LGPL).

* The outlines come from the 2D polygons (arcs discretised). Each outline is cut at its corners
  (:func:`~torqueforge3d.layout.corner_nodes`); every piece between two corners becomes one straight edge,
  true circular arcs (centre fitted, snapped to the origin) or – for a fine polyline such as a curved flux
  barrier – one interpolating spline. A piece is built once, in a canonical direction, and shared by both
  regions it separates, so neighbouring solids meet on identical edges.
* Every region becomes one prism (solid) named after the region (``solid.name``, the domain name in the mesh);
  :func:`build_shape` glues all solids into one conformal shape (shared faces), ready for meshing with
  ``netgen.occ.OCCGeometry``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

from netgen import occ
from shapely.geometry.polygon import orient

from .layout import Layout3D, node_key

_REL_TOL = 1e-6  # deviation from a line / circle relative to the size of the piece
_MAX_ARC_STEP_DEG = 10.0  # points further apart on a circle are a polygon, not an arc
_SPLINE_DEVIATION = 0.05  # a spline further from its polyline (× its longest segment) is replaced by the polyline
# the plane z = 0 with normal +z: every face of the cross-section is built on it (one orientation for all)
_REF_PLANE = occ.WorkPlane(occ.Axes((0, 0, 0), n=occ.Z, h=occ.X)).Rectangle(1.0, 1.0).Face()


def _pnt(p, z: float = 0.0):
    return occ.Pnt(float(p[0]), float(p[1]), z)


def _circle(a, b, c) -> tuple[tuple[float, float], float] | None:
    """Centre and radius of the circle through three points (None if they are collinear)."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy), math.hypot(ax - ux, ay - uy)


def _straight(pts) -> bool:
    (ax, ay), (bx, by) = pts[0], pts[-1]
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-12:
        return False
    return all(abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length <= _REL_TOL * length for px, py in pts)


def _arcs(pts) -> list | None:
    """True arcs through the points if they lie on one circle with small angular steps, else None."""
    n = len(pts)
    fit = _circle(pts[0], pts[max(1, n // 3)], pts[min(max(2, 2 * n // 3), n - 1)])
    if fit is None:
        return None
    (cx, cy), r = fit
    if math.hypot(cx, cy) < _REL_TOL * r:  # nearly all arcs of a machine are concentric
        cx = cy = 0.0
        r = math.hypot(*pts[0])
    elif n <= 3:  # any three points lie on a circle: no evidence of an arc (e.g. a cut piece of a bent polyline)
        return None
    if any(abs(math.hypot(x - cx, y - cy) - r) > _REL_TOL * r for x, y in pts):
        return None
    angles = [math.atan2(y - cy, x - cx) for x, y in pts]
    steps = [(b - a + math.pi) % (2 * math.pi) - math.pi for a, b in itertools.pairwise(angles)]
    if max(abs(s) for s in steps) > math.radians(_MAX_ARC_STEP_DEG):
        return None
    sweep = sum(steps)
    m = max(1, math.ceil(abs(sweep) / math.radians(120.0)))  # three points define an arc < 360°
    edges, start = [], pts[0]
    for k in range(m):
        t_mid = angles[0] + sweep * (k + 0.5) / m
        t_end = angles[0] + sweep * (k + 1) / m
        end = pts[-1] if k == m - 1 else (cx + r * math.cos(t_end), cy + r * math.sin(t_end))
        edges.append(occ.ArcOfCircle(_pnt(start), _pnt((cx + r * math.cos(t_mid), cy + r * math.sin(t_mid))),
                                     _pnt(end)))
        start = end
    return edges


def piece_edges(pts) -> list:
    """Edges of one piece of an outline between two corners: a segment, true arcs or a smooth spline."""
    if len(pts) == 2 or _straight(pts):
        return [occ.Segment(_pnt(pts[0]), _pnt(pts[-1]))]
    if pts[0] == pts[-1]:  # closed piece without any corner: two halves
        h = len(pts) // 2
        return piece_edges(pts[:h + 1]) + piece_edges(pts[h:])
    arcs = _arcs(pts)
    if arcs is not None:
        return arcs
    if len(pts) >= 4:  # a fine polyline that bends smoothly (no corner inside): one interpolating spline
        spline = occ.SplineInterpolation([_pnt(p) for p in pts])
        if _spline_faithful(spline, pts):
            return [spline]
    return [occ.Segment(_pnt(a), _pnt(b)) for a, b in itertools.pairwise(pts)]


def _spline_faithful(spline, pts) -> bool:
    """Whether the spline stays near the polyline it interpolates. Points of very uneven spacing (imported DXF
    outlines with small radii next to long arcs) make an interpolating spline overshoot between the sparse points –
    there the polyline, which is what FEMM solves, is used instead. The spline is sampled densely; no sample may
    lie further from the polyline than a fraction of its longest segment (a smooth curve deviates by its sagitta,
    a few % of a segment)."""
    from shapely.geometry import LineString, Point

    line = LineString(pts)
    longest = max(math.dist(a, b) for a, b in itertools.pairwise(pts))
    t0, t1 = spline.parameter_interval
    n = 8 * len(pts)
    for k in range(1, n):
        v = spline.Value(t0 + (t1 - t0) * k / n)
        if line.distance(Point(v[0], v[1])) > _SPLINE_DEVIATION * longest:
            return False
    return True


class EdgeCache:
    """Edges of the outline pieces, built once per piece (both neighbours share them)."""

    def __init__(self, corners: set):
        self.corners = corners
        self._edges: dict[tuple, list] = {}
        self._nodes: dict[tuple, tuple] = {}  # node_key -> the coordinates every outline uses for that node

    def node(self, p) -> tuple[tuple[float, float], bool]:
        """One point for all outlines through a node, and whether it is a corner.

        Two regions can carry the same node with coordinates that differ below the rounding of ``node_key`` but
        above the OpenCASCADE tolerance (e.g. a rotor cut computed by two different rotations); built from either
        set, their shared edges would not meet and a wire would fall apart. The first coordinates seen are used for
        every later point of the same node (also one just across a rounding boundary, within 1e-6 mm)."""
        k = node_key(p)
        corner = k in self.corners
        q = self._nodes.get(k)
        if q is None:
            for dx in (-1e-6, 0.0, 1e-6):
                for dy in (-1e-6, 0.0, 1e-6):
                    c = self._nodes.get((round(k[0] + dx, 6), round(k[1] + dy, 6)))
                    if c is not None and math.hypot(c[0] - p[0], c[1] - p[1]) <= 1e-6:
                        q = c
            if q is None:
                q = self._nodes[k] = (float(p[0]), float(p[1]))
        return q, corner or node_key(q) in self.corners

    def piece(self, pts) -> list:
        """Edges of the piece in the order of ``pts`` (each edge itself keeps its canonical direction)."""
        keys = tuple(node_key(p) for p in pts)
        backwards = keys[::-1] < keys
        if backwards:  # canonical direction
            keys, pts = keys[::-1], pts[::-1]
        if keys not in self._edges:
            self._edges[keys] = piece_edges(pts)
        return self._edges[keys][::-1] if backwards else self._edges[keys]

    def ring(self, coords) -> list:
        """Edges of a closed polygon ring, cut at its corners."""
        raw = list(coords)
        if raw[0] == raw[-1]:
            raw = raw[:-1]
        nodes = [self.node(p) for p in raw]
        # a point repeated within the rounding of node_key (a cut of the turned rotor can do that) would give a
        # zero-length edge, which Netgen meshes as a fan over the neighbouring regions: one point per node
        pts, is_corner = [], []
        for q, c in nodes:
            if pts and q == pts[-1]:
                is_corner[-1] = is_corner[-1] or c
            else:
                pts.append(q)
                is_corner.append(c)
        while len(pts) > 1 and pts[0] == pts[-1]:
            is_corner[0] = is_corner[0] or is_corner.pop()
            pts.pop()
        cut = [i for i, c in enumerate(is_corner) if c]
        if not cut:  # smooth closed outline: start at a point that does not depend on the ring's own start
            cut = [min(range(len(pts)), key=lambda i: node_key(pts[i]))]
        edges = []
        for k, i in enumerate(cut):
            j = cut[(k + 1) % len(cut)]
            edges += self.piece(pts[i:j + 1] if j > i else pts[i:] + pts[:j + 1])
        return edges

    def face(self, poly):
        """Planar face (z = 0, normal +z) of a shapely polygon with its holes.

        Every face is built on the same reference plane (normal +z): faces of opposite orientation would not be
        merged by a glue, and the mesh would not be conformal along their common edges. On that plane the area
        is signed, which fixes the sense of each wire (a wire takes its sense from its shared, canonically
        directed edges). The holes are added as bounding wires (a boolean cut fails on some spline outlines)."""
        poly = orient(poly, 1.0)
        outer = occ.Wire(self.ring(poly.exterior.coords))
        if occ.Face(_REF_PLANE, [outer]).mass < 0:
            outer = outer.Reversed()
        wires = [outer]
        for h in poly.interiors:
            w = occ.Wire(self.ring(h.coords))
            if occ.Face(_REF_PLANE, [w]).mass > 0:  # a hole runs clockwise
                w = w.Reversed()
            wires.append(w)
        face = occ.Face(_REF_PLANE, wires)
        # true arcs/splines instead of chords change the area slightly; this only catches gross errors
        if abs(face.mass - poly.area) > 1e-2 * poly.area + 1e-3:
            raise ValueError(f"CAD face of area {face.mass:.6g} mm² for a region of {poly.area:.6g} mm² "
                             f"at {poly.representative_point().coords[0]}.")
        return face


def slice_solids(layout: Layout3D) -> list:
    """Per axial slice: the faces of its regions glued in 2D and extruded together, so neighbouring prisms of a
    slice already share their side faces (much faster than gluing separate prisms in 3D). Every solid is named
    after its region (``part/material/index/slice``, e.g. ``rotor/Magnet/21/z2``): that is its domain name in the
    mesh, and :class:`~torqueforge3d.layout.Region` holds its material, magnetisation and group."""
    cache = EdgeCache(layout.corners)
    faces: dict[int, object] = {}
    by_name = {r.name: r for r in layout.regions}
    slabs = []
    for z0, z1 in layout.axial.slices():
        regs = [r for r in layout.regions if r.z0 == z0 and r.z1 == z1]
        if not regs:  # (only in a reduced layout, e.g. the machine parts without the end region)
            continue
        for r in regs:
            if id(r.polygon) not in faces:
                faces[id(r.polygon)] = cache.face(r.polygon)
            faces[id(r.polygon)].name = r.name  # read back right after the glue of this slice
        glued = occ.Glue([faces[id(r.polygon)] for r in regs])
        h = z1 - z0
        slab = occ.Prism(glued.Move((0.0, 0.0, z0)), occ.Vec(0.0, 0.0, h))
        # the prism keeps the order of the faces (its solids carry no names of their own)
        for f, s in zip(glued.faces, slab.solids, strict=True):
            r = by_name[f.name]
            size = math.sqrt(f.mass)
            if (math.hypot(f.center.x - s.center.x, f.center.y - s.center.y) > 0.05 * size
                    or abs(f.mass * h - s.mass) > 0.05 * s.mass):
                raise RuntimeError(f"Prism of region {r.name} does not match its face.")
            s.name = r.name  # = the domain name in the mesh (``mat`` is the same property in netgen.occ)
        slabs.append(slab)
    return slabs


def build_shape(layout: Layout3D):
    """All regions in one conformal shape (neighbouring solids share their faces), materials and names set."""
    return occ.Glue(slice_solids(layout))


def machine_parts(layout: Layout3D) -> Layout3D:
    """The layout without its air: only the regions of a material inside the length of their part (iron, magnets,
    coil sides, shaft …) – no air of slots, pockets, air gap or end region, no air conductors of the end region."""
    keep = [r for r in layout.regions if r.active and r.material != "Air" and r.part != "gap"]
    return dataclasses.replace(layout, regions=keep)


def step_shape(layout: Layout3D, *, air: bool = True, sectors: int = 1, sector_deg: float | None = None):
    """Shape for a STEP file: the regions (all, or with ``air=False`` the machine parts only), and with ``sectors`` > 1
    that many copies of the sector turned about the z-axis by ``sector_deg`` each (the whole machine; the geometry
    repeats every sector also for an antiperiodic model, only the magnetisation alternates). Copy k > 0 has the solid
    names suffixed ``/s<k>``."""
    lay = layout if air else machine_parts(layout)
    if not lay.regions:
        raise ValueError("The model has no solids to export.")
    slabs = slice_solids(lay)
    base = occ.Glue(slabs) if len(slabs) > 1 else slabs[0]
    if sectors <= 1:
        return base
    angle = float(sector_deg if sector_deg is not None else layout.sector_deg)
    copies = [base]
    for k in range(1, sectors):
        c = base.Rotate(occ.Axis((0, 0, 0), occ.Z), k * angle)
        for s0, s in zip(base.solids, c.solids, strict=True):
            s.name = f"{s0.name}/s{k}"
        copies.append(c)
    return occ.Glue(copies)
