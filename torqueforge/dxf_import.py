"""DXF import of a rotor and / or a stator.

A DXF drawing (lines, arcs, circles, polylines, splines, ellipses, blocks) becomes closed *faces* (the smallest regions
its lines enclose). The user assigns the faces by points – one point inside a face gives it a role (rotor: iron,
magnet, field coil, shaft, wedge; stator: iron, coil, wedge). Everything not assigned inside the part is air.

The rest is found automatically:

* **symmetry** – the number of repeats in 360° (rotor: the poles, stator: the slots). A full drawing or a sector of
  whole periods both work. An assigned face passes its role on to all its rotated copies.
* **orientation** – the pole axis of the rotor (d-axis: TorqueForge's convention of the parametric rotors – the
  magnets, the solid pole body of a field-wound pole, the barrier centres of a reluctance rotor) and the slot axis of
  the stator. Both are turned to the parametric frame: pole 0 (north) centred at half a pole pitch, slot 0 at half a
  slot pitch, so winding, rotor position and current angle mean the same as for a parametric machine.
* **magnetisation** – parallel, perpendicular to the long side of each magnet, into the pole for north poles; a
  direction can be given per magnet point instead.

The result (:class:`ImportedRotor`, :class:`ImportedStator`) keeps one period of the geometry in that frame and
builds any number of poles / slots from it, like the parametric builders (``build``). It is plain data
(``to_dict`` / ``from_dict``) for project files. The parametric machine uses an import through the geometry keys
``rotor_import`` / ``stator_import`` (``geometry_overrides``).

Library: ezdxf (MIT) for reading DXF; shapely (BSD) for the faces.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize

ROTOR_ROLES = {"iron": "Rotor iron", "magnet": "Magnet", "coil": "Rotor coil (field winding)", "shaft": "Shaft",
               "wedge": "Rotor wedge / separator"}
STATOR_ROLES = {"iron": "Stator iron", "coil": "Stator coil (slot)", "wedge": "Slot wedge"}
PARTS = ("rotor", "stator")
_SOLID = {"rotor": ("iron", "magnet", "coil", "shaft", "wedge"), "stator": ("iron", "coil", "wedge")}
# $INSUNITS -> mm (0: no unit given – taken as mm)
_UNITS = {0: 1.0, 1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0, 8: 25.4e-6, 9: 0.0254, 10: 914.4, 13: 1e-3,
          14: 100.0}
_CURVES = ("LINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "LWPOLYLINE", "POLYLINE")
# linetypes of centre lines, axes and hidden edges: construction lines, not outlines (they would cut the faces)
_CONSTRUCTION_LINETYPES = ("CENTER", "DASHDOT", "PHANTOM", "HIDDEN", "DASHED", "DIVIDE", "DOT", "BORDER")
_BIG = 1e5  # radius of the wedges that cut a period [mm]


# ================================================================================================ reading
@dataclass
class Drawing:
    """The closed faces of a DXF drawing [mm]."""

    faces: list[Polygon]
    source: str = ""
    warnings: list[str] = field(default_factory=list)
    # outlines that stop short of closing a region: {"layer", "x", "y" (middle of the gap), "gap", "message"} [mm]
    open_contours: list[dict] = field(default_factory=list)

    def face_at(self, x: float, y: float) -> int | None:
        """Index of the face that contains the point (the smallest one), None outside every face."""
        p = Point(x, y)
        hits = [i for i in self._tree.query(p, predicate="intersects")]
        if not hits:
            return None
        return min(hits, key=lambda i: self.faces[i].area)

    @property
    def _tree(self):
        if getattr(self, "_t", None) is None:
            self._t = shapely.STRtree(self.faces)
        return self._t

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return shapely.union_all(self.faces).bounds if self.faces else (0.0, 0.0, 1.0, 1.0)


def dxf_layers(path: str) -> list[dict]:
    """Layers of a DXF file with their curve count and whether they look like construction lines (centre lines,
    hidden edges): ``{"name", "curves", "construction"}``."""
    doc = _read(path)
    counts: dict[str, int] = {}
    for e in _flat_entities(doc.modelspace()):
        if e.dxftype() in _CURVES:
            counts[e.dxf.layer] = counts.get(e.dxf.layer, 0) + 1
    out = []
    for name, n in sorted(counts.items()):
        lt = doc.layers.get(name).dxf.linetype.upper() if doc.layers.has_entry(name) else ""
        out.append({"name": name, "curves": n, "construction": lt.startswith(_CONSTRUCTION_LINETYPES)})
    return out


def read_dxf(path: str, layers: list[str] | None = None, tolerance: float = 1e-3,
             flatten: float = 2e-3) -> Drawing:
    """Faces of the drawing in ``path`` (model space, blocks exploded) in mm. ``layers``: only these layers (default:
    every layer except construction lines – linetypes like CENTER or HIDDEN). ``tolerance`` [mm]: line ends this
    close count as joined; ``flatten`` [mm]: largest distance of the polygon chords from arcs and splines (every
    vertex lies exactly on the curve)."""
    doc = _read(path)
    scale = _UNITS.get(int(doc.header.get("$INSUNITS", 0) or 0), 1.0)
    if layers is None:
        layers = [ly["name"] for ly in dxf_layers(path) if not ly["construction"]]

    lines, names, skipped = [], [], 0
    for e in _flat_entities(doc.modelspace()):
        if e.dxftype() not in _CURVES or e.dxf.layer not in layers:
            continue
        lt = e.dxf.get("linetype", "BYLAYER").upper()
        if lt.startswith(_CONSTRUCTION_LINETYPES):
            skipped += 1
            continue
        for pts in _curve_points(e, flatten / scale):
            pts = [(x * scale, y * scale) for x, y in pts]
            if len(pts) >= 2:
                lines.append(pts)
                names.append(e.dxf.layer)
    drawing = faces_from_lines(lines, tolerance, layers=names)
    drawing.source = path
    if skipped:
        drawing.warnings.append(f"{skipped} construction lines (centre / hidden linetypes) were skipped.")
    return drawing


def _arc_points(cx: float, cy: float, r: float, a0: float, a1: float, flatten: float) -> list[tuple[float, float]]:
    """Points on the arc around (cx, cy) from ``a0`` to ``a1`` [rad, CCW, a1 > a0]: its two ends and, between them,
    the points of a grid of the whole circle fine enough that every chord lies within ``flatten`` of the arc. Every
    vertex lies exactly on the circle, and arcs of one circle share their vertices (a CIRCLE and the arcs of the
    magnets on it give the same polygon)."""
    if r <= 0.0:
        return [(cx, cy)]
    n = max(8, math.ceil(2 * math.pi / (2 * math.acos(max(-1.0, 1.0 - flatten / r)))))
    step = 2 * math.pi / n
    eps = 1e-9 * step
    ks = range(math.floor(a0 / step) + 1, math.ceil(a1 / step))
    angles = [a0, *(k * step for k in ks if a0 + eps < k * step < a1 - eps), a1]
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]


def _curve_points(e, flatten: float) -> list[list[tuple[float, float]]]:
    """The polylines of a DXF curve (drawing units, x/y of the world frame) with every vertex on the curve:
    lines exactly, arcs and circles (also polyline bulges) as :func:`_arc_points`, ellipses and splines by
    evaluating the curve. Not the Bézier approximation of ``ezdxf.path`` – its radial error of up to 2.7e-4·r
    breaks the symmetry detection."""
    t = e.dxftype()
    if t in ("ARC", "CIRCLE"):
        c, r = e.dxf.center, float(e.dxf.radius)
        if t == "CIRCLE":
            a0, a1 = 0.0, 2 * math.pi
        else:
            a0, a1 = math.radians(e.dxf.start_angle) % (2 * math.pi), math.radians(e.dxf.end_angle) % (2 * math.pi)
            a1 = a1 if a1 > a0 else a1 + 2 * math.pi
        pts = _arc_points(c.x, c.y, r, a0, a1, flatten)
        if t == "CIRCLE":
            pts[-1] = pts[0]
        return [_to_wcs(e, pts, c.z)]
    if t == "LWPOLYLINE" or (t == "POLYLINE" and e.is_2d_polyline and not (e.dxf.flags & 6)):
        if t == "LWPOLYLINE":
            verts = [(x, y, b) for x, y, b in e.get_points("xyb")]
            closed, elev = bool(e.closed), float(e.dxf.get("elevation", 0.0))
        else:
            verts = [(v.dxf.location.x, v.dxf.location.y, float(v.dxf.get("bulge", 0.0))) for v in e.vertices]
            closed, elev = bool(e.is_closed), float(e.dxf.elevation.z)
        if not verts:
            return []
        segs = list(itertools.pairwise(verts)) + ([(verts[-1], verts[0])] if closed else [])
        pts = [verts[0][:2]]
        for (x0, y0, b), (x1, y1, _) in segs:
            if abs(b) > 1e-12 and (x0, y0) != (x1, y1):
                pts += _bulge_points((x0, y0), (x1, y1), b, flatten)[1:]
            else:
                pts.append((x1, y1))
        return [_to_wcs(e, pts, elev)]
    if t in ("ELLIPSE", "SPLINE"):
        try:
            return [[(v.x, v.y) for v in e.flattening(flatten)]]
        except (TypeError, ValueError, ZeroDivisionError):
            return []
    from ezdxf import path as ezpath  # lines, 3D polylines, curve-fitted 2D polylines: straight segments

    try:
        p = ezpath.make_path(e)
    except (TypeError, ValueError):
        return []
    return [[(v.x, v.y) for v in sub.flattening(distance=flatten)] for sub in p.sub_paths()]


def _bulge_points(p0, p1, bulge: float, flatten: float) -> list[tuple[float, float]]:
    """Points of a polyline arc segment from ``p0`` to ``p1`` (its ends exactly as given)."""
    from ezdxf.math import bulge_to_arc

    c, a0, a1, r = bulge_to_arc(p0, p1, bulge)
    a0 %= 2 * math.pi
    a1 %= 2 * math.pi
    a1 = a1 if a1 > a0 else a1 + 2 * math.pi
    pts = _arc_points(c[0], c[1], r, a0, a1, flatten)
    if bulge < 0:  # clockwise: bulge_to_arc returns the arc counter-clockwise from p1 to p0
        pts.reverse()
    pts[0], pts[-1] = tuple(p0), tuple(p1)
    return pts


def _to_wcs(e, pts: list, elevation: float) -> list[tuple[float, float]]:
    """Points of a planar entity from its object coordinate system (extrusion) to the world frame."""
    ocs = e.ocs()
    if not ocs.transform:
        return [(float(x), float(y)) for x, y in pts]
    return [(v.x, v.y) for v in ocs.points_to_wcs([(x, y, elevation) for x, y in pts])]


def _read(path: str):
    import ezdxf
    from ezdxf import recover

    try:
        return ezdxf.readfile(path)
    except ezdxf.DXFStructureError:
        doc, _ = recover.readfile(path)
        return doc


def _flat_entities(layout, layer: str | None = None, linetype: str | None = None):
    """The entities of ``layout``, blocks exploded at their insert position. As in CAD, an entity of a block on
    layer "0" lies on the layer of its insert and one with linetype BYBLOCK has the insert's linetype."""
    for e in layout:
        if layer is not None and e.dxf.get("layer", "0") == "0":
            e.dxf.layer = layer  # (a virtual copy of the block entity)
        if linetype is not None and e.dxf.get("linetype", "BYLAYER").upper() == "BYBLOCK":
            e.dxf.linetype = linetype
        if e.dxftype() == "INSERT":
            yield from _flat_entities(e.virtual_entities(), e.dxf.get("layer", "0"),
                                      e.dxf.get("linetype", "BYLAYER"))
        else:
            yield e


def faces_from_lines(lines: list[list[tuple[float, float]]], tolerance: float = 1e-3,
                     layers: list[str] | None = None, gap_search: float = 2.0) -> Drawing:
    """Closed faces of a set of polylines [mm]: line ends closer than ``tolerance`` are joined, ends that stop just
    short of another line are moved onto it, crossings become nodes. ``layers``: the layer of every line (for the
    messages). Open contours – a free line end up to ``gap_search`` [mm] from another line whose gap, closed, would
    close a region – are listed in ``open_contours`` and the warnings."""
    from scipy.spatial import cKDTree

    names = list(layers) if layers is not None and len(layers) == len(lines) else [""] * len(lines)
    keep = [k for k, ln in enumerate(lines) if len(ln) >= 2]
    lines = [list(map(tuple, lines[k])) for k in keep]
    names = [names[k] for k in keep]
    warnings = []
    if not lines:
        return Drawing([], warnings=["The drawing has no lines."])
    # 1. ends that (nearly) meet: one common point
    ends = np.array([ln[i] for ln in lines for i in (0, -1)], dtype=float)
    parent = list(range(len(ends)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(ends).query_pairs(tolerance):
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(ends)):
        groups.setdefault(find(i), []).append(i)
    joined = np.empty_like(ends)
    for members in groups.values():
        joined[members] = ends[members].mean(axis=0)
    single = {m[0] for m in groups.values() if len(m) == 1}
    for k, ln in enumerate(lines):
        ln[0], ln[-1] = tuple(joined[2 * k]), tuple(joined[2 * k + 1])
    # 2. a free end just short of another line: onto that line
    geoms = [LineString(ln) for ln in lines]
    tree = shapely.STRtree(geoms)
    free = []  # ends that meet nothing (no other end, no line within the tolerance)
    for e in sorted(single):
        k, at = divmod(e, 2)
        pt = Point(lines[k][0 if at == 0 else -1])
        best, dist = None, tolerance
        for j in tree.query(pt.buffer(tolerance)):
            g = geoms[j] if j != k else _rest_of_line(lines[k], at, tolerance)  # its own line: a ring that
            if g is None:  # ends just short of its own start or middle
                continue
            d = g.distance(pt)
            if d < dist:
                best, dist = g, d
        if best is not None:
            q = best.interpolate(best.project(pt))
            lines[k][0 if at == 0 else -1] = (q.x, q.y)
        else:
            free.append(e)
    # 3. nodes at every crossing (fixed precision far below the tolerance), faces
    grid = min(tolerance / 20, 1e-5)
    noded = shapely.union_all([LineString(ln) for ln in lines if len(set(ln)) >= 2], grid_size=grid)
    # faces thinner than 20 tolerances are slivers between nearly coincident lines (two circles discretised
    # differently, overlapping outlines): drawing artefacts, not regions – each joins the neighbour it shares the
    # longest border with (dropped, it would leave a gap)
    raw = [f for f in polygonize(shapely.get_parts(noded)) if f.area > 1e-9]
    open_contours = _open_contours(lines, names, free, noded, grid, tolerance, gap_search) if free else []
    warnings += [oc["message"] for oc in open_contours]
    thin = lambda f: 2 * f.area / f.length <= 20 * tolerance
    faces = [f for f in raw if not thin(f)]
    slivers = [f for f in raw if thin(f)]
    if slivers and faces:
        tree = shapely.STRtree(faces)
        for sl in slivers:
            near = tree.query(sl, predicate="intersects")
            shared = {j: sl.boundary.intersection(faces[j].boundary).length for j in near}
            j = max(shared, key=shared.get, default=None)
            if j is not None and shared[j] > 0:
                merged = shapely.union_all([faces[j], sl], grid_size=grid)
                if merged.geom_type == "Polygon":
                    faces[j] = merged
    if not faces:
        warnings.append("No closed region was found – are the outlines closed (tolerance "
                        f"{tolerance:g} mm)?")
    return Drawing(faces, warnings=warnings, open_contours=open_contours)


def _rest_of_line(ln: list, at: int, tolerance: float) -> LineString | None:
    """The line ``ln`` without its end ``at`` (0: start, 1: end) and the vertices next to that end closer than
    ``tolerance`` to it: what the end may join of its own line."""
    pts = ln if at else ln[::-1]
    end = pts[-1]
    i = len(pts) - 1
    while i > 0 and math.dist(pts[i - 1], end) <= tolerance:
        i -= 1
    rest = pts[:i]
    return LineString(rest) if len(set(rest)) >= 2 else None


def _open_contours(lines, names, free, noded, grid, tolerance, gap_search) -> list[dict]:
    """The gaps of open outlines: from every free line end the nearest other free end (else the nearest other line)
    up to ``gap_search`` [mm]. A gap counts if closing it closes a region that is not thin compared with the gap
    (a line that runs a little past a crossing – an overshoot – would only cut off a small triangle)."""
    ends = {e: lines[e // 2][0 if e % 2 == 0 else -1] for e in free}
    geoms = [LineString(ln) if len(set(ln)) >= 2 else Point(ln[0]) for ln in lines]
    tree = shapely.STRtree(geoms)
    cands, seen = [], set()
    for e, xy in ends.items():
        p = Point(xy)
        # another free end close by: the other side of the gap
        partners = [(math.dist(xy, ends[f]), f) for f in ends if f != e and math.dist(xy, ends[f]) <= gap_search]
        if partners:
            d, f = min(partners)
            pair = frozenset((e, f))
            if pair in seen:
                continue
            seen.add(pair)
            cands.append((e, f, xy, ends[f], d))
            continue
        best = None
        for j in tree.query(p.buffer(gap_search)):
            if j == e // 2:
                continue
            d = geoms[j].distance(p)
            if d <= gap_search and (best is None or d < best[0]):
                best = (d, j)
        if best is not None:
            q = geoms[best[1]].interpolate(geoms[best[1]].project(p))
            cands.append((e, None, xy, (q.x, q.y), best[0]))
    if not cands:
        return []
    segs = [LineString([a, b]) for _, _, a, b, d in cands if d > 0]
    faces = [f for f in polygonize(shapely.get_parts(shapely.union_all([noded, *segs], grid_size=grid)))
             if f.area > 1e-9]
    ftree = shapely.STRtree(faces) if faces else None
    out = []
    for e, f, a, b, d in cands:
        if d <= 0 or ftree is None:
            continue
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        near = [faces[i] for i in ftree.query(Point(mid).buffer(10 * grid))
                if faces[i].boundary.distance(Point(mid)) <= 10 * grid]
        if not near or min(2 * g.area / g.length for g in near) <= d:
            continue  # closing it closes no region / only a sliver
        layer = names[e // 2]
        if f is not None and names[f // 2] != layer:
            layer = f"{layer} / {names[f // 2]}"
        where = f" on layer {layer}" if layer else ""
        out.append({"layer": layer, "x": mid[0], "y": mid[1], "gap": d,
                    "message": f"Open contour{where} near ({mid[0]:.3f}, {mid[1]:.3f}) mm – gap {d:.3g} mm "
                               f"(line ends join only closer than {tolerance:g} mm)."})
    return out


# ================================================================================================ helpers
def _ang(x, y) -> float:
    return math.degrees(math.atan2(y, x)) % 360.0


def _rot_pts(pts: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return pts @ np.array([[c, s], [-s, c]])


def _rotate(g, deg: float):
    from shapely import affinity

    return affinity.rotate(g, deg, origin=(0.0, 0.0))


def _mirror_pts(pts: np.ndarray, axis_deg: float) -> np.ndarray:
    t = math.radians(2 * axis_deg)
    c, s = math.cos(t), math.sin(t)
    return pts @ np.array([[c, s], [s, -c]])


def _snap_rays(g, angles: tuple[float, ...], tol: float = 1e-3):
    """``g`` with every vertex closer than ``tol`` [mm] to one of the rays at ``angles`` [deg] moved onto it: edges
    of the drawing on a pole or slot boundary lie exactly on the sector edges of the model (the turn into the
    parametric frame leaves them a few µm off)."""
    rays = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles]

    def onto(xy):
        out = xy.copy()
        for ux, uy in rays:
            along = xy[:, 0] * ux + xy[:, 1] * uy
            near = (np.abs(xy[:, 0] * uy - xy[:, 1] * ux) < tol) & (along > 0)
            out[near, 0], out[near, 1] = along[near] * ux, along[near] * uy
        return out

    return shapely.transform(g, onto)


def _same_edges(groups: dict, angles: tuple[float, float], tol: float = 0.01) -> dict:
    """The vertices on the two sector edges (rays at ``angles``) of all polygons in ``groups`` (key -> list) at the same
    radii on both edges: radii closer than ``tol`` [mm] become one (their mean). The edges of a sector model are
    periodic boundaries, node for node – the drawing's two edges differ by its chords."""
    rays = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles]
    on = lambda xy, u: (np.abs(xy[:, 0] * u[1] - xy[:, 1] * u[0]) < 1e-9) & (xy[:, 0] * u[0] + xy[:, 1] * u[1] > 0)
    radii = []
    for gs in groups.values():
        for g in gs:
            xy = shapely.get_coordinates(g)
            for u in rays:
                radii += list(np.hypot(*xy[on(xy, u)].T))
    if not radii:
        return groups
    r = np.sort(np.array(radii))
    clusters = np.split(r, np.flatnonzero(np.diff(r) > tol) + 1)
    lo = np.array([c[0] for c in clusters])
    mean = np.array([c.mean() for c in clusters])

    def unify(xy):
        out = xy.copy()
        for u in rays:
            m = on(xy, u)
            if m.any():
                rr = np.hypot(*xy[m].T)
                k = np.searchsorted(lo, rr + 1e-12, side="right") - 1
                out[m, 0], out[m, 1] = mean[k] * u[0], mean[k] * u[1]
        return out

    return {key: [shapely.transform(g, unify) for g in gs] for key, gs in groups.items()}


def _healed(gs: list):
    """Union of the period copies of one material without the hairline seams where the copies meet (closed by a
    mitred ±0.1 µm buffer: corners stay)."""
    u = shapely.union_all(gs, grid_size=1e-7)
    return u.buffer(1e-7, join_style="mitre").buffer(-1e-7, join_style="mitre")


def _pie(a0: float, a1: float, r: float = _BIG) -> Polygon:
    """Wedge from the origin between the angles ``a0`` … ``a1`` [deg]."""
    n = max(4, int(abs(a1 - a0) * 4))
    t = np.radians(np.linspace(a0, a1, n + 1))
    return Polygon([(0.0, 0.0), *zip(r * np.cos(t), r * np.sin(t), strict=True)])


def _radii(g) -> tuple[float, float]:
    """Smallest and largest distance of a polygon from the origin."""
    r_max = max(math.hypot(x, y) for x, y in g.exterior.coords)
    return g.distance(Point(0.0, 0.0)), r_max  # 0 if the polygon covers the origin


_ON_CIRCLE = 0.02  # [mm] vertices this close to a circle of the FEMM model are moved onto it (femm.model)


def _r_inside(g) -> float:
    """Smallest radius of a polygon (0 if it covers the centre): the circle through its innermost vertices if its
    edges there are chords of that circle (FEMM draws them as that arc), else its distance from the centre (a flat
    face)."""
    d = g.distance(Point(0.0, 0.0))
    if d <= 0.0:
        return 0.0
    v = min(float(np.hypot(*np.asarray(ring.coords).T).min()) for ring in (g.exterior, *g.interiors))
    return v if v - d <= _ON_CIRCLE else d


def _ray_radius(polys: list, outermost: bool) -> float | None:
    """Radius where the ray at 0° leaves (``outermost``) / enters the polygons: on a chord of a circle (both ends at
    one radius, within :data:`_ON_CIRCLE`) the circle's radius, else the crossing."""
    hits = []
    for g in polys:
        for ring in (g.exterior, *g.interiors):
            c = np.asarray(ring.coords)
            p, q = c[:-1], c[1:]
            cross = ((p[:, 1] <= 0) & (q[:, 1] > 0)) | ((q[:, 1] <= 0) & (p[:, 1] > 0))
            for (x0, y0), (x1, y1) in zip(p[cross], q[cross], strict=True):
                x = x0 + (x1 - x0) * (0.0 - y0) / (y1 - y0)
                if x > 0:
                    r0, r1 = math.hypot(x0, y0), math.hypot(x1, y1)
                    on = abs(r0 - r1) <= 1e-9 * max(1.0, r0) and abs(r0 - x) <= _ON_CIRCLE
                    hits.append((x, r0 if on else x))
    if not hits:
        return None
    return (max if outermost else min)(hits)[1]


def _samples(polys: list[Polygon], step: float) -> np.ndarray:
    """Points along all outlines, about ``step`` apart (and every vertex)."""
    out = []
    for p in polys:
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords)
            for a, b in itertools.pairwise(c):
                n = max(1, int(math.hypot(*(b - a)) / step))
                out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out) if out else np.empty((0, 2))


class _Outline:
    """The outlines of a set of polygons, for fast nearest-distance tests."""

    def __init__(self, polys: list[Polygon], tol: float):
        segs = []
        for p in polys:
            for ring in (p.exterior, *p.interiors):
                c = list(ring.coords)
                segs += [LineString([a, b]) for a, b in itertools.pairwise(c) if a != b]
        self.segs = segs
        self.tree = shapely.STRtree(segs)
        self.tol = tol

    def matches(self, pts: np.ndarray) -> bool:
        if not len(pts):
            return True
        _, dist = self.tree.query_nearest(shapely.points(pts), return_distance=True, all_matches=False)
        return bool(np.max(dist) <= self.tol)


def _coverage(polys: list[Polygon]) -> tuple[bool, float, float]:
    """(full circle, start, end) of the angular range the outlines cover [deg] (a sector: start … end CCW): the
    union of the angular intervals of all their edges – exact, however long or short the edges are."""
    lo, width = [], []
    for p in polys:
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords)
            r = np.hypot(c[:, 0], c[:, 1])
            a = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360.0
            r0, r1, a0, a1 = r[:-1], r[1:], a[:-1], a[1:]
            d = (a1 - a0 + 180.0) % 360.0 - 180.0  # sweep of the edge (it does not pass the centre: |d| < 180°)
            at0, at1 = r0 <= 1e-9, r1 <= 1e-9  # an edge from the centre covers the angle of its other end only
            d = np.where(at0 | at1, 0.0, d)
            start = np.where(at0, a1, np.where(d >= 0, a0, a1))
            keep = ~(at0 & at1)
            lo += list(start[keep])
            width += list(np.abs(d[keep]))
    if not lo:
        return True, 0.0, 360.0
    order = np.argsort(lo)
    lo, hi = np.asarray(lo)[order], (np.asarray(lo) + np.asarray(width))[order]
    eps = 1e-9
    merged: list[list[float]] = []
    for a, b in zip(lo, hi, strict=True):
        if merged and a <= merged[-1][1] + eps:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([float(a), float(b)])
    wrap = merged[-1][1] - 360.0  # what the last intervals cover beyond 360° (= from 0°)
    gaps = []  # (from, to) [deg] of the angles no edge covers
    for (_, b), (a, _) in itertools.pairwise(merged):
        a0 = max(b, wrap)
        if a - a0 > eps:
            gaps.append((a0, a))
    if merged[0][0] + 360.0 - merged[-1][1] > eps:
        gaps.append((merged[-1][1], merged[0][0] + 360.0))
    if not gaps:
        return True, 0.0, 360.0
    g0, g1 = max(gaps, key=lambda g: g[1] - g[0])  # the largest gap: the sector is the rest
    start = g1 % 360.0
    return False, start, start + 360.0 - (g1 - g0)


# ================================================================================================ symmetry
def _features(polys: list[Polygon], r_max: float, sector: tuple[float, float] | None) -> np.ndarray:
    """(x, y, area) of the faces that are no rings around the centre and – in a sector drawing – do not touch its
    edges (those are cut): what a symmetry must map onto each other."""
    out = []
    for p in polys:
        c = p.centroid
        if math.hypot(c.x, c.y) < 1e-3 * r_max:
            continue
        if sector is not None:
            a = (np.degrees(np.arctan2(*np.asarray(p.exterior.coords)[:, ::-1].T)) - sector[0] + 1e-9) % 360.0
            if a.min() < 1e-4 or a.max() > (sector[1] - sector[0]) - 1e-4:
                continue
        out.append((c.x, c.y, p.area))
    return np.array(out) if out else np.empty((0, 3))


def _features_match(feat: np.ndarray, xy: np.ndarray, tol: float) -> bool:
    """Every mapped feature ``xy`` (same order as ``feat``) lands on a feature of the same area."""
    if not len(feat):
        return True
    from scipy.spatial import cKDTree

    d, j = cKDTree(feat[:, :2]).query(xy)
    return bool(np.all(d <= tol) and np.all(np.abs(feat[j, 2] - feat[:, 2]) <= 1e-3 * feat[:, 2] + 1e-4))


def _in_sector(xy: np.ndarray, sector: tuple[float, float]) -> np.ndarray:
    a = (np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) - sector[0] + 1e-9) % 360.0
    return a < (sector[1] - sector[0]) - 1e-6


def periodicity(polys: list[Polygon], tol: float | None = None, max_repeats: int = 400) -> dict:
    """Rotational symmetry of a set of faces: ``{"repeats", "period", "full", "start", "end"}`` – the number of
    repeats in 360°, the angle of one period [deg], whether the drawing is the full circle and else its sector."""
    r_max = max(_radii(p)[1] for p in polys)
    tol = tol or max(0.01, 2e-4 * r_max)
    pts = _samples(polys, step=max(0.2, r_max / 400))
    outline = _Outline(polys, tol)
    full, a0, a1 = _coverage(polys)
    rng = np.random.default_rng(0)
    sub = pts[rng.choice(len(pts), min(len(pts), 600), replace=False)]
    if full:
        feat = _features(polys, r_max, None)
        for n in range(max_repeats, 0, -1):
            if not _features_match(feat, _rot_pts(feat[:, :2], 360.0 / n), tol):
                continue
            if outline.matches(_rot_pts(sub, 360.0 / n)) and outline.matches(_rot_pts(pts, 360.0 / n)):
                if n == max_repeats:
                    raise ValueError("The drawing is rotationally symmetric for any angle – no poles or slots found.")
                return {"repeats": n, "period": 360.0 / n, "full": True, "start": 0.0, "end": 360.0}
    alpha = a1 - a0
    feat = _features(polys, r_max, (a0, a1))
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) - a0
    ang = (ang + 1e-9) % 360.0
    inner = (ang > 1e-3 * alpha + 1e-6) & (ang < alpha * (1 - 1e-3) - 1e-6)  # not on the sector edges
    for m in range(max(1, int(alpha / 0.5)), 0, -1):
        period = alpha / m
        n = 360.0 / period
        if abs(n - round(n)) > 1e-3 * n:
            continue
        if m > 1:
            fa = (np.degrees(np.arctan2(feat[:, 1], feat[:, 0])) - a0 + 1e-9) % 360.0 if len(feat) else feat
            fsel = feat[fa < alpha - period - 1e-6] if len(feat) else feat
            if len(fsel):
                moved = _rot_pts(fsel[:, :2], period)
                from scipy.spatial import cKDTree

                d, j = cKDTree(feat[:, :2]).query(moved)
                if not (np.all(d <= tol) and np.all(np.abs(feat[j, 2] - fsel[:, 2]) <= 1e-3 * fsel[:, 2] + 1e-4)):
                    continue
            sel = inner & (ang < alpha - period - 1e-6)
            if not outline.matches(_rot_pts(pts[sel], period)):
                continue
        return {"repeats": round(n), "period": 360.0 / round(n), "full": False, "start": a0, "end": a1}
    raise ValueError(f"The drawing covers a sector of {alpha:.4g}°, which is no whole fraction of 360°.")


def mirror_axes(polys: list[Polygon], period: float, sector: tuple[float, float] | None = None,
                tol: float | None = None) -> list[float]:
    """Mirror axes of the faces within one period [deg, 0 … period): usually two, half a period apart (none for an
    asymmetric design). Candidates: the bisectors of congruent features (same radius and area), checked on the
    feature centroids, then on the outlines."""
    r_max = max(_radii(p)[1] for p in polys)
    tol = tol or max(0.01, 2e-4 * r_max)
    feat = _features(polys, r_max, sector)
    pts = _samples(polys, step=max(0.2, r_max / 400))
    outline = _Outline(polys, tol)
    if sector is not None:  # only points whose mirror image lies in the drawn sector, off its edges
        keep_pts = lambda q, m: _in_sector(m, sector) & _in_sector(q, sector)
    else:
        keep_pts = lambda q, m: np.ones(len(q), dtype=bool)

    def outline_ok(axis, q):
        m = _mirror_pts(q, axis)
        k = keep_pts(q, m)
        return outline.matches(m[k])

    def features_ok(axis):
        if not len(feat):
            return True
        m = _mirror_pts(feat[:, :2], axis)
        k = _in_sector(m, sector) if sector is not None else np.ones(len(feat), dtype=bool)
        if not k.any():
            return True
        from scipy.spatial import cKDTree

        d, j = cKDTree(feat[:, :2]).query(m[k])
        return bool(np.all(d <= tol) and np.all(np.abs(feat[j, 2] - feat[k, 2]) <= 1e-3 * feat[k, 2] + 1e-4))

    half = period / 2
    if len(feat):
        r = np.hypot(feat[:, 0], feat[:, 1])
        th = np.degrees(np.arctan2(feat[:, 1], feat[:, 0]))
        i, j = np.triu_indices(len(feat))
        same = (np.abs(r[i] - r[j]) <= tol) & (np.abs(feat[i, 2] - feat[j, 2]) <= 1e-3 * feat[i, 2] + 1e-4)
        cand = np.sort(((th[i[same]] + th[j[same]]) / 2) % half)
        groups = np.split(cand, np.flatnonzero(np.diff(cand) > 1e-3) + 1) if len(cand) else []
        groups.sort(key=len, reverse=True)
        cands = [float(np.mean(g)) for g in groups]
    else:  # only rings: search the angle
        cands = list(np.arange(0.0, half, half / 360))
    rng = np.random.default_rng(1)
    sub = pts[rng.choice(len(pts), min(len(pts), 400), replace=False)]
    found = []
    for a in cands:
        if any(min(abs(a - f) % half, half - abs(a - f) % half) < 1e-3 for f in found):
            continue
        if features_ok(a) and outline_ok(a, sub) and outline_ok(a, pts):
            found.append(a % half)
            break
    if not found:
        return []
    a = found[0]
    return sorted({round(a % period, 9), round((a + half) % period, 9)})


# ================================================================================================ magnets
def _long_side_normal(poly: Polygon) -> np.ndarray:
    """Unit normal of the long side of a magnet (minimum rotated rectangle)."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    n = np.array([-e[1], e[0]])
    return n / np.hypot(*n)


MAGNETISATIONS = {"normal": "Perpendicular to the long side of each magnet",
                  "parallel": "Parallel to the pole axis (d-axis)", "radial": "Radial"}


def auto_direction(poly: Polygon, d_axis_deg: float, north: bool, outer: bool = False,
                   mode: str = "normal") -> float:
    """Magnetisation of a magnet [deg]: ``mode`` "normal" – parallel, perpendicular to its long side; "parallel" –
    parallel to the pole axis at ``d_axis_deg``; "radial". A north pole drives its flux outwards through the air gap
    (the convention of the parametric rotors, outer rotors included) – its magnets point outwards and ("normal"), in
    an inner rotor, towards the pole axis (into the pole piece at the gap), in an outer rotor away from it (the pole
    piece lies inside, at the gap); a south pole the other way. For magnets on the pole axis (surface, I) as well as
    V legs and spoke magnets between the poles."""
    c = np.array(poly.representative_point().coords[0])
    u = np.array([math.cos(math.radians(d_axis_deg)), math.sin(math.radians(d_axis_deg))])
    if mode in ("parallel", "radial"):
        n = u if mode == "parallel" else c / np.hypot(*c)
        n = n if north else -n
        return math.degrees(math.atan2(n[1], n[0])) % 360.0
    n = _long_side_normal(poly)
    to_axis = (c @ u) * u - c  # from the magnet to the pole axis at its radius
    lt = np.hypot(*to_axis)
    s = n @ u + (-1.0 if outer else 1.0) * (n @ to_axis / lt if lt > 1e-9 * max(1.0, np.hypot(*c)) else 0.0)
    if s < 0:
        n = -n
    if not north:
        n = -n
    return math.degrees(math.atan2(n[1], n[0])) % 360.0


# ================================================================================================ imported parts
def _poly_data(p: Polygon) -> dict:
    r = lambda ring: [[round(x, 7), round(y, 7)] for x, y in list(ring.coords)[:-1]]
    return {"shell": r(p.exterior), "holes": [r(h) for h in p.interiors]}


def _poly_from(d: dict) -> Polygon:
    return Polygon(d["shell"], d.get("holes", []))


class _Imported:
    """Common part of an imported rotor / stator: one period of pieces ``(role, polygon, direction)`` in the
    parametric frame, starting at ``w0`` [deg]."""

    kind = ""

    def __init__(self, data: dict):
        self.data = data
        self.pieces = [(p["role"], _poly_from(p), p.get("dir")) for p in data["pieces"]]
        self.period = float(data["period"])
        self.w0 = float(data.get("w0", 0.0))
        # (without the folder of the drawing: a project file keeps only its name, and the results stay valid)
        content = data | {"source": re.split(r"[\\/]", data.get("source") or "")[-1]}
        self.digest = hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]
        self._cache: dict = {}

    def __repr__(self) -> str:  # result fingerprints: the content, not the object
        return f"Imported{self.kind.capitalize()}({self.digest})"

    def __eq__(self, other) -> bool:
        return isinstance(other, _Imported) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def to_dict(self) -> dict:
        return self.data

    @property
    def source(self) -> str:
        return self.data.get("source", "")

    def _copies(self, span: float, full: bool):
        """(k, rotation [deg]) of the period copies that cover 0 … ``span``."""
        n = round(360.0 / self.period)
        if full:
            return [(k, k * self.period) for k in range(n)]
        k0 = math.floor(-self.w0 / self.period) - 1
        k1 = math.ceil((span - self.w0) / self.period) + 1
        return [(k, k * self.period) for k in range(k0, k1)]


class ImportedRotor(_Imported):
    """A rotor from a DXF drawing. ``data``: zp, antiperiodic, outer (rotor outside the stator), r_gap (radius at the
    air gap), r_back (shaft side / outside), pieces of one period (one pole, two for consequent poles)."""

    kind = "rotor"

    @property
    def zp(self) -> int:
        return int(self.data["zp"])

    @property
    def outer(self) -> bool:
        return bool(self.data.get("outer", False))

    @property
    def r_gap(self) -> float:
        return float(self.data["r_gap"])

    @property
    def r_back(self) -> float:
        return float(self.data["r_back"])

    def roles(self) -> set[str]:
        return {r for r, _, _ in self.pieces}

    def _check(self) -> None:
        if self.zp < 1:  # (plain data from a script or a project)
            raise ValueError(f"The imported rotor has {2 * self.zp} poles – import the drawing again with the pole "
                             "count.")

    def geometry_overrides(self) -> dict:
        """Geometry keys of a parametric machine with this rotor (``generate_machine`` / ``build_model``)."""
        self._check()
        r_in, r_out = (self.r_gap, self.r_back) if self.outer else (self.r_back, self.r_gap)
        return {"rotor_import": self, "Zp": self.zp, "z_p": self.zp, "r_in": r_in, "r_out": r_out, "sleeve": False}

    def build(self, num_poles: int = 1, rotate_deg: float = 0.0):
        """Rotor polygons of ``num_poles`` poles from 0° (all poles: the whole rotor), turned by ``rotate_deg`` – as
        the parametric rotor builders: ``(polys, para, valid)``."""
        key = (num_poles, round(rotate_deg, 9))
        if key in self._cache:  # copies: callers take entries out of the dicts
            polys, para, ok = self._cache[key]
            return dict(polys), dict(para), ok
        self._check()
        pitch = 180.0 / self.zp
        full = num_poles >= 2 * self.zp
        span = 360.0 if full else num_poles * pitch
        clip = None if full else _pie(0.0, span)
        anti = bool(self.data.get("antiperiodic", True))
        per_pole = round(self.period / pitch)
        out: dict[str, list] = {}
        dirs = []
        for k, rot in self._copies(span, full):
            for role, poly, d in self.pieces:
                g = _rotate(poly, rot)
                if clip is not None:
                    if not g.intersects(clip):
                        continue
                    g = _snap_rays(g.intersection(clip), (0.0, span))
                for q in shapely.get_parts(g):
                    if not isinstance(q, Polygon) or q.area < 1e-9:
                        continue
                    if role == "magnet":
                        c = q.representative_point()
                        pole = math.floor((_ang(c.x, c.y) + 1e-9) / pitch) % (2 * self.zp)
                        key_m = "magnets_north" if pole % 2 == 0 else "magnets_south"
                        ang = (d + rot + (180.0 if anti and per_pole % 2 and k % 2 else 0.0)) % 360.0
                        dirs.append(((c.x, c.y), ang))
                        out.setdefault(key_m, []).append(q)
                    else:
                        out.setdefault({"air": "barriers"}.get(role, role), []).append(q)
        if clip is not None:
            out = _same_edges(out, (0.0, span))
        polys = {}
        for key_p, gs in out.items():
            if key_p in ("iron", "shaft", "barriers"):  # one region per material, the period cuts healed
                polys[key_p] = _healed(gs)
            else:
                polys[key_p] = shapely.MultiPolygon(gs) if len(gs) > 1 else gs[0]
        if rotate_deg:
            polys = {k: _rotate(g, rotate_deg) for k, g in polys.items()}
            dirs = [((_rotate(Point(p), rotate_deg).x, _rotate(Point(p), rotate_deg).y), (a + rotate_deg) % 360.0)
                    for p, a in dirs]
        from .geometry.shapes import interior_point

        para = {"magnet_dirs": dirs, "pole_offset_deg": 0.0, "imported": True,
                "region_points": {k: interior_point(g) for k, g in polys.items() if not g.is_empty}}
        self._cache[key] = (polys, para, True)
        return dict(polys), dict(para), True


class ImportedStator(_Imported):
    """A stator from a DXF drawing. ``data``: n_slot, side ("inner": slots open at the bore, inner runner; "outer":
    slots open outwards, outer runner), r_gap (radius at the air gap), r_back (radius of the other side along the
    sector edges), slot_params (equivalent slot dimensions for the estimates), pieces of one slot pitch."""

    kind = "stator"

    @property
    def n_slot(self) -> int:
        return int(self.data["n_slot"])

    @property
    def side(self) -> str:
        return self.data.get("side", "inner")

    @property
    def r_gap(self) -> float:
        return float(self.data["r_gap"])

    @property
    def r_back(self) -> float:
        return float(self.data["r_back"])

    @property
    def slot_params(self) -> dict:
        return dict(self.data["slot_params"])

    def _check(self) -> None:
        if self.n_slot < 1:  # (plain data from a script or a project)
            raise ValueError(f"The imported stator has {self.n_slot} slots – import the drawing again with the slot "
                             "count.")

    def geometry_overrides(self) -> dict:
        self._check()
        r_in, r_out = (self.r_gap, self.r_back) if self.side == "inner" else (self.r_back, self.r_gap)
        return {"stator_import": self, "N_slot": self.n_slot, "R_in": r_in, "R_out": r_out}

    def build(self, num_slots: int = 1, rotate_deg: float = 0.0):
        """Stator polygons of ``num_slots`` slots from 0° (all slots: the whole stator), turned by ``rotate_deg`` –
        as ``geometry.stator.generate_stator``: ``(polys, para, valid)`` with the coil sides of every slot ("left" =
        the counter-clockwise half)."""
        key = (num_slots, round(rotate_deg, 9))
        if key in self._cache:  # copies: callers take entries out of the dicts (generate_machine: coil_sides)
            polys, para, ok = self._cache[key]
            return dict(polys), dict(para), ok
        self._check()
        from .geometry.shapes import interior_point

        q_slots, pitch = self.n_slot, 360.0 / self.n_slot
        n = min(num_slots, q_slots)
        full = n >= q_slots
        span = 360.0 if full else n * pitch
        clip = None if full else _pie(0.0, span)
        out: dict[str, list] = {"iron": [], "wedge": [], "slot_air": []}
        coils: dict[tuple[int, str], list] = {}
        for _, rot in self._copies(span, full):
            for role, poly, _ in self.pieces:
                g = _rotate(poly, rot)
                if clip is not None:
                    if not g.intersects(clip):
                        continue
                    g = _snap_rays(g.intersection(clip), (0.0, span))
                for q in shapely.get_parts(g):
                    if not isinstance(q, Polygon) or q.area < 1e-9:
                        continue
                    if role != "coil":
                        out[{"air": "slot_air"}.get(role, role)].append(q)
                        continue
                    c = q.representative_point()
                    slot = math.floor((_ang(c.x, c.y) + 1e-9) / pitch) % q_slots
                    centre = (slot + 0.5) * pitch
                    for side, a0, a1 in (("left", centre, centre + pitch / 2 + 1e-6),
                                         ("right", centre - pitch / 2 - 1e-6, centre)):
                        h = q.intersection(_pie(a0, a1))
                        for piece in shapely.get_parts(h):
                            if isinstance(piece, Polygon) and piece.area > 1e-9:
                                coils.setdefault((slot, side), []).append(piece)
        if clip is not None:
            out = _same_edges(out | {("coil", *k): v for k, v in coils.items()}, (0.0, span))
            coils = {k[1:]: out.pop(k) for k in [k for k in out if isinstance(k, tuple)]}
        polys = {k: _healed(gs) if gs else Polygon() for k, gs in out.items()}
        sides = {}
        for (slot, side), gs in coils.items():
            if slot < n or full:
                sides[(slot, side)] = shapely.union_all(gs, grid_size=1e-7)
        polys["coil_left"] = shapely.union_all([g for (_, s), g in sides.items() if s == "left"]) if sides else Polygon()
        polys["coil_right"] = shapely.union_all([g for (_, s), g in sides.items() if s == "right"]) if sides else Polygon()
        if rotate_deg:
            polys = {k: _rotate(g, rotate_deg) for k, g in polys.items()}
            sides = {k: _rotate(g, rotate_deg) for k, g in sides.items()}
        coil_sides = [{"slot": slot, "side": side, "geometry": g, "point": interior_point(g), "stator_side": self.side}
                      for (slot, side), g in sorted(sides.items())]
        sp = self.slot_params
        para = {"side": self.side, "slot_params": sp, "slot_depth": sp["slot_depth"], "tooth_tip_angle": 0.0,
                "imported": True, "coil_sides": coil_sides,
                "region_points": {k: interior_point(g) for k, g in polys.items() if not g.is_empty},
                "cutouts": shapely.union_all([polys["coil_left"], polys["coil_right"], polys["wedge"],
                                              polys["slot_air"]])}
        self._cache[key] = (polys, para, True)
        return dict(polys), dict(para), True

    def coil_side_area(self) -> float:
        """Area of one coil side (half a slot) [mm²]."""
        _, para, _ = self.build(1)
        areas = [cs["geometry"].area for cs in para["coil_sides"]]
        return sum(areas) / len(areas) if areas else 0.0


def from_dict(data: dict | None):
    """An imported part from its plain data (project files); None stays None."""
    if not data:
        return None
    return ImportedRotor(data) if data.get("kind") == "rotor" else ImportedStator(data)


# ================================================================================================ assignment
@dataclass
class RegionPoint:
    """A point that gives the face it lies in a role; ``direction``: magnetisation of a magnet [deg, drawing frame],
    None = automatic."""

    part: str  # "rotor" | "stator"
    role: str
    x: float
    y: float
    direction: float | None = None

    def to_dict(self) -> dict:
        d = {"part": self.part, "role": self.role, "x": self.x, "y": self.y}
        if self.direction is not None:
            d["direction"] = self.direction
        return d

    @staticmethod
    def from_dict(d: dict) -> RegionPoint:
        return RegionPoint(d["part"], d["role"], float(d["x"]), float(d["y"]), d.get("direction"))


@dataclass
class Detection:
    """What was found for one part (also for the preview of the import dialog)."""

    part: str
    faces: dict[int, str]  # face index -> role (assigned and found by symmetry; others of the part: air)
    air: list[int]  # faces of the part without a role
    repeats: int
    period: float
    full: bool
    sector: tuple[float, float]
    axis: float  # d-axis (rotor) / slot axis (stator) in the drawing [deg]
    rotation: float  # turn into the parametric frame [deg]
    outer: bool  # rotor outside the stator / stator slots open outwards
    poles: int = 0  # rotor
    slots: int = 0  # stator
    mirror: bool = True  # a mirror axis was found
    r_min: float = 0.0  # radial extent of the assigned faces [mm]
    r_max: float = 0.0
    directions: dict[int, float] = field(default_factory=dict)  # magnet face -> given magnetisation [deg, drawing]
    warnings: list[str] = field(default_factory=list)


def _part_faces(drawing: Drawing, assigned: dict[int, str], exclude: set[int]) -> tuple[list[int], float, float]:
    """Faces of a part: those within the radial range of its assigned faces (air pockets, slots inside it)."""
    rr = [_radii(drawing.faces[i]) for i in assigned]
    lo, hi = min(r[0] for r in rr), max(r[1] for r in rr)
    tol = 1e-6 * max(1.0, hi)
    out = []
    for i, f in enumerate(drawing.faces):
        if i in exclude and i not in assigned:
            continue
        r0, r1 = _radii(f)
        if r0 >= lo - tol and r1 <= hi + tol:
            out.append(i)
    return out, lo, hi


def detect(drawing: Drawing, part: str, points: list[RegionPoint], *, other_faces: set[int] = frozenset(),
           poles: int | None = None, slots: int | None = None, consequent_pole: bool = False,
           swap_axis: bool = False, outer: bool | None = None) -> Detection:
    """Faces, symmetry and orientation of one part from its region points. Overrides: ``poles`` (rotor) / ``slots``
    (stator) instead of the detected ones, ``consequent_pole`` (rotor: magnet and iron poles alternate, a period
    holds two poles), ``swap_axis`` (the other axis is the d / slot axis), ``outer`` (rotor outside the stator /
    stator slots open outwards; default: from the drawing)."""
    pts = [p for p in points if p.part == part]
    if not any(p.role == "iron" for p in pts):
        raise ValueError(f"Mark the {part} iron with a point.")
    if part == "stator" and not any(p.role == "coil" for p in pts):
        raise ValueError("Mark at least one stator coil (slot) with a point.")
    warnings = []
    assigned: dict[int, str] = {}
    given: dict[int, float] = {}
    for p in pts:
        i = drawing.face_at(p.x, p.y)
        if i is None:
            raise ValueError(f"The {part} {p.role} point ({p.x:.3g}, {p.y:.3g}) lies in no closed region.")
        if i in assigned and assigned[i] != p.role:
            raise ValueError(f"Two roles for one region: {assigned[i]} and {p.role} ({p.x:.3g}, {p.y:.3g}).")
        assigned[i] = p.role
        if p.role == "magnet" and p.direction is not None:
            given[i] = float(p.direction)
    faces_idx, r_lo, r_hi = _part_faces(drawing, assigned, set(other_faces))
    polys = [drawing.faces[i] for i in faces_idx]
    sym = periodicity(polys)
    per_period = 2 if (part == "rotor" and consequent_pole) else 1
    wanted = poles if part == "rotor" else slots
    if wanted:
        if wanted % per_period:
            raise ValueError(f"{wanted} poles cannot be consequent poles (an even number is needed).")
        n = wanted // per_period
        if sym["full"] and n % sym["repeats"] and sym["repeats"] % n:
            warnings.append(f"The drawing repeats {sym['repeats']} times in 360°, which does not fit {wanted} "
                            f"{'poles' if part == 'rotor' else 'slots'}.")
    else:
        n = sym["repeats"]
    period = 360.0 / n
    sector = (sym["start"], sym["end"])
    axes = mirror_axes(polys, period, None if sym["full"] else sector)
    mirror = bool(axes)
    # roles (and given magnetisations) of the rotated and mirrored copies: an assigned face passes them on
    part_set = set(faces_idx)
    roles = dict(assigned)
    for i, role in assigned.items():
        rp = np.array(drawing.faces[i].representative_point().coords)
        for mirrored, img in ((False, rp), *(((True, _mirror_pts(rp, axes[0])),) if axes else ())):
            for k in range(n):
                q = _rot_pts(img, k * period)[0]
                j = drawing.face_at(*q)
                if j is not None and j in part_set and j not in roles:
                    roles[j] = role
    air = [i for i in faces_idx if i not in roles]
    twins = _congruent_air(drawing, roles, air)
    if twins:
        what = "poles" if part == "rotor" else "slots"
        warnings.append(f"{len(twins)} region{'s' if len(twins) > 1 else ''} of the {part} look like a marked "
                        f"{' / '.join(sorted({r for _, r in twins}))} region but get no role (air) – check the number "
                        f"of {what} (now {n * per_period if part == 'rotor' else n}) or mark them.")
    # the side of the air gap: more openings, magnets, slots near that surface of the ring
    if outer is None and part == "rotor" and "shaft" in assigned.values():
        outer = False  # a shaft: the rotor is inside (an outer rotor has the stator inside)
    if outer is None:
        gap_inside = _gap_inside(drawing, roles, air, r_lo, r_hi)
        outer = gap_inside if part == "rotor" else not gap_inside
    if not axes:
        warnings.append("No mirror axis found (asymmetric design): the axis is placed by the feature centroids.")
        axes = [_feature_axis(drawing, roles, part, period)]
    pitch = period / per_period
    unit = pitch / 2  # candidate axes every half pole / half slot pitch
    # a geometry that repeats more often than the poles (Halbach segments): every one of its mirror axes
    fine = 180.0 / sym["repeats"] if sym["full"] and sym["repeats"] > n and sym["repeats"] % n == 0 else unit
    cands = sorted({round((axes[0] + j * fine) % period, 9) for j in range(round(period / fine))})

    def directions(c, mirror=True):
        """Given magnetisations passed on to the magnets they map onto by the symmetries of the poles with the axis
        at ``c`` as a d-axis: turns by whole periods (alternating poles: reversed per pole) and (``mirror``) the
        mirror about it. Other geometric symmetries (e.g. between Halbach segments) say nothing about the
        magnetisation."""
        out = {}
        for i, d0 in given.items():
            rp = np.array(drawing.faces[i].representative_point().coords)
            for mirrored in (False, True) if mirror else (False,):
                img = _mirror_pts(rp, c) if mirrored else rp
                d1 = (2 * c - d0) if mirrored else d0
                for k in range(n):
                    j = drawing.face_at(*_rot_pts(img, k * period)[0])
                    if j is not None and roles.get(j) == "magnet" and j not in out:
                        out[j] = (d1 + k * period + (180.0 * k if per_period == 1 else 0.0)) % 360.0
        return out | {i: d % 360.0 for i, d in given.items()}

    # the axis from what was given (and its turned copies), not from its own mirror images
    best = max(cands, key=lambda c: _axis_score(drawing, roles, air, part, c, period, pitch,
                                                directions(c, mirror=False)))
    if swap_axis:
        best = (best + unit) % period
    det = Detection(part=part, faces=roles, air=air, repeats=n, period=period, full=sym["full"], sector=sector,
                    axis=best, rotation=pitch / 2 - best, outer=bool(outer), mirror=mirror, r_min=r_lo, r_max=r_hi,
                    directions=directions(best), warnings=warnings)
    if part == "rotor":
        det.poles = n * per_period  # checked by import_drawing (at least two, an even number)
    else:
        det.slots = n
    return det


def _congruent_air(drawing: Drawing, roles: dict[int, str], air: list[int]) -> list[tuple[int, str]]:
    """Air faces of the same area and radial extent as a face with a role other than iron and shaft – most likely
    a magnet or slot the symmetry did not reach: ``[(face, role)]``."""
    marked = []
    for i, role in roles.items():
        if role not in ("iron", "shaft"):
            f = drawing.faces[i]
            marked.append((role, f.area, *_radii(f)))
    out = []
    for i in air:
        f = drawing.faces[i]
        r0, r1 = _radii(f)
        tol = max(0.01, 2e-4 * r1)
        for role, area, m0, m1 in marked:
            if abs(f.area - area) <= 1e-3 * area and abs(r0 - m0) <= tol and abs(r1 - m1) <= tol:
                out.append((i, role))
                break
    return out


def _gap_inside(drawing, roles, air, r_lo, r_hi) -> bool:
    """True if the air gap is at the inner surface of the ring r_lo … r_hi: the band there holds more of what is no
    iron (openings, bridges, magnets, slots) than the band at the outer surface."""
    other = [drawing.faces[i] for i, r in roles.items() if r not in ("iron", "shaft")] + [drawing.faces[i]
                                                                                         for i in air]
    iron = [drawing.faces[i] for i, r in roles.items() if r == "iron"]
    lo = min(_radii(g)[0] for g in iron) if iron else r_lo
    if not other or r_hi - lo <= 0:
        return False
    w = 0.2 * (r_hi - lo)
    u = shapely.union_all(other)
    o = Point(0.0, 0.0)
    share = lambda a, b: u.intersection(o.buffer(b, 512).difference(o.buffer(a, 512))).area / (math.pi * (b * b - a * a))
    return share(lo, lo + w) > share(r_hi - w, r_hi)


def _feature_axis(drawing, roles, part, period) -> float:
    feats = [drawing.faces[i] for i, r in roles.items() if r in (("magnet", "coil") if part == "rotor" else ("coil",))]
    if not feats:
        return 0.0
    v = sum(np.array(f.centroid.coords[0]) * f.area for f in feats)
    return _ang(*v) % period


def _ang_dist(a: float, c: float, period: float) -> float:
    d = (a - c) % period
    return min(d, period - d)


def _axis_score(drawing, roles, air, part, c, period, pitch, dirs: dict[int, float]) -> float:
    """How well the axis at ``c`` (repeating every ``period``; poles / slots ``pitch`` wide) fits the d-axis
    (rotor) / slot axis (stator). ``dirs``: given magnetisations (face -> deg) if there are any."""
    faces = drawing.faces
    feat = lambda role: [faces[i] for i, r in roles.items() if r == role]
    window = lambda gs: sum(g.area for g in gs if _ang_dist(_ang(*g.centroid.coords[0]), c, period) < pitch / 4)
    if part == "stator":
        return window(feat("coil"))
    if dirs:  # given magnetisation: the d-axis is where it crosses the surface (largest radial component)
        n_axes = round(360.0 / pitch)
        total = 0.0
        for k in range(n_axes):
            a = c + k * pitch
            u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
            s = 0.0
            for i, d in dirs.items():
                g = faces[i]
                if _ang_dist(_ang(*g.centroid.coords[0]), a, 360.0) < pitch / 2:
                    s += g.area * (np.array([math.cos(math.radians(d)), math.sin(math.radians(d))]) @ u)
            total += abs(s)
        return total
    magnets, coils = feat("magnet"), feat("coil")
    if magnets:  # magnets on the d-axis – or, magnetised across it (spoke), between two d-axes
        total = sum(m.area for m in magnets)
        radial = sum(m.area * abs(_long_side_normal(m) @ (np.array(m.centroid.coords[0])
                                                          / np.hypot(*m.centroid.coords[0]))) for m in magnets) / total
        return window(magnets) if radial >= 0.5 else -window(magnets)
    rays = shapely.MultiLineString([[(0.0, 0.0), (_BIG * math.cos(math.radians(c + k * period)),
                                                  _BIG * math.sin(math.radians(c + k * period)))]
                                    for k in range(round(360.0 / period))])
    if coils:  # the pole body: solid iron from the yoke to the pole shoe; then the fewest coils (non-salient)
        iron = sum(g.intersection(rays).length for g in feat("iron"))
        return round(iron, 1) * 1e6 - window(coils)
    # reluctance rotor: the barriers are centred on the pole axis – the most air along it (all poles drawn)
    holes = [faces[i] for i in air] + feat("wedge")
    return sum(h.intersection(rays).length for h in holes if not h.contains(Point(0, 0)))


# ================================================================================================ building
def _canonical_pieces(drawing: Drawing, det: Detection, extra_dirs: dict[int, float]) -> tuple[list[dict], float]:
    """Pieces of one period in the parametric frame: faces that span less than a period whole (by their
    representative point), rings (iron, shaft, the centre) cut to the period. Returns (pieces, w0)."""
    period = det.period
    w0 = 0.0 if det.full else (det.sector[0] + det.rotation)
    win = _pie(w0, w0 + period)
    items = []  # (role, polygon, magnetisation)
    for i in [*det.faces, *det.air]:
        role = det.faces.get(i, "air")
        g = _rotate(drawing.faces[i], det.rotation)
        a = np.degrees(np.arctan2(*np.asarray(g.exterior.coords)[:, ::-1].T)) % 360.0
        spread = _arc_span(a)
        ring = g.contains(Point(0.0, 0.0)) or spread >= period * 0.999
        if ring:
            items += [(role, q, extra_dirs.get(i) if role == "magnet" else None)  # (e.g. Halbach segments: a
                      for q in shapely.get_parts(g.intersection(win))  # magnet a period wide)
                      if isinstance(q, Polygon) and q.area > 1e-9]
            continue
        # the period a piece belongs to: by its centroid (turns with the piece, unlike representative_point);
        # within 0.001° of a period edge counted to the next period, so that a piece centred on the edge (between two
        # poles; its copies differ by the chords of the drawing) lands in exactly one period
        c = g.centroid
        bucket = math.floor(((_ang(c.x, c.y) - w0) % 360.0 + 1e-3) / period)
        if bucket % round(360.0 / period):
            continue
        items.append((role, g, extra_dirs.get(i) if role == "magnet" else None))
    # both edges of the period alike, vertex for vertex: the copies fit together without seams or slivers
    edges = (w0, w0 + period)
    fixed = _same_edges({"all": [_snap_rays(g, edges) for _, g, _ in items]}, edges)["all"]
    out = []
    for (role, _, d), g in zip(items, fixed, strict=True):
        g = g if g.is_valid else shapely.make_valid(g)
        for q in shapely.get_parts(g):
            if isinstance(q, Polygon) and q.area > 1e-9:
                out.append({"role": role, **_poly_data(q)} | ({"dir": d} if role == "magnet" else {}))
    return out, w0


def _arc_span(a: np.ndarray) -> float:
    """Angular extent of a set of angles [deg] (the complement of their largest gap)."""
    s = np.sort(a % 360.0)
    gaps = np.diff(np.append(s, s[0] + 360.0))
    return 360.0 - float(gaps.max())


def _magnet_dirs(drawing: Drawing, det: Detection, pitch: float, mode: str = "normal") -> dict[int, float]:
    """Automatic magnetisation of every magnet face in the parametric frame (pole 0 north)."""
    dirs = {}
    for i, role in det.faces.items():
        if role != "magnet":
            continue
        g = _rotate(drawing.faces[i], det.rotation)
        c = g.representative_point()
        pole = math.floor((_ang(c.x, c.y) + 1e-9) / pitch)
        dirs[i] = auto_direction(g, (pole + 0.5) * pitch, pole % 2 == 0, det.outer, mode)
    return dirs


def build_rotor(drawing: Drawing, det: Detection, points: list[RegionPoint],
                magnetisation: str = "normal") -> ImportedRotor:
    if magnetisation not in MAGNETISATIONS:
        raise ValueError(f"magnetisation must be one of {', '.join(MAGNETISATIONS)}, not {magnetisation!r}.")
    if det.poles < 2 or det.poles % 2 or det.poles < det.repeats:
        raise ValueError(f"{det.poles} poles from {det.repeats} repeats of the drawing – give the pole count.")
    pitch = det.period / (det.poles // det.repeats)
    zp = det.poles // 2
    dirs = _magnet_dirs(drawing, det, pitch, magnetisation)
    # magnetisation given per magnet point (drawing frame; passed on to the copies): it says which poles are north –
    # if the first one points against the automatic direction, the rotor turns by a pole pitch (pole 0 north, as
    # the parametric rotors)
    if det.directions:
        i, d = next(iter(det.directions.items()))
        if abs(((d + det.rotation - dirs[i] + 180.0) % 360.0) - 180.0) > 90.0:
            det.rotation += pitch
            det.axis = (det.axis - pitch) % det.period
            dirs = _magnet_dirs(drawing, det, pitch, magnetisation)
    for i, d in det.directions.items():
        dirs[i] = (d + det.rotation) % 360.0
    pieces, w0 = _canonical_pieces(drawing, det, dirs)
    gap_faces = [_rotate(drawing.faces[i], det.rotation) for i, r in det.faces.items() if r in _SOLID["rotor"]]
    rr = [_radii(g) for g in gap_faces]
    r_gap = min(_r_inside(g) for g in gap_faces) if det.outer else max(r[1] for r in rr)
    if det.outer:  # the outside along the sector edge (0°)
        r_back = max(r[1] for r in rr)
    else:  # the shaft side: the bore of the lamination (0 with a solid shaft)
        r_back = min(_r_inside(_rotate(drawing.faces[i], det.rotation)) for i, r in det.faces.items() if r == "iron")
    data = {"kind": "rotor", "source": drawing.source, "zp": zp, "antiperiodic": det.poles == det.repeats,
            "magnetisation": magnetisation,
            "outer": det.outer, "r_gap": round(r_gap, 7), "r_back": round(r_back, 7), "period": det.period,
            "w0": w0, "pieces": pieces, "points": [p.to_dict() for p in points if p.part == "rotor"],
            "detected": {"poles": det.poles, "repeats": det.repeats, "axis_deg": det.axis, "mirror": det.mirror}}
    return ImportedRotor(data)


def build_stator(drawing: Drawing, det: Detection, points: list[RegionPoint]) -> ImportedStator:
    pieces, w0 = _canonical_pieces(drawing, det, {})
    q = det.slots
    pitch = 360.0 / q
    turned = {i: _rotate(drawing.faces[i], det.rotation) for i in det.faces}
    iron = [g for i, g in turned.items() if det.faces[i] == "iron"]
    rr = [_radii(g) for g in iron]
    side = "outer" if det.outer else "inner"
    r_gap = max(r[1] for r in rr) if det.outer else min(_r_inside(g) for g in iron)
    # the other side along the sector edge (a tooth centre at 0°)
    r_back = _ray_radius(iron, outermost=not det.outer)
    if r_back is None:
        r_back = min(r[0] for r in rr) if det.outer else max(r[1] for r in rr)
    # equivalent slot dimensions (mesh sizes, end-winding length, metrics)
    coil = [g for i, g in turned.items() if det.faces[i] == "coil"]
    slot_faces = coil + [_rotate(drawing.faces[i], det.rotation) for i in det.air] + \
        [g for i, g in turned.items() if det.faces[i] == "wedge"]
    dist = lambda r: (r_gap - r) if det.outer else (r - r_gap)
    d_slot = max(max(dist(r) for r in _radii(g)) for g in slot_faces)
    cd = [sorted(dist(r) for r in _radii(g)) for g in coil]
    h0 = max(0.0, min(c[0] for c in cd))
    h2 = max(1e-3, max(c[1] for c in cd) - h0)
    drawn = q if det.full else max(1, round((det.sector[1] - det.sector[0]) / pitch))  # slots in the drawing
    b1 = sum(g.area for g in coil) / drawn / h2  # mean slot width of the coil
    r_mid = r_gap + (-1 if det.outer else 1) * (h0 + h2 / 2)
    tooth = max(0.1, 2 * math.pi * r_mid / q - b1)
    ring = Point(0, 0).buffer(r_gap + (-0.05 if det.outer else 0.05), 2048).exterior
    iron_u = shapely.union_all(iron)
    on_iron = ring.intersection(iron_u).length / ring.length
    b0 = max(0.0, (1 - on_iron) * 2 * math.pi * r_gap / q)
    sp = {"side": side, "R_in": r_gap if not det.outer else r_back, "R_out": r_back if not det.outer else r_gap,
          "R_gap": r_gap, "N_slot": q, "alpha_STA": math.pi / q, "slot_depth": d_slot, "tooth_width": tooth,
          "B_s0": b0, "B_s1": b1, "B_s2": b1, "H_s0": h0, "H_s1": 0.0, "H_s2": h2, "R": 0.0,
          "slot_type": "parallel_tooth", "slot_bottom": "flat", "imported": True}
    data = {"kind": "stator", "source": drawing.source, "n_slot": q, "side": side, "r_gap": round(r_gap, 7),
            "r_back": round(r_back, 7), "period": pitch, "w0": w0, "pieces": pieces, "slot_params": sp,
            "points": [p.to_dict() for p in points if p.part == "stator"],
            "detected": {"slots": q, "axis_deg": det.axis, "mirror": det.mirror}}
    return ImportedStator(data)


class DxfImportError(ValueError):
    """The drawing cannot be imported as it is (open contours, no pole / slot symmetry). ``detections``: what was
    detected so far (part -> :class:`Detection`, for the preview), ``open_contours``: those of the drawing."""

    def __init__(self, message: str, detections: dict | None = None, open_contours: list[dict] | None = None):
        super().__init__(message)
        self.detections = detections or {}
        self.open_contours = open_contours or []


def _within(oc: dict, det: Detection) -> bool:
    r = math.hypot(oc["x"], oc["y"])
    tol = 1e-3 * max(1.0, det.r_max)
    return det.r_min - tol <= r <= det.r_max + tol


def _open_note(drawing: Drawing) -> str:
    return ("\nClose the open contours in the CAD drawing (or leave their layer out):\n"
            + "\n".join(f"• {oc['message']}" for oc in drawing.open_contours))


def import_problems(drawing: Drawing, detections: dict[str, Detection]) -> list[str]:
    """Why the detection is not plausible enough to import (empty: fine): open contours inside a part, fewer than two
    poles or an odd number, fewer than three slots."""
    out = []
    inside = [oc for oc in drawing.open_contours if any(_within(oc, d) for d in detections.values())]
    if inside:
        where = " and ".join(p for p, d in detections.items() if any(_within(oc, d) for oc in inside))
        out.append(f"The {where} drawing has open contours – a region whose outline does not close is no region (it "
                   "joins its neighbour), so the symmetry and the regions found are wrong:\n"
                   + "\n".join(f"• {oc['message']}" for oc in inside))
    rot, sta = detections.get("rotor"), detections.get("stator")
    if rot is not None:
        if rot.poles < 2:
            out.append(f"Only {rot.poles} pole found – the rotor drawing does not repeat in 360° (an open contour, a "
                       "missing or extra line?). Give the pole count if the design is asymmetric.")
        elif rot.poles % 2:
            out.append(f"The rotor drawing repeats {rot.repeats} times – an odd number of poles ({rot.poles}): give "
                       "the pole count or tick 'consequent pole'.")
    if sta is not None and sta.slots < 3:
        out.append(f"Only {sta.slots} slot{'s' if sta.slots != 1 else ''} found – the stator drawing does not "
                   "repeat in 360° (an open contour, a missing or extra line?). Give the slot count if the design is "
                   "asymmetric.")
    return out


def import_drawing(drawing: Drawing, part: str, points: list[RegionPoint], **overrides) -> dict:
    """Import ``part`` ("rotor", "stator" or "both") of a drawing: ``{"rotor": ImportedRotor | None, "stator": …,
    "detections": {part: Detection}, "warnings": [...]}``. ``overrides``: ``poles``, ``consequent_pole``,
    ``rotor_swap_axis``, ``rotor_outer`` (rotor outside the stator), ``magnetisation`` (``MAGNETISATIONS``: "normal",
    "parallel", "radial"); ``slots``, ``stator_swap_axis``. Raises :class:`DxfImportError` (a ``ValueError``) if the
    detection is not plausible (:func:`import_problems`), ``ValueError`` for wrong points or settings."""
    parts = PARTS if part == "both" else (part,)
    if any(p not in PARTS for p in parts):
        raise ValueError(f"part must be 'rotor', 'stator' or 'both', not {part!r}.")
    unknown = set(overrides) - {"poles", "consequent_pole", "rotor_swap_axis", "rotor_outer", "magnetisation",
                                "slots", "stator_swap_axis", "stator_outer"}
    if unknown:
        raise ValueError(f"Unknown import settings: {', '.join(sorted(unknown))}.")
    out: dict = {"rotor": None, "stator": None, "detections": {}, "warnings": list(drawing.warnings)}
    claimed = {}
    for pt in points:  # faces of the other part are not air of this one
        i = drawing.face_at(pt.x, pt.y)
        if i is not None:
            claimed.setdefault(pt.part, set()).add(i)
    outer = {"rotor": overrides.get("rotor_outer"), "stator": overrides.get("stator_outer")}
    if outer["rotor"] is not None and outer["stator"] is None:
        outer["stator"] = outer["rotor"]  # an outer rotor runs around a stator with slots outside
    for p in parts:
        other = claimed.get("stator" if p == "rotor" else "rotor", set())
        try:
            out["detections"][p] = detect(
                drawing, p, points, other_faces=other, poles=overrides.get("poles"), slots=overrides.get("slots"),
                consequent_pole=bool(overrides.get("consequent_pole")),
                swap_axis=bool(overrides.get(f"{p}_swap_axis")), outer=outer[p])
        except DxfImportError:
            raise
        except ValueError as e:  # e.g. a point in no closed region: the open contours are the likely cause
            if not drawing.open_contours:
                raise
            raise DxfImportError(f"{e}{_open_note(drawing)}", dict(out["detections"]), drawing.open_contours) from e
    dets = out["detections"]
    if len(dets) == 2 and outer["rotor"] is None:  # both: the rotor is the outer one if it lies further out
        r_out = dets["rotor"].r_min > dets["stator"].r_min
        dets["rotor"].outer = dets["stator"].outer = r_out
    problems = import_problems(drawing, dets)
    if problems:
        raise DxfImportError("\n".join(problems), dict(dets), drawing.open_contours)
    for p, det in dets.items():
        out["warnings"] += det.warnings
        out[p] = (build_rotor(drawing, det, points, overrides.get("magnetisation", "normal")) if p == "rotor"
                  else build_stator(drawing, det, points))
    if out["rotor"] is not None and out["stator"] is not None:
        r, st = out["rotor"], out["stator"]
        gap = (r.r_gap - st.r_gap) if r.outer else (st.r_gap - r.r_gap)
        if gap <= 0:
            raise ValueError("Rotor and stator overlap – there is no air gap between them.")
    return out


def import_dxf(path: str, part: str, points: list[RegionPoint] | list[dict], layers: list[str] | None = None,
               tolerance: float = 1e-3, **overrides) -> dict:
    """Read ``path`` and import ``part`` with ``points`` (:class:`RegionPoint` or their dicts; in mm, also for a
    drawing in other units – it is read in mm) – see :func:`import_drawing`."""
    pts = [p if isinstance(p, RegionPoint) else RegionPoint.from_dict(p) for p in points]
    return import_drawing(read_dxf(path, layers=layers, tolerance=tolerance), part, pts, **overrides)
