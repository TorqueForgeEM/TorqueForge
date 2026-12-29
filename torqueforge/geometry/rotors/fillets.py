"""Corner radii of the rotor lamination: the corners of the cut-outs (barriers, magnet pockets, notches) are rounded
with the radius ``r_fillet``. Salient field-wound poles have their two corners drawn with their own radii instead:
``line_fillet`` under the pole shoe, ``flank_fillet`` at the pole root (exact tangent arcs, used by the builders).

The rounding is a morphological opening (erode, then dilate by the radius) of all cut-outs together with everything
outside the lamination (air gap, shaft side, the space beyond the cut lines of a sector): a convex corner of a
cut-out – a concave, notch-like corner of the iron, where the centrifugal stresses concentrate – becomes an arc of
the radius, the iron gains the corner. Corners where a cut-out opens into the air gap, a sector edge or the shaft
are not corners of that union and stay as they are. Every region inside a cut-out (magnet, barrier air, coil, …)
is clipped by the rounded cut-out, so the regions keep fitting exactly into the lamination.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import shapely
from shapely.geometry import box

from ..shapes import _polygonal as _poly
from ..shapes import interior_point, regions, subtract, union

FILLET_KEY = "r_fillet"
SOLID_KEYS = ("iron", "shaft")  # every other region of a rotor lies in a cut-out of the lamination
MIN_KEPT = 0.7  # a region that keeps less of its area is too thin for the radius
SURFACE_BAND = 0.05  # [mm] corners this close to the rotor surface are artefacts (hairline slivers at the gap)
GRID = 1e-9  # [mm] precision grid of the rounding (far below the 1e-6 mm node matching of the FEMM sketch)
WINDING_SPACE = ("coil_left", "coil_right", "separator_left", "separator_right", "air")  # between salient poles
ARC_SEGMENTS = 12  # straight pieces of the arc of a pole corner radius


def _snapped(polys: dict) -> dict:
    # on a 1 pm grid: the arcs of neighbouring regions are discretised differently, nearly coincident edges would
    # break the overlay operations (the change is far below any drawing or mesh size)
    return {k: (shapely.set_precision(g, GRID) if g is not None and not g.is_empty else g) for k, g in polys.items()}


def _cut_keys(polys: dict) -> list[str]:
    # the winding space of a salient pole has its own two radii (pole_corners), r_c rounds only what lies in the
    # lamination (the magnet pockets of a hybrid rotor)
    skip = WINDING_SPACE if "coil_left" in polys else ()
    return [k for k, g in polys.items() if k not in SOLID_KEYS and k not in skip and g is not None and not g.is_empty]


def _arc(start, end, center, n: int = ARC_SEGMENTS) -> list[tuple[float, float]]:
    """Points of the short arc around ``center`` from ``start`` to ``end``, both included (exactly)."""
    c = np.asarray(center, float)
    a0 = math.atan2(start[1] - c[1], start[0] - c[0])
    a1 = math.atan2(end[1] - c[1], end[0] - c[0])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    r = math.hypot(start[0] - c[0], start[1] - c[1])
    inner = [(c[0] + r * math.cos(a0 + da * i / n), c[1] + r * math.sin(a0 + da * i / n)) for i in range(1, n)]
    return [(float(start[0]), float(start[1])), *inner, (float(end[0]), float(end[1]))]


def line_fillet(corner, a, b, r: float):
    """Arc of radius ``r`` between the straight edges ``corner``–``a`` and ``corner``–``b``.
    Returns ``(points from the a side to the b side, centre, tangent length along the edges)``."""
    v = np.asarray(corner, float)
    if r <= 0:
        return [(float(v[0]), float(v[1]))], (float(v[0]), float(v[1])), 0.0
    e1, e2 = np.asarray(a, float) - v, np.asarray(b, float) - v
    e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
    half = math.acos(max(-1.0, min(1.0, float(e1 @ e2)))) / 2
    t = r / math.tan(half)
    bisector = (e1 + e2) / np.linalg.norm(e1 + e2)
    c = v + bisector * r / math.sin(half)
    return _arc(v + t * e1, v + t * e2, c), (float(c[0]), float(c[1])), t


def flank_fillet(corner, along, towards_air, r_circle: float, r: float, air_outside: bool):
    """Arc of radius ``r`` between a straight pole flank and the yoke circle ``r_circle`` around the origin.
    ``corner``: where the flank meets the circle, ``along``: unit vector up the flank, ``towards_air``: unit normal
    of the flank on the air side, ``air_outside``: the air lies outside the circle (inner rotor).
    Returns ``(points from the circle to the flank, centre, tangent length along the flank)``."""
    v = np.asarray(corner, float)
    if r <= 0:
        return [(float(v[0]), float(v[1]))], (float(v[0]), float(v[1])), 0.0
    u, n = np.asarray(along, float), np.asarray(towards_air, float)
    r_c = r_circle + r if air_outside else r_circle - r
    q = v + r * n
    b, disc = float(q @ u), float(q @ u) ** 2 - (float(q @ q) - r_c**2)
    roots = [] if disc < 0 or r_c <= 0 else [s for s in (-b - math.sqrt(disc), -b + math.sqrt(disc)) if s >= -1e-9]
    if not roots:
        raise ValueError(f"Pole root radius r_pr = {r:g} mm does not fit between the pole flank and the yoke.")
    s = min(roots)
    c = q + s * u
    return _arc(c * r_circle / r_c, v + s * u, c), (float(c[0]), float(c[1])), s


def radius_dims(symbol: str, r: float, center, corner, transform: Callable) -> list[dict]:
    """Dimension of a pole corner radius (``transform``: its frame → machine frame); r = 0 marks the sharp corner."""
    if r <= 0:
        return [{"kind": "callout", "text": f"{symbol} = 0: sharp corner", "p1": transform(corner)}]
    # the leader runs from the arc centre through the middle of the arc, towards the corner
    d = np.asarray(corner, float) - np.asarray(center, float)
    on_arc = np.asarray(center, float) + r * d / np.linalg.norm(d)
    return [{"kind": "radius", "text": f"{symbol} = {r:g} mm", "center": transform(center), "p2": transform(on_arc)}]


def corner_pieces(polys: dict, radius: float):
    """The corners of the cut-outs of ``polys`` (best the full machine: no sector cut lines) that the rounding with
    ``radius`` gives to the iron."""
    polys = _snapped(polys)
    cut_keys = _cut_keys(polys)
    iron = polys.get("iron")
    if not cut_keys or iron is None:
        return shapely.Polygon()
    cutouts = union(*(polys[k] for k in cut_keys))
    footprint = union(iron, polys.get("shaft"), cutouts)
    x0, y0, x1, y1 = footprint.bounds
    m = 10 * radius + 1.0
    outside = subtract(box(x0 - m, y0 - m, x1 + m, y1 + m), footprint)
    opened = union(cutouts, outside).buffer(-radius, quad_segs=16).buffer(radius, quad_segs=16)
    rounded = _poly(shapely.intersection(shapely.set_precision(opened, GRID), cutouts, grid_size=GRID))
    taken = _poly(shapely.difference(cutouts, rounded, grid_size=GRID))
    corner = (1 - math.pi / 4) * radius**2  # area cut off one right-angled corner
    # a corner joins the iron along an edge and lies inside the rotor; pieces far smaller than a corner, pieces on
    # the rotor surface (discretised arcs of magnet and iron at the air gap) and pieces that touch the iron only at
    # a point or not at all (behind a thin channel – they would become islands) stay with their region
    near_out = outside.buffer(SURFACE_BAND)
    iron_edge = iron.boundary.buffer(1e-6)  # the edges of a corner and the iron are only nearly collinear
    joins = lambda q: (q.area > 0.01 * corner and not q.intersects(near_out)
                       and q.boundary.intersection(iron_edge).length > 1e-3)
    # not shapes.union: at some radii a corner keeps a hairline tail along its edge (zero area, up to the full edge
    # long), its sliver filter would take the whole corner for a sliver and the corner would stay sharp
    return _poly(shapely.union_all([q for q in regions(taken) if joins(q)]))


def round_corners(polys: dict, radius: float, reference: dict | None = None) -> dict:
    """``polys`` with the cut-out corners rounded by ``radius`` [mm] (see the module docstring). The corners are
    found on ``reference`` (the full rotor; default: ``polys`` themselves) and cut out of the regions of ``polys``."""
    if radius <= 0:
        return polys
    polys = _snapped(polys)
    cut_keys = _cut_keys(polys)
    cut_off = corner_pieces(reference if reference is not None else polys, radius)
    if not cut_keys or cut_off.is_empty or polys.get("iron") is None:
        return polys
    out = dict(polys)
    for k in cut_keys:
        out[k] = _poly(shapely.difference(polys[k], cut_off, grid_size=GRID))
    gained = _poly(shapely.intersection(cut_off, union(*(polys[k] for k in cut_keys)), grid_size=GRID))
    out["iron"] = _poly(shapely.union(polys["iron"], gained, grid_size=GRID))
    for k in cut_keys:
        if out[k].area < MIN_KEPT * polys[k].area:
            raise ValueError(f"Corner radius r_c = {radius:g} mm is too large for the rotor's '{k.replace('_', ' ')}' "
                             f"(keeps only {100 * out[k].area / polys[k].area:.0f} % of its area) – use a smaller radius.")
    return out


def _update_points(para: dict, polys: dict) -> None:
    """Region seed points that fell outside their (clipped) region move inside it."""
    pts = para.get("region_points")
    if not isinstance(pts, dict):
        return
    from shapely.geometry import Point

    for k, pt in list(pts.items()):
        g = polys.get(k)
        if g is None or g.is_empty or not (isinstance(pt, tuple) and len(pt) == 2):
            continue
        if not g.contains(Point(pt)):
            pts[k] = interior_point(g)


def with_fillets(build: Callable) -> Callable:
    """A rotor builder that rounds the cut-out corners with ``geom["r_fillet"]`` (no change for 0 or missing)."""

    def build_rounded(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
        polys, para, valid = build(geom, num_poles, rotate_deg)
        r = float(geom.get(FILLET_KEY) or 0.0)
        if r > 0:
            n_all = 2 * int(geom.get("Zp", 1))
            # the corners from the full rotor: a sector's cut lines would count as corners or hide real ones
            full = build(geom, n_all, rotate_deg)[0] if num_poles < n_all else None
            polys = round_corners(polys, r, full)
            _update_points(para, polys)
        return polys, para, valid

    build_rounded.__wrapped__ = build
    return build_rounded
