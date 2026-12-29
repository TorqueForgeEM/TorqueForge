"""Polygon helpers of the geometry: boolean operations, rotation, rounding, interior points.

All geometry is in millimetres, angles in radians unless a name ends in ``_deg``.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polylabel, unary_union

EMPTY = Polygon()

# Intersections smaller than this [mm^2] are treated as touching, not overlapping.
OVERLAP_TOL = 1e-6


def mround(x: float) -> int:
    """Round half away from zero."""
    return int(math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1))


def _polygonal(geom: BaseGeometry) -> BaseGeometry:
    """Keep only the polygonal parts of a geometry (drops lines/points from degenerate booleans)."""
    if geom.is_empty:
        return Polygon()
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        parts = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        return unary_union(parts) if parts else Polygon()
    return Polygon()


def polygon(x, y) -> BaseGeometry:
    """Build a polygon from vertex arrays like ``polyshape(x, y)`` (self-intersections are repaired)."""
    pts = np.column_stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()])
    if len(pts) < 3:
        return Polygon()
    p = Polygon(pts)
    if not p.is_valid:
        p = shapely.make_valid(p)
    return _polygonal(p)


# Snap grid [mm] for merging rotated copies whose shared edges differ by ~1e-14 and would
# otherwise remain as seams.
GRID = 1e-6


def union(*geoms: BaseGeometry, grid_size: float | None = None) -> BaseGeometry:
    parts = [g for g in geoms if g is not None and not g.is_empty]
    if not parts:
        return Polygon()
    if len(parts) == 1:
        return parts[0]
    return _without_slivers(_polygonal(shapely.union_all(parts, grid_size=grid_size)))


SLIVER_WIDTH = 0.01  # [mm] pieces thinner than this (mean width 2·area/perimeter) are cut-out artefacts


def _without_slivers(geom: BaseGeometry) -> BaseGeometry:
    """Drop hair-thin pieces: cutting a shape out along an arc that is discretised differently (e.g. magnets
    from a lamination of the same outer radius) leaves slivers between the two polygonal arcs."""
    if not isinstance(geom, MultiPolygon):
        return geom
    keep = [p for p in geom.geoms if 2 * p.area / max(p.length, 1e-12) >= SLIVER_WIDTH]
    if len(keep) == len(geom.geoms):
        return geom
    return MultiPolygon(keep) if len(keep) > 1 else (keep[0] if keep else Polygon())


def subtract(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    if a.is_empty or b.is_empty:
        return a
    return _without_slivers(_polygonal(a.difference(b)))


def intersect(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    if a.is_empty or b.is_empty:
        return Polygon()
    return _polygonal(a.intersection(b))


def rotate(g: BaseGeometry, angle_deg: float) -> BaseGeometry:
    """Rotate counter-clockwise about the origin."""
    return g if g.is_empty else affinity.rotate(g, angle_deg, origin=(0.0, 0.0))


def mirror_x_axis(g: BaseGeometry) -> BaseGeometry:
    """Mirror across the x-axis (y -> -y)."""
    return g if g.is_empty else affinity.scale(g, 1.0, -1.0, origin=(0.0, 0.0))


def reflect_about_line(g: BaseGeometry, theta: float) -> BaseGeometry:
    """Reflect across the line through the origin at angle ``theta``."""
    if g.is_empty:
        return g
    c, s = math.cos(2 * theta), math.sin(2 * theta)
    return _polygonal(affinity.affine_transform(g, [c, s, s, -c, 0.0, 0.0]))


def regions(g: BaseGeometry) -> list[Polygon]:
    """Split into connected polygons."""
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in g.geoms if isinstance(p, Polygon) and not p.is_empty]


def disk(r: float, n: int = 360) -> BaseGeometry:
    th = np.linspace(0.0, 2 * np.pi, n + 1)[:-1]
    return polygon(r * np.cos(th), r * np.sin(th))


def annulus(r_in: float, r_out: float, n: int = 360) -> BaseGeometry:
    return subtract(disk(r_out, n), disk(r_in, n))


def arc_points(span: float, minimum: int, max_step_deg: float = 1.5) -> int:
    """Points of a polygonal arc over ``span`` [rad]: at least ``minimum``, chords of at most ``max_step_deg`` (wide
    arcs of rotors with few poles: their chords stay close to the exact arcs of the FEMM model)."""
    return max(minimum, math.ceil(math.degrees(abs(span)) / max_step_deg) + 1)


def annular_sector(r_in: float, r_out: float, th0: float, th1: float, n: int) -> BaseGeometry:
    """Ring sector between ``th0`` and ``th1``: outer arc forward, inner arc back."""
    th = np.linspace(th0, th1, n)
    return polygon(
        np.concatenate([r_out * np.cos(th), r_in * np.cos(th[::-1])]),
        np.concatenate([r_out * np.sin(th), r_in * np.sin(th[::-1])]),
    )


def has_overlap(geoms: list[BaseGeometry], tol: float = OVERLAP_TOL) -> bool:
    """True if any two geometries share area (touching boundaries are fine)."""
    geoms = [g for g in geoms if not g.is_empty]
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            if geoms[i].intersection(geoms[j]).area > tol:
                return True
    return False


def overlap_pairs(named: dict[str, BaseGeometry], tol: float = OVERLAP_TOL) -> list[tuple[str, str, BaseGeometry]]:
    """The pairs of ``named`` geometries that share area: ``(name, name, intersection)``, largest overlap first."""
    items = [(k, g) for k, g in named.items() if g is not None and not g.is_empty]
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            cut = items[i][1].intersection(items[j][1])
            if cut.area > tol:
                out.append((items[i][0], items[j][0], cut))
    return sorted(out, key=lambda t: -t[2].area)


def interior_point(g: BaseGeometry) -> tuple[float, float]:
    """Point strictly inside ``g`` with maximum clearance to its boundary (FEMM block-label seed).

    The pole of inaccessibility.
    Returns ``(nan, nan)`` for empty geometry.
    """
    best, best_d = None, -1.0
    for p in regions(g):
        if p.area <= 0:
            continue
        minx, miny, maxx, maxy = p.bounds
        tol = max(1e-4, 1e-3 * min(maxx - minx, maxy - miny))
        pt = polylabel(p, tolerance=tol)
        if not p.contains(pt):
            pt = p.representative_point()
        d = p.boundary.distance(pt)
        if d > best_d:
            best, best_d = pt, d
    if best is None:
        return (math.nan, math.nan)
    return (best.x, best.y)


def to_point(xy) -> Point:
    return Point(float(xy[0]), float(xy[1]))
