"""Rotor position in the 3D model: the rotor regions turned and wrapped into the modelled sector.

The 2D model draws the rotor at 0° and turns it inside FEMM's air-gap element (``FemmModel.rotor_angle_deg``). The
3D model has no such element, so the rotor regions themselves are turned. In a sector model the part that leaves the
sector on one side re-enters on the other (rotated back by the sector angle) – with the opposite polarity in an
anti-periodic sector: magnetisation + 180°, field-coil current reversed. Stator and AGE bands stay.

Cut points on the sector sides become corners; a cut point on a chord of a discretised circle is moved onto the
circle (both neighbours of the cut share the chord, so they move it identically) so that the cut meets the corners
of the bands and arcs exactly.
"""

from __future__ import annotations

import math
import re

import numpy as np
import shapely
import shapely.affinity
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon

from .layout import ROTOR, Region2D, node_key


def _wedge(a_deg: float, b_deg: float, radius: float) -> Polygon:
    n = max(2, math.ceil(abs(b_deg - a_deg) / 2.0))
    pts = [(0.0, 0.0)] + [(radius * math.cos(math.radians(a_deg + (b_deg - a_deg) * k / n)),
                           radius * math.sin(math.radians(a_deg + (b_deg - a_deg) * k / n))) for k in range(n + 1)]
    return Polygon(pts)


def _polys(g) -> list[Polygon]:
    if isinstance(g, Polygon):
        return [g] if g.area > 1e-9 else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if p.area > 1e-9]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 1e-9]


def _on_ray(p, ang_deg: float, tol: float = 1e-7) -> bool:
    a = math.radians(ang_deg)
    return abs(-math.sin(a) * p[0] + math.cos(a) * p[1]) < tol and math.cos(a) * p[0] + math.sin(a) * p[1] > 0


def _snap_ring(coords, rays) -> list:
    """A cut point (on a sector side) whose neighbour on one side starts a circle around the origin (that neighbour
    and the next point have the same radius): moved onto that circle. Both regions next to the cut share the chord,
    so they move the point identically."""
    pts = list(coords)[:-1]
    n = len(pts)
    out = list(pts)
    for i, p in enumerate(pts):
        ray = next((a for a in rays if _on_ray(p, a)), None)
        if ray is None:
            continue
        rp = math.hypot(*p)
        for d in (-1, 1):
            q1, q2 = pts[(i + d) % n], pts[(i + 2 * d) % n]
            if _on_ray(q1, ray):
                continue
            r1, r2 = math.hypot(*q1), math.hypot(*q2)
            if abs(r1 - r2) < 1e-9 * r1 and 0 < abs(rp - r1) < 1e-3 * r1:
                out[i] = (r1 * math.cos(math.radians(ray)), r1 * math.sin(math.radians(ray)))
                break
    return [*out, out[0]]


def _unify_rays(polys: list[Polygon], theta: float) -> list[Polygon]:
    """The points on the two sector sides at (nearly) the same radius get exactly the same radius, so that both
    sides carry the same nodes (periodic partners): a cut snapped onto a circle on one side but not on the other
    (its neighbours differ) would otherwise leave the sides unmatched."""
    rad = {0.0: set(), theta: set()}
    for poly in polys:
        for ring in (poly.exterior, *poly.interiors):
            for p in ring.coords:
                for a, found in rad.items():
                    if _on_ray(p, a, 1e-6):
                        found.add(math.hypot(*p))
    canon: dict[tuple[float, float], float] = {}
    # a node on one side without an exact partner on the other: paired with the nearest such node within the
    # tolerance of the snap onto a circle (_snap_ring, 1e-3·r) – the snap may have moved only one of them
    # (preferably another such node; else the nearest node there, which the lone one then joins)
    for a, b in ((0.0, theta), (theta, 0.0)):
        lone_b = [r for r in rad[b] if not any(abs(r - q) < 1e-9 for q in rad[a])]
        for r in sorted(rad[a]):
            if any(abs(r - q) < 1e-9 for q in rad[b]) or (a, r) in canon:
                continue
            near = [q for q in rad[b] if abs(r - q) < 1e-3 * max(r, q)]
            if not near:
                continue
            q = min(near, key=lambda x: (x not in lone_b, abs(x - r)))
            if q in lone_b:  # two lone nodes: both onto the larger radius (the circle the snap chose)
                canon[(a, r)] = canon[(b, q)] = max(r, canon.get((b, q), q))
            else:  # q has its partner on side a already: the lone node joins it there
                canon[(a, r)] = q
    if not canon:
        return polys

    def fix(coords):
        out = []
        for p in coords:
            for a in rad:
                r = math.hypot(*p)
                if (a, r) in canon and _on_ray(p, a, 1e-6):
                    rc = canon[(a, r)]
                    p = (rc * math.cos(math.radians(a)), rc * math.sin(math.radians(a)))
                    break
            out.append(p)
        return out

    return [Polygon(fix(q.exterior.coords), [fix(h.coords) for h in q.interiors]) for q in polys]


def _snap(poly: Polygon, rays) -> Polygon:
    return Polygon(_snap_ring(poly.exterior.coords, rays), [_snap_ring(h.coords, rays) for h in poly.interiors])


CORNER_TOL = 1e-5  # [mm] a point of a turned piece this close to a turned corner is that corner (two rotation paths)


def turn_magdir(magdir, rot_deg: float, flip: bool):
    """Magnetisation direction of a magnet turned by ``rot_deg`` (``flip``: reversed)."""
    add = rot_deg + (180.0 if flip else 0.0)
    if isinstance(magdir, int | float):
        return float(magdir) + add
    expr = re.sub(r"\btheta\b", f"(theta-({rot_deg:.12g}))", str(magdir))
    return f"({expr})+({add:.12g})"


def _flip_material(material: str, flip: bool) -> str:
    if flip and material.startswith("Field ") and material[-1] in "+-":
        return material[:-1] + ("-" if material[-1] == "+" else "+")
    return material


def rotate_rotor(regs: list[Region2D], corners: set, angle_deg: float, symmetry) -> tuple[list[Region2D], set]:
    """Regions and corners with the rotor turned by ``angle_deg`` (mechanical, counter-clockwise)."""
    theta = symmetry.angle_deg
    full = theta >= 360.0 - 1e-9
    anti = symmetry.kind == "antiperiodic"
    k = 0 if full else math.floor(angle_deg / theta + 1e-12)
    beta = angle_deg % 360.0 if full else angle_deg - k * theta
    flip0 = anti and k % 2 == 1
    rotor = [r for r in regs if r.part == ROTOR]
    others = [r for r in regs if r.part != ROTOR]
    rotor_keys = {node_key(p) for r in rotor for ring in (r.polygon.exterior, *r.polygon.interiors) for p in ring.coords}
    other_keys = {node_key(p) for r in others for ring in (r.polygon.exterior, *r.polygon.interiors)
                  for p in ring.coords}
    new_corners = {c for c in corners if c in other_keys or c not in rotor_keys}
    rotor_corners = [c for c in corners if c in rotor_keys]
    radius = 10 * max(math.hypot(*p) for r in regs for p in r.polygon.exterior.coords)
    rays = [] if full else [0.0, theta]
    out = list(others)
    pieces: list[tuple[Region2D, Polygon, float, bool]] = []  # source, polygon, rotation, flipped
    for r in rotor:
        q = shapely.affinity.rotate(r.polygon, beta, origin=(0, 0)) if beta else r.polygon
        if full or not beta:
            pieces += [(r, q, beta, flip0)]
            continue
        pieces += [(r, p, beta, flip0) for p in _polys(q.intersection(_wedge(0.0, theta, radius)))]
        back = q.intersection(_wedge(theta, theta + beta, radius))
        pieces += [(r, shapely.affinity.rotate(p, -theta, origin=(0, 0)), beta - theta, flip0 ^ anti)
                   for p in _polys(back)]
    if rays:
        snapped = _unify_rays([_snap(poly, rays) for _, poly, _, _ in pieces], theta)
        # a cut moved onto a point of the circle coincides with it: no zero-length edges
        snapped = [shapely.remove_repeated_points(q, tolerance=1e-9) for q in snapped]
        pieces = [(src, poly, rot, flip) for (src, _, rot, flip), poly in zip(pieces, snapped, strict=True)]
    trees = {}
    for src, poly, rot, flip in pieces:
        out.append(Region2D(0, ROTOR, _flip_material(src.material, flip), src.group,
                            turn_magdir(src.magdir, rot, flip) if src.material == "Magnet" or src.magdir else src.magdir,
                            poly, src.mesh_size))
        if rot not in trees:  # the corners turned as this piece: matched by distance (two rotation paths differ by
            c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))  # rounding, a key could fall either side)
            trees[rot] = cKDTree(np.array([(x * c - y * s, x * s + y * c) for x, y in rotor_corners]).reshape(-1, 2))                 if rotor_corners else None
        tree = trees[rot]
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)
            near = tree.query(xy, distance_upper_bound=CORNER_TOL)[0] <= CORNER_TOL if tree is not None else                 np.zeros(len(xy), dtype=bool)
            for p, hit in zip(ring.coords, near, strict=True):
                if hit or any(_on_ray(p, a, 1e-6) for a in rays):
                    new_corners.add(node_key(p))
    # renumber: the index is the position in the list (as regions_2d does)
    out = [Region2D(i, r.part, r.material, r.group, r.magdir, r.polygon, r.mesh_size) for i, r in enumerate(out)]
    return out, new_corners
