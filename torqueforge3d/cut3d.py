"""Cuts of the 3D view of a radial-flux machine (numpy / shapely, no Qt), as in the 3D field view of the axial-flux
machines: **axial** (the plane z = const), **circumferential** (the r–z half-plane θ = const) and **radial** (the
cylinder r = const). Every cut keeps one side (not inverted: below z, below θ, inside r); the surfaces are cut away
beyond every active cut (:func:`clip`) and every solid shows its face on each cut (:func:`faces`):

* a **prism** (a polygon of the cross-section over z0 … z1 – the bodies of the cross-section and the round parts of
  the frame) is cut exactly: the polygon itself on an axial cut, the radial intervals of the ray θ inside it × z0 … z1
  on a circumferential cut, the arcs of the circle r inside it × z0 … z1 on a radial cut;
* any other solid (end windings, the spiral coolant channel, bearing balls) is sliced from its closed triangle surface:
  the segments where the triangles cross the cut, joined into polygons in the cut's own coordinates.

The faces are triangulated finely enough (``h``) for a field coloured on them; a face of the housing around a spiral
channel leaves out the coolant (the channel has its own face).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

CUT_KEYS = ("z", "theta", "r")
EPS_DEG = 1e-7


@dataclass
class Solid:
    """A solid of the 3D view, for its faces on the cuts."""

    unit: int  # moving unit of the view (its item)
    color: tuple  # RGBA (unshaded)
    polygon: object = None  # a prism: its cross-section in place (x–y) over z0 … z1
    z0: float = 0.0
    z1: float = 0.0
    closed: np.ndarray | None = None  # else: its closed triangle surface (m, 3, 3)
    source: int = -1  # -1: a body of the cross-section (temperature: the FE field), else the index of its extra
    skew: float = 0.0  # rotor skew angle of the body [deg] (the FE field is looked up turned back)
    holed: bool = False  # the faces leave out the coolant
    coolant: bool = False


# ------------------------------------------------------------------------------------------------ coordinates
def coordinate(key: str, pts: np.ndarray) -> np.ndarray:
    """z [mm], θ [deg, 0 … 360] or r [mm] of points (…, 3)."""
    if key == "z":
        return pts[..., 2]
    if key == "r":
        return np.hypot(pts[..., 0], pts[..., 1])
    th = np.degrees(np.arctan2(pts[..., 1], pts[..., 0]))
    return np.mod(th + EPS_DEG, 360.0) - EPS_DEG


def kept(pts: np.ndarray, cuts: dict, skip: str | None = None) -> np.ndarray:
    """Points (n, 3) on the kept side of every cut (``cuts``: key -> (value, inverted)); ``skip``: a cut left out
    (its own face)."""
    keep = np.ones(len(pts), bool)
    for key, (value, inv) in cuts.items():
        if key == skip:
            continue
        below = coordinate(key, pts) <= value
        keep &= ~below if inv else below
    return keep


def clip(xyz: np.ndarray, corner: np.ndarray | None, cuts: dict, h: float, skip: str | None = None,
         full_circle: bool = False):
    """Triangles ``xyz`` (m, 3, 3) with values ``corner`` (m, 3, k) at their corners on the kept side of the cuts;
    triangles that a cut crosses are refined to ``h`` first (a clean cut edge) – with a θ cut of the full circle also
    those across θ = 0 (the other edge of the kept range). Returns (triangles, corner values, index of the original
    triangle)."""
    from torqueforge3d.afm.field3d import refine

    idx = np.arange(len(xyz))
    if not cuts or not len(xyz):
        return xyz, corner, idx
    cross = _crossed(xyz, cuts, skip, full_circle)
    # split only where a cut still runs through: the pieces beside it are whole on one side
    fine, c_fine, parent = refine(xyz[cross], None if corner is None else corner[cross], h,
                                  only=lambda t: _crossed(t, cuts, skip, full_circle) | _around_axis(t, cuts, skip))
    out = np.concatenate([xyz[~cross], fine])
    oc = None if corner is None else np.concatenate([corner[~cross], c_fine])
    oi = np.concatenate([idx[~cross], idx[cross][parent]])
    keep = kept(out.mean(axis=1), cuts, skip)
    return out[keep], (None if oc is None else oc[keep]), oi[keep]


def _crossed(xyz: np.ndarray, cuts: dict, skip: str | None, full_circle: bool) -> np.ndarray:
    """Which of the triangles a cut runs through."""
    cross = np.zeros(len(xyz), bool)
    for key, (value, _inv) in cuts.items():
        if key == skip:
            continue
        c = coordinate(key, xyz)
        if key == "theta":  # (a triangle across θ = 0 / 360 is not crossed by a cut in between)
            span = c.max(axis=1) - c.min(axis=1)
            cross |= (c.min(axis=1) < value) & (c.max(axis=1) > value) & (span < 180.0)
            if full_circle:
                signed = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
                cross |= (signed.min(axis=1) < 0) & (signed.max(axis=1) > 0) & (span >= 180.0)
        else:
            cross |= (c.min(axis=1) < value) & (c.max(axis=1) > value)
    return cross


def _around_axis(xyz: np.ndarray, cuts: dict, skip: str | None) -> np.ndarray:
    """With a θ cut: the triangles around the axis or across θ = 0, whose corners do not tell whether the cut runs
    through them."""
    if "theta" not in cuts or skip == "theta":
        return np.zeros(len(xyz), bool)
    c = coordinate("theta", xyz)
    return c.max(axis=1) - c.min(axis=1) >= 180.0


def clip_lines(seg: np.ndarray, cuts: dict) -> np.ndarray:
    """Segments (k, 2, 3) whose middle lies on the kept side."""
    if not cuts or not len(seg):
        return seg
    return seg[kept(seg.mean(axis=1), cuts)]


# ------------------------------------------------------------------------------------------------ faces
def _rects(intervals, z0: float, z1: float) -> list[Polygon]:
    return [box(a, z0, b, z1) for a, b in intervals if b - a > 1e-9]


def _crosses(poly, value: float, intervals) -> list:
    """The radial intervals of the ray θ = ``value`` where ``poly`` lies on both sides of it – not where only a wall
    of it lies on the ray (the side wall is the face there; two bodies on either side of it would both give the
    same face)."""
    t = math.radians(value)
    d = np.array([math.cos(t), math.sin(t)])
    n = np.array([-d[1], d[0]])
    out = []
    for a, b in intervals:
        m = 0.5 * (a + b) * d
        eps = max(1e-4 * (b - a), 1e-6)
        if poly.contains(shapely.Point(*(m + eps * n))) and poly.contains(shapely.Point(*(m - eps * n))):
            out.append((a, b))
    return out


def _prism_polygons(s: Solid, key: str, value: float) -> list[Polygon]:
    """The face of a prism on a cut, in the cut's coordinates (z: x–y; θ: (r, z); r: (arc length r·θ, z)) – only
    where the cut passes through the prism (not along a wall of it)."""
    poly = s.polygon
    if key == "z":
        if s.z0 < value < s.z1:
            return [poly]
        return []
    if not s.z0 < s.z1:
        return []
    if key == "theta":
        t = math.radians(value)
        far = 4.0 * max(abs(c) for c in poly.bounds) + 1.0
        inter = poly.intersection(LineString([(0.0, 0.0), (far * math.cos(t), far * math.sin(t))]))
        iv = []
        for g in getattr(inter, "geoms", [inter]):
            if g.geom_type == "LineString" and g.length > 1e-9:
                xy = np.asarray(g.coords)
                r = np.hypot(xy[:, 0], xy[:, 1])
                iv.append((float(r.min()), float(r.max())))
        return _rects(_crosses(poly, value, iv), s.z0, s.z1)
    # radial cut: the arcs of the circle inside the polygon
    if value <= 0:
        return []
    n = max(720, int(2 * math.pi * value / 0.5))
    a = np.linspace(0.0, 2 * math.pi, n + 1)
    circle = LineString(np.column_stack([value * np.cos(a), value * np.sin(a)]))
    inter = poly.intersection(circle)
    iv = []
    for g in getattr(inter, "geoms", [inter]):
        if g.geom_type == "LineString" and g.length > 1e-9:
            xy = np.asarray(g.coords)
            th = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
            mid = 0.5 * (th.min() + th.max())
            d = np.array([math.cos(mid), math.sin(mid)])
            eps = max(1e-6 * value, 1e-7)
            if poly.contains(shapely.Point(*((value + eps) * d))) and poly.contains(shapely.Point(*((value - eps) * d))):
                iv.append((value * float(th.min()), value * float(th.max())))
    return _merge_arcs(iv, value, s.z0, s.z1)


def _merge_arcs(iv, r: float, z0: float, z1: float) -> list[Polygon]:
    """Arc intervals (in arc length, possibly cut at the start of the circle) joined where they meet over 0 / 2π."""
    if not iv:
        return []
    full = 2 * math.pi * r
    iv = sorted(((a % full, a % full + (b - a)) for a, b in iv))
    merged = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) > 1 and merged[-1][1] >= full - 1e-6 and merged[0][0] <= 1e-6:
        merged[0] = [merged[-1][0] - full, merged[0][1]]
        merged.pop()
    return _rects([(a, min(b, a + full)) for a, b in merged], z0, z1)


def _slice_segments(tri: np.ndarray, key: str, value: float) -> np.ndarray:
    """Segments (k, 2, 3) where the triangles cross the cut surface (the full plane through the axis for θ)."""
    if key == "z":
        f = tri[..., 2] - value
    elif key == "r":
        f = np.hypot(tri[..., 0], tri[..., 1]) - value
    else:
        t = math.radians(value)
        f = -math.sin(t) * tri[..., 0] + math.cos(t) * tri[..., 1]
    pos = f > 0
    n_pos = pos.sum(axis=1)
    sel = (n_pos == 1) | (n_pos == 2)
    if not sel.any():
        return np.zeros((0, 2, 3))
    tri, f, pos = tri[sel], f[sel], pos[sel]
    # the lone corner (the one on its own side) and the two edges from it
    lone = np.where(pos.sum(axis=1) == 1, np.argmax(pos, axis=1), np.argmin(pos, axis=1))
    rows = np.arange(len(tri))
    pts = []
    for k in (1, 2):
        o = (lone + k) % 3
        a, b = tri[rows, lone], tri[rows, o]
        fa, fb = f[rows, lone], f[rows, o]
        # (the same point from both triangles of an edge: interpolate from the lexicographically smaller end)
        swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & ((a[:, 1] > b[:, 1]) | ((a[:, 1] == b[:, 1])
                                                                                     & (a[:, 2] > b[:, 2]))))
        p, q = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
        fp, fq = np.where(swap, fb, fa), np.where(swap, fa, fb)
        lam = fp / np.where(np.abs(fp - fq) < 1e-30, 1e-30, fp - fq)
        pts.append(p + lam[:, None] * (q - p))
    return np.stack(pts, axis=1)


def _to_plane(seg: np.ndarray, key: str, value: float) -> np.ndarray:
    """3D points (…, 3) on the cut to its 2D coordinates."""
    if key == "z":
        return seg[..., :2]
    if key == "theta":
        t = math.radians(value)
        return np.stack([math.cos(t) * seg[..., 0] + math.sin(t) * seg[..., 1], seg[..., 2]], axis=-1)
    th = np.arctan2(seg[..., 1], seg[..., 0])
    ref = math.atan2(float(np.mean(np.sin(th))), float(np.mean(np.cos(th))))
    th = ref + np.angle(np.exp(1j * (th - ref)))
    return np.stack([value * th, seg[..., 2]], axis=-1)


def _closed_polygons(s: Solid, key: str, value: float) -> list[Polygon]:
    seg = _slice_segments(s.closed, key, value)
    if not len(seg):
        return []
    xy = np.round(_to_plane(seg, key, value), 6)
    ok = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) > 1e-7
    lines = [LineString(p) for p in xy[ok]]
    if not lines:
        return []
    polys = list(shapely.polygonize(lines).geoms)
    out = []
    if polys:
        # (polygonize also yields a hole as a face of its own: the union fills it – the sliced solids have none)
        area = shapely.union_all([p for p in polys if p.area > 1e-9])
        out = [g for g in getattr(area, "geoms", [area]) if g.geom_type == "Polygon" and g.area > 1e-9]
    if key == "theta":  # the half-plane only
        half = box(0.0, -1e9, 1e9, 1e9)
        out = [g for p in out for g in getattr(p.intersection(half), "geoms", [p.intersection(half)])
               if g.geom_type == "Polygon" and g.area > 1e-9]
    return out


def solid_polygons(s: Solid, key: str, value: float) -> list[Polygon]:
    """The face of ``s`` on a cut, in the cut's 2D coordinates."""
    if s.polygon is not None:
        polys = _prism_polygons(s, key, value)
    elif s.closed is not None:
        polys = _closed_polygons(s, key, value)
    else:
        polys = []
    return [orient(p) for p in polys if not p.is_empty]


def _triangulate(polys, h: float) -> np.ndarray:
    from torqueforge3d.surface import CAP_LEVELS, _split4

    out = []
    for p in polys:
        p = shapely.segmentize(p, h)
        tri = np.array([np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(p).geoms])
        if not len(tri):
            continue
        tri = tri.reshape(-1, 3, 2)
        for _ in range(CAP_LEVELS + 1):
            long = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1) > 2 * h
            if not long.any():
                break
            tri = np.concatenate([tri[~long], _split4(tri[long])])
        out.append(tri)
    return np.concatenate(out) if out else np.zeros((0, 3, 2))


def _from_plane(tri2: np.ndarray, key: str, value: float) -> np.ndarray:
    a, b = tri2[..., 0], tri2[..., 1]
    if key == "z":
        return np.stack([a, b, np.full_like(a, value)], axis=-1)
    if key == "theta":
        t = math.radians(value)
        return np.stack([a * math.cos(t), a * math.sin(t), b], axis=-1)
    th = a / value
    return np.stack([value * np.cos(th), value * np.sin(th), b], axis=-1)


def faces(solids: list[Solid], cuts: dict, h: float, full_circle: bool = False) -> list[tuple[int, np.ndarray]]:
    """The faces of the ``solids`` on the active ``cuts``: (index of the solid, triangles (m, 3, 3)), on the kept
    side of the other cuts. ``full_circle``: the whole machine is shown – a θ cut then also opens it at θ = 0 (the
    other edge of the kept range), where the solids across that half-plane get a face too."""
    out = []
    planes = [(key, value) for key, (value, _inv) in cuts.items()]
    if full_circle and "theta" in cuts and 1e-6 < cuts["theta"][0] < 360.0 - 1e-6:
        planes.append(("theta", 0.0))
    for key, value in planes:
        polys = {i: solid_polygons(s, key, value) for i, s in enumerate(solids)}
        cool = [p for i, s in enumerate(solids) if s.coolant for p in polys[i]]
        cool_u = shapely.union_all(cool) if cool else None
        for i, s in enumerate(solids):
            ps = polys[i]
            if not ps:
                continue
            if s.holed and cool_u is not None:
                holes = cool_u
                if key == "r":  # (arc lengths of different turns: shifted copies by one circumference)
                    full = 2 * math.pi * value
                    holes = shapely.union_all([shapely.affinity.translate(cool_u, k * full, 0) for k in (-1, 0, 1)])
                ps = [g for p in ps for g in getattr(p.difference(holes), "geoms", [p.difference(holes)])
                      if g.geom_type == "Polygon" and g.area > 1e-9]
            tri2 = _triangulate(ps, h)
            if not len(tri2):
                continue
            tri = _from_plane(tri2, key, value)
            tri, _c, _i = clip(tri, None, cuts, h, skip=key, full_circle=full_circle)
            if len(tri):
                out.append((i, tri))
    return out

