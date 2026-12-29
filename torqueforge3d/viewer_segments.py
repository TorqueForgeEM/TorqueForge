"""Magnet segmentation for the 3D view (display only – the layout, the CAD model and the FEM model keep whole magnets).

Every magnet piece of the drawing is split into ``n_width`` equal strips across its width, as the magnet-loss model
does it (:mod:`torqueforge.femm.magnet_losses`): pieces drawn in layers across their thickness are joined, a magnet
cut by the sector edges is joined with its other half (turned by the sector angle), and a piece that fills an annular
sector (a magnet on a circle) is split by angle, the others along the long side of their minimum rotated rectangle.
The strips of a region of the cross-section are its intersections with these strips, separated by a small gap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon

from torqueforge.femm.magnet_losses import across_edge, join_stacked, piece_directions

MAGNET = "Magnet"


@dataclass
class MagnetStrip:
    """One strip of a magnet region (2D, frame of the modelled sector)."""

    polygon: Polygon
    piece: int  # magnet piece of the modelled sector (the two halves of a cut magnet share one)
    strip: int  # 0 … n_width − 1 across the width
    piece_center: np.ndarray  # (2,) centroid of the whole piece, seen from this region (a cut half: turned back)
    center: np.ndarray  # (2,) centroid of the whole strip of the piece, seen from this region
    whole: Polygon | None = None  # the whole piece, seen from this region (a cut half: turned back)


@dataclass
class _Piece:
    shape: Polygon  # whole piece, in its own frame
    members: list[tuple[int, float]] = field(default_factory=list)  # (index of the original piece, rotation [deg])


def _polygons(g) -> list[Polygon]:
    if isinstance(g, Polygon):
        return [g] if not g.is_empty and g.area > 1e-12 else []
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 1e-12]


def _valid(p: Polygon) -> Polygon:
    p = p if p.is_valid else p.buffer(0)
    return p if p.geom_type == "Polygon" else p.convex_hull


def _pieces(model2d, magnets: list[Polygon]) -> tuple[list[_Piece], list[tuple[int, float]]]:
    """Joined magnet pieces of the modelled sector and, for every magnet region, its piece and the rotation [deg]
    that turns the region into the frame of the piece (a cut half on the start edge: the sector angle)."""
    polys = [_valid(Polygon(p)) for p in getattr(model2d, "magnet_pieces", ()) or ()]
    if not polys:
        polys = [_valid(p) for p in magnets]
    polys, _ = join_stacked(polys, np.arange(len(polys)))
    polys = [_valid(p) for p in polys]
    # cut magnets: a piece on the end edge (θ) continues with a piece on the start edge (0) turned by θ
    sym = model2d.symmetry
    theta = sym.angle_deg
    pieces = [_Piece(p, [(i, 0.0)]) for i, p in enumerate(polys)]
    owner = list(range(len(polys)))  # piece -> the piece it is joined to
    if sym.kind != "full":
        dirs = piece_directions(model2d, polys)  # whole segments touching at the edge stay apart (Halbach)
        for j, pj in enumerate(polys):
            turned = affinity.rotate(pj, theta, origin=(0, 0))
            for i, pi in enumerate(polys):
                if i == j or owner[i] != i or owner[j] != j:
                    continue
                if (pi.boundary.intersection(turned.boundary).length > 1e-3 * max(pi.length, 1e-9)
                        and across_edge(model2d, polys, i, j, dirs)):
                    owner[j] = i
                    pieces[i].shape = _valid(shapely.union_all([pieces[i].shape, turned]).buffer(0))
                    pieces[i].members.append((j, theta))
                    break
    keep = sorted(set(owner))
    renum = {p: k for k, p in enumerate(keep)}
    rotation = {j: rot for p in keep for j, rot in pieces[p].members}
    # every magnet region belongs to the (original) piece that contains it, else the nearest one
    region_piece = []
    for m in magnets:
        pt = m.representative_point()
        k = min(range(len(polys)), key=lambda i: (not polys[i].buffer(1e-6).contains(pt), polys[i].distance(pt)))
        region_piece.append((renum[owner[k]], rotation.get(k, 0.0)))
    return [pieces[p] for p in keep], region_piece


def _strip_cutters(shape: Polygon, n: int, gap: float) -> list[Polygon]:
    """``n`` polygons that cut ``shape`` into equal strips across its width, ``gap`` [mm] apart (at most a quarter of
    the strip width; on circles at the inner radius)."""
    xy = np.asarray(shape.exterior.coords)
    r_max = float(np.hypot(xy[:, 0], xy[:, 1]).max())
    big = 4.0 * r_max + 100.0
    phi0 = math.atan2(shape.centroid.y, shape.centroid.x)
    wrap = lambda a: (a - phi0 + math.pi) % (2 * math.pi) - math.pi  # relative to the piece centre
    phi_v = wrap(np.arctan2(xy[:, 1], xy[:, 0]))
    r_min = Point(0.0, 0.0).distance(shape)
    span = float(phi_v.max() - phi_v.min())
    sector = 0.5 * (r_max**2 - r_min**2) * span
    out = []
    if r_min > 1e-9 and sector > 0 and shape.area / sector > 0.97:  # on circles: split by angle
        dg = min(2 * math.asin(min(0.5 * gap / r_min, 1.0)), 0.25 * span / n)  # the gap at the inner radius
        w = (span - (n - 1) * dg) / n
        for k in range(n):
            a0 = phi_v.min() + k * (w + dg) - (0.2 if k == 0 else 0.0)
            a1 = phi_v.min() + k * (w + dg) + w + (0.2 if k == n - 1 else 0.0)
            steps = max(2, math.ceil((a1 - a0) / math.radians(2.0)))
            arc = [(big * math.cos(phi0 + a), big * math.sin(phi0 + a)) for a in np.linspace(a0, a1, steps + 1)]
            out.append(Polygon([(0.0, 0.0), *arc]))
        return out
    rect = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    u = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    length = float(np.hypot(*u))
    u = u / length
    gap = min(gap, 0.25 * length / n)
    v = np.array([-u[1], u[0]])
    p0 = float((rect @ u).min())
    c = np.asarray(shape.centroid.coords[0])
    c = c - (c @ u) * u  # the strips run across the whole plane
    w = (length - (n - 1) * gap) / n
    for k in range(n):
        s0 = p0 + k * (w + gap) - (big if k == 0 else 0.0)
        s1 = p0 + k * (w + gap) + w + (big if k == n - 1 else 0.0)
        out.append(Polygon([c + s0 * u - big * v, c + s1 * u - big * v, c + s1 * u + big * v, c + s0 * u + big * v]))
    return out


def _turn(xy: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([xy[0] * math.cos(t) - xy[1] * math.sin(t), xy[0] * math.sin(t) + xy[1] * math.cos(t)])


def magnet_strips(model2d, regions2d, n_width: int, gap: float = 0.0) -> dict[int, list[MagnetStrip]]:
    """Strips of every magnet region of the cross-section: ``Region2D.index`` -> its strips (``n_width`` per piece,
    ``gap`` [mm] between neighbours). With ``n_width = 1`` every region stays whole (one strip)."""
    regs = [r for r in regions2d if r.material == MAGNET]
    if not regs:
        return {}
    n = max(1, int(n_width))
    pieces, region_piece = _pieces(model2d, [r.polygon for r in regs])
    cutters = {}
    out: dict[int, list[MagnetStrip]] = {}
    for r, (pid, rot) in zip(regs, region_piece, strict=True):
        piece = pieces[pid]
        if pid not in cutters:
            cut = _strip_cutters(piece.shape, n, gap if n > 1 else 0.0)
            whole = _strip_cutters(piece.shape, n, 0.0) if n > 1 else [piece.shape]
            centers = [np.asarray(piece.shape.intersection(w).centroid.coords[0]) for w in whole] if n > 1 \
                else [np.asarray(piece.shape.centroid.coords[0])]
            cutters[pid] = (cut, centers, np.asarray(piece.shape.centroid.coords[0]))
        cut, centers, pc = cutters[pid]
        whole = affinity.rotate(piece.shape, -rot, origin=(0, 0)) if rot else piece.shape
        poly = affinity.rotate(r.polygon, rot, origin=(0, 0)) if rot else r.polygon
        strips = []
        for k, c in enumerate(cut):
            parts = [poly] if n == 1 else _polygons(poly.intersection(c))
            for p in parts:
                p = affinity.rotate(p, -rot, origin=(0, 0)) if rot else p
                for q in _polygons(p if p.is_valid else p.buffer(0)):
                    strips.append(MagnetStrip(q, pid, k, _turn(pc, -rot), _turn(centers[k], -rot), whole))
        out[r.index] = strips
    return out
