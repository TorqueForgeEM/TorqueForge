"""Per-layer features of the flux-barrier rotors (SynRM, PMa-SynRM), in the pole frame (pole axis along +x, the
barrier symmetric to it):

* ``Web_i`` – centre web: an iron rib of this width across the barrier on the pole axis (0 = none);
* ``Magnet_i`` – centre magnet: the barrier within ±w/2 of the pole axis (0 = none; split by a centre web). In a
  U barrier a rectangle on the straight bottom (full barrier thickness), at most as wide as that bottom;
* ``MagnetSide_i`` – side magnets (U barriers only): a rectangle in each leg, the full leg thickness wide (its
  ends perpendicular to the barrier) and this long along the leg, centred on the straight part of the leg (at
  most as long as that part; 0 = none).

The centre magnet is magnetised along the pole axis, the side magnets across their leg towards the pole axis – both
from the deep side of the barrier to the side facing the pole surface.
"""

from __future__ import annotations

import math

from ..shapes import intersect, polygon, subtract, union


def _strip(half_width: float, reach: float):
    """|y| < half_width, 0 ≤ x ≤ reach (pole frame)."""
    return polygon([0, reach, reach, 0], [-half_width, -half_width, half_width, half_width])


def _corner_offset(u: dict) -> float:
    """Distance from the bottom/leg corner of the centre line to where the barrier is straight on both sides
    (the inner corner of the bend, half the thickness times tan of half the turning angle)."""
    turn = math.acos(max(-1.0, min(1.0, u["leg"][1])))  # bottom runs along +y into the upper leg
    return u["thick"] / 2 * math.tan(turn / 2)


def _leg_rect(u: dict, s0: float, s1: float, sign: int):
    """Rectangle over the full leg thickness between centre-line positions ``s0`` and ``s1`` along the upper
    (``sign`` 1) or lower (−1) leg."""
    dx, dy = u["leg"][0], sign * u["leg"][1]
    nx, ny = -dy, dx  # normal of the leg
    h = u["thick"] / 2
    px, py = u["x"], sign * u["half"]
    pts = [(px + s * dx + k * h * nx, py + s * dy + k * h * ny) for s, k in ((s0, -1), (s1, -1), (s1, 1), (s0, 1))]
    return polygon([p[0] for p in pts], [p[1] for p in pts])


def _leg_end(barrier, u: dict, s_lo: float, reach: float) -> float:
    """Last centre-line position along the upper leg where the full leg cross-section still lies in ``barrier``."""
    inside = barrier.buffer(1e-6)

    def fits(s):
        return inside.contains(_leg_rect(u, s - 1e-4, s, 1))

    lo, hi = s_lo, reach
    if not fits(lo + 2e-4):
        return s_lo
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def split_layer(barrier, i: int, geom: dict, magnets: bool, r_axis: float, r_end: float, u: dict | None = None):
    """``(air, centre magnet, side magnets)`` of the pole-frame ``barrier`` of layer ``i``: the barrier without its
    centre web and magnets, the centre magnet (or empty) and ``[(side magnet, magnetisation angle [deg]), …]``.
    ``r_axis``: radius of the barrier's edge on the pole axis that faces the air gap, ``r_end``: radius of its ends
    (the bridge circle). ``u``: centre line of a U barrier (see ``u_barrier_layers``) – rectangular magnets and
    side magnets; without it (fluid barriers) only a centre magnet."""
    reach = 4 * max(r_axis, r_end, 1.0)
    web = float(geom.get(f"Web_{i}", 0.0) or 0.0)
    if web > 0:
        barrier = subtract(barrier, _strip(web / 2, reach))
    empty = polygon([], [])
    centre, sides = empty, []
    if magnets:
        w = float(geom.get(f"Magnet_{i}", 0.0) or 0.0)
        if w > 0:
            if u is None:
                centre = intersect(barrier, _strip(w / 2, reach))
            else:  # rectangle on the straight bottom, the full barrier thickness
                hw = min(w / 2, u["half"] - _corner_offset(u))
                if hw > 1e-3:
                    h = u["thick"] / 2
                    rect = polygon([u["x"] - h, u["x"] + h, u["x"] + h, u["x"] - h], [-hw, -hw, hw, hw])
                    centre = intersect(barrier, rect)  # split by a centre web
        ws = float(geom.get(f"MagnetSide_{i}", 0.0) or 0.0)
        if ws > 0 and u is not None:
            s_lo = _corner_offset(u)
            s_hi = _leg_end(barrier, u, s_lo, reach)
            length = min(ws, s_hi - s_lo)
            if length > 1e-3:
                s_c = (s_lo + s_hi) / 2
                for sign in (1, -1):
                    piece = intersect(barrier, _leg_rect(u, s_c - length / 2, s_c + length / 2, sign))
                    if piece.is_empty or piece.area < 1e-3:
                        continue
                    # across the leg, towards the pole axis (the leg normal with the y component pointing to it)
                    dx, dy = u["leg"][0], sign * u["leg"][1]
                    nx, ny = -dy, dx
                    if sign * ny > 0:
                        nx, ny = -nx, -ny
                    sides.append((piece, math.degrees(math.atan2(ny, nx))))
    air = subtract(barrier, union(centre, *(p for p, _ in sides)))
    return air, centre, sides
