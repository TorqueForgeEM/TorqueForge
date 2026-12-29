"""Hybrid-excited synchronous machine (HESM): an EESM rotor – salient poles or a cylindrical (non-salient) rotor with
slotted field winding – with permanent magnets in its lamination.

Magnet arrangements (per pole, pole axis = d-axis):

* ``spoke`` – a radial bar on the q-axis between two poles, magnetised tangentially towards the north pole
  (salient poles: in the yoke below the interpolar gap; non-salient: below the slots at the q-axis);
* ``bar`` – one bar across the d-axis inside the pole, magnetised along the d-axis;
* ``v`` – two bars forming a V that opens towards the air gap, magnetised across the bars;
* ``surface`` – a radial band of thickness h_m under the pole surface (inset: the rotor keeps its outer contour),
  magnetised in parallel along the d-axis.

The magnets of a north pole (even pole index: the field winding's north pole at positive field current) point
outwards: they aid the field winding at positive field current (a negative field current weakens them).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from shapely.geometry import LineString

from ..shapes import interior_point, intersect, polygon, rotate, subtract, union

ARRANGEMENTS = ("spoke", "bar", "v", "surface")
FIT_TOL = 1e-3  # [mm²] magnet area allowed outside the lamination (discretised arcs)


def _rect(x0: float, x1: float, half_w: float):
    """Rectangle x0 … x1 × ±half_w (local pole frame: the axis along +x)."""
    return polygon([x0, x1, x1, x0], [-half_w, -half_w, half_w, half_w])


def _bar(g: dict):
    """Bar across the d-axis: inner face at r_m, thickness h_m, width w_m – magnetised along +x."""
    return [(_rect(g["pm_r"], g["pm_r"] + g["pm_h"], g["pm_w"] / 2), 0.0)]


def _v(g: dict):
    """Two legs from the apex (r_apex on the d-axis, ± w_web/2) outwards, the V opening angle alpha_V between
    them; each magnetised across its leg, towards the pole surface."""
    a = math.radians(g["pm_alpha_v"]) / 2  # each leg alpha_V/2 from the d-axis
    out = []
    for s in (1, -1):
        u = np.array([math.cos(a), s * math.sin(a)])  # along the leg, away from the apex
        n = np.array([math.sin(a), -s * math.cos(a)])  # across the leg, into the V (towards the pole surface)
        p0 = np.array([g["pm_r"], s * g["pm_web"] / 2])
        p1 = p0 + g["pm_w"] * u
        q0, q1 = p0 - g["pm_h"] * n, p1 - g["pm_h"] * n  # thickness on the outer side: the legs never cross
        out.append((polygon([p0[0], p1[0], q1[0], q0[0]], [p0[1], p1[1], q1[1], q0[1]]),
                    math.degrees(math.atan2(n[1], n[0]))))
    return out


def _surface(g: dict, iron, pitch: float):
    """Band of thickness h_m under the pole surface over alpha_m·pitch (pole frame; the surface found on the
    lamination itself, so eccentric pole shoes are followed)."""
    half = g["pm_alpha"] * pitch / 2
    outer, inner = [], []
    for th in np.linspace(-half, half, 61):
        c, s = math.cos(th), math.sin(th)
        hit = LineString([(0, 0), (2 * g["r_out"] * c, 2 * g["r_out"] * s)]).intersection(iron)
        if hit.is_empty:
            raise ValueError("The surface magnets reach beyond the pole: reduce the magnet arc.")
        pts = [q for geom in getattr(hit, "geoms", [hit]) for q in geom.coords]
        r = max(math.hypot(*q) for q in pts)
        outer.append(((r + 1.0) * c, (r + 1.0) * s))  # beyond the surface: clipped by the lamination below
        inner.append(((r - g["pm_h"]) * c, (r - g["pm_h"]) * s))
    ring = outer + inner[::-1]
    # the outer edge is the pole contour itself (no slivers between sampled chords and the lamination)
    return [(intersect(polygon([q[0] for q in ring], [q[1] for q in ring]), iron), 0.0)]


def _spoke(g: dict):
    """Radial bar on the q-axis (local frame: the q-axis along +x) from r_s − l_m to r_s, width w_m; the
    direction (+y or −y) is set per q-axis."""
    return _rect(g["pm_r"] - g["pm_l"], g["pm_r"], g["pm_w"] / 2)


def _dims(g: dict, arrangement: str, pitch: float, rot: float, polys: dict) -> dict:
    """Dimension overlay of the magnet parameters (first pole, or its q-axis for spokes)."""
    from .outer import _Dims, _mm

    mags = union(polys["magnets_north"], polys["magnets_south"])
    if arrangement == "spoke":
        d = _Dims(math.degrees(pitch + rot))  # the q-axis between the first two poles along +x
        r, ln, w = g["pm_r"], g["pm_l"], g["pm_w"]
        d.radius("pm_r", r, 0.0, _mm("r_s", r))
        d.lin("pm_l", (r - ln, w / 2 + 1.5), (r, w / 2 + 1.5), _mm("l_m", ln))
        d.lin("pm_w", (r - ln / 2, -w / 2), (r - ln / 2, w / 2), _mm("w_m", w))
    else:
        d = _Dims(math.degrees(pitch / 2 + rot))  # pole 0 along +x
        if arrangement == "bar":
            r, w, h = g["pm_r"], g["pm_w"], g["pm_h"]
            d.radius("pm_r", r, 0.0, _mm("r_m", r))
            d.lin("pm_w", (r + h / 2, -w / 2), (r + h / 2, w / 2), _mm("w_m", w))
            d.lin("pm_h", (r, w / 2 + 1.0), (r + h, w / 2 + 1.0), _mm("h_m", h))
        elif arrangement == "v":
            a = math.radians(g["pm_alpha_v"]) / 2
            r, w, h, web = g["pm_r"], g["pm_w"], g["pm_h"], g["pm_web"]
            p0 = (r, web / 2)
            p1 = (r + w * math.cos(a), web / 2 + w * math.sin(a))
            n = (math.sin(a), -math.cos(a))
            d.radius("pm_r", r, 0.0, _mm("r_apex", r))
            d.lin("pm_web", (r, -web / 2), (r, web / 2), _mm("w_web", web))
            d.lin("pm_w", p0, p1, _mm("w_m", w))
            d.lin("pm_h", p1, (p1[0] - h * n[0], p1[1] - h * n[1]), _mm("h_m", h))
            d.region("pm_alpha_v", rotate(mags, -d.deg), f"V angle α_V = {g['pm_alpha_v']:g}°")
        else:  # surface
            half = g["pm_alpha"] * pitch / 2
            d.angle("pm_alpha", g["r_out"] - g["pm_h"] / 2, -half, half, f"α_m = {g['pm_alpha']:g} (of the pole pitch)")
            d.lin("pm_h", (g["r_out"] - g["pm_h"], 0.0), (g["r_out"], 0.0), _mm("h_m", g["pm_h"]))
    return d.out


def hybrid_rotor(base: Callable, arrangement: str) -> Callable:
    """Rotor builder: the EESM ``base`` with the magnets of ``arrangement`` cut into its lamination."""
    if arrangement not in ARRANGEMENTS:
        raise ValueError(f"Unknown magnet arrangement '{arrangement}'.")

    def build(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
        polys, para, valid = base(geom, num_poles, rotate_deg)
        zp = int(geom.get("Zp", geom.get("z_p", 4)))
        pitch = math.pi / zp
        n_poles = min(2 * zp, num_poles)
        rot = math.radians(rotate_deg)
        sign = 1.0  # aiding the field winding at positive field current
        iron = polys["iron"]
        north, south, dirs = [], [], []

        def place(piece, angle_rad: float, direction_deg: float, is_north: bool):
            g = rotate(piece, math.degrees(angle_rad))
            (north if is_north else south).append(g)
            dirs.append((interior_point(g), (direction_deg + math.degrees(angle_rad)) % 360.0))

        if arrangement == "spoke":
            # q-axes of the drawn poles (k·pitch); a spoke on a sector edge is cut by it
            footprint = union(*(gm for gm in polys.values() if gm is not None))
            for k in range(n_poles + 1 if n_poles < 2 * zp else n_poles):
                q = k * pitch + rot
                # the north pole: the even one of the poles k − 1 (CW) and k (CCW)
                ccw_north = (k % 2 == 0) == (sign > 0)
                piece = intersect(rotate(_spoke(geom), math.degrees(q)), footprint)
                if piece.is_empty:
                    continue
                d = math.degrees(q) + (90.0 if ccw_north else -90.0)
                (north if ccw_north else south).append(piece)
                dirs.append((interior_point(piece), d % 360.0))
        else:
            pole_frame = rotate(iron, -math.degrees(pitch / 2 + rot))  # pole 0 on +x (surface: its contour)
            shapes = (_bar(geom) if arrangement == "bar" else _v(geom) if arrangement == "v"
                      else _surface(geom, pole_frame, pitch))
            for k in range(n_poles):
                th = (k + 0.5) * pitch + rot
                is_north = (k % 2 == 0) == (sign > 0)
                for piece, d in shapes:
                    place(piece, th, d if is_north else d + 180.0, is_north)

        magnets = union(*north, *south)
        outside = subtract(magnets, iron).area
        if outside > FIT_TOL * max(1, len(north) + len(south)):
            raise ValueError(f"The magnets do not fit into the rotor lamination ({outside:.2f} mm² outside the iron "
                             "– they would cut into the field winding or the air): change their size or position.")
        polys = dict(polys)
        polys["iron"] = subtract(iron, magnets)
        polys["magnets_north"] = intersect(union(*north), iron)
        polys["magnets_south"] = intersect(union(*south), iron)
        para = dict(para)
        para["magnet_dirs"] = dirs
        points = dict(para.get("region_points", {}))
        points["iron"] = interior_point(polys["iron"])
        for k in ("magnets_north", "magnets_south"):
            if not polys[k].is_empty:
                points[k] = interior_point(polys[k])
        para["region_points"] = points
        para["parameters"] = {**para.get("parameters", {}), "pm_arrangement": arrangement}
        para["dims"] = {**para.get("dims", {}), **_dims(geom, arrangement, pitch, rot, polys)}
        return polys, para, valid and not polys["iron"].is_empty

    return build
