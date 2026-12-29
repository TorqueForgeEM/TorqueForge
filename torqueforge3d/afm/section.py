"""Circumferential section of an AFM layer at a radius: the angular intervals of its faces (2.5D slices, views)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, MultiLineString

from .geometry import AfmModel, Face, Layer

SECTION_STEP_DEG = 0.01  # sampling of the circle (chord error ~1e-6 mm at r = 100 mm)


@dataclass
class Interval:
    a0: float  # [deg]
    a1: float
    face: Face | None  # None: background of the layer
    r: float = 0.0  # radius of the section [mm]

    @property
    def mid(self) -> float:
        return 0.5 * (self.a0 + self.a1)


def _circle(r: float, a0: float, a1: float) -> LineString:
    n = max(2, math.ceil((a1 - a0) / SECTION_STEP_DEG))
    t = np.radians(np.linspace(a0, a1, n + 1))
    return LineString(np.column_stack([r * np.cos(t), r * np.sin(t)]))


def _angle(x: float, y: float, a_ref: float) -> float:
    """Angle [deg] of a point, unwrapped next to ``a_ref``."""
    a = math.degrees(math.atan2(y, x))
    return a + 360.0 * round((a_ref - a) / 360.0)


def layer_intervals(layer: Layer, r: float, a_lo: float, a_hi: float, min_deg: float = 1e-7) -> list[Interval]:
    """Intervals of the faces of ``layer`` on the circle of radius ``r`` between the angles a_lo and a_hi, sorted,
    covering [a_lo, a_hi] completely (gaps: background)."""
    circ = _circle(r, a_lo, a_hi)
    pieces: list[Interval] = []
    for f in layer.faces:
        if not f.poly.intersects(circ):
            continue
        inter = f.poly.intersection(circ)
        geoms = inter.geoms if isinstance(inter, MultiLineString) or hasattr(inter, "geoms") else [inter]
        for g in geoms:
            if g.geom_type != "LineString" or g.length <= 0:
                continue
            xy = np.asarray(g.coords)
            if np.allclose(xy[0], xy[-1], atol=1e-9):
                if g.length > 0.5 * circ.length:  # the whole (closed) circle of a full machine
                    pieces.append(Interval(a_lo, a_hi, f))
                continue  # (else a touch of a few nm: no interval)
            mid = 0.5 * (a_lo + a_hi)
            a = sorted((_angle(*xy[0], mid), _angle(*xy[-1], mid)))
            a = [min(max(a[0], a_lo), a_hi), min(max(a[1], a_lo), a_hi)]
            if a[1] - a[0] > min_deg:
                pieces.append(Interval(a[0], a[1], f))
    pieces.sort(key=lambda iv: iv.a0)
    # merge touching pieces of the same face (a polygon cut by the sampling), fill gaps with the background
    out: list[Interval] = []
    cur = a_lo
    for iv in pieces:
        if out and out[-1].face is iv.face and iv.a0 - out[-1].a1 < 1e-6:
            out[-1].a1 = max(out[-1].a1, iv.a1)
            cur = out[-1].a1
            continue
        if iv.a0 - cur > min_deg:
            out.append(Interval(cur, iv.a0, None))
        out.append(Interval(max(iv.a0, cur), iv.a1, iv.face))
        cur = iv.a1
    if a_hi - cur > min_deg:
        out.append(Interval(cur, a_hi, None))
    # snap tiny gaps / overlaps between neighbours
    for x, y in itertools.pairwise(out):
        if abs(y.a0 - x.a1) < 1e-6:
            y.a0 = x.a1
    if out:
        out[0].a0, out[-1].a1 = a_lo, a_hi
    for iv in out:
        iv.r = r
    return [iv for iv in out if iv.a1 - iv.a0 > min_deg]


def arc_intervals(poly, r: float, ref: float) -> list[tuple[float, float]]:
    """Angular intervals [deg] of ``poly`` on the circle of radius r, unwrapped next to ``ref``."""
    circ = _circle(r, ref - 180.0, ref + 180.0)
    inter = poly.intersection(circ)
    out = []
    for g in getattr(inter, "geoms", [inter]):
        if g.geom_type != "LineString" or g.length <= 0:
            continue
        xy = np.asarray(g.coords)
        out.append(tuple(sorted((_angle(*xy[0], ref), _angle(*xy[-1], ref)))))
    return out


def model_section(m: AfmModel, r: float) -> list[list[Interval]]:
    """Intervals of every layer of the model at radius ``r`` over its sector."""
    a_hi = 360.0 if m.full else m.sector_deg
    return [layer_intervals(la, r, 0.0, a_hi) for la in m.layers]


def coil_side_sign(m: AfmModel, iv: Interval) -> int:
    """+1 for the clockwise side of a coil (its positive current flows radially outwards, +r), −1 for the
    counter-clockwise side (inwards)."""
    centre = (iv.face.coil + 0.5) * 360.0 / m.Q + (m.tooth_offset(iv.r) if iv.r else 0.0)
    return 1 if iv.mid < centre else -1


def coil_side_area(m: AfmModel, iv: Interval, thickness: float) -> float:
    """Cross-section [mm²] of the whole coil side that the interval ``iv`` (of a coil face) belongs to: of the
    interval itself, or – for a coil cut at a sector side – of its whole side on the circle (``Face.full``)."""
    k = math.pi / 180 * iv.r
    full = getattr(iv.face, "full", None)
    if full is None:
        return (iv.a1 - iv.a0) * k * thickness
    for a0, a1 in arc_intervals(full, iv.r, iv.mid):
        if a0 - 1e-6 <= iv.mid <= a1 + 1e-6:
            return (a1 - a0) * k * thickness
    return (iv.a1 - iv.a0) * k * thickness
