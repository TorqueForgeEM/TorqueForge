"""Exact radial profiles in the prism mesh: per radius a piecewise-linear map of the cylinder cross-section (u, z).

The faces of every radial layer (:mod:`.geometry`) are drawn in one **reference frame**; the 2D overlay mesh is made
in it once and extruded along the radius. Edges whose position changes with the radius – the flanks of a chamfer
(r–z profile: an edge z = const moving in z), the sides of a cut-out (θ–r profile: an edge u = const moving in u), the
sides of parallel-sided laminated cores (their width in mm constant, u ∝ 1/r) – are **tracks**: a reference coordinate
and the physical coordinate as a function of r (piecewise linear in r, the kinks on layer boundaries). On every radial
level of the prism mesh the points are moved by a piecewise-linear, monotone map

    z' = Σ_Z w_Z(u) · g_Z(z)          (z-map: zones Z in u, e.g. the U-core, the I-core),
    u' = Σ_Z w_Z(z) · f_Z(u)          (u-map: zones Z in z, e.g. the two side walls of a claw-pole stator),

g_Z / f_Z interpolating linearly between the **anchors** of the zone at that level: the edges of the faces of the two
layers next to the level that lie in the zone – a track at its position at that radius, any other edge where it is
(fixed) – and the domain bounds. Lines that are no edge of these layers float (interpolated). Between zones the maps
blend linearly (w_Z: 1 in its zone, linear across the gap to the next zone). Every face edge therefore sits exactly
where it belongs on every level, and the prisms between two levels have straight flanks: chamfers, tapers and cut-outs
of any polygonal shape are exact in the mesh – no staircase.

Valid prisms: each map is monotone (its anchors keep their order – checked, with an error naming the radius), the
blends are convex combinations of monotone maps (∂z'/∂z > 0; the u-map after the z-map: the Jacobian f_u·g_z > 0).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

TOL = 1e-7
SMOOTH = True  # C1 blend weights (smoothstep): no shear kink at the zone limits


@dataclass(frozen=True)
class Track:
    """An edge that moves with the radius: ``axis`` the coordinate that changes ("u" or "z"), ``ref`` its value in the
    reference frame, ``profile`` ((r, coordinate), …) piecewise linear in r (constant beyond), ``zone`` the zone of the
    map it belongs to (None: all), ``uc`` a parallel-sided core edge instead: uc + (ref − uc)·r_g/r (its width in mm
    constant)."""

    axis: str
    ref: float
    profile: tuple = ()
    zone: str | None = None
    uc: float | None = None
    name: str = ""
    pin: tuple | None = None  # (r_lo, r_hi): an anchor there even without an edge (an edge on the air gap whose
    # reference is not its position at the gap: held there across the gap and the rotor – no skewed gap prisms)

    def pinned(self, r: float) -> bool:
        return self.pin is not None and self.pin[0] - 1e-9 <= r <= self.pin[1] + 1e-9

    def pos(self, r: float, r_g: float) -> float:
        if self.uc is not None:
            return self.uc + (self.ref - self.uc) * r_g / r
        rs, vs = zip(*self.profile, strict=True)
        return float(np.interp(r, rs, vs))


def _edges(poly) -> tuple[list, list]:
    """Horizontal (z, u_a, u_b) and vertical (u, z_a, z_b) edges of a polygon (exterior and holes)."""
    hz, vu = [], []
    for ring in (poly.exterior, *poly.interiors):
        c = np.asarray(ring.coords)
        for (ua, za), (ub, zb) in itertools.pairwise(c):
            if abs(za - zb) < TOL and abs(ua - ub) > TOL:
                hz.append((0.5 * (za + zb), min(ua, ub), max(ua, ub)))
            elif abs(ua - ub) < TOL and abs(za - zb) > TOL:
                vu.append((0.5 * (ua + ub), min(za, zb), max(za, zb)))
    return hz, vu


class Morph:
    """The level maps of a model: ``faces`` per layer (the whole model, not a half one – the maps must be those of the
    whole machine), ``tracks``, ``zones`` {"z": [(zone, u_lo, u_hi), …], "u": [(zone, z_lo, z_hi), …]} (an axis without
    zones: one map for the whole cross-section), ``bounds`` (u0, u1, z_lo, z_hi)."""

    def __init__(self, faces: list[list], tracks, zones: dict, bounds: tuple, r_g: float):
        self.tracks = list(tracks)
        self.r_g = float(r_g)
        self.u0, self.u1, self.z_lo, self.z_hi = (float(b) for b in bounds)
        self.zones = {ax: sorted(zones.get(ax, ()), key=lambda t: t[1]) for ax in ("u", "z")}
        self.edges = {"z": [], "u": []}  # per layer: z-anchors from horizontal edges, u-anchors from vertical ones
        self.segments = []  # per layer: all edges of its faces ((u_a, z_a), (u_b, z_b))
        for fl in faces:
            hz, vu, seg = [], [], []
            for f in fl:
                h, v = _edges(f.poly)
                hz += h
                vu += v
                for ring in (f.poly.exterior, *f.poly.interiors):
                    c = np.asarray(ring.coords)
                    seg += list(zip(map(tuple, c[:-1]), map(tuple, c[1:]), strict=True))
            self.edges["z"].append(hz)
            self.edges["u"].append(vu)
            self.segments.append(seg)
        self.active = {ax: any(t.axis == ax for t in self.tracks) for ax in ("u", "z")}
        if self.active["z"] and self.zones["u"]:
            raise NotImplementedError("z-tracks together with zoned u-maps")
        for ax in ("u", "z"):
            iv = self.zones[ax]
            for (za, _a, ha), (zb, lb, _b) in itertools.pairwise(iv):
                if za != zb and lb - ha <= TOL:
                    raise ValueError(f"Zones {za} and {zb} of the {ax}-map touch – no room to blend.")

    @property
    def identity(self) -> bool:
        return not self.tracks

    def zone_ids(self, axis: str) -> list:
        ids = []
        for z, _lo, _hi in self.zones[axis]:
            if z not in ids:
                ids.append(z)
        return ids or ["*"]

    def _overlaps(self, axis: str, zone, a: float, b: float) -> bool:
        if zone == "*":
            return True
        return any(z == zone and min(b, hi) - max(a, lo) > TOL for z, lo, hi in self.zones[axis])

    def anchors(self, axis: str, r: float, layers) -> dict:
        """{zone: (reference coordinates, coordinates at the radius r)} of the ``axis``-map on a level between the
        ``layers`` (indices)."""
        lo, hi = (self.z_lo, self.z_hi) if axis == "z" else (self.u0, self.u1)
        tracks = [t for t in self.tracks if t.axis == axis]
        out = {}
        self._busy = set()  # zones with edges on this level
        for zone in self.zone_ids(axis):
            pts = {lo: lo, hi: hi}
            # a pinned track holds its line across the whole cross-section (all zones: no shear in the rotor)
            pins = [t for t in tracks if t.pinned(r)]
            own = [t for t in tracks if t.zone in (None, zone) or zone == "*"] + pins
            lines = [(c, a, b) for li in layers for c, a, b in self.edges[axis][li]]
            lines += [(t.ref, -np.inf, np.inf) for t in pins]
            for c, a, b in lines:
                if not self._overlaps(axis, zone, a, b):
                    continue
                tr = next((t for t in own if abs(t.ref - c) < 1e-6), None)
                target = tr.pos(r, self.r_g) if tr is not None else c
                key = next((k for k in pts if abs(k - c) < 1e-6), None)
                if key is None:
                    pts[c] = target
                elif abs(pts[key] - target) > 1e-6:
                    raise ValueError(f"Two edges at {axis} = {c:.3f} mm move differently at r = {r:.3f} mm.")
            ref = np.array(sorted(pts))
            tgt = np.array([pts[k] for k in ref])
            if np.any(np.diff(tgt) <= 1e-5):
                raise ValueError(f"Edges cross or meet at r = {r:.2f} mm ({axis}: {np.round(tgt, 3).tolist()}) – "
                                 "check the chamfer / cut-out sizes against the neighbouring parts.")
            out[zone] = (ref, tgt)
            if len(ref) > 2:
                self._busy.add(zone)
        return out

    def weights(self, axis: str, x: np.ndarray, active=None) -> dict:
        """Blend weights {zone: w(x)} of the ``axis``-map at the other coordinate ``x``, over the ``active`` zones
        (default all): a zone without edges on a level takes the map of its neighbours (nothing of it to keep in
        place – e.g. the I-core zone in the layers of the U-core back, where only the back chamfer moves). The zones of
        the z-map lie on the periodic u (one pole pair): the last zone continues before the first and the first after
        the last, so that both sector sides get the same map."""
        iv = [t for t in self.zones[axis] if active is None or t[0] in active]
        ids = [z for z in self.zone_ids(axis) if active is None or z in active]
        if len(ids) == 1 or not iv:
            return {ids[0]: np.ones_like(x, dtype=float)}
        if axis == "z":
            period = self.u1 - self.u0
            (zl, ll, hl), (zf, lf, hf) = iv[-1], iv[0]
            iv = [(zl, ll - period, hl - period), *iv, (zf, lf + period, hf + period)]
        xs = np.array([v for _z, lo, hi in iv for v in (lo, hi)])
        out = {z: np.interp(x, xs, np.array([float(zz == z) for zz, _lo, _hi in iv for _ in (0, 1)])) for z in ids}
        if SMOOTH:
            out = {z: w * w * (3 - 2 * w) for z, w in out.items()}  # C1 at the zone limits (sums stay 1: 2 zones)
        return out

    def apply(self, u, z, r: float, layers) -> tuple[np.ndarray, np.ndarray]:
        """The points (u, z) of the reference frame on the level at the radius ``r`` between ``layers``."""
        u = np.asarray(u, float)
        z = np.asarray(z, float)
        if self.identity:
            return u.copy(), z.copy()
        z2 = z.copy()
        if self.active["z"]:
            anc = self.anchors("z", r, layers)
            if self._busy:
                w = self.weights("z", u, self._busy)
                z2 = sum(w[k] * np.interp(z, *anc[k]) for k in w)
        u2 = u.copy()
        if self.active["u"]:
            anc = self.anchors("u", r, layers)
            if self._busy:
                w = self.weights("u", z, self._busy)
                u2 = sum(w[k] * np.interp(u, *anc[k]) for k in w)
        return u2, z2

