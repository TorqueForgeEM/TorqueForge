"""Generalised 2D shapes of the axial-flux machines (no Qt, no FEM).

The plain machine – radial slot centre lines, parallel slot walls, sector magnets – is built by :mod:`.geometry` as
before. These shapes are used when one of the options below is set:

* **tooth skew** ``tooth_skew`` Δθ [deg mech.] between R_i and R_o, symmetric about the mean radius r_m, of shape
  ``curved`` (θ = θ0 + Δθ·(r − r_m)/(R_o − R_i): every radius shifted in proportion, the classic skew) or ``straight``
  (the slot centre line is the straight line from R_i∠(θ0 − Δθ/2) to R_o∠(θ0 + Δθ/2): the teeth are tilted). The
  slot walls are the parallel curves of the slot centre line at ± b_s/2, so slots and coil sides keep their width.
* **tooth fillet** ``tooth_fillet`` r_f [mm]: the four corners of every tooth (and shoe) rounded with r_f, tangent to
  the slot wall and to the arc at R_i / R_o; the coil ring follows the rounded tooth (the coil is the tooth outline
  offset by the coil width).
* **magnet focal point** ``magnet_focus`` d [mm]: the straight sides of every magnet run through the point at radius
  d on its centre line (0: the axis – sector magnets; d < 0 beyond the axis – towards parallel sides; 0 < d < R_i –
  more tapered); the magnet width α_m·τ_p is kept at the mean radius.
* **magnet skew** ``magnet_skew`` Δθ, ``magnet_skew_shape``: every point of the magnets turned by the skew offset at
  its radius (the same two shapes as the teeth).
* **magnet overhang** ``mag_overhang_i`` / ``mag_overhang_o`` [mm]: magnets and rotor back iron from R_i − o_i to
  R_o + o_o (negative: shorter than the teeth).

Faces that cross the sides of the modelled sector are cut there (a skewed tooth); a cut coil keeps its whole outline in ``Face.full`` (the 2.5D slices need the whole coil side).
"""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon

ARC_STEP_DEG = 0.5  # as :data:`.geometry.ARC_STEP_DEG`
CURVE_STEP_MM = 1.0  # sampling of curved centre lines along the radius
FILLET_POINTS = 12  # points of a fillet arc
SNAP_MM = 1e-3  # vertices this close to a model circle on a sector side are put onto it


# ------------------------------------------------------------------------------------------------ options
def tooth_options(p: dict) -> dict:
    return {"skew": float(p.get("tooth_skew", 0.0) or 0.0), "shape": p.get("tooth_skew_shape", "curved"),
            "fillet": float(p.get("tooth_fillet", 0.0) or 0.0)}


def magnet_options(p: dict) -> dict:
    return {"focus": float(p.get("magnet_focus", 0.0) or 0.0), "skew": float(p.get("magnet_skew", 0.0) or 0.0),
            "shape": p.get("magnet_skew_shape", "curved")}


def stator_generic(p: dict) -> bool:
    """The stator needs the shapes of this module (else the plain construction of :mod:`.geometry`)."""
    o = tooth_options(p)
    return bool(o["skew"] or o["fillet"])


def rotor_generic(p: dict) -> bool:
    o = magnet_options(p)
    return bool(o["focus"] or o["skew"])


def rotor_radii(p: dict) -> tuple[float, float]:
    """Inner and outer radius of the magnets and the rotor back iron [mm]."""
    return (float(p["R_i"]) - float(p.get("mag_overhang_i", 0.0) or 0.0),
            float(p["R_o"]) + float(p.get("mag_overhang_o", 0.0) or 0.0))


# ------------------------------------------------------------------------------------------------ skew
def skew_offset(r, r_i: float, r_o: float, dtheta: float, shape: str):
    """Angle [deg] by which the skewed centre line at radius ``r`` (scalar or array) is turned against its position
    at the mean radius."""
    r = np.asarray(r, dtype=float)
    if not dtheta:
        return np.zeros_like(r) if r.ndim else 0.0
    if shape != "straight":
        out = dtheta * (r - 0.5 * (r_i + r_o)) / (r_o - r_i)
        return out if r.ndim else float(out)
    a, b = _straight_ends(r_i, r_o, dtheta)
    d = b - a
    t_min = -float(a @ d) / float(d @ d)  # the point of the line nearest to the axis
    near = a + t_min * d
    d_min = float(np.hypot(*near))
    rr = np.maximum(r, d_min)
    t = t_min + np.sqrt(np.maximum(rr * rr - d_min * d_min, 0.0)) / math.sqrt(float(d @ d))
    pts = a[None, :] + np.atleast_1d(t)[:, None] * d[None, :]
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    return ang.reshape(r.shape) if r.ndim else float(ang[0])


def _straight_ends(r_i: float, r_o: float, dtheta: float) -> tuple[np.ndarray, np.ndarray]:
    h = math.radians(dtheta / 2)
    return (np.array([r_i * math.cos(-h), r_i * math.sin(-h)]), np.array([r_o * math.cos(h), r_o * math.sin(h)]))


def centre_line(theta: float, r0: float, r1: float, r_i: float, r_o: float, dtheta: float, shape: str) -> np.ndarray:
    """Points (n, 2) of the (skewed) centre line through θ (radial, curved: at the mean radius; straight: the line
    from R_i∠(θ − Δθ/2) to R_o∠(θ + Δθ/2)), from radius r0 to r1 [mm] (a straight line below its point nearest to
    the axis: from that point)."""
    if dtheta and shape == "straight":
        a, b = _straight_ends(r_i, r_o, dtheta)
        d = b - a
        dd = float(d @ d)
        t_min = -float(a @ d) / dd
        d_min = float(np.hypot(*(a + t_min * d)))
        ts = [t_min + math.sqrt(max(r * r - d_min * d_min, 0.0) / dd) for r in (r0, r1)]
        pts = np.array([a + t * d for t in ts])
        c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
        return pts @ np.array([[c, s], [-s, c]])
    if not dtheta:
        rs = np.array([r0, r1])
    else:
        rs = np.linspace(r0, r1, max(2, math.ceil((r1 - r0) / CURVE_STEP_MM) + 1))
    a = np.radians(theta + np.asarray(skew_offset(rs, r_i, r_o, dtheta, shape)))
    return np.column_stack([rs * np.cos(a), rs * np.sin(a)])


def warp(pts: np.ndarray, r_i: float, r_o: float, dtheta: float, shape: str) -> np.ndarray:
    """Points (n, 2) turned by the skew offset at their radius (magnet skew)."""
    pts = np.asarray(pts, dtype=float)
    if not dtheta:
        return pts
    r = np.hypot(pts[:, 0], pts[:, 1])
    a = np.arctan2(pts[:, 1], pts[:, 0]) + np.radians(skew_offset(r, r_i, r_o, dtheta, shape))
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


# ------------------------------------------------------------------------------------------------ helpers
def _arc(r: float, a0: float, a1: float) -> list[tuple[float, float]]:
    n = max(2, math.ceil(abs(a1 - a0) / ARC_STEP_DEG - 1e-9))
    return [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n + 1)]


def _angle(pt, ref: float) -> float:
    """Angle [deg] of a point, unwrapped next to ``ref``."""
    a = math.degrees(math.atan2(pt[1], pt[0]))
    return a + 360.0 * round((ref - a) / 360.0)


def _offset(line: np.ndarray, d: float) -> np.ndarray:
    """The parallel curve of the polyline at the distance d (> 0: to the left of its direction)."""
    line = np.asarray(line, dtype=float)
    t = np.diff(line, axis=0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    n_seg = np.column_stack([-t[:, 1], t[:, 0]])  # left normals of the segments
    n = np.empty_like(line)
    n[0], n[-1] = n_seg[0], n_seg[-1]
    if len(line) > 2:  # inner vertices: the mitre of the two segments (exact parallel segments)
        m = n_seg[:-1] + n_seg[1:]
        m /= np.hypot(m[:, 0], m[:, 1])[:, None]
        cos_half = np.einsum("ij,ij->i", m, n_seg[1:])
        n[1:-1] = m / cos_half[:, None]
    return line + d * n


def _hit(line: np.ndarray, r: float) -> tuple[np.ndarray, int]:
    """First point where the polyline (running outwards) crosses the circle of radius r, and its segment."""
    for i in range(len(line) - 1):
        a, b = line[i], line[i + 1]
        d = b - a
        qa, qb, qc = d @ d, 2 * (a @ d), a @ a - r * r
        disc = qb * qb - 4 * qa * qc
        if disc < 0 or qa <= 0:
            continue
        for s in sorted(((-qb - math.sqrt(disc)) / (2 * qa), (-qb + math.sqrt(disc)) / (2 * qa))):
            if -1e-12 <= s <= 1 + 1e-12:
                pt = a + s * d
                return pt * (r / np.hypot(*pt)), i  # exactly on the circle
    raise ValueError(f"A slot wall does not reach the radius {r:.3f} mm – reduce the skew or the slot width.")


def _between(line: np.ndarray, h0: tuple, h1: tuple) -> list:
    """The polyline from the hit h0 to the hit h1 (both (point, segment))."""
    (p0, i0), (p1, i1) = h0, h1
    return [tuple(p0), *[tuple(q) for q in line[i0 + 1:i1 + 1]], tuple(p1)]


FILLET_STEP_DEG = 6.5  # at least this much per chord of a fillet: its end points stay corners of the outline (the
# CAD and the 3D overlay split outlines at turns > 3°), so the arcs at R_i / R_o stay true arcs next to their ends


def _fillet(centre, p_from, p_to) -> list[tuple[float, float]]:
    """Points of the arc about ``centre`` from ``p_from`` to ``p_to`` (the shorter way; both ends excluded)."""
    cx, cy = centre
    r = math.hypot(p_from[0] - cx, p_from[1] - cy)
    a0 = math.atan2(p_from[1] - cy, p_from[0] - cx)
    a1 = math.atan2(p_to[1] - cy, p_to[0] - cx)
    sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    n = max(1, min(FILLET_POINTS, int(abs(math.degrees(sweep)) // FILLET_STEP_DEG)))
    return [(cx + r * math.cos(a0 + sweep * k / n), cy + r * math.sin(a0 + sweep * k / n)) for k in range(1, n)]


# ------------------------------------------------------------------------------------------------ teeth
def slot_angles(p: dict, n: int, start: int = 0) -> list[float]:
    """Angles [deg] at the mean radius of the slot centre lines start … start + n − 1 (slot s left of tooth s)."""
    pitch = 360.0 / int(p["N_slot"])
    return [s * pitch for s in range(start, start + n)]


FILLET_JOIN_DEG = 20.0  # the corner rounding meets the arc at R_i / R_o at this angle, not tangentially: a tangent
# junction leaves a needle-thin gap against the arcs of the other layers on the same circle (shoes, yoke, magnets) that
# the 3D mesher cannot mesh


def _tooth_frame(p: dict, theta_l: float, theta_r: float, width: float, fillet: float, r_i: float, r_o: float):
    """The construction of a tooth: its two slot-wall centre lines and its four corners (C, u_wall, u_arc, ρ, R, P):
    the corner circle about C with radius ρ (the rounding, 0: a sharp corner at C) touches the wall at C + ρ·u_wall
    and meets the circle R (R_i or R_o) at P = C + ρ·u_arc under :data:`FILLET_JOIN_DEG`; u_wall points out of the
    tooth into the slot."""
    o = tooth_options(p)
    dt, shape = o["skew"], o["shape"]
    ext = max(4.0 * width, 0.25 * (r_o - r_i), 2.0)  # the walls reach beyond R_i and R_o
    lo, hi = max(r_i - ext, 0.2 * r_i), r_o + ext
    lines = {"l": centre_line(theta_l, lo, hi, r_i, r_o, dt, shape),
             "r": centre_line(theta_r, lo, hi, r_i, r_o, dt, shape)}
    sides = {"l": 1.0, "r": -1.0}  # the tooth lies to the left of the left line (towards +θ), right of the right one
    cb = math.cos(math.radians(FILLET_JOIN_DEG))
    corners = {}
    for s, line in lines.items():
        sg = sides[s]
        off = _offset(line, sg * (width / 2 + fillet))  # the corner centres lie on the wall moved into the tooth
        for name, r_arc, out in (("i", r_i, -1.0), ("o", r_o, 1.0)):
            # distance of the centre from the axis: the circle ρ about it meets the circle R under the join angle
            d = math.sqrt(max(r_arc * r_arc + fillet * fillet - out * 2 * r_arc * fillet * cb, 0.0))
            c, seg = _hit(off, d)
            t = off[seg + 1] - off[seg]
            t /= np.hypot(*t)
            u_wall = -sg * np.array([-t[1], t[0]])  # out of the tooth, towards the slot centre line
            if fillet <= 0:
                pt = c
                u_arc = out * c / np.hypot(*c)
            else:  # the crossing of the two circles on the side of the wall
                e = c / d
                n = np.array([-e[1], e[0]])
                a = (r_arc * r_arc - fillet * fillet + d * d) / (2 * d)
                h = math.sqrt(max(r_arc * r_arc - a * a, 0.0))
                cands = [a * e + h * n, a * e - h * n]
                pt = max(cands, key=lambda q: float((q - c) @ u_wall))
                pt = pt * (r_arc / np.hypot(*pt))
                u_arc = (pt - c) / np.hypot(*(pt - c))
            corners[s + name] = (c, u_wall, u_arc, fillet, r_arc, pt, out)
    return lines, corners, sides


def _tooth_ring(p: dict, frame, width: float, delta: float, mid: float) -> list:
    """Points of the tooth outline offset by ``delta`` (0: the tooth, w: the outer outline of its coil)."""
    lines, corners, sides = frame

    def corner(key) -> tuple:
        """(the wall point, the points of the corner from the wall to the arc – both ends included –, the arc
        point) of a corner at the offset δ: the rounding about C (radius ρ + δ), then about the junction P (radius δ,
        from the rounding's direction to the radial one), ending on the circle R ± δ."""
        c, u_w, u_a, rho, _r, pt, out = corners[key]
        rr = rho + delta
        w_pt = c + rr * u_w
        a_pt = c + rr * u_a
        path = [tuple(w_pt)]
        if rr > 1e-12:
            path += _fillet(c, w_pt, a_pt) + [tuple(a_pt)]
        u_r = out * pt / np.hypot(*pt)
        end = pt + delta * u_r
        if delta > 1e-12 and np.hypot(*(end - a_pt)) > 1e-9:  # the kink at P, offset: an arc about P
            path += _fillet(pt, a_pt, end) + [tuple(end)]
        return w_pt, path, end

    def wall(s, a, b):
        line = _offset(lines[s], sides[s] * (width / 2 - delta))
        ls = LineString(line)
        s0, s1 = ls.project(Point(a)), ls.project(Point(b))
        dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        inner = [tuple(q) for q, d in zip(line, dist, strict=True) if s0 + 1e-9 < d < s1 - 1e-9]
        return [tuple(a), *inner, tuple(b)]

    r_i, r_o = corners["li"][4], corners["lo"][4]
    li_w, li_path, li_a = corner("li")
    lo_w, lo_path, lo_a = corner("lo")
    ri_w, ri_path, ri_a = corner("ri")
    ro_w, ro_path, ro_a = corner("ro")
    # the arcs exactly on R_i − δ and R_o + δ
    lo_a, ro_a = (q * ((r_o + delta) / np.hypot(*q)) for q in (lo_a, ro_a))
    li_a, ri_a = (q * ((r_i - delta) / np.hypot(*q)) for q in (li_a, ri_a))
    pts = wall("l", li_w, lo_w)
    pts += lo_path[1:-1]
    pts += _arc(r_o + delta, _angle(lo_a, mid), _angle(ro_a, mid))
    pts += ro_path[::-1][1:-1]
    pts += wall("r", ri_w, ro_w)[::-1]
    pts += ri_path[1:-1]
    pts += _arc(r_i - delta, _angle(ri_a, mid), _angle(li_a, mid))
    pts += li_path[::-1][1:-1]
    out = [tuple(pts[0])]
    for q in pts[1:]:  # (a sharp corner: wall end, arc end and corner coincide)
        if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-9:
            out.append(tuple(q))
    if math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) <= 1e-9:  # (the ring closes by itself)
        out.pop()
    return out


def tooth_shape(p: dict, theta_l: float, theta_r: float, width: float, fillet: float, r_i: float, r_o: float,
                coil: float | None = None) -> tuple[Polygon, Polygon | None]:
    """A tooth (or shoe) between the slot centre lines through θ_l < θ_r (at the mean radius): the slot walls at
    ``width`` / 2 from them, the arcs at R_i and R_o, the corners rounded with ``fillet``; with ``coil`` = w also
    the outer outline of its coil (the tooth outline offset by w: walls, concentric corner arcs, arcs at R_i − w and
    R_o + w – every piece exact, no polygon buffering)."""
    frame = _tooth_frame(p, theta_l, theta_r, width, fillet, r_i, r_o)
    mid = 0.5 * (theta_l + theta_r)
    tooth = Polygon(_tooth_ring(p, frame, width, 0.0, mid))
    if not tooth.is_valid or tooth.area <= 0:
        raise ValueError(f"The tooth between {theta_l:.2f}° and {theta_r:.2f}° is not a valid shape (slot "
                         f"{width:g} mm, corner radius {fillet:g} mm) – check the skew, the slot width and the "
                         "corner radius.")
    outer = None
    if coil:
        outer = Polygon(_tooth_ring(p, frame, width, coil, mid))
        if not outer.is_valid or not outer.contains(tooth):
            raise ValueError("The coil around a tooth is not a valid shape – check the coil width and the skew.")
    return tooth, outer


def tooth_outline(p: dict, theta_l: float, theta_r: float, width: float, fillet: float,
                  r_i: float, r_o: float) -> Polygon:
    """The tooth of :func:`tooth_shape`."""
    return tooth_shape(p, theta_l, theta_r, width, fillet, r_i, r_o)[0]


def half_cells(p: dict, j: int, span: float) -> tuple[Polygon, Polygon]:
    """The regions R_i … R_o within ``span`` [deg] before and after the (skewed) centre line of tooth j (the clockwise
    and the counter-clockwise coil side)."""
    q = int(p["N_slot"])
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    o = tooth_options(p)
    c = (j + 0.5) * 360.0 / q
    line = centre_line(c, r_i, r_o, r_i, r_o, o["skew"], o["shape"])
    if len(line) == 2 and o["skew"]:  # a straight skew: points along it (the arcs below follow it)
        line = np.linspace(line[0], line[1], 32)
    a0, a1 = _angle(line[0], c), _angle(line[-1], c)
    pts = [tuple(pt) for pt in line]
    out = []
    for d in (-span, span):  # the centre line, the arc at R_o by d, back along R_i
        ring = pts + _arc(r_o, a1, a1 + d)[1:] + _arc(r_i, a0 + d, a0)[:-1]
        out.append(Polygon(ring).buffer(0))
    return out[0], out[1]


def coil_ring(tooth: Polygon, outer: Polygon) -> Polygon:
    """The coil ring between the outer outline of the coil and its tooth."""
    return Polygon(outer.exterior.coords, [tooth.exterior.coords])


# ------------------------------------------------------------------------------------------------ magnets
def magnet_outline(p: dict, centre: float) -> Polygon:
    """One magnet centred at ``centre`` [deg]: sides through the focal point, arcs at the rotor radii, skewed."""
    zp = int(p["Zp"])
    tau = 180.0 / zp
    hw = math.radians(float(p["alpha_m"]) * tau / 2)
    r_i, r_o = rotor_radii(p)
    rm = 0.5 * (float(p["R_i"]) + float(p["R_o"]))
    o = magnet_options(p)
    f = np.array([o["focus"], 0.0])
    sides = []
    for s in (-1.0, 1.0):
        m = np.array([rm * math.cos(s * hw), rm * math.sin(s * hw)])
        d = m - f
        pts = []
        for r in (r_i, r_o):  # where the line F + t·d meets the circle (the branch through M)
            qa, qb, qc = d @ d, 2 * (f @ d), f @ f - r * r
            disc = qb * qb - 4 * qa * qc
            if disc < 0:
                raise ValueError("The magnet sides do not reach the rotor radii – move the focal point.")
            t = (-qb + math.sqrt(disc)) / (2 * qa)
            pt = f + t * d
            pts.append(pt * (r / np.hypot(*pt)))
        sides.append(pts)
    (lo_i, lo_o), (hi_i, hi_o) = sides
    a = {k: math.degrees(math.atan2(v[1], v[0])) for k, v in (("lo_i", lo_i), ("lo_o", lo_o), ("hi_i", hi_i),
                                                                ("hi_o", hi_o))}
    if not (a["lo_i"] < a["hi_i"] and a["lo_o"] < a["hi_o"]):
        raise ValueError("The magnet sides cross between the rotor radii – move the focal point.")
    n_side = max(2, math.ceil((r_o - r_i) / CURVE_STEP_MM) + 1) if o["skew"] else 2  # skewed: the sides bend
    lo_side = np.linspace(lo_i, lo_o, n_side)
    hi_side = np.linspace(hi_i, hi_o, n_side)
    pts = [*map(tuple, lo_side)]
    pts += _arc(r_o, a["lo_o"], a["hi_o"])[1:-1]
    pts += [*map(tuple, hi_side[::-1])]
    pts += _arc(r_i, a["hi_i"], a["lo_i"])[1:-1]
    xy = warp(np.array(pts), float(p["R_i"]), float(p["R_o"]), o["skew"], o["shape"])
    c, s = math.cos(math.radians(centre)), math.sin(math.radians(centre))
    xy = xy @ np.array([[c, s], [-s, c]])
    return Polygon(xy)


# ------------------------------------------------------------------------------------------------ sector
def clip_to_sector(poly: Polygon, a_hi: float, radii) -> list[Polygon]:
    """The pieces of ``poly`` inside the sector 0 … a_hi [deg]; vertices on the sector sides that lie within
    :data:`SNAP_MM` of one of the circles ``radii`` are put exactly onto it (no slivers against the true arcs of the
    other layers)."""
    rmax = 10.0 * max(np.hypot(*np.asarray(poly.exterior.coords).T).max(), 1.0)
    wedge = Polygon([(0.0, 0.0), *_arc(rmax, 0.0, a_hi)])
    inter = poly.intersection(wedge)
    out = []
    for g in getattr(inter, "geoms", [inter]):
        if g.geom_type != "Polygon" or g.area < 1e-9:
            continue
        out.append(_snap_sides(g, a_hi, radii))
    return out


def _snap_sides(poly: Polygon, a_hi: float, radii) -> Polygon:
    radii = [float(r) for r in radii]

    def on_side(x, y):
        a = math.degrees(math.atan2(y, x))
        return min(abs(a), abs(a - a_hi), abs(a - a_hi + 360.0)) < 1e-7

    def circle(x, y):
        r = math.hypot(x, y)
        return next((rr for rr in radii if abs(r - rr) < 1e-7), None)

    def ring(coords):
        pts = []
        for x, y in list(coords)[:-1]:
            r = math.hypot(x, y)
            if on_side(x, y) and r > 0:
                for rr in radii:
                    if abs(r - rr) < SNAP_MM:
                        x, y = x * rr / r, y * rr / r
                        break
            pts.append((x, y))
        # an arc cut at a sector side keeps at least three points (else the CAD sees a chord beside the true arc of
        # the other layers – a sliver face): the middle of a cut arc segment is added on its circle
        out = []
        for i, (x, y) in enumerate(pts):
            out.append((x, y))
            u, v = pts[(i + 1) % len(pts)]
            rr = circle(x, y)
            if rr is not None and circle(u, v) == rr and (on_side(x, y) or on_side(u, v)):
                a0 = math.atan2(y, x)
                a1 = a0 + (math.atan2(v, u) - a0 + math.pi) % (2 * math.pi) - math.pi
                am = 0.5 * (a0 + a1)
                out.append((rr * math.cos(am), rr * math.sin(am)))
        return out

    return Polygon(ring(poly.exterior.coords), [ring(h.coords) for h in poly.interiors])


# ------------------------------------------------------------------------------------------------ winding
def tooth_coils(p: dict) -> list[tuple[int, int] | None]:
    """(phase, sign) of the coil around every tooth of the machine: the double-layer tooth-coil winding of
    TorqueForge (coil span 1, a coil on every tooth)."""
    from torqueforge.winding import generate_winding

    q, zp = int(p["N_slot"]), int(p["Zp"])
    w = generate_winding(q, 2 * zp, 1)
    return [(w.top[j].phase, w.top[j].sign) for j in range(q)]


def winding_factor_coils(p: dict) -> float:
    """Fundamental winding factor of the tooth coils of :func:`tooth_coils` (phase A, the coil-pitch factor of
    every coil included)."""
    q, zp = int(p["N_slot"]), int(p["Zp"])
    pitch = math.radians(zp * 360.0 / q)
    s, n = 0j, 0
    for j, c in enumerate(tooth_coils(p)):
        if c is None or c[0] != 0:
            continue
        s += c[1] * (np.exp(1j * j * pitch) - np.exp(1j * (j + 1) * pitch))
        n += 1
    return abs(s) / (2 * n) if n else 0.0
