"""The parts of a radial-flux machine beyond its active length, for the 3D view (numpy / shapely, no Qt):

* **end windings** – every coil of the winding (:class:`torqueforge.winding.WindingLayout`, ``coils``) closes over
  both stack ends: its two coil sides (the polygons of the cross-section) leave the slots axially and meet over the
  coil pitch in a rounded arch. The arch is drawn in the unrolled plane (circumferential arc length at the mean slot
  radius × axial distance from the stack end) and wrapped onto the cylinder; the section is swept along it and turns
  with the arch, so that the tube starts exactly on the coil side in the slot. Coils over more than one slot pitch
  cross the coils between their sides: the go half of every end winding lies in the inner half of the slot depth,
  the return half in the outer half (an involute "basket"); tooth coils keep their section. The field winding of an
  EESM closes around each pole the same way. The axial reach is that of the thermal model (Cooling › end-winding
  overhang, else from the end-turn length);
* **housing** (an outer rotor: the stationary hub inside the stator) with its overhang beyond the stack, **end
  caps**, **bearings** (inner and outer ring, balls) and the **shaft ends** – with the dimensions of the thermal
  network (:func:`torqueforge.thermal.builder.frame_dims`);
* **coolant** of the water jacket – a spiral channel (one channel of n turns) or n axial channels in the housing –
  and the **cooling fins** around the housing.

Every part carries how its temperature follows from the thermal operating point (:attr:`Extra.temp`, evaluated by
:func:`torqueforge3d.thermal3d.extra_values`) and the group it moves with in the exploded view (:attr:`Extra.move`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

ARC_DEG = 1.0  # arcs of the round parts: chords of at most this angle
FAN_FILL = 0.9  # crossing end windings: a bundle fills this share of the room between its neighbours
FAN_MAX = 2.2  # … widening at most this much
FAN_MIN = 0.45  # … and flattening at most this much where the room is narrower than the slot (flat end windings)
SECTION_POINTS = 24  # points of a swept section (end windings)
NOSE_RADIUS = 0.4  # crossing end windings: radius of the nose fillet / half width of the bundle (a pointed nose)
BEND_RADIUS = 1.3  # … radius of the bend out of the slot / half width (the sweep does not fold)
NOSE_WINDOW = (0.2, 0.5)  # … the change from the inner to the outer half: where the neighbour (one slot pitch
# along) comes closer than the bundle width, within these shares of the slot pitch on either side of the nose
BAND_GAP = 0.04  # … radial gap between the inner and the outer half / radial extent
HOUSING_COLOR = "#8F9AA6"  # cast aluminium
CAP_COLOR = "#A4AEB9"
BEARING_COLOR = "#737B85"
BALL_COLOR = "#D3D8DE"
COOLANT_COLOR = "#2F8FDC"
SHAFT_COLOR = "#8C9097"
SIDES = ("DE", "NDE")  # DE at z < 0, NDE at z > 0


@dataclass
class Extra:
    """One drawn part beyond the cross-section bodies (all sector copies shown, in place)."""

    key: str  # component (Components menu): coils_A …, field, housing, end_caps, bearings, coolant, rotor_shaft
    label: str  # legend
    color: str
    category: str  # opacity group of the viewer
    part: str  # "stator" | "rotor" (Display › show stator / rotor)
    move: str  # exploded view: "stator" (stays), "shaft", "field", "cap_DE", "cap_NDE"
    tri: np.ndarray  # (m, 3, 3) drawn triangles [mm]
    lines: np.ndarray  # (k, 2, 3) outline segments
    temp: dict  # temperature: {"kind": "node", "node"} | {"kind": "axial", "profile"} | {"kind": "end_turn", …}
    polygon: object = None  # a prism: its cross-section (in place) over z0 … z1 (cut faces from it)
    z0: float = 0.0
    z1: float = 0.0
    closed: np.ndarray | None = None  # not a prism: the closed surface (m', 3, 3) the cut faces are sliced from
    holed: bool = False  # its cut faces leave out the coolant (the housing around a spiral channel)
    corner: dict = field(default_factory=dict)  # per-corner data of the drawn triangles (end windings: s, xa, xb)
    closed_corner: dict = field(default_factory=dict)  # the same for the closed surface


# ------------------------------------------------------------------------------------------------ geometry helpers
def _ring(r0: float, r1: float, a0: float = 0.0, a1: float = 360.0) -> Polygon:
    """Annulus (sector a0 … a1 [deg]) r0 … r1 [mm]; a full annulus has a hole (r0 > 0)."""
    full = a1 - a0 >= 359.999
    n = max(8, int(math.ceil((a1 - a0) / ARC_DEG)))
    t = np.radians(np.linspace(a0, a1, n + 1))
    if full:
        t = t[:-1]
        outer = np.column_stack([r1 * np.cos(t), r1 * np.sin(t)])
        if r0 <= 1e-9:
            return Polygon(outer)
        return orient(Polygon(outer, [np.column_stack([r0 * np.cos(t), r0 * np.sin(t)])[::-1]]))
    outer = np.column_stack([r1 * np.cos(t), r1 * np.sin(t)])
    inner = (np.column_stack([r0 * np.cos(t), r0 * np.sin(t)])[::-1] if r0 > 1e-9 else np.zeros((1, 2)))
    return orient(Polygon(np.concatenate([outer, inner])))


def _rot(xy: np.ndarray, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray(xy, float) @ np.array([[c, s], [-s, c]])


def prism(poly, z0: float, z1: float, levels=(), max_edge: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Closed surface (triangles, outline segments) of ``poly`` extruded over z0 … z1; the side walls split at the
    axial ``levels`` (a temperature linear between them)."""
    from torqueforge3d.surface import _body_geometry

    caps, segs = _body_geometry(poly, max_edge)
    tri = [np.concatenate([caps, np.full((*caps.shape[:2], 1), z)], axis=2) for z in (z0, z1)]
    zs = np.unique(np.clip(np.concatenate([[z0, z1], np.asarray(levels, float)]), z0, z1))
    a, b = segs[:, 0], segs[:, 1]
    for zl, zh in zip(zs[:-1], zs[1:]):
        za, zb = np.full((len(a), 1), zl), np.full((len(a), 1), zh)
        p00, p10, p01, p11 = np.hstack([a, za]), np.hstack([b, za]), np.hstack([a, zb]), np.hstack([b, zb])
        tri += [np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)]
    lines = [np.stack([np.hstack([a, np.full((len(a), 1), z)]), np.hstack([b, np.full((len(a), 1), z)])], axis=1)
             for z in (z0, z1)]
    return np.concatenate(tri), np.concatenate(lines)


def _grid_tris(v: np.ndarray, closed_u: bool = True) -> np.ndarray:
    """Triangles of a structured surface ``v`` (ns, nu, k) (rows along the sweep, columns around the section)."""
    nu = v.shape[1]
    j1 = (np.arange(nu) + 1) % nu if closed_u else np.arange(1, nu)
    j0 = np.arange(nu) if closed_u else np.arange(nu - 1)
    a, b = v[:-1][:, j0], v[:-1][:, j1]
    c, d = v[1:][:, j0], v[1:][:, j1]
    t1 = np.stack([a, b, d], axis=2).reshape(-1, 3, *v.shape[2:])
    t2 = np.stack([a, d, c], axis=2).reshape(-1, 3, *v.shape[2:])
    return np.concatenate([t1, t2])


def _sphere(center: np.ndarray, radius: float, n_lat: int = 7, n_lon: int = 12) -> np.ndarray:
    lat = np.linspace(0, math.pi, n_lat + 1)
    lon = np.linspace(0, 2 * math.pi, n_lon + 1)[:-1]
    v = np.stack([np.outer(np.sin(lat), np.cos(lon)), np.outer(np.sin(lat), np.sin(lon)),
                  np.outer(np.cos(lat), np.ones_like(lon))], axis=2) * radius + center
    return _grid_tris(v)


# ------------------------------------------------------------------------------------------------ end windings
def _bezier(p0, p1, p2, p3, n) -> np.ndarray:
    """Points of a cubic Bézier curve: ``n`` equally spaced parameters, or the parameters ``n`` (array)."""
    t = (np.linspace(0.0, 1.0, n) if np.isscalar(n) else np.asarray(n, float))[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _resample(ring: np.ndarray, n: int) -> np.ndarray:
    """``n`` points along the closed polyline ``ring`` (k, 2) at equal arc length, from its first point."""
    pts = np.vstack([ring, ring[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n + 1)[:-1]
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def _section(poly, theta_c: float, r_ref: float, mirror: bool, n: int = SECTION_POINTS) -> tuple[np.ndarray, ...]:
    """A coil side in the frame of its end winding: (t, ρ) of ``n`` points around its outline (t: circumferential
    offset from the slot centre ``theta_c`` [rad] as arc length at ``r_ref``, mirrored for the return side; ρ: the
    radius) – counter-clockwise in (t, ρ), from the point furthest along +t – and the same points in x–y."""
    poly = orient(poly, 1.0)
    xy = np.asarray(poly.exterior.coords)[:-1]
    phi = np.angle(np.exp(1j * (np.arctan2(xy[:, 1], xy[:, 0]) - theta_c)))
    t = r_ref * phi * (-1.0 if mirror else 1.0)
    rho = np.hypot(xy[:, 0], xy[:, 1])
    pts = np.column_stack([t, rho])
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = np.roll(pts, -int(np.argmin(np.abs(ang))), axis=0)
    pts = _resample(pts, n)
    th = theta_c + (-1.0 if mirror else 1.0) * pts[:, 0] / r_ref
    return pts, np.column_stack([pts[:, 1] * np.cos(th), pts[:, 1] * np.sin(th)])


def _band(sec: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The section with its radii mapped linearly onto lo … hi."""
    out = sec.copy()
    r0, r1 = sec[:, 1].min(), sec[:, 1].max()
    out[:, 1] = lo + (sec[:, 1] - r0) / max(r1 - r0, 1e-9) * (hi - lo)
    return out


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def end_turn(poly_a, poly_b, theta_a: float, theta_b: float, r_ref: float, z_face: float, direction: float,
             reach: float, *, cross: bool, tau: float = 0.0, n_u: int = SECTION_POINTS) -> dict:
    """The end winding of one coil at one stack end: from the coil side ``poly_a`` (slot centre ``theta_a`` [rad])
    to ``poly_b`` (``theta_b`` > ``theta_a``), out of the face at ``z_face`` in ``direction`` (±1) up to ``reach``
    [mm] from it. ``cross``: the coil crosses others (go half inner, return half outer); ``tau``: the slot pitch as arc
    length at ``r_ref`` (crossing bundles fan out to fill the room between their neighbours). Returns the drawn triangles,
    the closed surface (with the two end sections) and per corner: s (0 … 1 along the arch), the matching point of
    each coil side in x–y (for the temperature at the slot exits)."""
    sa, xa = _section(poly_a, theta_a, r_ref, False, n_u)
    sb, xb = _section(poly_b, theta_b, r_ref, True, n_u)
    half_w = max(np.abs(sa[:, 0]).max(), np.abs(sb[:, 0]).max())
    if cross:  # the go half in the inner half of the radial extent, the return half in the outer half
        lo = min(sa[:, 1].min(), sb[:, 1].min())
        hi = max(sa[:, 1].max(), sb[:, 1].max())
        mid = 0.5 * (lo + hi)
        gap = BAND_GAP * (hi - lo)
        sa2, sb2 = _band(sa, lo, mid - gap), _band(sb, mid + gap, hi)
    else:
        sa2, sb2 = sa, sb
    xa_c, xb_c = r_ref * theta_a, r_ref * theta_b
    d = xb_c - xa_c
    reach = max(reach, 1.2 * half_w + 1.0)
    straight = max(min(max(0.18 * reach, 1.0), 12.0), 1.1 * half_w)  # the inner side of the bend stays outside
    top = max(reach - half_w, straight + 0.5 * half_w)  # the centre line at the nose
    p0, p3 = np.array([xa_c, straight]), np.array([xa_c + d / 2, top])
    rise = top - straight
    if cross:
        # lap end windings: diagonals up to a pointed nose. The handles from the radii of curvature at both ends of
        # the cubic (R = 1.5·h² / offset of the other handle): a nose fillet of about the half width – neighbouring
        # coils, one slot pitch apart, run parallel up to it – and a bend out of the slot that does not fold
        h2 = min(math.sqrt(NOSE_RADIUS * half_w * rise / 1.5), 0.45 * d / 2)
        h1 = min(max(math.sqrt(BEND_RADIUS * half_w * max(d / 2 - h2, 1e-9) / 1.5), 0.12 * rise), 0.6 * rise)
        n_half = max(14, min(30, int(math.ceil((d / 2 + rise) / max(0.3 * half_w, 0.5)))))
    else:
        h1, h2 = 0.55 * rise, 0.55 * d / 2
        n_half = max(10, min(22, int(math.ceil((d / 2 + top) / max(0.4 * half_w, 0.5)))))
    t = np.linspace(0.0, 1.0, n_half)
    if cross:  # denser towards the nose (its fillet is short)
        t = 1.0 - (1.0 - t) ** 1.6
    first = _bezier(p0, p0 + [0, h1], p3 - [h2, 0], p3, t)
    second = (first[::-1] * [-1, 1] + [2 * p3[0], 0])[1:]
    n_str = 4
    up = np.column_stack([np.full(n_str, xa_c), np.linspace(0.0, straight, n_str + 1)[:-1]])
    down = up[::-1] * [1, 1] + [d, 0]
    path = np.vstack([up, first, second, down])
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_len = s[-1]
    s = s / max(s_len, 1e-12)
    tang = np.gradient(path, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    normal = np.column_stack([tang[:, 1], -tang[:, 0]])
    # the section along the arch: A → A' over the straight part, A' → B' over the nose, B' → B over the last part
    s1 = s[n_str]
    s2 = s[len(path) - n_str - 1]
    w_in = _smooth(s / max(s1, 1e-9))[:, None, None]
    w_out = _smooth((s - s2) / max(1.0 - s2, 1e-9))[:, None, None]
    if cross:  # the change of half around the nose (in x), where the neighbour would come too close in the same half
        x_mid = xa_c + d / 2
        if tau > 0:
            tz = np.abs(np.gradient(path[:, 1]) / np.maximum(np.hypot(*np.gradient(path, axis=0).T), 1e-12))
            near = ((FAN_FILL * tau * tz < FAN_MIN * 2.0 * half_w * 1.05) & (np.arange(len(path)) > n_str)
                    & (path[:, 0] <= x_mid))
            gap = x_mid - path[near, 0].min() if near.any() else 0.0
            win = min(max(gap, NOSE_WINDOW[0] * tau), NOSE_WINDOW[1] * tau)
        else:
            win = 0.08 * d
        i_lo = int(np.searchsorted(path[: len(path) // 2 + 1, 0], x_mid - win))
        s_lo = s[min(max(i_lo, 0), len(s) - 1)]
        s_hi = 1.0 - s_lo
        w_nose = _smooth((s - s_lo) / max(s_hi - s_lo, 1e-9))[:, None, None]
    else:
        w_nose = _smooth(s)[:, None, None]
    a_part = sa + (sa2 - sa) * w_in
    b_part = sb2 + (sb - sb2) * w_out
    sec = a_part + (b_part - a_part) * w_nose  # (ns, nu, 2)
    if cross and tau > 0:
        # fitted to the room: neighbouring coils run parallel τ apart, τ·|t_z| across their path; the bundle widens or
        # flattens to fill most of it (back to the slot width at both exits; at the nose the halves change instead)
        hw = np.maximum(np.abs(sec[..., 0]).max(axis=1), 1e-9)
        target = np.clip(FAN_FILL * tau * np.abs(tang[:, 1]) / (2 * hw), FAN_MIN, FAN_MAX)
        target = np.convolve(np.pad(target, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        ramp = (w_in * (1 - w_out))[:, 0, 0]
        sec[..., 0] *= (1 + (target - 1) * ramp)[:, None]
    xp = path[:, None, 0] + sec[..., 0] * normal[:, None, 0]
    zp = np.maximum(path[:, None, 1] + sec[..., 0] * normal[:, None, 1], 0.0)  # never into the stack
    th = xp / r_ref
    v = np.stack([sec[..., 1] * np.cos(th), sec[..., 1] * np.sin(th), z_face + direction * zp], axis=2)
    tri = _grid_tris(v)
    ns, nu = v.shape[:2]
    s_grid = np.broadcast_to(s[:, None], (ns, nu))[..., None]
    xa_grid = np.broadcast_to(xa[None], (ns, nu, 2))
    xb_grid = np.broadcast_to(xb[None], (ns, nu, 2))
    corner = {"s": _grid_tris(s_grid)[..., 0], "xa": _grid_tris(xa_grid), "xb": _grid_tris(xb_grid)}
    caps = []
    cap_corner = {"s": [], "xa": [], "xb": []}
    for poly, xy_sec, val in ((poly_a, xa, 0.0), (poly_b, xb, 1.0)):
        from torqueforge3d.surface import _body_geometry

        c2, _ = _body_geometry(poly)
        caps.append(np.concatenate([c2, np.full((*c2.shape[:2], 1), z_face)], axis=2))
        cap_corner["s"].append(np.full(c2.shape[:2], val))
        cap_corner["xa" if val == 0 else "xb"].append(c2)
        cap_corner["xb" if val == 0 else "xa"].append(c2)  # (s = 0 / 1: only one side counts)
    closed = np.concatenate([tri, *caps])
    closed_corner = {k: np.concatenate([corner[k], *cap_corner[k]]) for k in corner}
    return {"tri": tri, "corner": corner, "closed": closed, "closed_corner": closed_corner,
            "length": s_len, "reach": top + half_w}


def _coil_side_polygons(model3d) -> dict:
    """(slot of the sector, "left" / "right") -> (polygon, material) of the stator coil sides of the cross-section."""
    sides = getattr(model3d.model2d, "coil_sides", None) or []
    regions = [r for r in model3d.regions if r.active and r.part == "stator" and r.material.startswith("Coil ")]
    seen, out = set(), {}
    for cs in sides:
        p = Point(*cs.point)
        for r in regions:
            if id(r.polygon) in seen:
                continue
            if r.polygon.contains(p):
                seen.add(id(r.polygon))
                out[(int(cs.slot), cs.side)] = (r.polygon, r.material)
                break
    return out


def _phase_color(material: str, flip: bool) -> str:
    from torqueforge.plotting import phase_color

    sign = 1 if material[6:7] == "+" else -1
    return phase_color("ABC".index(material[5]), -sign if flip else sign)


def stator_end_windings(model3d, layout, reach: float, copies: int) -> list[Extra]:
    """The end windings of the stator coils whose go side lies in the first ``copies`` sectors, at both ends."""
    if layout is None:
        return []
    sym = model3d.model2d.symmetry
    sides = _coil_side_polygons(model3d)
    if not sides:
        return []
    q = int(layout.slots)
    n_sec = int(sym.n_slots)
    pitch = 360.0 / q
    half = model3d.axial.stator_length / 2
    radii = [np.hypot(*np.asarray(p.exterior.coords).T) for p, _ in sides.values()]
    r_ref = float(np.mean([0.5 * (r.min() + r.max()) for r in radii]))
    span1 = int(layout.coil_span) <= 1

    def polygon(slot: int, side: str):
        j = slot % n_sec
        k = (slot - j) // n_sec
        if layout.single_layer:
            parts = [sides[(j, s)] for s in ("left", "right") if (j, s) in sides]
            if not parts:
                return None
            poly = shapely.union_all([p for p, _ in parts]).buffer(0)
            if poly.geom_type != "Polygon":
                poly = max(getattr(poly, "geoms", [poly]), key=lambda g: g.area)
            mat = parts[0][1]
        else:
            if (j, side) not in sides:
                return None
            poly, mat = sides[(j, side)]
        flip = sym.kind == "antiperiodic" and k % 2 == 1
        return shapely.affinity.rotate(poly, k * sym.angle_deg, origin=(0, 0)), mat, flip

    out = []
    for a, b, _ph in layout.coils:
        a, b = int(a), int(b)
        if not 0 <= a < copies * n_sec:
            continue
        b = a + (b - a) % q  # the return side counter-clockwise of the go side
        pa = polygon(a, "left")
        pb = polygon(b, "right")
        if pa is None or pb is None:
            continue
        (poly_a, mat, flip), (poly_b, _, _) = pa, pb
        th_a, th_b = math.radians((a + 0.5) * pitch), math.radians((b + 0.5) * pitch)
        # the slot centres from the polygons (the sector may start elsewhere than at slot 0's left edge)
        th_a = _centre_angle(poly_a, th_a)
        th_b = _centre_angle(poly_b, th_b)
        if th_b <= th_a:
            th_b += 2 * math.pi
        ph = mat[5]
        for side, z_face, direction in (("DE", -half, -1.0), ("NDE", half, 1.0)):
            et = end_turn(poly_a, poly_b, th_a, th_b, r_ref, z_face, direction, reach, cross=not span1,
                          tau=r_ref * math.radians(pitch))
            out.append(Extra(key=f"coils_{ph}", label=f"Phase {ph} end windings", color=_phase_color(mat, flip),
                             category="coils", part="stator", move="stator", tri=et["tri"],
                             lines=np.zeros((0, 2, 3)),
                             temp={"kind": "end_turn", "side": side, "z": z_face - direction * 0.05,
                                   "winding": "winding"},
                             closed=et["closed"], corner=et["corner"], closed_corner=et["closed_corner"]))
    return out


def _centre_angle(poly, guess: float) -> float:
    """The slot centre angle [rad] of a coil side: its slot is the pitch interval around ``guess``; the angle of the
    polygon's centroid is close to it – the guess (slot centre from the slot number) is kept unless the centroid lies
    more than 8° from it (another numbering), then the centroid angle."""
    c = poly.centroid
    a = math.atan2(c.y, c.x)
    diff = math.remainder(a - guess, 2 * math.pi)
    return guess if abs(diff) < math.radians(8.0) else a


def field_end_windings(model3d, reach: float, copies: int) -> list[Extra]:
    """The end windings of the field coils (EESM): each "Field +" coil side closes with the nearest "Field −" side
    (across its pole) in the shown sectors."""
    sym = model3d.model2d.symmetry
    regs = [r for r in model3d.regions if r.active and r.part == "rotor" and r.material.startswith("Field")]
    if not regs:
        return []
    seen, uniq = set(), []
    for r in regs:
        if id(r.polygon) not in seen:
            seen.add(id(r.polygon))
            uniq.append(r)
    cand = []  # (polygon, sign, sector) in the sectors around the shown ones
    for k in range(-1, copies + 1):
        flip = sym.kind == "antiperiodic" and k % 2 != 0
        for r in uniq:
            sign = 1 if "+" in r.material else -1
            cand.append((shapely.affinity.rotate(r.polygon, k * sym.angle_deg, origin=(0, 0)),
                         -sign if flip else sign, k))
    z_lo, z_hi = model3d.axial.part_range("rotor")
    out = []
    for poly, sign, k in cand:
        if sign < 0 or not 0 <= k < copies:
            continue
        ang = math.atan2(poly.centroid.y, poly.centroid.x)
        others = [(abs(math.remainder(math.atan2(q.centroid.y, q.centroid.x) - ang, 2 * math.pi)), q)
                  for q, sg, _k in cand if sg < 0]
        if not others:
            continue
        _d, partner = min(others, key=lambda t: t[0])
        th_p = math.atan2(partner.centroid.y, partner.centroid.x)
        pa, pb, ta, tb = poly, partner, ang, th_p
        if math.remainder(tb - ta, 2 * math.pi) < 0:
            pa, pb, ta, tb = partner, poly, th_p, ang
        tb = ta + (tb - ta) % (2 * math.pi)
        r_all = np.hypot(*np.concatenate([np.asarray(pa.exterior.coords), np.asarray(pb.exterior.coords)]).T)
        r_ref = float(0.5 * (r_all.min() + r_all.max()))
        for side, z_face, direction in (("DE", z_lo, -1.0), ("NDE", z_hi, 1.0)):
            et = end_turn(pa, pb, ta, tb, r_ref, z_face, direction, reach, cross=False)
            from torqueforge.plotting import DEFAULT_COLORS

            out.append(Extra(key="field", label="Field end windings", color=DEFAULT_COLORS["rotorCoil"],
                             category="coils", part="rotor", move="field", tri=et["tri"], lines=np.zeros((0, 2, 3)),
                             temp={"kind": "end_turn", "side": side, "z": z_face - direction * 0.05,
                                   "winding": "field"},
                             closed=et["closed"], corner=et["corner"], closed_corner=et["closed_corner"]))
    return out


# ------------------------------------------------------------------------------------------------ frame
@dataclass
class FrameDims:
    """Dimensions of the frame parts [mm] (from the thermal setup)."""

    outer_rotor: bool
    length: float  # stack
    r_hous_in: float
    r_hous_out: float
    r_shaft: float
    r_bore: float  # hollow shaft bore (0: solid)
    t_ec: float
    l_oh: float
    bearings: dict  # side -> {"r_seat", "r_out", "w"} (bore / 2, outer diameter / 2, width)
    rings: dict  # side -> radii of the end-cap rings (thermal nodes end_cap.<side>.<k>), inside out
    reach: float  # end-winding overhang
    reach_field: float
    slices: int
    jacket: dict | None  # layout, n, width, height, r (channel centre)
    fins: tuple[int, float, float]  # count, height, thickness
    notes: list = field(default_factory=list)


def frame_dims_of(ts, slices: int = 4) -> FrameDims:
    from torqueforge.thermal.builder import frame_dims

    raw = frame_dims(ts)
    fd = {k: v * 1e3 for k, v in raw.items() if isinstance(v, float)}
    bearings = {s: {k: v * 1e3 for k, v in b.items()} for s, b in raw["bearings"].items()}
    rings = {s: [r * 1e3 for r in rr] for s, rr in raw["rings"].items()}
    c = ts.cool
    jacket = None
    notes = list(raw["notes"])
    length = ts.L * 1e3
    if bool(c["th_jacket"]):
        n = max(1, int(c["th_j_channels"]))
        w, h = float(c["th_j_width"]), float(c["th_j_height"])
        wall = float(c["th_j_wall"])
        r_c = ts.r_stator_back * 1e3 + (wall + h / 2) * (1 if not ts.outer_rotor else -1)
        layout = c["th_j_layout"]
        if layout == "spiral" and w * (n + 1) >= length:
            w_draw = 0.8 * (length / (n + 1))
            notes.append(f"The spiral channel is drawn {w_draw:.1f} mm wide (its turns would overlap at {w:g} mm).")
            w = w_draw
        jacket = {"layout": layout, "n": n, "width": w, "height": h, "r": r_c}
    fins = (int(c["th_fin_count"]), float(c["th_fin_height"]), float(c["th_fin_thick"]))
    ew = ts.ew_overhang * 1e3
    ewf = (ts.l_end_field / math.pi * 1e3 + 2.0) if ts.l_end_field > 0 else 0.0
    return FrameDims(outer_rotor=ts.outer_rotor, length=length, r_hous_in=fd["r_hous_in"],
                     r_hous_out=fd["r_hous_out"], r_shaft=fd["r_shaft"], r_bore=fd["r_bore"],
                     t_ec=fd["t_ec"], l_oh=fd["l_oh"], bearings=bearings, rings=rings, reach=ew,
                     reach_field=ewf, slices=max(1, int(slices)), jacket=jacket, fins=fins, notes=notes)


def _slice_centres(length: float, n: int) -> np.ndarray:
    ls = length / n
    return -length / 2 + ls * (np.arange(n) + 0.5)


def frame_parts(dims: FrameDims, a0: float, a1: float, *, shaft_in_model: bool) -> list[Extra]:
    """Housing (hub), end caps, bearings, shaft ends, coolant and fins over the angles a0 … a1 [deg]."""
    out: list[Extra] = []
    full = a1 - a0 >= 359.999
    L, n_sl = dims.length, dims.slices
    half = L / 2
    zc = _slice_centres(L, n_sl)
    loh, tec = dims.l_oh, dims.t_ec
    z_cap = (half + loh, half + loh + tec)  # NDE; DE mirrored
    hous = [(-half - loh / 2, "frame.DE"), *[(float(z), f"housing.{s}") for s, z in enumerate(zc)],
            (half + loh / 2, "frame.NDE")]
    levels = [z for z, _ in hous]

    def add(key, label, color, cat, part, move, poly, z0, z1, temp, lv=(), holed=False, max_edge=None, ends=(1, 1)):
        tri, lines = prism(poly, z0, z1, lv, max_edge)
        n = len(lines) // 2
        keep = [lines[:n]] * ends[0] + [lines[n:]] * ends[1]
        lines = np.concatenate(keep) if n and keep else np.zeros((0, 2, 3))
        out.append(Extra(key, label, color, cat, part, move, tri, lines, temp, polygon=poly, z0=z0, z1=z1,
                         holed=holed))

    ri, ro = dims.r_hous_in, dims.r_hous_out
    housing_label = "Hub" if dims.outer_rotor else "Housing"
    axial = {"kind": "axial", "profile": hous}
    jk = dims.jacket
    channels = []
    if jk is not None and jk["layout"] != "spiral":
        n = jk["n"]
        dth = math.degrees(jk["width"] / jk["r"])
        for i in range(n):
            c = (i + 0.5) * 360.0 / n
            lo, hi = max(c - dth / 2, a0), min(c + dth / 2, a1)
            if hi - lo > 1e-6:
                channels.append(_ring(jk["r"] - jk["height"] / 2, jk["r"] + jk["height"] / 2, lo, hi))
    ring = _ring(ri, ro, a0, a1)
    for z0, z1, ends in ((-half - loh, -half, (1, 0)), (half, half + loh, (0, 1))):
        add("housing", housing_label, HOUSING_COLOR, "housing", "stator", "stator", ring, z0, z1, axial, levels,
            ends=ends)
    middle = ring
    if channels:
        middle = ring.difference(shapely.union_all(channels)).buffer(0)
    for g in getattr(middle, "geoms", [middle]):
        if g.area > 1e-6:
            add("housing", housing_label, HOUSING_COLOR, "housing", "stator", "stator", orient(g), -half, half,
                axial, levels, holed=jk is not None and jk["layout"] == "spiral", ends=(0, 0))
    # coolant
    if jk is not None:
        prof = [(-half - 1e-6, "jacket inlet"), *[(float(z), f"jacket.{s}") for s, z in enumerate(zc)]]
        temp = {"kind": "axial", "profile": prof}
        if jk["layout"] == "spiral":
            for tube, closed in _helix(jk, L, a0, a1):
                out.append(Extra("coolant", "Coolant (water jacket)", COOLANT_COLOR, "coolant", "stator", "stator",
                                 tube, np.zeros((0, 2, 3)), temp, closed=closed))
        else:
            for ch in channels:
                add("coolant", "Coolant (water jacket)", COOLANT_COLOR, "coolant", "stator", "stator", ch, -half,
                    half, temp, levels)
    # fins around the housing (inner rotor)
    n_f, h_f, t_f = dims.fins
    if n_f > 0 and h_f > 0 and not dims.outer_rotor:
        for i in range(n_f):
            c = (i + 0.5) * 360.0 / n_f
            if not a0 <= c < a1:
                continue
            d = np.array([math.cos(math.radians(c)), math.sin(math.radians(c))])
            tvec = np.array([-d[1], d[0]])
            r0, r1 = ro - 0.3, ro + h_f
            poly = Polygon([r0 * d - t_f / 2 * tvec, r1 * d - t_f / 2 * tvec, r1 * d + t_f / 2 * tvec,
                            r0 * d + t_f / 2 * tvec])
            add("housing", housing_label, HOUSING_COLOR, "housing", "stator", "stator", orient(poly), -half - loh,
                half + loh, axial, levels)
    # end caps (with a boss around the bearing seat), bearings, shaft ends
    rs_full = dims.r_shaft
    for side, sgn in (("DE", -1.0), ("NDE", 1.0)):
        bg = dims.bearings[side]
        rs, rbo, w_b = bg["r_seat"], bg["r_out"], bg["w"]
        boss = max(0.22 * rbo, 4.0)
        za, zb = sorted((sgn * z_cap[0], sgn * z_cap[1]))
        zm = 0.5 * (za + zb)
        edges = dims.rings[side]
        names = [f"end_cap.{side}.{k}" for k in range(len(edges) - 1)]
        cap = {"kind": "radial", "profile": [(math.sqrt(r0 * r1), n) for r0, r1, n in
                                             zip(edges[:-1], edges[1:], names, strict=True)]}
        fine = max((ro - rbo) / (2 * max(len(names), 1)), 3.0)  # cap faces fine enough for the radial profile
        add("end_caps", "End caps", CAP_COLOR, "housing", "stator", f"cap_{side}", _ring(rbo, ro, a0, a1), za, zb,
            cap, max_edge=fine)
        if w_b > tec + 0.5:  # the boss on both faces of the plate (not through it: the solids do not overlap)
            for b0, b1 in ((zm - w_b / 2, za), (zb, zm + w_b / 2)):
                add("end_caps", "End caps", CAP_COLOR, "housing", "stator", f"cap_{side}",
                    _ring(rbo, min(rbo + boss, ro), a0, a1), b0, b1, cap, max_edge=fine)
        bear = {"kind": "node", "node": f"bearing.{side}"}
        dr = rbo - rs
        ring_t = 0.24 * dr
        wr = 0.96 * w_b
        add("bearings", "Bearings", BEARING_COLOR, "housing", "stator", f"cap_{side}",
            _ring(rs, rs + ring_t, a0, a1), zm - wr / 2, zm + wr / 2, bear)
        add("bearings", "Bearings", BEARING_COLOR, "housing", "stator", f"cap_{side}",
            _ring(rbo - ring_t, rbo, a0, a1), zm - wr / 2, zm + wr / 2, bear)
        rm = 0.5 * (rs + rbo)
        d_ball = min(0.55 * dr, 0.8 * w_b)
        n_ball = max(6, int(2 * math.pi * rm / (1.5 * d_ball)))
        for i in range(n_ball):
            c = (i + 0.5) * 360.0 / n_ball
            if not a0 <= c < a1:
                continue
            ctr = np.array([rm * math.cos(math.radians(c)), rm * math.sin(math.radians(c)), zm])
            sph = _sphere(ctr, d_ball / 2)
            out.append(Extra("bearings", "Bearings", BALL_COLOR, "housing", "stator", f"cap_{side}", sph,
                             np.zeros((0, 2, 3)), bear, closed=sph))
        # shaft ends: from the rotor end (inner rotor: the shaft of the model) through the cap and beyond
        shaft_t = {"kind": "axial", "profile": _shaft_profile(dims, zc)}
        reach = (max(2.2 * rs, 30.0) if side == "DE" else max(0.4 * rs, 6.0))
        z_out = sgn * (half + loh + tec + reach)
        z_in = sgn * half if shaft_in_model else 0.0
        if dims.outer_rotor:
            z_in = 0.0
        # a bearing bore below the shaft diameter: the shaft steps down to its seat 1 mm before the bearing
        z_step = sgn * max(abs(zm) - w_b / 2 - 1.0, half + 0.5 * loh)
        pieces = [(z_in, z_out, rs_full)] if rs >= rs_full - 1e-6 else [(z_in, z_step, rs_full), (z_step, z_out, rs)]
        key = "rotor_shaft" if not dims.outer_rotor else "hub_shaft"
        for p0, p1, r_piece in pieces:
            za, zb = sorted((p0, p1))
            add(key, "Shaft", SHAFT_COLOR, "rotor" if not dims.outer_rotor else "stator",
                "rotor" if not dims.outer_rotor else "stator", "shaft" if not dims.outer_rotor else "stator",
                _ring(dims.r_bore, r_piece, a0, a1), za, zb, shaft_t, [z for z, _ in shaft_t["profile"]])
    del full
    return out


def _shaft_profile(dims: FrameDims, zc: np.ndarray) -> list:
    """Shaft temperature along z: the shaft ends (their node at the middle of the overhang and the cap), the shaft
    slices (inner rotor); an outer rotor's stationary shaft has only its two end nodes."""
    half = dims.length / 2
    ze = half + (dims.l_oh + dims.t_ec) / 2
    if dims.outer_rotor:
        return [(-ze, "shaft.DE"), (ze, "shaft.NDE")]
    return [(-ze, "shaft.DE"), *[(float(z), f"shaft.{s}") for s, z in enumerate(zc)], (ze, "shaft.NDE")]


def _helix(jk: dict, length: float, a0: float, a1: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The spiral channel within the angles a0 … a1: one tube piece per turn (rectangular section, axial width ×
    radial height), each closed at its ends."""
    n, w, h, r = jk["n"], jk["width"], jk["height"], jk["r"]
    z0, z1 = -length / 2 + w / 2, length / 2 - w / 2
    total = 360.0 * n
    out = []
    for k in range(int(math.ceil(n)) + 1):
        lo, hi = max(a0 + 360.0 * k, 0.0), min(a1 + 360.0 * k, total)
        if hi - lo < 1e-6:
            continue
        steps = max(2, int(math.ceil((hi - lo) / 2.0)))
        th = np.linspace(lo, hi, steps + 1)
        zc = z0 + (z1 - z0) * th / total
        rad = np.radians(th)
        sec = np.array([[r - h / 2, -w / 2], [r + h / 2, -w / 2], [r + h / 2, w / 2], [r - h / 2, w / 2]])
        v = np.stack([np.stack([sec[:, 0] * math.cos(t), sec[:, 0] * math.sin(t), z + sec[:, 1]], axis=1)
                      for t, z in zip(rad, zc, strict=True)])
        tube = _grid_tris(v)
        caps = np.stack([np.stack([v[i][0], v[i][1], v[i][2]]) for i in (0, -1)] +
                        [np.stack([v[i][0], v[i][2], v[i][3]]) for i in (0, -1)])
        out.append((tube, np.concatenate([tube, caps])))
    return out


# ------------------------------------------------------------------------------------------------ all of it
def machine_extras(model3d, layout, ts, copies: int, slices: int = 4) -> tuple[list[Extra], list[str]]:
    """Every part beyond the cross-section bodies for ``copies`` sector copies (all of them: the full machine):
    end windings and – with a thermal setup ``ts`` (None: the machine has no thermal model) – the frame. Returns
    (parts, notes)."""
    sym = model3d.model2d.symmetry
    full = copies >= sym.repeats
    a0, a1 = (0.0, 360.0) if full else (0.0, copies * sym.angle_deg)
    notes: list[str] = []
    dims = frame_dims_of(ts, slices) if ts is not None else None
    reach = dims.reach if dims is not None else None
    if reach is None:  # no thermal setup: a quarter of the coil pitch at the slot radius, at least 10 mm
        q = max(int(getattr(layout, "slots", 0) or 1), 1)
        span = max(int(getattr(layout, "coil_span", 1) or 1), 1)
        sides = _coil_side_polygons(model3d)
        r = np.mean([np.hypot(*np.asarray(p.exterior.coords).T).mean() for p, _ in sides.values()]) if sides else 50
        reach = max(0.3 * 2 * math.pi * r * span / q, 10.0)
    out = stator_end_windings(model3d, layout, reach, copies if not full else sym.repeats)
    reach_f = dims.reach_field if dims is not None and dims.reach_field > 0 else 0.6 * reach
    out += field_end_windings(model3d, reach_f, copies if not full else sym.repeats)
    if dims is not None:
        shaft = any(r.material == "Shaft" and r.active for r in model3d.regions)
        out += frame_parts(dims, a0, a1, shaft_in_model=shaft)
        notes += dims.notes
    return out, notes
