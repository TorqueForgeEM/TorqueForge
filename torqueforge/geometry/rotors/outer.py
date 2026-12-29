"""Outer rotors (outer runner, outer rotor of a double-rotor machine).

The rotor is a ring outside the stator: ``r_in`` is its radius at the air gap, ``r_out`` its outside.
Every shape is built for one pole in the pole frame (+x = pole axis) and replicated with alternating
polarity. In the pole frame "north" drives flux *inwards* across the gap; ``_finish`` then reverses all
magnets so that, as for the inner rotors, the first pole drives flux radially *outwards* through the gap
(the stator sees the same polarity from both rotors of a double-rotor machine: the flux passes through).

* Straight constructions (surface and inset magnets, bars, V layers, spokes, salient poles and their
  coils, rotor slots) are built natively: the inner-rotor construction mirrored at the air gap, i.e. the
  depth is measured outwards from ``r_in``; magnets stay rectangles and V layers open towards the gap.
* Flux barriers of the reluctance rotors (fluid, circular-arc, U, straight) are the inversion
  z → r_in²/z̄ of the inner-rotor barriers at the gap circle. The inversion is conformal: flow lines of
  the inner rotor map to flow lines of the outer one, circles to circles; the depths and thicknesses
  are converted exactly at the pole axis.

Every builder returns the magnetisation of each magnet piece in ``para["magnet_dirs"]`` and the
dimension overlay of its parameters in ``para["dims"]`` (``{key: [dimension dicts]}``, first pole).
"""

from __future__ import annotations

import math

import numpy as np
from shapely import affinity, segmentize
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShPolygon

from ..shapes import (
    GRID,
    annular_sector,
    annulus,
    arc_points,
    disk,
    has_overlap,
    interior_point,
    intersect,
    polygon,
    regions,
    rotate,
    subtract,
    union,
)
from .common import fit_to_pole
from .eesm import check_rotor_teeth, pole_head_arc, slots_per_pole
from .extra import (
    _barrier_layers,
    _valid,
    halbach_main_ratio,
    halbach_points,
    halbach_segments,
    halbach_text,
    segment_frame,
    u_barrier_layers,
)
from .fillets import flank_fillet, line_fillet, radius_dims
from .layers import split_layer
from .synrm import fluid_barriers, layer_specs

YOKE_OVERLAP = 0.01  # [mm] the pole bodies of the salient rotor reach this far into the yoke


# ---------------------------------------------------------------------- common
def _setup(geom: dict, num_poles: int, rotate_deg: float):
    Zp = geom.get("Zp", geom.get("z_p", 4))
    pitch = math.pi / Zp
    n_poles = min(2 * Zp, num_poles)
    return Zp, pitch, n_poles, math.radians(rotate_deg), n_poles == 2 * Zp


def ring(r_in: float, r_out: float, n_poles: int, pitch: float, rot: float, is_full: bool):
    """Rotor ring (full machine) or ring sector under the drawn poles."""
    if is_full:
        return annulus(r_in, r_out, 360)
    total = n_poles * pitch
    return annular_sector(r_in, r_out, rot, rot + total, max(40, round(math.degrees(total))))


def periodic_ring(r_in: float, r_out: float, n_poles: int, pitch: float, rot: float, is_full: bool):
    """As :func:`ring`, with the same arc points in every pole (a whole number of chords per pole): a circle inside
    the rotor that FEMM draws as a polyline is cut at both sector edges of a rotor turned against the sector (double
    rotor with a shifted outer side) through equal chords – periodic partners."""
    if is_full:
        return annulus(r_in, r_out, 360)
    per_pole = math.ceil(max(40, round(math.degrees(n_poles * pitch))) / n_poles)
    return annular_sector(r_in, r_out, rot, rot + n_poles * pitch, n_poles * per_pole + 1)


def _pole_wedge(pitch: float, r_max: float, r_rib: float, rib: float):
    """Pole frame: |polar angle| ≤ pitch/2 minus a rib of width ``rib`` (measured at ``r_rib``) per side."""
    half = pitch / 2 - rib / (2 * r_rib)
    th = np.linspace(-half, half, 90)
    return polygon(np.concatenate([[0.0], 2 * r_max * np.cos(th)]), np.concatenate([[0.0], 2 * r_max * np.sin(th)]))


def _poly(*pts):
    return polygon([p[0] for p in pts], [p[1] for p in pts])


def _mirror(g):
    return affinity.scale(g, 1.0, -1.0, origin=(0.0, 0.0))


def _dir_deg(v) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


class _Dims:
    """Dimension overlay of the first pole (pole frame → machine frame by ``deg``)."""

    def __init__(self, deg: float):
        self.deg, self.out = deg, {}
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        self._t = lambda p: (float(p[0] * c - p[1] * s), float(p[0] * s + p[1] * c))

    def lin(self, key, p1, p2, text):
        self.out.setdefault(key, []).append({"kind": "linear", "text": text, "p1": self._t(p1), "p2": self._t(p2)})

    def radius(self, key, r, th_local, text):
        th = th_local + math.radians(self.deg)
        self.out.setdefault(key, []).append({"kind": "radius", "text": text, "center": (0.0, 0.0),
                                             "p2": (r * math.cos(th), r * math.sin(th))})

    def angle(self, key, r, th1, th2, text):
        d = math.radians(self.deg)
        self.out.setdefault(key, []).append({"kind": "angle", "text": text, "center": (0.0, 0.0), "r": r,
                                             "th1": th1 + d, "th2": th2 + d})

    def region(self, key, geom, text):
        if geom is not None and not geom.is_empty:
            g = rotate(geom, self.deg)
            c = g.representative_point()
            self.out.setdefault(key, []).extend([{"kind": "region", "geom": g},
                                                 {"kind": "callout", "text": text, "p1": (c.x, c.y)}])


def _mm(sym, v):
    return f"{sym} = {v:.2f} mm"


def _assemble(geom, pitch, n_poles, rot, is_full, pieces, barriers=None, extra=None, alternate_keys=False):
    """Replicate pole-frame ``pieces`` ``(polygon, local north magnetisation [deg] or None)`` with
    alternating polarity (first pole north) and cut magnets, barriers and ``extra`` (dict key → pole-frame
    polygon, e.g. coils) from the ring. ``alternate_keys``: neighbouring pieces alternate between the north
    and south keys (they would merge otherwise, e.g. Halbach segments)."""
    r_in, r_out = geom["r_in"], geom["r_out"]
    north, south, bars, dirs = [], [], [], []
    more: dict[str, list] = {k: [] for k in (extra or {})}
    idx = 0
    for k in range(1, n_poles + 1):
        deg = math.degrees((k - 0.5) * pitch + rot)
        north_pole = k % 2 == 1
        for poly, local in pieces:
            if poly is None or poly.is_empty:
                continue
            g = _valid(rotate(poly, deg))
            key_north = (idx % 2 == 0) if alternate_keys else north_pole
            (north if key_north else south).append(g)
            idx += 1
            if local is not None:
                ang = (deg + local + (0.0 if north_pole else 180.0)) % 360
                # one label per separate part (e.g. a magnet split by a centre web)
                dirs += [(interior_point(part), ang) for part in getattr(g, "geoms", [g]) if part.area > 1e-6]
        if barriers is not None and not barriers.is_empty:
            bars.append(_valid(rotate(barriers, deg)))
        for key, g in (extra or {}).items():
            if g is not None and not g.is_empty:
                more[key].append(_valid(rotate(g, deg)))
    polys = {"magnets_north": union(*north), "magnets_south": union(*south), "barriers": union(*bars)}
    for key, gs in more.items():
        # full machine: pieces of neighbouring poles meeting on a pole boundary (e.g. the two halves of the air gap
        # between two magnets) are snapped so they merge into one region – also across the seam at 0°
        polys[key] = union(*gs, grid_size=GRID if is_full else None)
    solid = union(polys["magnets_north"], polys["magnets_south"], polys["barriers"], *(polys[k] for k in more))
    polys["iron"] = subtract(ring(r_in, r_out, n_poles, pitch, rot, is_full), solid)
    return polys, dirs


def _finish(geom, Zp, polys, dirs, dims, extra_para=None,
            check=("iron", "magnets_north", "magnets_south", "barriers")):
    # first pole: radially outward air-gap flux (same convention as the inner rotors) – the magnets built
    # with "north towards the gap" are reversed, the north/south keys swap
    dirs = [(pt, (ang + 180.0) % 360) for pt, ang in dirs]
    if "magnets_north" in polys:
        polys["magnets_north"], polys["magnets_south"] = polys["magnets_south"], polys["magnets_north"]
    para = {"parameters": {**geom, "Zp": Zp}, "magnet_dirs": dirs, "dims": dims.out,
            "region_points": {k: interior_point(g) for k, g in polys.items() if not g.is_empty},
            "outer_rotor": True}
    para.update(extra_para or {})
    valid = not polys["iron"].is_empty and not has_overlap([polys[k] for k in check if k in polys])
    return polys, para, valid


def _common_dims(d: _Dims, geom, pitch, r_gap_key="r_in"):
    r_in, r_out = geom["r_in"], geom["r_out"]
    if r_gap_key == "r_in":
        d.radius("r_in", r_in, -0.3 * pitch, _mm("r_in (air gap)", r_in))
    d.radius("r_out", r_out, 0.3 * pitch, _mm("r_out", r_out))


# ---------------------------------------------------------------------- surface magnets
def _surface_geom(geom):
    """Surface rotors: the magnets sit on the iron ring (r_iron_in … r_out); air-gap radius r_iron_in − h_m."""
    g = dict(geom)
    g["r_in"] = geom["r_iron_in"] - geom["magnet_thickness"]
    return g


def _surface_dims(d, geom, pitch, half_arc, key_arc="alpha_m"):
    r_fe, h = geom["r_iron_in"], geom["magnet_thickness"]
    d.radius("r_iron_in", r_fe, 0.0, _mm("r_iron_in", r_fe))
    d.lin("magnet_thickness", (r_fe - h, 0.0), (r_fe, 0.0), _mm("h_m", h))
    d.radius("r_out", geom["r_out"], 0.3 * pitch, _mm("r_out", geom["r_out"]))
    d.angle(key_arc, r_fe - h / 2, -half_arc, half_arc,
            f"{key_arc} = {geom[key_arc]:g} ({math.degrees(2 * half_arc):.1f}° of {math.degrees(pitch):.1f}°)")


def outer_spmsm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Arc magnets on the inside of the rotor yoke; magnetisation parallel (pole axis) or radial."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    g = _surface_geom(geom)
    r_fe, h = geom["r_iron_in"], geom["magnet_thickness"]
    hs = geom["alpha_m"] * pitch / 2
    mag = annular_sector(r_fe - h, r_fe, -hs, hs, arc_points(2 * hs, 31, 2.0))
    # air between the magnets, both halves inside this pole (the modelled sector ends on pole boundaries)
    n_gap = arc_points(pitch / 2 - hs, 9, 2.0)
    gaps = union(annular_sector(r_fe - h, r_fe, hs, pitch / 2, n_gap),
                 annular_sector(r_fe - h, r_fe, -pitch / 2, -hs, n_gap))
    radial = geom.get("magnetization", "parallel") == "radial"
    pieces = [(mag, 180.0)]
    polys, dirs = _assemble(g, pitch, n_poles, rot, is_full, pieces, extra={"inter_magnet_air": gaps})
    if radial:  # radial: inwards on north poles, outwards on south poles (taken at the magnet centre)
        out = []
        for k, (pt, _) in enumerate(dirs):
            ang = math.degrees(math.atan2(pt[1], pt[0]))
            out.append((pt, (ang + (180.0 if k % 2 == 0 else 0.0)) % 360))
        dirs = out
    polys["iron"] = subtract(polys["iron"], polys["inter_magnet_air"])
    if not is_full:
        polys["inter_magnet_air"] = intersect(polys["inter_magnet_air"], ring(g["r_in"], g["r_out"], n_poles, pitch,
                                                                              rot, False))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _surface_dims(d, geom, pitch, hs)
    d.region("magnetization", mag, "radial magnetisation" if radial else "parallel magnetisation (pole axis)")
    # radial: ``magnet_dirs`` holds the direction at each magnet centre (drawing); the FEMM model magnetises the
    # pieces at these points radially everywhere ("theta" / "theta+180", femm.model._radial_direction)
    extra = {"r_gap": g["r_in"]} | ({"radial_magnets": [pt for pt, _ in dirs]} if radial else {})
    return _finish(g, Zp, polys, dirs, d, extra)


def outer_spmsm_loaf_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Bread-loaf magnets: back on the yoke arc, the face towards the gap an arc of radius
    loaf_ratio·r_gap (>= r_gap, centre beyond the machine axis), flatter than the gap circle, so the
    edges recede from the gap (thinner edges); parallel magnetisation."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    g = _surface_geom(geom)
    r_fe, r_gap = geom["r_iron_in"], g["r_in"]
    hs = geom["alpha_m"] * pitch / 2
    R_l = geom["loaf_ratio"] * r_gap
    if R_l < r_gap:
        raise ValueError("Bread-loaf radius must not be smaller than the air-gap radius (loaf_ratio >= 1).")
    c = r_gap - R_l  # centre of the loaf arc on the pole axis (on the far side of the machine axis)
    th = np.linspace(-hs, hs, 41)
    r_face = c * np.cos(th) + np.sqrt(np.maximum(R_l**2 - (c * np.sin(th)) ** 2, 0.0))
    if r_face.max() > r_fe - 0.3:
        raise ValueError("Bread-loaf magnet too thin at its edges – increase the loaf radius or reduce the arc.")
    tb = np.linspace(hs, -hs, 31)
    mag = polygon(np.concatenate([r_face * np.cos(th), r_fe * np.cos(tb)]),
                  np.concatenate([r_face * np.sin(th), r_fe * np.sin(tb)]))
    polys, dirs = _assemble(g, pitch, n_poles, rot, is_full, [(mag, 180.0)])
    polys["iron"] = subtract(ring(r_fe, geom["r_out"], n_poles, pitch, rot, is_full),  # air between the magnets
                             union(polys["magnets_north"], polys["magnets_south"]))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _surface_dims(d, geom, pitch, hs)
    d.radius("loaf_ratio", R_l, math.pi, f"loaf radius = {R_l:.1f} mm ({geom['loaf_ratio']:g}·r_gap)")
    d.out["loaf_ratio"][0]["center"] = d._t((c, 0.0))
    d.out["loaf_ratio"][0]["p2"] = d._t((c + R_l, 0.0))
    return _finish(g, Zp, polys, dirs, d, {"r_gap": r_gap, "edge_thickness": float(r_fe - r_face.max())})


def outer_spmsm_bar_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Flat rectangular magnets (bars) on the inside of the yoke: the back sits in a flat seat milled into the yoke,
    the face towards the gap is flat, so the gap is smallest at the pole centre (r_iron_in − h_m, the radius used for
    the air gap) and grows towards the magnet edges; parallel magnetisation."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    g = _surface_geom(geom)
    r_fe, h, w = geom["r_iron_in"], geom["magnet_thickness"], geom["w_m"]
    x0 = r_fe - h  # face towards the gap
    if x0 <= 0:
        raise ValueError("The magnets are thicker than the yoke's inner radius.")
    if math.atan2(w / 2, x0) >= pitch / 2:
        raise ValueError("The bar magnets are wider than a pole pitch – reduce the magnet width.")
    if math.hypot(r_fe, w / 2) >= geom["r_out"] - 0.5:
        raise ValueError("The magnet seats cut through the yoke – reduce the magnet width or enlarge r_out.")
    if math.hypot(x0, w / 2) >= r_fe - 0.05:
        raise ValueError("The magnet edges reach the yoke circle r_iron_in – make the magnets thicker or narrower.")
    mag = _poly((x0, -w / 2), (r_fe, -w / 2), (r_fe, w / 2), (x0, w / 2))
    # air beside and in front of the bar, one piece per side, built from exact points: the corner where the magnet
    # side leaves the yoke circle lies on both (a boolean cut would put it on the polygon arc, µm off the magnet)
    xq = math.sqrt(r_fe**2 - (w / 2) ** 2)
    tq = math.atan2(w / 2, xq)
    arc = lambda r, t0, t1: [(r * math.cos(t), r * math.sin(t))
                             for t in np.linspace(t0, t1, max(2, round(math.degrees(abs(t1 - t0))) + 1))]
    lower = [(x0, 0.0), (x0, -w / 2), (xq, -w / 2), *arc(r_fe, -tq, -pitch / 2)[1:], *arc(x0, -pitch / 2, 0.0)[:-1]]
    air = union(_poly(*lower), _poly(*[(x, -y) for x, y in lower]))
    polys, dirs = _assemble(g, pitch, n_poles, rot, is_full, [(mag, 180.0)], extra={"inter_magnet_air": air})
    d = _Dims(math.degrees(0.5 * pitch + rot))
    d.radius("r_iron_in", r_fe, 0.0, _mm("r_iron_in", r_fe))
    d.lin("magnet_thickness", (x0, 0.0), (r_fe, 0.0), _mm("h_m", h))
    d.lin("w_m", (x0, -w / 2), (x0, w / 2), _mm("w_m", w))
    d.radius("r_out", geom["r_out"], 0.3 * pitch, _mm("r_out", geom["r_out"]))
    return _finish(g, Zp, polys, dirs, d, {"r_gap": x0})


def outer_spmsm_inset_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Magnets sunk into the rotor at the gap; iron teeth between them reach the gap."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, h = geom["r_in"], geom["magnet_thickness"]
    hs = geom["alpha_m"] * pitch / 2
    mag = annular_sector(r_in, r_in + h, -hs, hs, arc_points(2 * hs, 31))
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, [(mag, 180.0)])
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    d.lin("magnet_thickness", (r_in, 0.0), (r_in + h, 0.0), _mm("h_m", h))
    d.angle("alpha_m", r_in + h / 2, -hs, hs, f"alpha_m = {geom['alpha_m']:g}")
    return _finish(geom, Zp, polys, dirs, d)


def outer_spmsm_consequent_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Consequent pole: magnets (all north) on every other pole, iron poles in between."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    g = _surface_geom(geom)
    r_fe, h = geom["r_iron_in"], geom["magnet_thickness"]
    r_gap = g["r_in"]
    hm, hi = geom["alpha_m"] * pitch / 2, geom["alpha_iron"] * pitch / 2
    mags, air, dirs = [], [], []
    for k in range(1, n_poles + 1):
        th = (k - 0.5) * pitch + rot
        half = hm if k % 2 else hi
        if k % 2:
            m = annular_sector(r_gap, r_fe, th - half, th + half, arc_points(2 * half, 31, 2.0))
            mags.append(m)
            dirs.append((interior_point(m), (math.degrees(th) + 180.0) % 360))
        n_air = arc_points(pitch / 2 - half, 9)
        air += [annular_sector(r_gap, r_fe, th - pitch / 2, th - half, n_air),
                annular_sector(r_gap, r_fe, th + half, th + pitch / 2, n_air)]
    polys = {"magnets_north": union(*mags), "magnets_south": ShPolygon(),
             "inter_magnet_air": union(*air, grid_size=GRID if is_full else None)}  # full: halves merge
    polys["iron"] = subtract(ring(r_gap, geom["r_out"], n_poles, pitch, rot, is_full),
                             union(polys["magnets_north"], polys["inter_magnet_air"]))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _surface_dims(d, geom, pitch, hm)
    d.angle("alpha_iron", r_fe - h / 2, pitch - hi, pitch + hi, f"alpha_Fe = {geom['alpha_iron']:g}")
    return _finish(g, Zp, polys, dirs, d, {"r_gap": r_gap})


# The magnetisation turns against the direction of travel: the field is focused on the inner side of the
# ring, i.e. into the air gap of an outer rotor (opposite sense to the inner-rotor array)
HALBACH_SENSE_OUTER = 1


def outer_spmsm_halbach_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Halbach array on the inside of the rotor yoke, field focused into the air gap."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    g = _surface_geom(geom)
    r_fe, h, m = geom["r_iron_in"], geom["magnet_thickness"], int(geom["segments"])
    north, south, dirs, frames = [], [], [], []
    th_c = pitch / 2 + rot
    for j, (t0, t1, t, rel) in enumerate(halbach_segments(geom, Zp, n_poles, rot, is_full)):
        seg = annular_sector(r_fe - h, r_fe, t0, t1, halbach_points(t0, t1, pitch, geom))
        (north if j % 2 == 0 else south).append(seg)
        # radial inwards at the centre of the first (north) pole, turning with the position
        dirs.append((interior_point(seg), (math.degrees(t) + 180.0 + HALBACH_SENSE_OUTER * rel) % 360))
        frames.append(segment_frame(seg, t0, t1, t))
    polys = {"magnets_north": union(*north), "magnets_south": union(*south)}
    polys["iron"] = subtract(ring(r_fe, geom["r_out"], n_poles, pitch, rot, is_full), union(*north, *south))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    d.radius("r_iron_in", r_fe, 0.0, _mm("r_iron_in", r_fe))
    d.lin("magnet_thickness", (r_fe - h, 0.0), (r_fe, 0.0), _mm("h_m", h))
    d.radius("r_out", geom["r_out"], 0.3 * pitch, _mm("r_out", geom["r_out"]))
    if geom.get("halbach_layout", "equal") == "main":
        hm = halbach_main_ratio(geom) * pitch / 2
        d.angle("segments", r_fe - h / 2, -hm, hm, f"{m} segments per pole (main magnet + {m - 1} side)")
        d.angle("halbach_main", r_fe - h / 2, -hm, hm,
                f"main magnet {halbach_main_ratio(geom):g}·τ_p ({math.degrees(2 * hm):.1f}°)")
    else:
        span = pitch / m
        d.angle("segments", r_fe - h / 2, -span / 2, span / 2,
                f"{m} segments per pole ({math.degrees(span):.1f}° each)")
    for key in ("halbach_mode", "halbach_layout", "halbach_angles", "halbach_side_angle"):
        d.region(key, rotate(union(*north, *south), -d.deg), halbach_text(geom))  # region in the pole frame
    extra = {"r_gap": g["r_in"], "magnet_frames": frames}
    if geom.get("halbach_mode") == "ideal":  # continuous: inwards + 180° (the polarity flip of _finish) = + 0°
        from .extra import halbach_expression

        extra["magdir_expr"] = halbach_expression(HALBACH_SENSE_OUTER * Zp, math.degrees(th_c), 0.0)
        extra["magdir_law"] = (HALBACH_SENSE_OUTER * Zp, math.degrees(th_c), 0.0)
    return _finish(g, Zp, polys, dirs, d, extra)


# ---------------------------------------------------------------------- interior magnets
def _bar(r_in, pitch, r_m, w_m, h_m, w_bridge, l_barrier, w_web=0.0):
    """Flat magnet across the pole axis, gap-side face at r_m, with air pockets at its ends that run
    towards the gap and end at the bridge circle r_in + w_bridge."""
    r_b = r_in + w_bridge
    hw = min(w_m / 2, (r_m) * math.tan(pitch / 2) - 2 * w_bridge)
    x0, x1 = r_m, r_m + h_m
    ys = (w_web / 2, hw)
    mag = _poly((x0, ys[0]), (x1, ys[0]), (x1, ys[1]), (x0, ys[1]))
    # pocket: from the magnet end towards the gap, clipped at the bridge circle and the pole rib
    y_end = min(hw + l_barrier, r_b * math.sin(pitch / 2) - w_bridge)
    pocket = _poly((x0, hw), (x1, hw), (x1, y_end), (r_b * 0.5, y_end), (r_b * 0.5, hw))
    pocket = subtract(intersect(pocket, _pole_wedge(pitch, x1 * 2, r_b, 2 * w_bridge)), disk(r_b, 1440))
    pocket = subtract(pocket, mag)
    web = _poly((x0, -ys[0]), (x1, -ys[0]), (x1, ys[0]), (x0, ys[0])) if w_web > 0 else None
    mag_all = union(mag, _mirror(mag))
    bars = union(pocket, _mirror(pocket))
    return mag, mag_all, bars, web, hw


def outer_ipmsm_i_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """One flat magnet per pole (optionally split by a centre web), end pockets towards the gap."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in = geom["r_in"]
    half, _mag_all, bars, _, hw = _bar(r_in, pitch, geom["r_m"], geom["w_m"], geom["h_m"], geom["w_bridge"],
                                      geom["l_barrier"], geom.get("w_web", 0.0))
    pieces = [(half, 180.0), (_mirror(half), 180.0)]
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, bars)
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    r_m, h = geom["r_m"], geom["h_m"]
    d.radius("r_m", r_m, 0.0, _mm("r_m", r_m))
    d.lin("w_m", (r_m + h + 1, -hw), (r_m + h + 1, hw), _mm("w_m", 2 * hw))
    d.lin("h_m", (r_m, hw * 0.5), (r_m + h, hw * 0.5), _mm("h_m", h))
    d.lin("w_web", (r_m + h / 2, -geom.get("w_web", 0.0) / 2), (r_m + h / 2, geom.get("w_web", 0.0) / 2),
          _mm("w_web", geom.get("w_web", 0.0)))
    d.lin("w_bridge", (r_in, 0.0), (r_in + geom["w_bridge"], 0.0), _mm("w_bridge", geom["w_bridge"]))
    d.region("l_barrier", bars, f"end barriers, {geom['l_barrier']:.1f} mm")
    return _finish(geom, Zp, polys, dirs, d)


def _v_layer(r_in, alpha_v, w_m, h_m, r_apex, w_web, w_bridge, l_barrier, l_barrier_in, min_scale=0.3):
    """V layer of an outer rotor: apex deep in the rotor (r_apex), the legs run towards the gap and open
    towards it (V-angle alpha_v). Upper leg in the pole frame; returns (magnet, barriers, points, w_m)."""
    gamma = math.radians(alpha_v / 2)
    u = np.array([-math.cos(gamma), math.sin(gamma)])  # along the leg, towards the gap
    n = np.array([math.sin(gamma), math.cos(gamma)])  # across the leg, away from the pole axis
    p_web = np.array([r_apex, w_web / 2])
    p1 = p_web + l_barrier_in * u
    p2 = p1 + h_m * n
    r_b = r_in + w_bridge

    def end(w):
        return p1 + w * u, p2 + w * u

    p4, p3 = end(w_m)
    r_min = min(np.linalg.norm(p) for p in (p1, p2, p3, p4))
    if r_min < r_b:  # keep the magnet outside the gap-side bridge
        lo, hi = 0.0, w_m
        for _ in range(60):
            mid = (lo + hi) / 2
            q4, q3 = end(mid)
            lo, hi = (mid, hi) if min(np.linalg.norm(q4), np.linalg.norm(q3)) > r_b else (lo, mid)
        if lo > min_scale * w_m:
            w_m = lo
        p4, p3 = end(w_m)
    mag = _poly(p1, p2, p3, p4)
    bar_in = _poly(p_web, p1, p2) if l_barrier_in > 0 else None
    # tip: from the magnet end along the leg towards the gap, ending at the bridge circle
    m = (p3 + p4) / 2
    b = float(m @ u)
    disc = b * b - (float(m @ m) - r_b**2)
    t_max = (-b - math.sqrt(disc)) if disc > 0 else l_barrier
    t = max(0.0, min(l_barrier, t_max))
    tip = m + t * u
    bar_out = _poly(p3, tip, p4) if t > 1e-6 else None
    bars = union(*(x for x in (bar_in, bar_out) if x is not None))
    pts = {"web": p_web, "p1": p1, "p2": p2, "p3": p3, "p4": p4, "tip": tip, "gamma": gamma}
    north_dir = _dir_deg(-n)  # into the V (pole piece side), towards the gap
    return mag, bars, pts, w_m, north_dir


def _v_pieces(mag, bars, north_dir):
    pieces = [(mag, north_dir), (_mirror(mag), -north_dir)]
    return pieces, union(bars, _mirror(bars))


def _v_dims(d, geom, suffix, pts, w_m):
    p = lambda k: tuple(pts[k])
    g = lambda k: geom[f"{k}{suffix}"]
    d.lin(f"h_m{suffix}", p("p1"), p("p2"), _mm("h_m", g("h_m")))
    d.lin(f"w_m{suffix}", p("p2"), p("p3"), _mm("w_m", w_m))
    d.radius(f"r_apex{suffix}", g("r_apex"), 0.0, _mm("r_apex", g("r_apex")))
    d.lin(f"w_web{suffix}", (g("r_apex"), -g("w_web") / 2), (g("r_apex"), g("w_web") / 2), _mm("w_web", g("w_web")))
    d.lin(f"l_barrier_in{suffix}", p("web"), p("p1"), _mm("inner notch", g("l_barrier_in")))
    d.lin(f"l_barrier{suffix}", tuple((pts["p3"] + pts["p4"]) / 2), p("tip"), "barrier tip")
    gam = pts["gamma"]
    d.out.setdefault(f"alpha_v{suffix}", []).append(
        {"kind": "angle", "text": f"V-angle = {g('alpha_v'):g}°", "center": d._t(p("web")), "r": 8.0,
         "th1": math.pi - gam + math.radians(d.deg), "th2": math.pi + gam + math.radians(d.deg)})
    d.lin(f"w_bridge{suffix}", p("tip"), tuple(pts["tip"] * 0 + pts["tip"] / np.linalg.norm(pts["tip"])
                                               * (np.linalg.norm(pts["tip"]) - g("w_bridge"))),
          _mm("w_bridge", g("w_bridge")))


def outer_ipmsm_v_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """One V-shaped magnet pair per pole, opening towards the air gap."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    mag, bars, pts, w_m, nd = _v_layer(geom["r_in"], geom["alpha_v"], geom["w_m"], geom["h_m"], geom["r_apex"],
                                       geom["w_web"], geom["w_bridge"], geom["l_barrier"], geom["l_barrier_in"])
    pieces, bars2 = _v_pieces(mag, bars, nd)
    bars2, fits = fit_to_pole(bars2, [p for p, _ in pieces], pitch, 2 * geom["w_bridge"], geom["r_out"])
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, bars2)
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    _v_dims(d, geom, "", pts, w_m)
    polys, para, valid = _finish(geom, Zp, polys, dirs, d, {"parameters": {**geom, "Zp": Zp, "w_m": w_m}})
    return polys, para, valid and fits


def outer_ipmsm_double_v_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Two nested V layers (layer 1 near the gap, layer 2 deeper and wider)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    pieces, bars, d = [], [], _Dims(math.degrees(0.5 * pitch + rot))
    for i in (1, 2):
        v = {k: geom[f"{k}{i}"] for k in ("alpha_v", "w_m", "h_m", "r_apex", "w_web", "w_bridge", "l_barrier",
                                          "l_barrier_in")}
        mag, b, pts, w_m, nd = _v_layer(geom["r_in"], **v, min_scale=0.2)
        pc, bb = _v_pieces(mag, b, nd)
        pieces += pc
        bars.append(bb)
        _v_dims(d, geom, str(i), pts, w_m)
    bars, fits = fit_to_pole(union(*bars), [p for p, _ in pieces], pitch,
                             2 * min(geom["w_bridge1"], geom["w_bridge2"]), geom["r_out"])
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, bars)
    _common_dims(d, geom, pitch)
    polys, para, valid = _finish(geom, Zp, polys, dirs, d)
    return polys, para, valid and fits


def outer_ipmsm_delta_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """V layer plus a flat magnet between the V and the gap (Δ arrangement)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    mag, b, pts, w_m, nd = _v_layer(geom["r_in"], geom["alpha_v"], geom["w_m_v"], geom["h_m_v"], geom["r_apex"],
                                    geom["w_web"], geom["w_bridge"], geom["l_barrier_v"], geom["l_barrier_in"])
    pieces, bars = _v_pieces(mag, b, nd)
    half, _, bbar, _, hw = _bar(geom["r_in"], pitch, geom["r_m_i"], geom["w_m_i"], geom["h_m_i"], geom["w_bridge"],
                                geom["l_barrier_i"])
    # the bar's end pockets run towards the gap and end at the V magnets (they would cut into them otherwise)
    bbar = subtract(bbar, union(*(p for p, _ in pieces)))
    pieces += [(half, 180.0), (_mirror(half), 180.0)]
    bars, fits = fit_to_pole(bars, [p for p, _ in pieces], pitch, 2 * geom["w_bridge"], geom["r_out"])
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, union(bars, bbar))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    alias = {"w_m": "w_m_v", "h_m": "h_m_v", "l_barrier": "l_barrier_v"}
    g2 = {**geom, **{k: geom[v] for k, v in alias.items()}}
    _v_dims(d, g2, "", pts, w_m)
    for k, v in alias.items():
        d.out[v] = d.out.pop(k)
    r_m, h = geom["r_m_i"], geom["h_m_i"]
    d.radius("r_m_i", r_m, 0.0, _mm("r_m (bar)", r_m))
    d.lin("w_m_i", (r_m - 1, -hw), (r_m - 1, hw), _mm("w_m (bar)", 2 * hw))
    d.lin("h_m_i", (r_m, hw * 0.5), (r_m + h, hw * 0.5), _mm("h_m (bar)", h))
    d.region("l_barrier_i", bbar, f"bar end barriers, {geom['l_barrier_i']:.1f} mm")
    polys, para, valid = _finish(geom, Zp, polys, dirs, d)
    return polys, para, valid and fits


def outer_ipmsm_spoke_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Radial, tangentially magnetised magnets between the poles; notch at the gap, bridge at the outside."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, r_out = geom["r_in"], geom["r_out"]
    w_m, l_m = geom["w_m"], geom["l_m"]
    wb_out, wb_in = geom["w_bridge_out"], geom["w_bridge_in"]
    w_notch, d_notch = geom["w_notch"], geom["d_notch"]
    r_start = r_in + d_notch + wb_in  # gap side: notch, then the bridge
    r_end = min(r_out - wb_out, r_start + l_m)
    if r_end <= r_start:
        raise ValueError("Spoke magnet length or bridges exceed the rotor dimensions.")
    hw = w_m / 2
    mag_pos = _poly((r_start, 0), (r_end, 0), (r_end, hw), (r_start, hw))
    mag_neg = _mirror(mag_pos)
    notch = _poly((r_in - 0.5, -w_notch / 2), (r_in + d_notch, -w_notch / 2), (r_in + d_notch, w_notch / 2),
                  (r_in - 0.5, w_notch / 2)) if d_notch > 0 and w_notch > 0 else None
    sector = None if is_full else ring(0.0, 2 * r_out, n_poles, pitch, rot, False)
    north, south, bars, dirs = [], [], [], []
    n_spokes = 2 * Zp if is_full else n_poles + 1
    for k in range(1, n_spokes + 1):
        deg = math.degrees((k - 1) * pitch + rot)
        mp, mn = rotate(mag_pos, deg), rotate(mag_neg, deg)
        nb = rotate(notch, deg) if notch is not None else None
        if sector is not None:
            mp, mn = intersect(mp, sector), intersect(mn, sector)
            nb = intersect(nb, sector) if nb is not None else None
        # alternating tangential magnetisation, pointing into the north poles
        sgn = 1 if k % 2 else -1
        for g, is_pos in ((mp, True), (mn, False)):
            if g.is_empty:
                continue
            (north if (k % 2 == 1) == is_pos else south).append(g)
            dirs.append((interior_point(g), (deg + 90.0 * sgn) % 360))
        if nb is not None and not nb.is_empty:
            bars.append(nb)
    polys = {"magnets_north": union(*north), "magnets_south": union(*south), "barriers": union(*bars)}
    polys["iron"] = subtract(ring(r_in, r_out, n_poles, pitch, rot, is_full),
                             union(polys["magnets_north"], polys["magnets_south"], polys["barriers"]))
    d = _Dims(math.degrees(rot))  # spoke 1 lies on the first pole boundary
    _common_dims(d, geom, pitch)
    d.lin("w_m", (r_end - 2, -hw), (r_end - 2, hw), _mm("w_m", w_m))
    d.lin("l_m", (r_start, hw + 1), (r_end, hw + 1), _mm("l_m", r_end - r_start))
    d.lin("w_bridge_out", (r_end, 0), (r_out, 0), _mm("outer bridge", r_out - r_end))
    d.lin("w_bridge_in", (r_in + d_notch, 0), (r_start, 0), _mm("gap-side bridge", wb_in))
    d.lin("w_notch", (r_in + d_notch / 2, -w_notch / 2), (r_in + d_notch / 2, w_notch / 2), _mm("w_notch", w_notch))
    d.lin("d_notch", (r_in, w_notch / 2 + 0.5), (r_in + d_notch, w_notch / 2 + 0.5), _mm("d_notch", d_notch))
    return _finish(geom, Zp, polys, dirs, d, {"r_mag_start": r_start, "r_mag_end": r_end})


# ---------------------------------------------------------------------- reluctance rotors (inversion)
def _invert(g, r_gap: float):
    """Inversion z → r_gap²/z̄ (conformal; circles through nothing special stay circles)."""
    if g is None or g.is_empty:
        return g
    dense = segmentize(g, 0.2)

    def f(x, y, z=None):
        r2 = np.maximum(np.asarray(x) ** 2 + np.asarray(y) ** 2, 1e-12)
        return np.asarray(x) * r_gap**2 / r2, np.asarray(y) * r_gap**2 / r2

    from shapely.ops import transform

    out = transform(f, dense)
    return _valid(out if out.is_valid else out.buffer(0))


def _equivalent_inner(geom: dict) -> dict:
    """Inner rotor whose inversion at the gap circle is this outer rotor: surface r_gap, 'shaft'
    r_gap²/r_out, depths d (outer) ↔ r_gap·d/(r_gap + d) (inner), measured at the pole axis."""
    r_gap = geom["r_in"]
    to_inner = lambda d: r_gap * d / (r_gap + d)
    eq = dict(geom)
    eq["r_out"], eq["r_in"] = r_gap, r_gap**2 / geom["r_out"]
    prev_end = 0.0
    for i, (depth, thick, bridge) in enumerate(layer_specs(geom), start=1):
        d0, d1 = to_inner(depth), to_inner(depth + thick)
        eq[f"Distance_{i}"] = d0 - prev_end
        eq[f"Dicke_{i}"] = d1 - d0
        eq[f"Bridge_{i}"] = to_inner(bridge)
        prev_end = d1
    return eq


def _outer_barriers(geom: dict, pitch: float, shape: str, u_frames: list | None = None):
    """Pole-frame barriers of an outer reluctance rotor (inverted inner barriers); ``u_frames``: filled with
    the centre lines of U barriers (see :func:`u_barrier_layers`)."""
    if shape == "u":  # built natively: nested U layers opening towards the gap
        r_gap = geom["r_in"]
        u_bars = u_barrier_layers(geom, pitch, r_gap, outer=True, frames=u_frames)
        return [intersect(b, _pole_wedge(pitch, 2 * geom["r_out"], r_gap, 2 * bridge))
                for b, (_, _, bridge) in zip(u_bars, layer_specs(geom), strict=True)]
    eq = _equivalent_inner(geom)
    if shape == "fluid":
        first, _, _ = fluid_barriers(eq)
        inner = [rotate(b.buffer(0), -math.degrees(pitch / 2)) for b in first]
    else:
        inner, _ = _barrier_layers(eq, pitch, shape)
    return [_invert(b, geom["r_in"]) for b in inner]


def _synrm_outer(geom, num_poles, rotate_deg, shape, magnets):
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    depth, thick, _ = layer_specs(geom)[-1]
    if depth + thick >= geom["r_out"] - geom["r_in"] - 1.0:
        raise ValueError(f"The barrier layers ({depth + thick:.1f} mm deep) do not fit into the rotor "
                         f"({geom['r_out'] - geom['r_in']:.1f} mm thick) – fewer layers or a larger r_out.")
    u_frames: list = []
    bars = _outer_barriers(geom, pitch, shape, u_frames)
    pieces, air = [], []
    for i, (b, (depth_i, _t, bridge_i)) in enumerate(zip(bars, layer_specs(geom), strict=True), start=1):
        # centre web, centre and side magnets (rotors/layers.py); the gap is inside: the barrier faces it at
        # r_in + depth, its ends lie on the bridge circle r_in + bridge. Rectangular magnets in U barriers,
        # side magnets only there
        rest, centre, sides = split_layer(b, i, geom, magnets, geom["r_in"] + depth_i, geom["r_in"] + bridge_i,
                                          u_frames[i - 1] if u_frames else None)
        if not centre.is_empty:
            pieces.append((centre, 180.0))  # along the pole axis, towards the gap (north)
        pieces += sides  # across their legs, towards the pole axis
        air.append(_valid(rest))
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, union(*air))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    r_gap = geom["r_in"]
    for i, (depth, thick, bridge) in enumerate(layer_specs(geom), start=1):
        prev = 0.0 if i == 1 else layer_specs(geom)[i - 2][0] + layer_specs(geom)[i - 2][1]
        d.lin(f"Distance_{i}", (r_gap + prev, 0.0), (r_gap + depth, 0.0), _mm(f"distance {i}", depth - prev))
        d.lin(f"Dicke_{i}", (r_gap + depth, 0.6), (r_gap + depth + thick, 0.6), _mm(f"thickness {i}", thick))
        d.region(f"Bridge_{i}", bars[i - 1], f"layer {i}: bridge {bridge:.2f} mm at the gap")
        web = geom.get(f"Web_{i}", 0.0)
        d.lin(f"Web_{i}", (r_gap + depth + thick / 2, -web / 2), (r_gap + depth + thick / 2, web / 2),
              _mm(f"centre web {i}", web))
        if magnets:
            w = geom.get(f"Magnet_{i}", 0.0)
            d.lin(f"Magnet_{i}", (r_gap + depth + thick / 2, -w / 2), (r_gap + depth + thick / 2, w / 2),
                  _mm(f"centre magnet {i}", w))
            ws = geom.get(f"MagnetSide_{i}", 0.0)
            if shape == "u":  # side magnets only in U barriers
                d.region(f"MagnetSide_{i}", bars[i - 1], f"layer {i}: side magnets {ws:.2f} mm" if ws > 0
                         else f"layer {i}: no side magnets")
    d.region("num_layers", union(*bars), f"{len(bars)} barrier layers")
    if shape == "u":
        d.region("u_ratio", bars[0], f"bottom width ratio {geom.get('u_ratio', 0.45):g}")
    return _finish(geom, Zp, polys, dirs, d, check=("iron", "barriers"))


def outer_synrm_rotor(geom, num_poles=1, rotate_deg=0.0):
    """Fluid-shaped barriers (inverted flow lines)."""
    return _synrm_outer(geom, num_poles, rotate_deg, "fluid", False)


def outer_synrm_arc_rotor(geom, num_poles=1, rotate_deg=0.0):
    return _synrm_outer(geom, num_poles, rotate_deg, "arc", False)


def outer_synrm_u_rotor(geom, num_poles=1, rotate_deg=0.0):
    return _synrm_outer(geom, num_poles, rotate_deg, "u", False)


def outer_synrm_flat_rotor(geom, num_poles=1, rotate_deg=0.0):
    return _synrm_outer(geom, num_poles, rotate_deg, "flat", False)


def outer_pmasynrm_rotor(geom, num_poles=1, rotate_deg=0.0):
    return _synrm_outer(geom, num_poles, rotate_deg, "fluid", True)


def outer_pmasynrm_u_rotor(geom, num_poles=1, rotate_deg=0.0):
    return _synrm_outer(geom, num_poles, rotate_deg, "u", True)


def outer_synrm_salient_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Iron poles at the gap with cut-outs centred on the pole axes (low-permeance d-axis)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, depth = geom["r_in"], geom["notch_depth"]
    hn = (1 - geom["alpha_p"]) * pitch / 2
    cut = annular_sector(r_in - 0.5, r_in + depth, -hn, hn, 31)
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, [], None, extra={"air": cut})
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    d.lin("notch_depth", (r_in, 0.0), (r_in + depth, 0.0), _mm("cut-out depth", depth))
    d.angle("alpha_p", r_in + depth + 2, hn, pitch - hn, f"iron pole arc alpha_p = {geom['alpha_p']:g}")
    polys["air"] = intersect(polys["air"], ring(r_in, geom["r_out"], n_poles, pitch, rot, is_full))
    return _finish(geom, Zp, polys, dirs, d, check=("iron", "air"))


# ---------------------------------------------------------------------- electrically excited
def outer_eesm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Salient poles protruding inwards from the rotor yoke: pole body, pole shoe at the gap (concentric or
    eccentric arc, pole arc alpha_pu), field coil on both sides of the body."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, r_out = geom["r_in"], geom["r_out"]
    half = pitch / 2
    th_s = geom["alpha_pu"] * half  # half pole arc of the shoe
    hps = geom["hps_s"]  # shoe thickness at its tips
    bw, depth = geom["pole_width"] / 2, geom["pole_depth"]
    shoe = str(geom.get("pole_shoe_type", "curved"))
    th = np.linspace(-th_s, th_s, 61)
    if shoe == "curved":  # eccentric arc: closest to the gap at the pole centre, receding by hps_c at the tips
        drop = geom["hps_c"]
        x_tip = r_in * math.sin(th_s)
        R_s = (x_tip**2 + drop**2) / (2 * max(drop, 1e-4))
        c = r_in + R_s
        r_face = c * np.cos(th) - np.sqrt(np.maximum(R_s**2 - (c * np.sin(th)) ** 2, 0.0))
    else:
        r_face = np.full_like(th, r_in)
    face = np.column_stack([r_face * np.cos(th), r_face * np.sin(th)])
    x_shoe_back = float(r_face.max()) + hps  # back of the shoe (body starts here)
    x_root = x_shoe_back + depth  # pole body meets the yoke
    if x_root >= r_out - 2:
        raise ValueError("Pole body too long: the rotor yoke would be thinner than 2 mm.")
    y_tip = float(face[-1, 1])
    # corner radii of the flank y = +bw: behind the pole shoe and on the yoke circle (the other flank is its mirror)
    r_tip, r_root = float(geom.get("r_pole_tip") or 0.0), float(geom.get("r_pole_root") or 0.0)
    r_yoke = x_root - YOKE_OVERLAP
    tip_arc, tip_c, t_tip = line_fillet((x_shoe_back, bw), (x_shoe_back, y_tip), (x_root, bw), r_tip)
    x_foot = math.sqrt(max(r_yoke**2 - bw**2, 0.0))  # where the flank meets the yoke circle
    root_arc, root_c, t_root = flank_fillet((x_foot, bw), (-1.0, 0.0), (0.0, 1.0), r_yoke, r_root, air_outside=False)
    if t_tip + t_root > x_foot - x_shoe_back:
        raise ValueError(f"The pole corner radii r_pt = {r_tip:g} mm and r_pr = {r_root:g} mm do not fit on the pole "
                         f"flank ({x_foot - x_shoe_back:.3g} mm).")
    if t_tip > y_tip - bw:
        raise ValueError(f"Pole tip radius r_pt = {r_tip:g} mm does not fit behind the pole shoe.")
    if r_root > 0 and math.atan2(root_arc[0][1], root_arc[0][0]) >= half:
        raise ValueError(f"Pole root radius r_pr = {r_root:g} mm reaches beyond the pole pitch.")
    tip = np.array(tip_arc)
    pole = polygon(
        np.concatenate([face[:, 0], [x_shoe_back], tip[:, 0], [x_root, x_root], tip[::-1, 0], [x_shoe_back]]),
        np.concatenate([face[:, 1], [y_tip], tip[:, 1], [bw, -bw], -tip[::-1, 1], [-y_tip]]))
    if r_root > 0:  # the corner on the yoke (it overlaps pole and yoke: no seams where the arc ends on them)
        x_c, y_c = root_arc[0]
        patch = _poly(*root_arc, (x_root, bw), (max(x_root, x_c) + YOKE_OVERLAP, y_c))
        pole = union(pole, patch, _mirror(patch))
    lin_s, lin_t = geom.get("Liner_Pole_Side", 0.0), geom.get("Liner_Pole_Tip", 0.0)
    cw, cd = geom["coil_width"], geom["coil_depth"]
    # the coil rests on the yoke (clipped by its circle below), the tip liner separates it from the shoe
    x1 = x_root
    x0 = max(x1 - cd, x_shoe_back + lin_t)
    coil = _poly((x0, bw + lin_s), (x1, bw + lin_s), (x1, bw + lin_s + cw), (x0, bw + lin_s + cw))
    coil = intersect(coil, _pole_wedge(pitch, r_out, 1.0, 0.0))  # stays inside the pole pitch
    if r_tip > 0 or r_root > 0:  # the iron gains the corners, the coil gives them up
        coil = subtract(coil, pole)
    coil_r = _mirror(coil)
    iron_pole = pole
    polys, dirs = _assemble({**geom, "r_in": r_in}, pitch, n_poles, rot, is_full, [], None,
                            extra={"coil_left": coil, "coil_right": coil_r})
    # iron = yoke + pole bodies/shoes; everything else in the ring is air
    poles = [rotate(iron_pole, math.degrees((k - 0.5) * pitch + rot)) for k in range(1, n_poles + 1)]
    ring_all = ring(r_in, r_out, n_poles, pitch, rot, is_full)
    # the yoke circle with the same chords in every pole; the outside is that of the ring (beyond: cut off)
    yoke_part = intersect(periodic_ring(r_yoke, r_out + 1.0, n_poles, pitch, rot, is_full), ring_all)
    # the flat coil ends on the yoke circle: cut into the yoke, its far corner would be a sharp notch in the iron
    polys["coil_left"], polys["coil_right"] = subtract(polys["coil_left"], yoke_part), subtract(polys["coil_right"],
                                                                                                yoke_part)
    polys["iron"] =subtract(intersect(union(yoke_part, *poles), ring_all),
                             union(polys["coil_left"], polys["coil_right"]))
    polys["air"] = subtract(ring_all, union(polys["iron"], polys["coil_left"], polys["coil_right"]))
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    d.angle("alpha_pu", r_in - 1.5, -th_s, th_s, f"pole arc alpha_pu = {geom['alpha_pu']:g}")
    d.lin("hps_s", (x_shoe_back - hps, y_tip * 0.9), (x_shoe_back, y_tip * 0.9), _mm("shoe tip", hps))
    d.lin("hps_c", (r_in, y_tip), (float(face[-1, 0]), y_tip), _mm("shoe drop", geom.get("hps_c", 0.0)))
    d.lin("pole_width", (x_root - 1, -bw), (x_root - 1, bw), _mm("pole width", 2 * bw))
    d.lin("pole_depth", (x_shoe_back, 0.0), (x_root, 0.0), _mm("pole depth", depth))
    d.lin("coil_width", (x0, bw + lin_s), (x0, bw + lin_s + cw), _mm("coil width", cw))
    d.lin("coil_depth", (x0, bw + lin_s), (x1, bw + lin_s), _mm("coil depth", x1 - x0))
    d.region("pole_shoe_type", pole, f"pole shoe: {shoe}")
    d.out["r_pole_tip"] = radius_dims("r_pt", r_tip, tip_c, (x_shoe_back, bw), d._t)
    d.out["r_pole_root"] = radius_dims("r_pr", r_root, root_c, (x_foot, bw), d._t)
    return _finish(geom, Zp, polys, dirs, d, check=("iron", "coil_left", "coil_right"))


def outer_eesm_non_salient_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Cylindrical outer rotor with field-winding slots opening towards the gap beside an unslotted pole
    head (alpha_pole_head)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, r_out = geom["r_in"], geom["r_out"]
    n_pole_slots = slots_per_pole(geom["N_r_slots_per_pole"])
    n_side = n_pole_slots // 2
    head = pole_head_arc(geom["alpha_pole_head"], pitch)
    B0, H0, H1, H2, B2 = (geom[k] for k in ("B_r0", "H_r0", "H_r1", "H_r2", "B_r2"))
    lin = geom.get("liner_thickness", 0.0)
    x0, x1, x2 = r_in - 0.5, r_in + H0, r_in + H0 + H1
    x3 = min(r_out - 3.0, r_in + H0 + H1 + H2)
    slot_air = _poly((x0, -B0 / 2), (x1, -B0 / 2), (x1, B0 / 2), (x0, B0 / 2))
    wedge = _poly((x1, -B0 / 2), (x2, -B2 / 2), (x2, B2 / 2), (x1, B0 / 2))
    yc = max(0.5, B2 / 2 - lin)
    coil = _poly((x2 + lin, -yc), (x3 - lin, -yc), (x3 - lin, yc), (x2 + lin, yc))
    cut = _poly((x0, -B0 / 2), (x1, -B0 / 2), (x2, -B2 / 2), (x3, -B2 / 2), (x3, B2 / 2), (x2, B2 / 2),
                (x1, B0 / 2), (x0, B0 / 2))
    if x3 <= x2:
        raise ValueError(f"The rotor slot opening and tooth tips (H_r0 + H_r1 = {H0 + H1:g} mm) leave no slot below "
                         f"the rotor yoke (3 mm below r_out).")
    step = (pitch - head) / 2 / n_side
    check_rotor_teeth(cut, step, n_pole_slots, B0, B2, head)
    angles = []
    for k in range(1, n_poles + 1):
        tc = (k - 0.5) * pitch + rot
        angles += [tc + head / 2 + (s - 0.5) * step for s in range(1, n_side + 1)]
        angles += [tc - head / 2 - (s - 0.5) * step for s in range(1, n_side + 1)]
    place = lambda g: union(*(rotate(g, math.degrees(a)) for a in angles))
    ring_all = ring(r_in, r_out, n_poles, pitch, rot, is_full)
    polys = {"coil": place(coil), "wedge": place(wedge), "air": intersect(place(slot_air), ring_all)}
    polys["iron"] = subtract(ring_all, place(cut))
    polys["magnets_north"] = polys["magnets_south"] = ShPolygon()
    d = _Dims(math.degrees(0.5 * pitch + rot))
    _common_dims(d, geom, pitch)
    a0 = angles[0] - (0.5 * pitch + rot)  # first slot in the pole frame
    S = lambda p: rotate_pt(p, a0)
    d.lin("B_r0", S((r_in, -B0 / 2)), S((r_in, B0 / 2)), _mm("B_r0", B0))
    d.lin("H_r0", S((r_in, B0 / 2 + 0.3)), S((x1, B0 / 2 + 0.3)), _mm("H_r0", H0))
    d.lin("H_r1", S((x1, B2 / 2 + 0.3)), S((x2, B2 / 2 + 0.3)), _mm("H_r1", H1))
    d.lin("H_r2", S((x2, 0.0)), S((x3, 0.0)), _mm("H_r2", x3 - x2) + (f" (input {H2:.2f})" if abs(x3 - x2 - H2) > 5e-3
                                                                       else ""))
    d.lin("B_r2", S((x3 - 1, -B2 / 2)), S((x3 - 1, B2 / 2)), _mm("B_r2", B2))
    d.angle("alpha_pole_head", r_in + 2, -head / 2, head / 2, f"pole head {math.degrees(head):.1f}°")
    d.region("N_r_slots_per_pole", place(cut) if n_poles else None, f"{n_pole_slots} slots per pole")
    return _finish(geom, Zp, polys, [], d, {"parameters": {**geom, "Zp": Zp, "N_r_slots_per_pole": n_pole_slots}},
                   check=("iron", "coil"))


def rotate_pt(p, ang_rad: float):
    c, s = math.cos(ang_rad), math.sin(ang_rad)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c)


_ = (LineString, regions)  # re-exported helpers used by tests
