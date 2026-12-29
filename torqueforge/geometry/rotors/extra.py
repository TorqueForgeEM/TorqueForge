"""Further rotor topologies.

* Surface PM: bread-loaf magnets, inset magnets, consequent pole, Halbach array.
* Interior PM: single flat magnet per pole ("I"), V + bar ("Δ").
* Synchronous reluctance: circular-arc, U-shaped (segmented) and straight barriers; salient-pole
  (cut-out) rotor.
* PM-assisted SynRM: magnets in the middle of fluid-shaped or U-shaped barriers.

Interior shapes are built for one pole in the pole frame (+x = pole axis) and replicated. Magnets
whose magnetisation does not follow from their shape (arc segments, Halbach, magnets inside curved
barriers) list it in ``para["magnet_dirs"]`` as ``((x, y), angle_deg)`` for the FEMM model.
"""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString

from ..shapes import (
    GRID,
    annular_sector,
    disk,
    has_overlap,
    interior_point,
    intersect,
    mirror_x_axis,
    polygon,
    regions,
    rotate,
    subtract,
    union,
)
from .common import build_v_layer, fit_to_pole, rotor_core, shaft_shape
from .layers import split_layer
from .synrm import fluid_barriers, layer_specs


def _setup(geom: dict, num_poles: int, rotate_deg: float):
    Zp = geom.get("Zp", geom.get("z_p", 4))
    pitch = math.pi / Zp
    n_poles = min(2 * Zp, num_poles)
    return Zp, pitch, n_poles, math.radians(rotate_deg), n_poles == 2 * Zp


def _region_points(polys: dict) -> dict:
    return {k: interior_point(g) for k, g in polys.items() if not g.is_empty}


def _pole_wedge(pitch: float, r: float, rib: float) -> object:
    """Pole frame: |polar angle| ≤ pitch/2 minus a rib of width ``rib`` (at radius ``r``) per side."""
    half = pitch / 2 - rib / (2 * r)
    th = np.linspace(-half, half, 90)
    R = 2 * r
    return polygon(np.concatenate([[0.0], R * np.cos(th)]), np.concatenate([[0.0], R * np.sin(th)]))


def _valid(g):
    """Repair rounding self-intersections (rotating nearly touching parts can create them) without
    moving vertices – neighbouring parts must keep sharing their edges exactly."""
    if g.is_valid:
        return g
    import shapely

    fixed = shapely.get_parts(shapely.make_valid(g))  # may be a collection of polygons and stray lines
    return union(*(q for part in fixed if part.geom_type in ("Polygon", "MultiPolygon") for q in regions(part)))


def _assemble(geom, pitch, n_poles, rot, is_full, pieces, barriers):
    """Replicate the pole-frame ``pieces`` ``(polygon, local magnetisation angle or None, "pole" |
    "core")`` and ``barriers`` with alternating polarity (first pole north) and cut them from the core."""
    r_in, r_out = geom["r_in"], geom["r_out"]
    north, south, bars, dirs = [], [], [], []
    for k in range(1, n_poles + 1):
        deg = math.degrees((k - 0.5) * pitch + rot)
        first_polarity = k % 2 == 1
        for poly, local, face in pieces:
            if poly is None or poly.is_empty:
                continue
            g = _valid(rotate(poly, deg))
            (north if (face == "pole") == first_polarity else south).append(g)
            if local is not None:
                ang = (deg + local + (0.0 if first_polarity else 180.0)) % 360
                # one label per separate part (e.g. a magnet split by a centre web)
                dirs += [(interior_point(part), ang) for part in getattr(g, "geoms", [g]) if part.area > 1e-6]
        if barriers is not None and not barriers.is_empty:
            bars.append(_valid(rotate(barriers, deg)))
    polys = {"shaft": shaft_shape(r_in, n_poles, pitch, rot, is_full), "magnets_north": union(*north),
             "magnets_south": union(*south), "barriers": union(*bars)}
    core = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"], polys["barriers"]))
    return polys, dirs


def _halves(magnet, r_mid: float):
    """Split a magnet at radius ``r_mid`` into its pole-facing and core-facing half (for colouring)."""
    inner = disk(r_mid, 720)
    return subtract(magnet, inner), intersect(magnet, inner)


# ---------------------------------------------------------------------- interior PM
def bar_layer(r_out: float, pitch: float, r_m: float, w_m: float, h_m: float, w_bridge: float,
              l_barrier: float, w_web: float = 0.0):
    """Flat magnet across the pole axis (inner face at ``r_m``) with air pockets at both ends that
    reach the outer bridge. Pole frame. Returns ``(pieces, barriers, frame)``."""
    r_b = r_out - w_bridge
    y_lim = r_b * math.sin(pitch / 2) - w_bridge  # rib to the neighbouring pole
    x0, x1 = r_m, r_m + h_m
    hw = min(w_m / 2, math.sqrt(max(r_b**2 - x1**2, 0.0)) - 0.3, y_lim - 0.5)
    y0 = w_web / 2
    if hw <= y0 + 0.5 or x1 >= r_b:
        raise ValueError("The magnet bar does not fit below the outer bridge – reduce its radius or width.")
    xm = (x0 + x1) / 2
    pf = polygon([xm, x1, x1, xm], [y0, y0, hw, hw])
    cf = polygon([x0, xm, xm, x0], [y0, y0, hw, hw])
    y_t = min(hw + l_barrier, y_lim)
    x_t = math.sqrt(r_b**2 - y_t**2)
    pocket = polygon([x0, x1, x_t], [hw, hw, y_t])
    if y0 > 0:  # two magnets with a centre web
        pieces = [(pf, 0.0, "pole"), (mirror_x_axis(pf), 0.0, "pole"), (cf, 0.0, "core"), (mirror_x_axis(cf), 0.0, "core")]
    else:
        pieces = [(union(pf, mirror_x_axis(pf)), 0.0, "pole"), (union(cf, mirror_x_axis(cf)), 0.0, "core")]
    frame = {"x0": x0, "x1": x1, "hw": hw, "y0": y0, "tip": (x_t, y_t), "r_b": r_b}
    return pieces, union(pocket, mirror_x_axis(pocket)), frame


def ipmsm_i_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Interior PM rotor with one flat magnet per pole (optionally split by a centre web)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    pieces, bars, frame = bar_layer(geom["r_out"], pitch, geom["r_m"], geom["w_m"], geom["h_m"], geom["w_bridge"],
                                    geom["l_barrier"], geom.get("w_web", 0.0))
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, bars)
    valid = not has_overlap([polys[k] for k in ("shaft", "iron", "magnets_north", "magnets_south", "barriers")])
    para = {"parameters": {**geom, "Zp": Zp}, "region_points": _region_points(polys), "magnet_dirs": dirs,
            "frame": frame | {"rot_deg": math.degrees(pitch / 2 + rot)}}
    return polys, para, valid


def ipmsm_delta_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Interior PM rotor with a V (inner) and a flat magnet above it (outer), the "Δ" arrangement."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    pts: dict = {}
    pf, cf, vbar, _ = build_v_layer(geom["r_out"], geom["alpha_v"], geom["w_m_v"], geom["h_m_v"], geom["r_apex"],
                                    geom["w_web"], geom["w_bridge"], geom["l_barrier_v"], geom["l_barrier_in"],
                                    min_scale=0.3, points=pts)
    bpieces, bbar, frame = bar_layer(geom["r_out"], pitch, geom["r_m_i"], geom["w_m_i"], geom["h_m_i"],
                                     geom["w_bridge"], geom["l_barrier_i"])
    pieces = [(pf, None, "pole"), (cf, None, "core"), *bpieces]
    vbar, fits = fit_to_pole(vbar, [pf, cf], pitch, 2 * geom["w_bridge"], geom["r_out"])
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, union(vbar, bbar))
    one_pole = [pf, cf, vbar, *(p for p, _, _ in bpieces), bbar]
    valid = fits and not has_overlap(one_pole) and not polys["iron"].is_empty
    para = {"parameters": {**geom, "Zp": Zp}, "region_points": _region_points(polys), "magnet_dirs": dirs,
            "frame": frame | {"v": pts, "rot_deg": math.degrees(pitch / 2 + rot)}}
    return polys, para, valid


# ---------------------------------------------------------------------- surface PM
def _surface_core(geom, Zp, pitch, n_poles, rot, is_full, r_core):
    return shaft_shape(geom["r_in"], n_poles, pitch, rot, is_full), rotor_core(geom["r_in"], r_core, n_poles, pitch,
                                                                                rot, is_full)


def spmsm_inset_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Surface magnets sunk into the rotor: iron teeth between the magnets reach the rotor surface."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_out, h, hs = geom["r_out"], geom["magnet_thickness"], geom["alpha_m"] * pitch / 2
    shaft, core = _surface_core(geom, Zp, pitch, n_poles, rot, is_full, r_out)
    north, south, dirs = [], [], []
    for k in range(1, n_poles + 1):
        th = (k - 0.5) * pitch + rot
        # on the rotor surface the magnet follows the lamination's own arc (no slivers between two polygonal arcs)
        mag = intersect(annular_sector(r_out - h, r_out + 1.0, th - hs, th + hs, 31), core)
        (north if k % 2 else south).append(mag)
        dirs.append((interior_point(mag), (math.degrees(th) + (0 if k % 2 else 180)) % 360))
    polys = {"shaft": shaft, "magnets_north": union(*north), "magnets_south": union(*south)}
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"]))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"], polys["magnets_south"]])
    return polys, {"parameters": {**geom, "Zp": Zp}, "region_points": _region_points(polys),
                   "magnet_dirs": dirs}, valid


def spmsm_consequent_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Consequent pole: magnets (all north) on every other pole, iron poles in between."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_fe, h = geom["r_iron_out"], geom["magnet_thickness"]
    r_out = r_fe + h
    hm, hi = geom["alpha_m"] * pitch / 2, geom["alpha_iron"] * pitch / 2
    shaft, core = _surface_core(geom, Zp, pitch, n_poles, rot, is_full, r_out)
    mags, air, dirs = [], [], []
    for k in range(1, n_poles + 1):
        th = (k - 0.5) * pitch + rot
        half = hm if k % 2 else hi
        if k % 2:  # magnet pole (on the rotor surface it follows the lamination's own arc: no slivers)
            mag = intersect(annular_sector(r_fe, r_out + 1.0, th - half, th + half, 31), core)
            mags.append(mag)
            dirs.append((interior_point(mag), math.degrees(th) % 360))
        air += [intersect(annular_sector(r_fe, r_out + 1.0, th - pitch / 2, th - half, 9), core),
                intersect(annular_sector(r_fe, r_out + 1.0, th + half, th + pitch / 2, 9), core)]
    polys = {"shaft": shaft, "magnets_north": union(*mags), "magnets_south": polygon([], []),
             "inter_magnet_air": union(*air, grid_size=GRID if is_full else None)}  # full: halves merge
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["inter_magnet_air"]))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"]])
    return polys, {"parameters": {**geom, "Zp": Zp, "r_out": r_out}, "region_points": _region_points(polys),
                   "magnet_dirs": dirs}, valid


# Halbach sense of rotation of the magnetisation (field focused on the outer side, verified in FEMM)
HALBACH_SENSE = -1


def halbach_side_angles(geom: dict) -> list[float]:
    """Magnetisation of the side magnets of a Halbach array with a radial main magnet, relative to the local radial
    direction [deg, electrical sense]: from the main magnet of a north pole (0°) to the next south pole (180°).

    ``halbach_angles``: ``"steps"`` – equal steps of 180°/m (m = segments per pole); ``"law"`` – the ideal law at the
    segment centre (depends on the widths); ``"custom"`` – the first side magnet at ``halbach_side_angle``, the others
    evenly up to the mirrored angle 180° − β (m = 2: the single side magnet sits on the pole boundary and is
    tangential, 90°, by symmetry)."""
    m = int(geom["segments"])
    mode = geom.get("halbach_angles", "steps")
    if mode == "law":
        wm = 180.0 * halbach_main_ratio(geom)
        ws = (180.0 - wm) / (m - 1)
        return [wm / 2 + (i + 0.5) * ws for i in range(m - 1)]
    if mode == "custom" and m > 2:
        b = min(max(float(geom.get("halbach_side_angle", 45.0)), 0.0), 90.0)
        return [b + i * (180.0 - 2 * b) / (m - 2) for i in range(m - 1)]
    return [(i + 1) * 180.0 / m for i in range(m - 1)]


def halbach_main_ratio(geom: dict) -> float:
    return min(max(float(geom.get("halbach_main", 0.5)), 0.05), 0.95)


def halbach_segments(geom: dict, Zp: int, n_poles: int, rot: float,
                     is_full: bool) -> list[tuple[float, float, float, float]]:
    """Segments of a Halbach array ``(t0, t1, t_mid, rel)``: angular span [rad], the centre of the whole segment
    [rad] (a segment cut at the sector edge keeps the direction of the whole one) and its magnetisation relative to
    the radial direction at ``t_mid`` in electrical degrees (0: radially outwards, the north pole of pole 0;
    180: south), in angular order, inside the modelled sector of ``n_poles`` poles from ``rot``.

    ``halbach_layout``: ``"equal"`` – ``segments`` equal segments per pole, the first one starting at the pole
    boundary, each magnetised by the ideal law at its centre (steps of 180°/m); ``"main"`` – a radial main magnet on
    every pole axis (arc ``halbach_main`` of the pole pitch) and ``segments`` − 1 equal side magnets in the gap to the
    next main magnet, magnetised by :func:`halbach_side_angles`."""
    m = int(geom["segments"])
    pitch = math.pi / Zp
    th_c = pitch / 2 + rot  # axis of pole 0 (north)
    segs = []  # electrical degrees from the axis of pole 0
    if geom.get("halbach_layout", "equal") != "main":
        w = 180.0 / m
        for k in range(n_poles):
            for i in range(m):
                a0 = -90.0 + 180.0 * k + i * w
                segs.append((a0, a0 + w, a0 + w / 2))
    else:
        wm = 180.0 * halbach_main_ratio(geom)
        ws = (180.0 - wm) / (m - 1)
        side = halbach_side_angles(geom)
        for k in (range(2 * Zp) if is_full else range(-1, n_poles + 1)):
            base = 180.0 * k
            segs.append((base - wm / 2, base + wm / 2, base))
            for i in range(m - 1):
                a0 = base + wm / 2 + i * ws
                segs.append((a0, a0 + ws, base + side[i]))
        if not is_full:  # the sector: side magnets on its edges are cut there
            lo, hi = -90.0, 180.0 * n_poles - 90.0
            segs = [(max(a0, lo), min(a1, hi), (a0 + a1) / 2, rel) for a0, a1, rel in segs
                    if a1 > lo + 1e-9 and a0 < hi - 1e-9]
    segs = [s if len(s) == 4 else (s[0], s[1], (s[0] + s[1]) / 2, s[2]) for s in segs]
    return [(th_c + math.radians(a0) / Zp, th_c + math.radians(a1) / Zp, th_c + math.radians(am) / Zp, rel)
            for a0, a1, am, rel in segs]


def segment_frame(seg, t0: float, t1: float, t_mid: float) -> tuple:
    """``(point inside, middle [deg], arc [deg])`` of the whole segment a (possibly cut) segment belongs to: the
    drawing splits it into its N and S half at the middle of the whole magnet."""
    return interior_point(seg), math.degrees(t_mid), 2 * math.degrees(max(t_mid - t0, t1 - t_mid))


def halbach_points(t0: float, t1: float, pitch: float, geom: dict) -> int:
    """Arc points of a segment: 13 for an equal segment, more for a wide main magnet – and chords of at most 1.5°
    (few, wide segments of a rotor with few poles: the slivers between its chords and the exact arcs of the FEMM
    model stay below the smallest region)."""
    return max(4, round(13 * (t1 - t0) / (pitch / int(geom["segments"]))), math.ceil(math.degrees(t1 - t0) / 1.5) + 1)


def halbach_text(geom: dict) -> str:
    """Short description of the magnetisation for the dimension overlay."""
    m = int(geom["segments"])
    if geom.get("halbach_mode") == "ideal":
        return "ideal: continuous magnetisation"
    if geom.get("halbach_layout", "equal") != "main":
        return f"segmented: {180 / m:g}° steps (relative to radial)"
    side = ", ".join(f"{a:.0f}°" for a in halbach_side_angles(geom))
    return f"radial main magnet, side magnets at {side} (relative to radial)"


def spmsm_halbach_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Halbach array: ``segments`` magnet segments per pole; the magnetisation turns from radial
    (pole centre) to tangential (between the poles), concentrating the field in the air gap. Equal segments or
    a radial main magnet with side magnets (:func:`halbach_segments`)."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_fe, h = geom["r_iron_out"], geom["magnet_thickness"]
    shaft, core = _surface_core(geom, Zp, pitch, n_poles, rot, is_full, r_fe)
    north, south, dirs, frames = [], [], [], []
    th_c = pitch / 2 + rot  # centre of the first (north) pole
    for j, (t0, t1, t, rel) in enumerate(halbach_segments(geom, Zp, n_poles, rot, is_full)):
        seg = annular_sector(r_fe, r_fe + h, t0, t1, halbach_points(t0, t1, pitch, geom))
        (north if j % 2 == 0 else south).append(seg)  # alternate keys: neighbouring segments stay separate
        dirs.append((interior_point(seg), (math.degrees(t) + HALBACH_SENSE * rel) % 360))
        frames.append(segment_frame(seg, t0, t1, t))
    polys = {"shaft": shaft, "magnets_north": union(*north), "magnets_south": union(*south)}
    # differently discretised arcs at r_iron_out: the magnets win, the iron gets their exact contour
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"]))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"], polys["magnets_south"]])
    para = {"parameters": {**geom, "Zp": Zp, "r_out": r_fe + h}, "region_points": _region_points(polys),
            "magnet_dirs": dirs, "magnet_frames": frames}
    if geom.get("halbach_mode") == "ideal":  # FEMM: direction as a function of the position (theta in degrees)
        para["magdir_expr"] = halbach_expression(HALBACH_SENSE * Zp, math.degrees(th_c), 0.0)
        para["magdir_law"] = (HALBACH_SENSE * Zp, math.degrees(th_c), 0.0)  # for the drawing
    return polys, para, valid


def halbach_expression(c: float, theta_c_deg: float, offset_deg: float) -> str:
    """FEMM magnetisation direction of the ideal (continuous) Halbach array: θ_M = θ + c·(θ − θ_c) + offset,
    evaluated by FEMM per element (``theta`` = polar angle of the element in degrees)."""
    return f"theta+({c:g})*(theta-({theta_c_deg:.10g}))+({offset_deg:g})"


def spmsm_loaf_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Bread-loaf magnets: flat inner face on the back iron, outer face an arc of smaller radius
    (thinner edges, more sinusoidal air-gap field). Parallel magnetisation along the pole axis."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_fe, h = geom["r_iron_out"], geom["magnet_thickness"]
    r_out = r_fe + h
    hs = geom["alpha_m"] * pitch / 2
    R_l = geom["loaf_ratio"] * r_out
    c = r_out - R_l  # centre of the loaf arc on the pole axis
    th = np.linspace(-hs, hs, 41)
    r_edge = c * np.cos(th) + np.sqrt(np.maximum(R_l**2 - (c * np.sin(th)) ** 2, 0.0))
    if r_edge.min() < r_fe + 0.3:
        raise ValueError("Bread-loaf magnet too thin at its edges – increase the loaf radius or reduce the arc.")
    ti = np.linspace(hs, -hs, 31)
    loaf = polygon(np.concatenate([r_edge * np.cos(th), r_fe * np.cos(ti)]),
                   np.concatenate([r_edge * np.sin(th), r_fe * np.sin(ti)]))
    shaft, core = _surface_core(geom, Zp, pitch, n_poles, rot, is_full, r_fe)
    north, south, dirs = [], [], []
    for k in range(1, n_poles + 1):
        deg = math.degrees((k - 0.5) * pitch + rot)
        mag = rotate(loaf, deg)
        (north if k % 2 else south).append(mag)
        dirs.append((interior_point(mag), (deg + (0 if k % 2 else 180)) % 360))
    polys = {"shaft": shaft, "magnets_north": union(*north), "magnets_south": union(*south)}
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"]))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"], polys["magnets_south"]])
    return polys, {"parameters": {**geom, "Zp": Zp, "r_out": r_out, "edge_thickness": float(r_edge.min() - r_fe)},
                   "region_points": _region_points(polys), "magnet_dirs": dirs}, valid


def bar_seat(geom: dict) -> tuple[float, float]:
    """Surface bar magnets: distance of the flat seat (chord of the back-iron circle r_iron_out over the magnet width)
    from the axis and the radius of the magnet's outer corners – the rotor radius at the air gap."""
    r_fe, h, w = geom["r_iron_out"], geom["magnet_thickness"], geom["w_m"]
    if w >= 2 * r_fe:
        raise ValueError("The bar magnet is wider than the back iron.")
    a = math.sqrt(r_fe**2 - (w / 2) ** 2)
    return a, math.hypot(a + h, w / 2)


def bar_iron_radius(geom: dict, r_corner: float) -> float:
    """Back-iron radius r_iron_out that puts the outer magnet corners at ``r_corner``."""
    h, w = geom["magnet_thickness"], geom["w_m"]
    top = r_corner**2 - (w / 2) ** 2
    if top <= h**2:
        raise ValueError("The bar magnet does not fit under that rotor radius.")
    return math.hypot(math.sqrt(top) - h, w / 2)


def spmsm_bar_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Flat rectangular magnets (bars) glued onto a flat seat milled into the round back iron: inner and outer face
    parallel, so the air gap grows from the magnet corners (smallest gap, at the rotor radius used for the air gap)
    towards the pole centre and between the magnets. Parallel magnetisation along the pole axis."""
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_fe, h, w = geom["r_iron_out"], geom["magnet_thickness"], geom["w_m"]
    a, r_c = bar_seat(geom)
    if a + h <= r_fe:
        raise ValueError(f"The bar magnet ({h:g} mm) is thinner than its seat is deep ({r_fe - a:.2f} mm): increase "
                         "the magnet thickness or reduce its width.")
    if math.asin(w / 2 / r_fe) >= pitch / 2:
        raise ValueError("The bar magnets are wider than a pole pitch – reduce the magnet width.")
    beta = math.asin(w / 2 / r_fe)  # seat corners on the back-iron circle, either side of the pole axis
    on_fe = lambda th: (r_fe * math.cos(th), r_fe * math.sin(th))
    # back-iron outline: arcs between the seats, the seats as straight lines; the magnets share its corner points
    # exactly (a boolean cut would put them on the polygon arc instead, a few µm off the magnet corners)
    outline, north, south, dirs = [], [], [], []
    th = rot
    for k in range(n_poles):
        c = (k + 0.5) * pitch + rot
        n_arc = max(2, round(math.degrees(c - beta - th)) + 1)
        outline += [on_fe(t) for t in np.linspace(th, c - beta, n_arc)[:-1]]
        p0, p1 = on_fe(c - beta), on_fe(c + beta)
        outline += [p0, p1]
        top = (h * math.cos(c), h * math.sin(c))
        mag = polygon(np.array([p0[0], p1[0], p1[0] + top[0], p0[0] + top[0]]),
                      np.array([p0[1], p1[1], p1[1] + top[1], p0[1] + top[1]]))
        (north if k % 2 == 0 else south).append(mag)
        dirs.append((interior_point(mag), (math.degrees(c) + (0 if k % 2 == 0 else 180)) % 360))
        th = c + beta
    if is_full:
        end = rot + 2 * math.pi  # back to the first point
        outline += [on_fe(t) for t in np.linspace(th, end, max(2, round(math.degrees(end - th)) + 1))[1:-1]]
        cap = polygon(np.array([p[0] for p in outline]), np.array([p[1] for p in outline]))
    else:
        end = rot + n_poles * pitch
        outline += [on_fe(t) for t in np.linspace(th, end, max(2, round(math.degrees(end - th)) + 1))[1:]]
        cap = polygon(np.array([0.0] + [p[0] for p in outline]), np.array([0.0] + [p[1] for p in outline]))
    shaft = shaft_shape(geom["r_in"], n_poles, pitch, rot, is_full)
    magnets = union(*north, *south)
    polys = {"shaft": shaft, "magnets_north": union(*north), "magnets_south": union(*south)}
    polys["iron"] = subtract(cap, shaft)
    core = polys["iron"]
    # air between the magnets and over the back iron up to the corner radius (the air gap starts there)
    polys["inter_magnet_air"] = subtract(rotor_core(geom["r_in"], r_c, n_poles, pitch, rot, is_full),
                                         union(core, magnets))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"], polys["magnets_south"]])
    para = {"parameters": {**geom, "Zp": Zp, "r_out": r_c, "seat_distance": a},
            "region_points": _region_points(polys), "magnet_dirs": dirs}
    return polys, para, valid


# ---------------------------------------------------------------------- synchronous reluctance
def _end_angle(barrier) -> float:
    """Largest polar angle of a pole-frame barrier (its end at the outer bridge)."""
    pts = np.asarray(barrier.exterior.coords) if barrier.geom_type == "Polygon" else np.vstack(
        [np.asarray(p.exterior.coords) for p in barrier.geoms])
    return float(np.arctan2(pts[:, 1], pts[:, 0]).max())


def _arc_barrier(r_out: float, pitch: float, depth: float, thick: float, bridge: float):
    """Barrier between two circular arcs centred on the pole axis outside the rotor (where the
    tangents at the pole boundaries meet); ends on the bridge circle."""
    x_c = r_out / math.cos(pitch / 2)
    r_b = r_out - bridge
    R_o = x_c - (r_out - depth)
    R_i = R_o + thick

    def phi_end(R):
        c = (x_c**2 + R**2 - r_b**2) / (2 * x_c * R)
        if abs(c) > 1:
            raise ValueError("A circular-arc barrier does not reach the bridge circle – check the depths.")
        return math.acos(c)

    def arc(R, a, b, n=40):
        phi = np.linspace(a, b, n)
        return np.column_stack([x_c - R * np.cos(phi), R * np.sin(phi)])

    def bridge_arc(p, q, n=8):
        a, b = math.atan2(p[1], p[0]), math.atan2(q[1], q[0])
        t = np.linspace(a, b, n)[1:-1]
        return np.column_stack([r_b * np.cos(t), r_b * np.sin(t)])

    fo, fi = phi_end(R_o), phi_end(R_i)
    outer = arc(R_o, fo, -fo)
    inner = arc(R_i, -fi, fi)
    pts = np.vstack([outer, bridge_arc(outer[-1], inner[0]), inner, bridge_arc(inner[-1], outer[0])])
    return polygon(pts[:, 0], pts[:, 1])


def _u_barrier(r_out: float, pitch: float, depth: float, thick: float, bridge: float, ratio: float):
    """U-shaped barrier: bottom segment across the pole axis, legs parallel to the pole boundaries."""
    x_mid = r_out - depth - thick / 2
    h_b = x_mid * math.tan(pitch / 2) * ratio
    d = np.array([math.cos(pitch / 2), math.sin(pitch / 2)])
    up, lo = np.array([x_mid, h_b]), np.array([x_mid, -h_b])
    line = LineString([up + 2 * r_out * d, up, lo, lo + 2 * r_out * d * [1, -1]])
    return intersect(line.buffer(thick / 2, cap_style="flat", join_style="mitre", mitre_limit=10.0),
                     disk(r_out - bridge, 1440))


def u_barrier_layers(geom: dict, pitch: float, r_gap: float, outer: bool = False, frames: list | None = None) -> list:
    """All U-shaped barriers of a pole (pole frame), nested with uniform iron paths: every layer has a
    bottom across the pole axis and two legs running to the air gap; the legs are spaced like the bottoms
    (same iron width along the whole flux path) and ``u_ratio`` sets the bottom width of the layer nearest
    to the gap (relative to the pole width there).

    Inner rotor (gap at ``r_gap`` = r_out): legs parallel to the pole boundaries, running outwards. Outer
    rotor (gap at ``r_gap`` = r_in, the pole narrows towards it): legs parallel to the pole axis, running
    inwards; the deeper (outer) layers enclose the shallower ones.

    ``frames``: if given, filled with one dict per layer describing its centre line for rectangular magnets
    (``x`` of the bottom, ``half`` length of the bottom, ``leg`` unit direction of the upper leg, ``thick``)."""
    a = pitch / 2
    frames = [] if frames is None else frames
    specs = layer_specs(geom)
    ratio = geom.get("u_ratio", 0.45)
    x_mid = [r_gap + (1.0 if outer else -1.0) * (depth + thick / 2) for depth, thick, _ in specs]
    centre = [depth + thick / 2 for depth, thick, _ in specs]
    mitre = {"cap_style": "flat", "join_style": "mitre", "mitre_limit": 10.0}
    out = []
    if outer:
        # half-widths of the legs: from u_ratio for layer 1, the deeper layers further out; squeezed to fit
        # the pole at the gap (rib = 2 bridges to the neighbouring pole)
        y1 = ratio * x_mid[0] * math.tan(a)
        _, thick_n, bridge_n = specs[-1]
        room = r_gap * math.sin(a) - 2 * bridge_n - thick_n / 2
        span = centre[-1] - centre[0]
        k = 1.0 if span <= 0 else max(0.0, min(1.0, (room - y1) / span))
        if y1 + k * span > room:  # even the first layer is too wide
            y1 = max(room - k * span, specs[0][1] / 2)
        for (_depth, thick, bridge), xm, c in zip(specs, x_mid, centre, strict=True):
            y = y1 + k * (c - centre[0])
            x_end = 0.5 * r_gap  # beyond the gap, cut there
            line = LineString([(x_end, y), (xm, y), (xm, -y), (x_end, -y)])
            b = subtract(line.buffer(thick / 2, **mitre), disk(r_gap + bridge, 1440))
            out.append(intersect(b, disk(geom["r_out"] - bridge, 1440)))
            frames.append({"x": xm, "half": y, "leg": (-1.0, 0.0), "thick": thick})
        return out
    d = np.array([math.cos(a), math.sin(a)])
    # distance of each leg centre line from the pole boundary: the shallowest layer from u_ratio, the deeper
    # ones closer to the boundary by their distance in depth; all moved inwards if a leg would cut the rib
    s1 = x_mid[0] * math.sin(a) * (1 - ratio)
    dist = [s1 - (c - centre[0]) for c in centre]
    shift = max(0.0, *((thick / 2 + bridge) - sd for sd, (_, thick, bridge) in zip(dist, specs, strict=True)))
    for (_depth, thick, bridge), xm, sd in zip(specs, x_mid, dist, strict=True):
        y = max(xm * math.tan(a) - (sd + shift) / math.cos(a), 0.0)
        up, lo = np.array([xm, y]), np.array([xm, -y])
        line = LineString([up + 2 * r_gap * d, up, lo, lo + 2 * r_gap * d * [1, -1]])
        out.append(intersect(line.buffer(thick / 2, **mitre), disk(r_gap - bridge, 1440)))
        frames.append({"x": xm, "half": y, "leg": (float(d[0]), float(d[1])), "thick": thick})
    return out


def _flat_barrier(r_out: float, depth: float, thick: float, bridge: float):
    x1 = r_out - depth
    return intersect(polygon([x1 - thick, x1, x1, x1 - thick], [-r_out, -r_out, r_out, r_out]),
                     disk(r_out - bridge, 1440))


_SHAPES = {
    "arc": lambda g, pitch, d, t, b: _arc_barrier(g["r_out"], pitch, d, t, b),
    "u": lambda g, pitch, d, t, b: _u_barrier(g["r_out"], pitch, d, t, b, g.get("u_ratio", 0.45)),
    "flat": lambda g, pitch, d, t, b: _flat_barrier(g["r_out"], d, t, b),
}


def _barrier_layers(geom: dict, pitch: float, shape: str, u_frames: list | None = None):
    """Pole-frame barriers of every layer, kept inside the pole (rib = bridge width) and apart. ``u_frames``:
    filled with the centre lines of U barriers (see :func:`u_barrier_layers`)."""
    out, frame = [], []
    u_layers = u_barrier_layers(geom, pitch, geom["r_out"], frames=u_frames) if shape == "u" else None
    for i, (depth, thick, bridge) in enumerate(layer_specs(geom)):
        shape_i = u_layers[i] if u_layers is not None else _SHAPES[shape](geom, pitch, depth, thick, bridge)
        b = intersect(shape_i, _pole_wedge(pitch, geom["r_out"] - bridge, 2 * bridge))
        if b.is_empty:
            raise ValueError("A barrier layer lies outside the rotor – check the layer depths.")
        out.append(b)
        frame.append({"r_outer": geom["r_out"] - depth, "r_inner": geom["r_out"] - depth - thick,
                      "th_outer": pitch / 2 - _end_angle(b), "bridge": bridge})
    return out, frame


def _synrm_like(geom, num_poles, rotate_deg, shape, magnets: bool):
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    u_frames: list = []
    if shape == "fluid":
        bars_first, frame, _ = fluid_barriers(geom)
        bars = [rotate(b.buffer(0), -math.degrees(pitch / 2)) for b in bars_first]  # into the pole frame, cleaned
    else:
        bars, frame = _barrier_layers(geom, pitch, shape, u_frames)
    pieces, air = [], []
    for i, (b, lay) in enumerate(zip(bars, frame, strict=True), start=1):
        # centre web, centre magnet and side magnets of the layer (rotors/layers.py); rectangular magnets in
        # U barriers, side magnets only there
        rest, centre, sides = split_layer(b, i, geom, magnets, lay["r_outer"], geom["r_out"] - lay["bridge"],
                                          u_frames[i - 1] if u_frames else None)
        if not centre.is_empty:
            pf, cf = _halves(centre, (lay["r_outer"] + lay["r_inner"]) / 2)
            pieces += [(pf, 0.0, "pole"), (cf, 0.0, "core")]
        pieces += [(piece, ang, "pole") for piece, ang in sides]
        air.append(_valid(rest))
    polys, dirs = _assemble(geom, pitch, n_poles, rot, is_full, pieces, union(*air))
    valid = not has_overlap([*bars]) and not polys["iron"].is_empty
    para = {"parameters": {**geom, "Zp": Zp}, "region_points": _region_points(polys), "magnet_dirs": dirs,
            "frame": {"rot_deg": math.degrees(rot), "pitch": pitch, "layers": frame}}
    return polys, para, valid


def synrm_arc_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    return _synrm_like(geom, num_poles, rotate_deg, "arc", magnets=False)


def synrm_u_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    return _synrm_like(geom, num_poles, rotate_deg, "u", magnets=False)


def synrm_flat_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    return _synrm_like(geom, num_poles, rotate_deg, "flat", magnets=False)


def pmasynrm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    return _synrm_like(geom, num_poles, rotate_deg, "fluid", magnets=True)


def pmasynrm_u_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    return _synrm_like(geom, num_poles, rotate_deg, "u", magnets=True)


def synrm_salient_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Salient-pole reluctance rotor: iron poles at the full radius with deep cut-outs between them.

    As for the other reluctance rotors the low-permeance direction is the pole axis (d-axis of the
    dq frame, γ = 0 … 90° gives positive torque): the cut-outs are centred on the pole axes and the
    iron poles (arc ``alpha_p`` of a pole pitch) on the pole boundaries.
    """
    Zp, pitch, n_poles, rot, is_full = _setup(geom, num_poles, rotate_deg)
    r_in, r_out = geom["r_in"], geom["r_out"]
    hn, depth = (1 - geom["alpha_p"]) * pitch / 2, geom["notch_depth"]
    air = []
    core = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)
    for k in range(1, n_poles + 1):
        th = (k - 0.5) * pitch + rot
        # open to the gap: cut beyond the rotor surface (no slivers between two polygonal arcs)
        air.append(annular_sector(r_out - depth, r_out + 1.0, th - hn, th + hn, 25))
    polys = {"shaft": shaft_shape(r_in, n_poles, pitch, rot, is_full), "air": intersect(union(*air), core)}
    polys["iron"] = subtract(core, union(*air))
    valid = not polys["iron"].is_empty and depth < r_out - r_in
    return polys, {"parameters": {**geom, "Zp": Zp}, "region_points": _region_points(polys)}, valid
