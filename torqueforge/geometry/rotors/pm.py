"""Permanent-magnet rotors: SPMSM, IPMSM single V, IPMSM double V and IPMSM spoke.

Magnets are split into a North (pole-facing on N poles) and South half for colouring and,
later, for assigning the magnetisation direction.
"""

from __future__ import annotations

import math

import numpy as np

from ..shapes import (
    annular_sector,
    has_overlap,
    interior_point,
    intersect,
    mround,
    polygon,
    rotate,
    subtract,
    union,
)
from .common import build_v_layer, fit_to_pole, rotor_core, shaft_shape


def _region_points(polys: dict) -> dict:
    return {k: interior_point(g) for k, g in polys.items() if not g.is_empty}


def _pole_setup(geom: dict, num_poles: int, rotate_deg: float):
    Zp = geom.get("Zp", geom.get("z_p", 4))
    pitch = math.pi / Zp
    n_poles = min(2 * Zp, num_poles)
    return Zp, pitch, n_poles, math.radians(rotate_deg), n_poles == 2 * Zp


def spmsm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Surface-mounted magnets on a solid back-iron with air between the magnets."""
    Zp, pitch, n_poles, rot, is_full = _pole_setup(geom, num_poles, rotate_deg)
    r_in = geom["r_in"]
    r_iron_out = geom.get("r_iron_out", geom.get("r_out", 72.0) - geom.get("magnet_thickness", 4.0))
    h_m = geom.get("magnet_thickness", geom.get("h_m", 4.0))
    r_out = r_iron_out + h_m
    alpha_m = geom.get("alpha_m", 0.85)
    half_span = alpha_m * pitch / 2

    shaft = shaft_shape(r_in, n_poles, pitch, rot, is_full)
    iron = rotor_core(r_in, r_iron_out, n_poles, pitch, rot, is_full)

    r_mid = r_iron_out + h_m / 2
    north, south, gaps = [], [], []
    for k in range(1, n_poles + 1):
        th_c = (k - 0.5) * pitch + rot
        outer = annular_sector(r_mid, r_out, th_c - half_span, th_c + half_span, 25)
        inner = annular_sector(r_iron_out, r_mid, th_c - half_span, th_c + half_span, 25)
        # Odd poles: outer half North; even poles: outer half South
        (north if k % 2 else south).append(outer)
        (south if k % 2 else north).append(inner)
        if k < n_poles or is_full:
            gaps.append(annular_sector(r_iron_out, r_out, th_c + half_span, th_c + pitch - half_span, 15))

    polys = {
        "shaft": shaft,
        "magnets_north": union(*north),
        "magnets_south": union(*south),
        "inter_magnet_air": union(*gaps),
    }
    polys["iron"] = subtract(iron, union(polys["magnets_north"], polys["magnets_south"]))
    valid = not has_overlap([shaft, polys["iron"], polys["magnets_north"], polys["magnets_south"]])
    para = {
        "parameters": {**geom, "Zp": Zp, "r_iron_out": r_iron_out, "magnet_thickness": h_m,
                       "r_out": r_out, "alpha_m": alpha_m},
        "region_points": _region_points({k: polys[k] for k in ("shaft", "iron", "magnets_north", "magnets_south")}),
    }
    return polys, para, valid


def _assemble_v_rotor(geom, Zp, pitch, n_poles, rot, is_full, pole_face, core_face, barriers):
    """Replicate one V pole with alternating polarity and cut it out of the rotor core."""
    r_in, r_out = geom["r_in"], geom["r_out"]
    north, south, bars = [], [], []
    for k in range(1, n_poles + 1):
        deg = math.degrees((k - 0.5) * pitch + rot)
        pf, cf = rotate(pole_face, deg), rotate(core_face, deg)
        # Odd poles: pole-facing half North; even poles: pole-facing half South
        (north if k % 2 else south).append(pf)
        (south if k % 2 else north).append(cf)
        bars.append(rotate(barriers, deg))

    polys = {
        "shaft": shaft_shape(r_in, n_poles, pitch, rot, is_full),
        "magnets_north": union(*north),
        "magnets_south": union(*south),
        "barriers": union(*bars),
    }
    core = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"], polys["barriers"]))
    return polys


def ipmsm_v_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Interior PM rotor with one V-shaped magnet pair per pole."""
    Zp, pitch, n_poles, rot, is_full = _pole_setup(geom, num_poles, rotate_deg)
    w_m = geom.get("w_m", 16.0)
    pf, cf, bar, w_m = build_v_layer(
        geom["r_out"], geom.get("alpha_v", 120.0), w_m, geom.get("h_m", 4.0),
        geom.get("r_apex", 46.0), geom.get("w_web", 2.5), geom.get("w_bridge", 1.5),
        geom.get("l_barrier", 3.5), geom.get("l_barrier_in", 1.5), min_scale=0.3,
        pocket_shape=geom.get("pocket_shape", "standard"), l_pocket=geom.get("l_pocket", 24.0),
    )
    bar, fits = fit_to_pole(bar, [pf, cf], pitch, 2 * geom.get("w_bridge", 1.5), geom["r_out"])
    polys = _assemble_v_rotor(geom, Zp, pitch, n_poles, rot, is_full, pf, cf, bar)
    valid = fits and not has_overlap([polys[k] for k in ("shaft", "iron", "magnets_north", "magnets_south",
                                                          "barriers")])
    para = {"parameters": {**geom, "Zp": Zp, "w_m": w_m}, "region_points": _region_points(polys)}
    return polys, para, valid


# Fallback values per layer (layer 1 = outer, 2 = inner); the GUI defaults come from the catalog
DOUBLE_V_DEFAULTS = {
    1: {"alpha_v": 100.0, "w_m": 9.0, "h_m": 4.0, "r_apex": 63.0, "w_web": 2.0, "w_bridge": 1.5, "l_barrier": 5.0,
        "l_barrier_in": 1.0, "pocket_shape": "standard", "l_pocket": 10.4},
    2: {"alpha_v": 115.0, "w_m": 17.0, "h_m": 5.0, "r_apex": 53.0, "w_web": 2.0, "w_bridge": 1.5, "l_barrier": 8.0,
        "l_barrier_in": 1.2, "pocket_shape": "standard", "l_pocket": 24.0},
}


def ipmsm_double_v_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Interior PM rotor with two nested V layers per pole (layer 1 = outer, layer 2 = inner)."""
    Zp, pitch, n_poles, rot, is_full = _pole_setup(geom, num_poles, rotate_deg)
    defaults = DOUBLE_V_DEFAULTS
    layers = []
    for i, d in defaults.items():
        v = {k: geom.get(f"{k}{i}", dv) for k, dv in d.items()}
        layers.append(build_v_layer(geom["r_out"], **v, min_scale=0.2))
    pf = union(layers[0][0], layers[1][0])
    cf = union(layers[0][1], layers[1][1])
    bar = union(layers[0][2], layers[1][2])
    bridge = min(geom.get(f"w_bridge{i}", d["w_bridge"]) for i, d in defaults.items())
    bar, fits = fit_to_pole(bar, [pf, cf], pitch, 2 * bridge, geom["r_out"])

    polys = _assemble_v_rotor(geom, Zp, pitch, n_poles, rot, is_full, pf, cf, bar)
    # one pole: magnets and barriers of both layers must not overlap (e.g. a layer's barrier in the other's magnet)
    one_pole = [layers[0][0], layers[0][1], layers[1][0], layers[1][1], layers[0][2], layers[1][2]]
    if _layers_overlap(one_pole):
        g = lambda k: geom.get(k, defaults[int(k[-1])][k[:-1]])
        raise ValueError(
            f"The two magnet layers overlap: layer 1 (V apex r_apex1 = {g('r_apex1'):g} mm, h_m1 = {g('h_m1'):g} mm, "
            f"w_m1 = {g('w_m1'):g} mm, α_V1 = {g('alpha_v1'):g}°) reaches into layer 2 (r_apex2 = {g('r_apex2'):g} mm, "
            f"h_m2 = {g('h_m2'):g} mm, w_m2 = {g('w_m2'):g} mm, α_V2 = {g('alpha_v2'):g}°). Move the apex radii further "
            "apart, or use thinner or narrower magnets.")
    valid = fits and not polys["iron"].is_empty and not has_overlap(
        [polys[k] for k in ("shaft", "iron", "magnets_north", "magnets_south")])
    para = {"parameters": {**geom, "Zp": Zp, "w_m1": layers[0][3], "w_m2": layers[1][3]},
            "region_points": _region_points(polys)}
    return polys, para, valid


def _layers_overlap(parts, tol: float = 1e-3) -> bool:
    """Two V layers of one pole (pole-face and core-face halves and barriers of each): a magnet in the other
    layer's magnet or in a barrier. Each layer's own barriers only touch its magnet."""
    pf1, cf1, pf2, cf2, b1, b2 = parts
    return has_overlap([union(pf1, cf1), union(pf2, cf2), union(b1, b2)], tol)


def ipmsm_spoke_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Spoke rotor: radial, tangentially magnetised magnets between the poles with outer notches."""
    Zp, pitch, n_poles, rot, is_full = _pole_setup(geom, num_poles, rotate_deg)
    r_in, r_out = geom["r_in"], geom["r_out"]
    w_m = geom.get("w_m", 4.0)
    l_m = geom.get("l_m", 28.0)
    w_bridge_in = geom.get("w_bridge_in", 2.5)
    w_bridge_out = geom.get("w_bridge_out", 1.2)
    w_notch = geom.get("w_notch", 1.6)
    d_notch = geom.get("d_notch", 1.2)

    core = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)
    if not is_full:
        total = n_poles * pitch
        th = np.linspace(rot, rot + total, max(40, mround(math.degrees(total))))
        sector = polygon(np.concatenate([[0.0], r_out * np.cos(th)]), np.concatenate([[0.0], r_out * np.sin(th)]))

    r_start = r_in + w_bridge_in
    r_end = min(r_out - w_bridge_out - d_notch, r_start + l_m)
    if r_end <= r_start:
        raise ValueError("Spoke magnet length or bridges exceed the rotor dimensions.")

    hw = w_m / 2
    mag_pos = polygon([r_start, r_end, r_end, r_start], [0, 0, hw, hw])  # +y half
    mag_neg = polygon([r_start, r_end, r_end, r_start], [-hw, -hw, 0, 0])  # -y half
    notch = None
    if d_notch > 0 and w_notch > 0:
        # reaches 0.5 mm beyond the rotor surface and is cut out of the core as such: a notch ending exactly at r_out
        # leaves slivers of iron between its flat top and the polygonal core outline (FEMM: an extra edge across the
        # notch opening, an unlabelled air region and unequal sector edges)
        r_n = max(r_end, r_out - d_notch)
        r_o = r_out + 0.5
        notch = polygon([r_n, r_o, r_o, r_n], [-w_notch / 2, -w_notch / 2, w_notch / 2, w_notch / 2])

    north, south, bars, cuts = [], [], [], []
    n_spokes = 2 * Zp if is_full else n_poles + 1
    for k in range(1, n_spokes + 1):
        deg = math.degrees((k - 1) * pitch + rot)
        mp, mn = rotate(mag_pos, deg), rotate(mag_neg, deg)
        cut = rotate(notch, deg) if notch is not None else None
        b = intersect(cut, core) if cut is not None else None  # the notch as drawn (inside the rotor)
        if cut is not None:
            cuts.append(cut)
        if not is_full:
            mp, mn = intersect(mp, sector), intersect(mn, sector)
            b = intersect(b, sector) if b is not None else None
        # Alternating magnetisation: odd spokes +y half North, even spokes +y half South
        (north if k % 2 else south).append(mp)
        (south if k % 2 else north).append(mn)
        if b is not None:
            bars.append(b)

    polys = {
        "shaft": shaft_shape(r_in, n_poles, pitch, rot, is_full),
        "magnets_north": union(*north),
        "magnets_south": union(*south),
        "barriers": union(*bars),
    }
    polys["iron"] = subtract(core, union(polys["magnets_north"], polys["magnets_south"], *cuts))
    valid = not polys["iron"].is_empty
    para = {
        "parameters": {**geom, "Zp": Zp, "r_mag_start": r_start, "r_mag_end": r_end},
        "region_points": _region_points(polys),
    }
    return polys, para, valid
