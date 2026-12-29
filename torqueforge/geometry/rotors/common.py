"""Building blocks shared by several rotor types."""

from __future__ import annotations

import math

import numpy as np

from ..shapes import annular_sector, annulus, disk, mirror_x_axis, mround, polygon, subtract, union


def shaft_shape(r_in: float, n_poles: int, pole_pitch: float, rot: float, is_full: bool):
    """Full shaft disk, or the shaft sector (including the origin) under the drawn poles."""
    if is_full:
        return disk(r_in, 360)
    total = n_poles * pole_pitch
    th = np.linspace(rot, rot + total, max(40, mround(math.degrees(total))))  # same arc points as rotor_core
    return polygon(np.concatenate([[0.0], r_in * np.cos(th)]), np.concatenate([[0.0], r_in * np.sin(th)]))


def rotor_core(r_in: float, r_out: float, n_poles: int, pole_pitch: float, rot: float, is_full: bool):
    """Solid lamination ring (full machine) or ring sector, before any cut-outs."""
    if is_full:
        return annulus(r_in, r_out, 360)
    total = n_poles * pole_pitch
    return annular_sector(r_in, r_out, rot, rot + total, max(40, mround(math.degrees(total))))


def build_v_layer(
    r_out: float,
    alpha_v: float,
    w_m: float,
    h_m: float,
    r_apex: float,
    w_web: float,
    w_bridge: float,
    l_barrier: float,
    l_barrier_in: float,
    min_scale: float,
    points: dict | None = None,
    pocket_shape: str = "standard",
    l_pocket: float = 0.0,
):
    """One V-shaped magnet pair with flux barriers, symmetric about the +x axis (pole centre line).

    Each magnet is split across its thickness into a pole-facing and a core-facing half so the two
    halves can be coloured/magnetised N and S. Returns ``(pole_face, core_face, barriers, w_m)``,
    where ``w_m`` is shortened if the magnet would cut through the outer bridge. ``points`` (if
    given) receives the construction points of the upper magnet for dimensioning.

    ``pocket_shape``: "standard" – the magnet with triangular air barriers at both ends (``l_barrier_in`` at the
    apex, ``l_barrier`` towards the outer bridge); "rounded" – a pocket of the magnet thickness and the total length
    ``l_pocket`` with semicircular ends, the magnet (``w_m`` ≤ the straight part) centred in it.
    """
    gamma = math.radians(alpha_v / 2)
    u = np.array([math.cos(gamma), math.sin(gamma)])  # along the magnet
    n = np.array([-math.sin(gamma), math.cos(gamma)])  # across the magnet

    p_web = np.array([r_apex, w_web / 2])
    if pocket_shape == "rounded":
        return _rounded_v_pocket(r_out, u, n, p_web, w_m, h_m, w_bridge, l_pocket, gamma, points)
    p1 = p_web + l_barrier_in * u
    p2 = p1 + h_m * n
    p3 = p2 + w_m * u
    p4 = p1 + w_m * u

    # Keep the magnet inside the outer bridge
    r_max = max(np.linalg.norm(p) for p in (p1, p2, p3, p4))
    if r_max > r_out - w_bridge:
        scale = (r_out - w_bridge - np.linalg.norm(p1)) / (r_max - np.linalg.norm(p1))
        if min_scale < scale < 1.0:
            w_m *= scale
            p3 = p2 + w_m * u
            p4 = p1 + w_m * u
        elif scale <= min_scale:  # it would keep too little of its width: an input to change, not to shorten
            raise ValueError(
                f"The V magnet (w_m = {w_m:g} mm) reaches {r_max - (r_out - w_bridge):.2f} mm into the outer bridge "
                f"(r_out − w_bridge = {r_out - w_bridge:.2f} mm); shortened it would keep only "
                f"{max(scale, 0.0) * 100:.0f} % of its width – a smaller apex radius r_apex, V angle α_V, notch l_in "
                f"or magnet width w_m.")

    pm1, pm2 = (p1 + p2) / 2, (p4 + p3) / 2

    def poly(*pts):
        return polygon([p[0] for p in pts], [p[1] for p in pts])

    bar_in = poly(p_web, p1, p2)
    pole_face = poly(pm1, p2, p3, pm2)
    core_face = poly(p1, pm1, pm2, p4)

    p_tip_dir = (p3 + p4) / 2 + l_barrier * u
    r_tip = min(r_out - w_bridge, np.linalg.norm(p_tip_dir))
    p_tip = r_tip * p_tip_dir / np.linalg.norm(p_tip_dir)
    bar_out = poly(p3, p_tip, p4)
    if points is not None:
        points.update({k: tuple(float(c) for c in v) for k, v in
                       (("web", p_web), ("p1", p1), ("p2", p2), ("p3", p3), ("p4", p4), ("tip", p_tip))})
        points["gamma"] = gamma

    barriers = union(bar_in, bar_out, mirror_x_axis(bar_in), mirror_x_axis(bar_out))
    return (
        union(pole_face, mirror_x_axis(pole_face)),
        union(core_face, mirror_x_axis(core_face)),
        barriers,
        w_m,
    )


def _rounded_v_pocket(r_out, u, n, p_web, w_m, h_m, w_bridge, l_pocket, gamma, points):
    """V leg as a rounded pocket: a slot of width h_m from the apex outwards, total length l_pocket (semicircular
    ends of radius h_m/2), the magnet of length w_m centred in its straight part."""
    from shapely.geometry import LineString

    r = h_m / 2
    straight = l_pocket - h_m
    if straight <= 0:
        raise ValueError(f"The pocket ({l_pocket:g} mm) must be longer than the magnet thickness ({h_m:g} mm).")
    if w_m > straight + 1e-9:
        raise ValueError(f"The magnet ({w_m:g} mm) is longer than the straight part of its pocket "
                         f"({straight:g} mm = pocket length − magnet thickness).")
    c0 = p_web + r * u + r * n  # centre of the semicircle at the apex end
    c1 = c0 + straight * u
    pocket = LineString([tuple(c0), tuple(c1)]).buffer(r, quad_segs=24)
    tip = c1 + r * u
    if max(np.linalg.norm(c1) + r, np.linalg.norm(tip)) > r_out - w_bridge + 1e-9:
        raise ValueError("The rounded V pocket reaches into the outer bridge – a shorter pocket, a smaller apex "
                         "radius or a narrower bridge.")
    s0 = (straight - w_m) / 2  # the magnet centred in the straight part
    p1 = p_web + r * u + s0 * u
    p2, p4 = p1 + h_m * n, p1 + w_m * u
    p3 = p2 + w_m * u
    pm1, pm2 = (p1 + p2) / 2, (p4 + p3) / 2

    def poly(*pts):
        return polygon([p[0] for p in pts], [p[1] for p in pts])

    pole_face, core_face = poly(pm1, p2, p3, pm2), poly(p1, pm1, pm2, p4)
    air = subtract(pocket, union(pole_face, core_face))
    if points is not None:
        points.update({k: tuple(float(c) for c in v) for k, v in
                       (("web", p_web), ("p1", p1), ("p2", p2), ("p3", p3), ("p4", p4), ("tip", tip),
                        ("pocket_start", p_web + r * n), ("pocket_end", tip))})
        points["gamma"] = gamma
    return (union(pole_face, mirror_x_axis(pole_face)), union(core_face, mirror_x_axis(core_face)),
            union(air, mirror_x_axis(air)), w_m)


def pole_region(pitch: float, rib: float, r_max: float):
    """Pole frame (+x = pole axis): the pole between its two boundaries, each moved towards the axis by
    ``rib/2`` – neighbouring poles keep an iron web of width ``rib`` between their cut-outs."""
    a = pitch / 2
    if a >= math.radians(89.0):  # one pole pair: the boundary is a straight line through the centre
        return polygon([0.0, 3 * r_max, 3 * r_max, 0.0], [-3 * r_max, -3 * r_max, 3 * r_max, 3 * r_max])
    s = rib / 2
    R = 3 * r_max
    y = R * math.tan(a) - s / math.cos(a)
    return polygon([s / math.sin(a), R, R], [0.0, y, -y])


def fit_to_pole(barriers, magnets, pitch: float, rib: float, r_max: float):
    """Air pockets cut back to their own pole (iron web ``rib`` to the neighbouring pole); ``ok`` is False
    when a magnet itself reaches over the pole boundary. Returns ``(barriers, ok)``."""
    from ..shapes import intersect

    region = pole_region(pitch, rib, r_max)
    clipped = intersect(barriers, region) if barriers is not None and not barriers.is_empty else barriers
    mags = [m for m in magnets if m is not None and not m.is_empty]
    ok = all(m.difference(region).area < 1e-3 for m in mags)
    return clipped, ok


def rounded_pocket_inputs(p: dict, sfx: str = "") -> dict:
    """Switch of a V layer (key suffix ``sfx``) to the rounded pocket: the pocket as long as the magnet plus its
    thickness, at most as long as fits below the outer bridge; the magnet shortened only if it does not fit the
    straight part of that pocket."""
    get = lambda k, d=0.0: float(p.get(f"{k}{sfx}", d))
    a = math.radians(get("alpha_v", 120.0) / 2)
    u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    h, w = get("h_m", 4.0), get("w_m", 16.0)
    web = np.array([get("r_apex", 46.0), get("w_web", 2.0) / 2])
    r_lim = float(p["r_out"]) - get("w_bridge", 1.5)
    reach = lambda length: np.linalg.norm(web + h / 2 * n + (length - h / 2) * u) + h / 2
    lo, hi = h, max(h, 4 * r_lim)
    if reach(lo) > r_lim:
        return {}  # not even a round hole fits: leave the inputs, the geometry reports it
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if reach(mid) <= r_lim else (lo, mid)
    length = round(min(w + h, lo) - 5e-4, 3)
    out = {f"l_pocket{sfx}": length}
    if w > length - h:
        out[f"w_m{sfx}"] = round(length - h, 3)
    return out
