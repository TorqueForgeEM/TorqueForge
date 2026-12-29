"""Stator slot dimensioning and slotted stator geometry."""

from __future__ import annotations

import math

import numpy as np

from .shapes import (
    has_overlap,
    interior_point,
    intersect,
    mround,
    polygon,
    regions,
    rotate,
    subtract,
    union,
)


def _given(d: dict, key: str) -> bool:
    return key in d and d[key] is not None


def _rotate_point(xy: tuple[float, float], angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    x, y = xy
    return (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))


def tooth_width_of(geom: dict, r_gap: float) -> float:
    """Tooth width b_t [mm]: ``tooth_width``, without one half the slot pitch angle at the air-gap radius ``r_gap``."""
    if _given(geom, "tooth_width"):
        return float(geom["tooth_width"])
    return 2 * r_gap * math.sin(0.5 * math.pi / geom["N_slot"])


def slot_bottom_of(geom: dict) -> str:
    return "curved" if str(geom.get("slot_bottom") or "").lower() == "curved" else "straight"


def calculate_stator_slot_parameters(geom: dict, winding: dict | None = None, side: str = "inner") -> dict:
    """Compute derived slot dimensions (B_s1, B_s2, H_s2, tooth width, ...) from the inputs.

    ``slot_type`` is ``"parallel_tooth"`` (default, constant tooth width ``tooth_width``) or ``"parallel_slot"``
    (constant slot width ``B_s2``; the tooth width follows). If ``H_s2`` is not given it is derived from the copper
    area in ``winding``. ``slot_bottom``: ``"straight"`` (flat) or ``"curved"`` (arc concentric with the stator);
    H_s2 is the depth on the slot centre line, the corner radius R lies inside it.
    ``side``: ``"inner"`` – slots open at the bore R_in (inner rotor); ``"outer"`` – slots open at the
    outer radius R_out towards an outer rotor (outer runner, outer side of a double-rotor stator).
    """
    if geom.get("stator_import") is not None:  # imported stator (DXF): its equivalent slot dimensions
        return geom["stator_import"].slot_params
    if side == "outer":
        return _outer_slot_parameters(geom)
    wind = winding or {}
    R_out, R_in, N_slot = geom["R_out"], geom["R_in"], geom["N_slot"]
    Zp = geom.get("Zp", geom.get("z_p", 1))
    B_s0, H_s0, H_s1 = geom["B_s0"], geom["H_s0"], geom["H_s1"]
    R = geom.get("R") or 0.0

    alpha_STA = math.pi / N_slot  # half slot pitch
    tau_u = 2 * math.pi * R_in / N_slot

    slot_type = "parallel_slot" if "slot" in str(geom.get("slot_type") or "").lower() else "parallel_tooth"
    r_h = R_in + H_s0 + H_s1  # end of the tooth-tip taper on the slot axis
    if slot_type == "parallel_slot" and _given(geom, "B_s2") and geom["B_s2"] > 0:
        # constant slot width: the tooth width at the end of the taper follows from it
        tooth_width = (2 * r_h * math.tan(alpha_STA) - geom["B_s2"]) * math.cos(alpha_STA)
    else:
        tooth_width = tooth_width_of(geom, R_in)

    # Slot width at the end of the tooth-tip taper: B_s1 = 2·r_h·tan α − b_t / cos α
    a_s1 = r_h - (tooth_width / 2) * math.sin(alpha_STA)
    b_s1 = a_s1 * math.tan(alpha_STA)
    B_s1 = 2 * (b_s1 - (tooth_width / 2) * math.cos(alpha_STA))

    def copper_area() -> float:
        strands = wind.get("Strands") or 1
        return (wind["d_cu"] ** 2 * math.pi / 4) * wind["N_s"] * strands / wind["k_cu"]

    if slot_type == "parallel_slot" and _given(geom, "B_s2") and geom["B_s2"] > 0:
        B_s1 = geom["B_s2"]
    t = math.tan(alpha_STA)
    width_at = (lambda h: B_s1) if slot_type == "parallel_slot" else (lambda h: B_s1 + 2 * h * t)
    if _given(geom, "H_s2"):
        H_s2 = geom["H_s2"]
        A_cal = (B_s1 + width_at(H_s2)) / 2 * H_s2
    else:  # depth whose drawn coil area (behind the tooth-tip taper, with corner radii) holds the copper
        A_cal = copper_area()
        base = {"R": R, "side": "inner", "slot_bottom": slot_bottom_of(geom), "R_gap": R_in, "R_in": R_in,
                "B_s0": B_s0, "H_s0": H_s0, "H_s1": H_s1, "B_s1": B_s1}
        H_s2 = _depth_for_area(A_cal, lambda h: base | {"H_s2": h, "B_s2": width_at(h)}, R_out - R_in - H_s0 - H_s1)
    B_s2 = width_at(H_s2)

    if B_s1 <= 0:
        raise ValueError(f"Tooth width b_t = {tooth_width:.2f} mm leaves no room for the slot at the tooth tips.")
    if H_s2 <= 0:
        raise ValueError(f"Slot depth H_s2 = {H_s2:g} mm: the slot needs a depth larger than 0 for the coil.")
    slot_depth = H_s0 + H_s1 + H_s2
    return {
        "slot_type": slot_type,
        "slot_bottom": slot_bottom_of(geom),
        "R_out": R_out,
        "R_in": R_in,
        "N_slot": N_slot,
        "Zp": Zp,
        "alpha_STA": alpha_STA,
        "tau_u": tau_u,
        "tooth_width": tooth_width,
        "B_s0": B_s0,
        "H_s0": H_s0,
        "H_s1": H_s1,
        "B_s1": B_s1,
        "H_s2": H_s2,
        "B_s2": B_s2,
        "R": R,
        "slot_depth": slot_depth,
        "yoke_width": R_out - (R_in + slot_depth),
        "A_cal": A_cal,
        "side": "inner",
        "R_gap": R_in,
    }


def _coil_area(sp: dict) -> float:
    """Copper area of one slot (both coil sides) as drawn by :func:`slot_profile`; 0 if the slot cannot be drawn."""
    try:
        half = slot_half_outline(slot_profile(sp))
    except ValueError:
        return 0.0
    x, y = np.append(half[:, 0], 0.0), np.append(half[:, 1], half[0, 1])
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))  # 2 × the half (shoelace / 2)


def _depth_for_area(area: float, sp_of, h_max: float) -> float:
    """Slot depth H_s2 whose coil area equals ``area`` (bisection; ``sp_of(h)``: slot parameters at depth h)."""
    lo, hi = 0.0, max(h_max, 0.0)
    if _coil_area(sp_of(hi)) < area:
        raise ValueError(f"The copper area {area:.1f} mm² does not fit into the stator (slot reaches the yoke).")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _coil_area(sp_of(mid)) < area else (lo, mid)
    return hi


def _outer_slot_parameters(geom: dict) -> dict:
    """Slots opening outwards at R_out. The half slot width of a parallel tooth is
    w(y) = y·tan α − b_z/(2·cos α) at the distance y from the centre along the slot axis – as for inner
    slots, only y now decreases with the slot depth (the slot narrows towards its bottom)."""
    R_out, R_in, N_slot = geom["R_out"], geom["R_in"], geom["N_slot"]
    Zp = geom.get("Zp", geom.get("z_p", 1))
    B_s0, H_s0, H_s1, H_s2 = geom["B_s0"], geom["H_s0"], geom["H_s1"], geom["H_s2"]
    R = geom.get("R") or 0.0
    alpha = math.pi / N_slot
    slot_type = "parallel_slot" if "slot" in str(geom.get("slot_type") or "").lower() else "parallel_tooth"
    y_h = R_out - H_s0 - H_s1  # end of the tooth-tip taper on the slot axis
    if slot_type == "parallel_slot" and _given(geom, "B_s2") and geom["B_s2"] > 0:
        tooth_width = (2 * y_h * math.tan(alpha) - geom["B_s2"]) * math.cos(alpha)  # follows the slot width
    else:
        tooth_width = tooth_width_of(geom, R_out)
    half_width = lambda y: y * math.tan(alpha) - tooth_width / (2 * math.cos(alpha))
    B_s1 = 2 * half_width(y_h)
    if slot_type == "parallel_slot":
        B_s2 = B_s1
    else:
        B_s2 = B_s1 - 2 * H_s2 * math.tan(alpha)
    if B_s1 <= 0 or B_s2 <= 0:
        raise ValueError("Outer slots too deep or teeth too wide: the slot closes before its bottom.")
    if H_s2 <= 0:
        raise ValueError(f"Slot depth H_s2 = {H_s2:g} mm: the slot needs a depth larger than 0 for the coil.")
    slot_depth = H_s0 + H_s1 + H_s2
    return {"slot_type": slot_type, "slot_bottom": slot_bottom_of(geom), "R_out": R_out, "R_in": R_in,
            "N_slot": N_slot, "Zp": Zp, "alpha_STA": alpha, "tau_u": 2 * math.pi * R_out / N_slot, "tooth_width": tooth_width, "B_s0": B_s0, "H_s0": H_s0,
            "H_s1": H_s1, "B_s1": B_s1, "H_s2": H_s2, "B_s2": B_s2, "R": R, "slot_depth": slot_depth,
            "yoke_width": R_out - slot_depth - R_in, "A_cal": (B_s1 + B_s2) / 2 * H_s2, "side": "outer",
            "R_gap": R_out}


def slot_profile(sp: dict) -> dict:
    """Left half of the slot contour, slot centred on the +y axis, origin = machine centre (the right half is
    mirrored).

    ``a1`` bore corner of the opening, ``a2`` top of the opening, ``w2`` end of the tooth-tip taper (= lower coil
    corner), ``c2`` the sharp corner of slot wall and a straight bottom (where ``B_s2`` is measured), ``y_top`` the
    slot bottom on the centre line: always H_s0 + H_s1 + H_s2 from the air gap. The slot wall runs from ``w2`` to
    ``t_wall``; with a corner radius ``R`` a fillet arc around ``fillet_center`` (CCW from ``fillet_start`` to
    ``fillet_end`` [rad]) joins it to the bottom at ``t_bottom``, so the radius stays inside the slot depth. The
    bottom is ``"straight"`` (from ``t_bottom`` to (0, y_top)) or ``"curved"``: an arc of the circle of radius
    ``y_top`` around the machine centre.
    """
    R_f = sp["R"]
    sgn = -1.0 if sp.get("side") == "outer" else 1.0  # direction of the slot depth along +y
    curved = sp.get("slot_bottom") == "curved"
    R_gap = sp.get("R_gap", sp["R_in"])
    xa1 = -sp["B_s0"] / 2
    ya1 = math.sqrt(R_gap**2 - xa1**2)
    ya2 = ya1 + sgn * sp["H_s0"]
    yw2 = ya2 + sgn * sp["H_s1"]
    y_top = yw2 + sgn * sp["H_s2"]
    p0 = np.array([-sp["B_s1"] / 2, yw2])
    c2 = np.array([-sp["B_s2"] / 2, y_top])
    u = (c2 - p0) / np.hypot(*(c2 - p0))  # along the wall, into the slot
    n = np.array([-u[1], u[0]])
    n = n if n[0] > 0 else -n  # normal towards the slot centre line

    def on_bottom(q: np.ndarray, offset: float) -> float | None:
        """Parameter t of the wall line q + t·u where it meets the bottom shifted ``offset`` into the slot."""
        if not curved:
            return (y_top - sgn * offset - q[1]) / u[1]
        rho = y_top - sgn * offset  # concentric circle
        b, c = q @ u, q @ q - rho**2
        disc = b * b - c
        if disc < 0:
            return None
        roots = (-b - math.sqrt(disc), -b + math.sqrt(disc))
        t_ref = (y_top - q[1]) / u[1]
        return min(roots, key=lambda t: abs(t - t_ref))

    prof = {"a1": (xa1, ya1), "a2": (xa1, ya2), "w2": (float(p0[0]), yw2), "c2": (float(c2[0]), y_top),
            "y_top": y_top, "sign": sgn, "bottom": "curved" if curved else "straight", "fillet_center": None}
    if R_f <= 0:
        t = on_bottom(p0, 0.0)
        corner = p0 + t * u
        prof["t_wall"] = prof["t_bottom"] = (float(corner[0]), float(corner[1]))
        return prof
    t = on_bottom(p0 + R_f * n, R_f)
    if t is None or t < 0:
        raise ValueError(f"Slot corner radius R = {R_f:g} mm is too large for this slot.")
    t_wall = p0 + t * u
    center = t_wall + R_f * n
    if center[0] > -1e-9:
        raise ValueError(f"Slot corner radius R = {R_f:g} mm is larger than half the slot width.")
    t_bot = (np.array([center[0], y_top]) if not curved
             else center * (y_top / np.hypot(*center)))
    a_wall = math.atan2(*(t_wall - center)[::-1])
    a_bot = math.atan2(*(t_bot - center)[::-1])
    start, end = (a_bot, a_wall) if (a_wall - a_bot) % (2 * math.pi) < math.pi else (a_wall, a_bot)
    prof.update({"t_wall": (float(t_wall[0]), float(t_wall[1])), "t_bottom": (float(t_bot[0]), float(t_bot[1])),
                 "fillet_center": (float(center[0]), float(center[1])),
                 "fillet_start": start, "fillet_end": end if end > start else end + 2 * math.pi})
    return prof


def slot_half_outline(prof: dict, n_fillet: int = 9, n_bottom: int = 13) -> np.ndarray:
    """Points of the left half of the slot from the end of the tooth-tip taper ``w2`` along the wall, the corner
    fillet and the bottom to the centre line (0, y_top)."""
    pts = [prof["w2"], prof["t_wall"]]
    if prof["fillet_center"] is not None:
        cx, cy = prof["fillet_center"]
        r = math.hypot(prof["t_wall"][0] - cx, prof["t_wall"][1] - cy)
        a_wall = math.atan2(prof["t_wall"][1] - cy, prof["t_wall"][0] - cx)
        a_bot = math.atan2(prof["t_bottom"][1] - cy, prof["t_bottom"][0] - cx)
        ang = np.linspace(a_wall, a_wall + math.remainder(a_bot - a_wall, 2 * math.pi), n_fillet)  # short way
        pts += [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in ang[1:-1]] + [prof["t_bottom"]]
    if prof["bottom"] == "curved":
        rho = abs(prof["y_top"])
        a_b = math.atan2(prof["t_bottom"][1], prof["t_bottom"][0])
        pts += [(rho * math.cos(a), rho * math.sin(a)) for a in np.linspace(a_b, math.pi / 2, n_bottom)[1:-1]]
    pts.append((0.0, prof["y_top"]))
    return np.array(pts, dtype=float)


MIN_TOOTH = 0.05  # [mm] narrowest iron between neighbouring slots (FEMM merges thinner pieces with the slots)


def _check_slot_pitch(slot, sp: dict, side: str) -> tuple[float, float]:
    """Neighbouring slots (one slot pitch apart) must leave a tooth between them; ValueError naming the inputs
    otherwise. ``slot``: the slot (opening, tooth-tip wedge, coil) centred on the +y axis. Returns the smallest and
    largest radius of its vertices (arcs are exact in FEMM) for :func:`_check_slot_ring`."""
    N_slot, R_gap = sp["N_slot"], sp.get("R_gap", sp["R_in"])
    pitch = 2 * sp["alpha_STA"]
    where = "bore R_in" if side != "outer" else "outer radius R_out"
    chord = 2 * R_gap * math.sin(sp["alpha_STA"])  # slot pitch at the air gap (chord)
    if sp["B_s0"] >= chord - MIN_TOOTH:
        raise ValueError(f"Slot opening B_s0 = {sp['B_s0']:g} mm is wider than the slot pitch at the {where} "
                         f"({chord:.2f} mm for N_slot = {N_slot}): B_s0 must be smaller.")
    if slot.distance(rotate(slot, math.degrees(pitch))) < MIN_TOOTH:
        raise ValueError(f"Neighbouring slots overlap: the slot (B_s0 = {sp['B_s0']:g} mm, B_s1 = {sp['B_s1']:.2f} "
                         f"mm, B_s2 = {sp['B_s2']:.2f} mm) is wider than the slot pitch "
                         f"{math.degrees(pitch):.2f}° (N_slot = {N_slot}) – narrower slots or a smaller B_s0.")
    rs = [math.hypot(x, y) for q in regions(slot) for x, y in q.exterior.coords]
    return min(rs), max(rs)


def _check_slot_ring(para: dict, R_in: float, R_out: float) -> None:
    """The slot stays inside the stator ring R_in … R_out (its corners leave it with few, wide slots); ValueError
    otherwise. Vertices cut out of a polygonal arc lie on its chords: up to 0.02 mm inside the circle."""
    r_min, r_max = para["slot_radii"]
    n_slot = para["slot_params"]["N_slot"]
    if r_max > R_out + 1e-3 or r_min < R_in - 0.02:
        r, lim = ((r_max, f"stator outer radius R_out = {R_out:g} mm") if r_max > R_out + 1e-3
                  else (r_min, f"stator inner radius R_in = {R_in:g} mm"))
        raise ValueError(f"The slots reach r = {r:.2f} mm, beyond the {lim}: with N_slot = {n_slot} the corners of "
                         f"the slot leave the stator ring – more slots, narrower slots (tooth width b_t / B_s2) or a "
                         f"shallower slot (H_s2).")


def generate_stator_geometry(
    geom: dict, num_slots: int = 1, rotate_deg: float = 0.0, winding: dict | None = None, side: str = "inner"
):
    """Build the slotted stator. Slot 1 spans [0, 2*alpha_STA]; further slots follow CCW.

    Returns ``(polys, para, valid)`` with polygons ``slot_air``, ``wedge``, ``coil_left``,
    ``coil_right`` and ``iron``. ``side``: slots open at the bore (``"inner"``) or at R_out (``"outer"``).
    """
    sp = calculate_stator_slot_parameters(geom, winding, side)
    R_in, R_out, N_slot = sp["R_in"], sp["R_out"], sp["N_slot"]
    R_gap = sp["R_gap"]
    alpha = sp["alpha_STA"]
    B_s0, H_s1 = sp["B_s0"], sp["H_s1"]

    # Built with the slot centred on the +y axis, rotated into place at the end.
    prof = slot_profile(sp)
    (xa1, ya1), (xa2, ya2) = prof["a1"], prof["a2"]
    (xw2, yw2), (xc2, yc2) = prof["w2"], prof["c2"]
    xc1, yc1 = xw2, yw2
    # Slot opening (air)
    xa3, ya3 = -xa2, ya2
    xa4, ya4 = -xa1, ya1
    th = np.linspace(math.atan2(ya4, xa4), math.atan2(ya1, xa1), 25)[1:-1]
    air = polygon(
        np.concatenate([[xa1, xa2, xa3, xa4], R_gap * np.cos(th)]),
        np.concatenate([[ya1, ya2, ya3, ya4], R_gap * np.sin(th)]),
    )

    # Wedge (tooth-tip taper)
    wedge = polygon([xa2, xw2, -xw2, -xa2], [ya2, yw2, yw2, ya2])
    tooth_tip_angle = math.degrees(math.atan(H_s1 / max(np.finfo(float).eps, abs(xw2 - xa2))))

    # Coil halves (left/right of the slot centre line): wall, corner fillet and bottom (straight or curved)
    half = slot_half_outline(prof)
    xl, yl = np.append(half[:, 0], 0.0), np.append(half[:, 1], yc1)
    coil_left = polygon(xl, yl)
    coil_right = polygon(-xl, yl)
    slot_depth = coil_left.bounds[3] - ya1 if side != "outer" else ya1 - coil_left.bounds[1]

    # Stator core sector spanning one slot pitch
    n_arc = max(30, mround(math.degrees(2 * alpha) * 3))
    t = np.linspace(math.pi / 2 - alpha, math.pi / 2 + alpha, n_arc)
    sector = polygon(
        np.concatenate([R_in * np.cos(t), R_out * np.cos(t[::-1])]),
        np.concatenate([R_in * np.sin(t), R_out * np.sin(t[::-1])]),
    )
    # Slot cut-out extended below the bore so the subtraction leaves no slivers
    y_ext = R_gap - 2 if side != "outer" else R_gap + 2  # beyond the gap surface
    slot_open_ext = polygon([-B_s0 / 2, -B_s0 / 2, B_s0 / 2, B_s0 / 2], [y_ext, ya2, ya2, y_ext])
    cutout = union(slot_open_ext, air, wedge, coil_left, coil_right)
    slot_radii = _check_slot_pitch(union(air, wedge, coil_left, coil_right), sp, side)
    lamination = subtract(sector, cutout)

    corners_before = {
        "slot_air": {"left_lower": (xa1, ya1), "left_upper": (xa2, ya2),
                     "right_upper": (xa3, ya3), "right_lower": (xa4, ya4)},
        "wedge": {"left_lower": (xa2, ya2), "left_upper": (xw2, yw2),
                  "right_upper": (-xw2, yw2), "right_lower": (-xa2, ya2)},
        "coil": {"left_lower": (xc1, yc1), "left_upper": (xc2, yc2),
                 "right_upper": (-xc2, yc2), "right_lower": (-xc1, yc1)},
        "iron": {"left_lower": (R_in * math.cos(t[-1]), R_in * math.sin(t[-1])),
                 "right_lower": (R_in * math.cos(t[0]), R_in * math.sin(t[0])),
                 "left_upper": (R_out * math.cos(t[-1]), R_out * math.sin(t[-1])),
                 "right_upper": (R_out * math.cos(t[0]), R_out * math.sin(t[0]))},
    }

    # Rotate slot 1 from the +y axis to the polar range [0, 2*alpha]
    rot_deg = -math.degrees(math.pi / 2 - alpha) + rotate_deg
    air, wedge = rotate(air, rot_deg), rotate(wedge, rot_deg)
    coil_left, coil_right = rotate(coil_left, rot_deg), rotate(coil_right, rot_deg)
    lamination, cutout = rotate(lamination, rot_deg), rotate(cutout, rot_deg)

    rr = math.radians(rot_deg)
    cr, sr = math.cos(rr), math.sin(rr)
    corners_after = {
        dom: {k: (x * cr - y * sr, x * sr + y * cr) for k, (x, y) in pts.items()}
        for dom, pts in corners_before.items()
    }

    para = {
        "side": side,
        "slot_params": sp,
        "slot_radii": slot_radii,
        "tooth_tip_angle": tooth_tip_angle,
        "slot_depth": slot_depth,
        "coordinates": {"before_rotate": corners_before, "after_rotate": corners_after},
        "region_points": {
            "slot_air": interior_point(air),
            "wedge": interior_point(wedge),
            "coil_left": interior_point(coil_left),
            "coil_right": interior_point(coil_right),
            "iron": interior_point(lamination),
        },
    }
    valid = not has_overlap([air, wedge, coil_left, coil_right, lamination])

    n_slots = min(N_slot, num_slots)
    # Individual coil sides per drawn slot (for winding assignment / FEMM circuits).
    # "left" is the counter-clockwise half of the slot.
    pitch_deg = 360.0 / N_slot
    rp = para["region_points"]
    para["coil_sides"] = [
        {
            "slot": k,
            "side": side,
            "geometry": rotate(g, k * pitch_deg),
            "point": _rotate_point(rp[f"coil_{side}"], k * pitch_deg),
        }
        for k in range(n_slots)
        for side, g in (("left", coil_left), ("right", coil_right))
    ]

    if n_slots == 1:
        para["cutouts"] = cutout
        polys = {"slot_air": air, "wedge": wedge, "coil_left": coil_left,
                 "coil_right": coil_right, "iron": lamination}
        return polys, para, valid

    shifts = [k * pitch_deg for k in range(n_slots)]
    replicate = lambda g: union(*(rotate(g, s) for s in shifts))
    cutouts = replicate(cutout)

    # Build the core in one piece so no artificial seams appear between slot pitches
    if n_slots == N_slot:
        th_full = np.linspace(0, 2 * np.pi, max(360, 10 * N_slot) + 1)[:-1]
        # the gap surface lies 0.01 mm inside the slot cut-outs so no seam remains at the openings
        r_o, r_i = (R_out, R_in + 0.01) if side != "outer" else (R_out - 0.01, R_in)
        outer = polygon(r_o * np.cos(th_full), r_o * np.sin(th_full))
        inner = polygon(r_i * np.cos(th_full), r_i * np.sin(th_full))
        core = subtract(outer, inner)
    else:
        total = n_slots * 2 * alpha
        off = math.radians(rotate_deg)
        n_sec = max(30, mround(math.degrees(total) * 3))
        ts = np.linspace(off, off + total, n_sec)
        core = polygon(
            np.concatenate([R_in * np.cos(ts), R_out * np.cos(ts[::-1])]),
            np.concatenate([R_in * np.sin(ts), R_out * np.sin(ts[::-1])]),
        )

    polys = {
        "slot_air": replicate(air),
        "wedge": replicate(wedge),
        "coil_left": replicate(coil_left),
        "coil_right": replicate(coil_right),
        "iron": subtract(core, cutouts),
    }
    para["cutouts"] = cutouts
    return polys, para, valid


OUTER_SLOT_PREFIX = "so_"  # slot parameters of the outer side of a double-rotor stator
SLOT_KEYS = ("slot_type", "slot_bottom", "B_s0", "H_s0", "H_s1", "H_s2", "B_s2", "tooth_width", "R")


def outer_side_geom(geom: dict) -> dict:
    """Slot parameters of the outer side of a double-rotor stator (keys ``so_*`` → plain keys)."""
    g = dict(geom)
    for k in SLOT_KEYS:
        if OUTER_SLOT_PREFIX + k in geom:
            g[k] = geom[OUTER_SLOT_PREFIX + k]
    return g


def generate_stator(geom: dict, arrangement: str = "inner", num_slots: int = 1, rotate_deg: float = 0.0):
    """Stator of an inner runner (slots at the bore), an outer runner (slots at R_out) or a double-rotor
    machine (slots on both sides, the same slot count and winding; outer slot dimensions ``so_*``).
    Returns ``(polys, para, valid)``; the coil sides of both sides carry ``stator_side``. A double-rotor
    stator with ``stator_type == "yokeless"`` consists of separate tooth segments with through-slots and one
    winding (:func:`generate_yokeless_stator`)."""
    if geom.get("stator_import") is not None:  # imported stator (DXF, see torqueforge.dxf_import)
        return geom["stator_import"].build(num_slots, rotate_deg)
    if arrangement == "double" and is_yokeless(geom):
        return generate_yokeless_stator(geom, num_slots, rotate_deg)
    if arrangement != "double":
        side = "outer" if arrangement == "outer" else "inner"
        polys, para, valid = generate_stator_geometry(geom, num_slots, rotate_deg, side=side)
        ring = geom["R_out"] - geom["R_in"]
        if para["slot_depth"] >= ring - 0.5:  # as the double-rotor stator: at least 0.5 mm of yoke
            raise ValueError(f"The slots ({para['slot_depth']:.2f} mm deep) do not fit into the stator ring "
                             f"R_out − R_in = {ring:.2f} mm: no yoke left. Reduce the slot depth or enlarge the ring.")
        _check_slot_ring(para, geom["R_in"], geom["R_out"])
        for cs in para["coil_sides"]:
            cs["stator_side"] = side
        return polys, para, valid
    pi, para_i, vi = generate_stator_geometry(geom, num_slots, rotate_deg, side="inner")
    po, para_o, vo = generate_stator_geometry(outer_side_geom(geom), num_slots, rotate_deg, side="outer")
    if para_i["slot_depth"] + para_o["slot_depth"] >= geom["R_out"] - geom["R_in"] - 0.5:
        raise ValueError("Inner and outer slots overlap: the stator ring is too thin for both slot depths.")
    _check_slot_ring(para_i, geom["R_in"], geom["R_out"])
    _check_slot_ring(para_o, geom["R_in"], geom["R_out"])
    if para_i["cutouts"].intersection(para_o["cutouts"]).area > 1e-3:  # corners of few, wide slots
        raise ValueError(f"Inner and outer slots overlap at their corners (N_slot = {geom['N_slot']}): more slots, "
                         f"narrower or shallower slots, or a thicker stator ring.")
    n = min(geom["N_slot"], num_slots)
    if n == geom["N_slot"]:
        th = np.linspace(0, 2 * np.pi, max(360, 10 * n) + 1)[:-1]
        # both gap surfaces 0.01 mm inside the slot cut-outs: no seams at the openings
        ro, ri = geom["R_out"] - 0.01, geom["R_in"] + 0.01
        ring = subtract(polygon(ro * np.cos(th), ro * np.sin(th)), polygon(ri * np.cos(th), ri * np.sin(th)))
    else:
        alpha = math.pi / geom["N_slot"]
        off = math.radians(rotate_deg)
        ts = np.linspace(off, off + n * 2 * alpha, max(30, mround(math.degrees(n * 2 * alpha) * 3)))
        ring = polygon(np.concatenate([geom["R_in"] * np.cos(ts), geom["R_out"] * np.cos(ts[::-1])]),
                       np.concatenate([geom["R_in"] * np.sin(ts), geom["R_out"] * np.sin(ts[::-1])]))
    cut_i, cut_o = para_i["cutouts"], para_o["cutouts"]
    polys = {k: union(pi[k], po[k]) for k in ("slot_air", "wedge", "coil_left", "coil_right")}
    polys["iron"] = subtract(subtract(ring, cut_i), cut_o)
    for cs in para_i["coil_sides"]:
        cs["stator_side"] = "inner"
    for cs in para_o["coil_sides"]:
        cs["stator_side"] = "outer"
    para = dict(para_i)
    para.update({"side": "double", "slot_params_outer": para_o["slot_params"], "slot_depth_outer": para_o["slot_depth"],
                 "coil_sides": para_i["coil_sides"] + para_o["coil_sides"],
                 "region_points": {**para_i["region_points"],
                                   **{f"{k}_outer": v for k, v in para_o["region_points"].items()}}})
    para["region_points"]["iron"] = interior_point(polys["iron"])
    return polys, para, bool(vi and vo)


# ---------------------------------------------------------------------- yokeless, segmented stator
def is_yokeless(geom: dict) -> bool:
    """Double-rotor stator without yoke: separate tooth segments (``stator_type == "yokeless"``)."""
    return geom.get("stator_type") == "yokeless"


def yokeless_slot_parameters(geom: dict) -> dict:
    """Yokeless, segmented stator of a double-rotor machine: separate parallel-sided teeth reach from the inner
    to the outer air gap, with tooth tips on both sides (inner: ``B_s0``, ``H_s0``, ``H_s1``; outer: ``so_B_s0``,
    ``so_H_s0``, ``so_H_s1``). The slots between the teeth run through from gap to gap and hold one winding;
    the flux passes radially from rotor to rotor through the teeth (no yoke to return it).

    Tooth width b_t from ``tooth_width`` (without one: half the slot pitch angle at the bore). The half slot width at
    the distance y from the centre along the slot axis is w(y) = y·tan α − b_t/(2·cos α)."""
    R_out, R_in, N_slot = geom["R_out"], geom["R_in"], geom["N_slot"]
    Zp = geom.get("Zp", geom.get("z_p", 1))
    alpha = math.pi / N_slot
    if _given(geom, "tooth_width"):
        tooth_width = geom["tooth_width"]
    else:
        tooth_width = R_in * math.sin(0.5 * alpha) * 2
    half_width = lambda y: y * math.tan(alpha) - tooth_width / (2 * math.cos(alpha))
    B_s0, H_s0, H_s1 = geom["B_s0"], geom["H_s0"], geom["H_s1"]
    pre = OUTER_SLOT_PREFIX
    B_o, H_o0, H_o1 = (geom.get(pre + "B_s0", B_s0), geom.get(pre + "H_s0", H_s0), geom.get(pre + "H_s1", H_s1))
    if B_s0 >= 2 * R_in * math.sin(alpha) or B_o >= 2 * R_out * math.sin(alpha):
        raise ValueError("Slot opening wider than the slot pitch.")
    ya1 = math.sqrt(R_in**2 - (B_s0 / 2) ** 2)
    yw = ya1 + H_s0 + H_s1  # end of the inner tooth tips: the coil starts here
    yo_a1 = math.sqrt(R_out**2 - (B_o / 2) ** 2)
    yo_w = yo_a1 - H_o0 - H_o1  # start of the outer tooth tips
    if half_width(yw) <= 0:
        raise ValueError("Teeth too wide: no room for the coils behind the inner tooth tips.")
    if yo_w - yw < 1.0:
        raise ValueError("Inner and outer tooth tips overlap: the stator ring is too thin.")
    B_s1, B_s2, H_s2 = 2 * half_width(yw), 2 * half_width(yo_w), yo_w - yw
    return {"slot_type": "parallel_tooth", "R_out": R_out, "R_in": R_in, "N_slot": N_slot, "Zp": Zp,
            "alpha_STA": alpha, "tau_u": 2 * math.pi * R_in / N_slot, "tooth_width": tooth_width,
            "B_s0": B_s0, "H_s0": H_s0, "H_s1": H_s1, "B_s0_o": B_o, "H_s0_o": H_o0, "H_s1_o": H_o1,
            "B_s1": B_s1, "H_s2": H_s2, "B_s2": B_s2, "R": 0.0, "slot_depth": R_out - R_in, "yoke_width": 0.0,
            "A_cal": (B_s1 + B_s2) / 2 * H_s2, "side": "yokeless", "R_gap": R_in}


def yokeless_profile(sp: dict) -> dict:
    """Left half of a through-slot of the yokeless stator (slot centred on the +y axis): inner opening
    ``a1`` (bore) – ``a2``, inner tip taper ``a2`` – ``w2``, coil ``w2`` – ``ow2`` along the tooth flank,
    outer tip taper ``ow2`` – ``oa2``, outer opening ``oa2`` – ``oa1`` (on R_out)."""
    alpha, bt = sp["alpha_STA"], sp["tooth_width"]
    half_width = lambda y: y * math.tan(alpha) - bt / (2 * math.cos(alpha))
    xa, xo = -sp["B_s0"] / 2, -sp["B_s0_o"] / 2
    ya1 = math.sqrt(sp["R_in"] ** 2 - xa**2)
    ya2 = ya1 + sp["H_s0"]
    yw = ya2 + sp["H_s1"]
    yo_a1 = math.sqrt(sp["R_out"] ** 2 - xo**2)
    yo_a2 = yo_a1 - sp["H_s0_o"]
    yo_w = yo_a2 - sp["H_s1_o"]
    return {"a1": (xa, ya1), "a2": (xa, ya2), "w2": (-half_width(yw), yw), "ow2": (-half_width(yo_w), yo_w),
            "oa2": (xo, yo_a2), "oa1": (xo, yo_a1)}


def generate_yokeless_stator(geom: dict, num_slots: int = 1, rotate_deg: float = 0.0):
    """Yokeless, segmented stator (see :func:`yokeless_slot_parameters`). Slot 1 spans [0, 2·alpha_STA];
    ``iron`` holds the separate tooth segments. One winding: every coil side fills one half of a slot from
    the inner to the outer tooth tips (``stator_side`` "inner" – the only winding)."""
    sp = yokeless_slot_parameters(geom)
    prof = yokeless_profile(sp)
    R_in, R_out, N_slot, alpha = sp["R_in"], sp["R_out"], sp["N_slot"], sp["alpha_STA"]
    (xa1, ya1), a2, w2, ow2, oa2, (xo1, yo1) = (prof[k] for k in ("a1", "a2", "w2", "ow2", "oa2", "oa1"))

    def opening(x1, y_gap, y_tip, ext):  # opening with the gap side extended beyond the gap circle
        return polygon([x1, x1, -x1, -x1], [y_gap + ext, y_tip, y_tip, y_gap + ext])

    open_in = opening(xa1, ya1, a2[1], -2.0)
    open_out = opening(xo1, yo1, oa2[1], 2.0)
    wedge_in = polygon([a2[0], w2[0], -w2[0], -a2[0]], [a2[1], w2[1], w2[1], a2[1]])
    wedge_out = polygon([ow2[0], oa2[0], -oa2[0], -ow2[0]], [ow2[1], oa2[1], oa2[1], ow2[1]])
    coil_left = polygon([w2[0], ow2[0], 0.0, 0.0], [w2[1], ow2[1], ow2[1], w2[1]])
    coil_right = polygon([-w2[0], 0.0, 0.0, -ow2[0]], [w2[1], w2[1], ow2[1], ow2[1]])
    cutout = union(open_in, open_out, wedge_in, wedge_out, coil_left, coil_right)
    ring_in = lambda r: polygon(r * np.cos(np.linspace(0, 2 * np.pi, 721)[:-1]),
                                r * np.sin(np.linspace(0, 2 * np.pi, 721)[:-1]))
    band = subtract(ring_in(R_out), ring_in(R_in))
    slot_air = intersect(union(open_in, open_out), band)  # openings up to the gap circles

    rot_deg = -math.degrees(math.pi / 2 - alpha) + rotate_deg
    pieces = {"slot_air": slot_air, "wedge": union(wedge_in, wedge_out), "coil_left": coil_left,
              "coil_right": coil_right}
    pieces = {k: rotate(g, rot_deg) for k, g in pieces.items()}
    cutout = rotate(cutout, rot_deg)

    n_slots = min(N_slot, num_slots)
    pitch_deg = 360.0 / N_slot
    shifts = [k * pitch_deg for k in range(n_slots)]
    replicate = lambda g: union(*(rotate(g, s) for s in shifts))
    if n_slots == N_slot:
        core = band
    else:
        total = n_slots * 2 * alpha
        off = math.radians(rotate_deg)
        ts = np.linspace(off, off + total, max(30, mround(math.degrees(total) * 3)))
        core = polygon(np.concatenate([R_in * np.cos(ts), R_out * np.cos(ts[::-1])]),
                       np.concatenate([R_in * np.sin(ts), R_out * np.sin(ts[::-1])]))
    cutouts = replicate(cutout)
    polys = {k: replicate(g) for k, g in pieces.items()}
    polys["iron"] = subtract(core, cutouts)  # the separate tooth segments
    valid = not has_overlap([pieces["slot_air"], pieces["wedge"], pieces["coil_left"], pieces["coil_right"],
                             subtract(core, cutouts)])
    rp = {k: interior_point(g) for k, g in pieces.items()}
    para = {
        "side": "yokeless",
        "slot_params": sp,
        "slot_depth": sp["slot_depth"],
        "region_points": {**rp, "iron": interior_point(polys["iron"])},
        "coil_sides": [{"slot": k, "side": side, "geometry": rotate(pieces[f"coil_{side}"], k * pitch_deg),
                        "point": _rotate_point(rp[f"coil_{side}"], k * pitch_deg), "stator_side": "inner"}
                       for k in range(n_slots) for side in ("left", "right")],
        "cutouts": cutouts,
    }
    return polys, para, valid


# ---------------------------------------------------------------------- couplings of the stator inputs (GUI and API)
def teeth_for_slot_count(stator: dict, old_n: int, new_n: int) -> dict:
    """Another slot count: the tooth widths scale with the slot pitch (the teeth keep their share of it)."""
    if not old_n or not new_n or old_n == new_n:
        return {}
    k = old_n / new_n
    return {key: round(stator[key] * k, 3) for key in ("tooth_width", OUTER_SLOT_PREFIX + "tooth_width")
            if stator.get(key)}


def shape_switch(params: dict, key: str, arrangement: str) -> dict:
    """``slot_type`` (or ``so_slot_type``) switched: the input of the new shape from the slot drawn so far, so that
    both slots have the same width at half their depth (the same area): the parallel slot gets the mean width of
    the tapered slot, the parallel tooth the width that tapers around the parallel slot's width – switching back
    and forth returns to the start. Empty if the old slot cannot be built."""
    second = key == OUTER_SLOT_PREFIX + "slot_type"  # outer slots of a double-rotor stator
    pre = OUTER_SLOT_PREFIX if second else ""
    geom = dict(outer_side_geom(params) if second else params)
    to_slot = geom["slot_type"] == "parallel_slot"
    geom["slot_type"] = "parallel_tooth" if to_slot else "parallel_slot"  # the shape it was
    outer = second or arrangement == "outer"
    try:
        sp = calculate_stator_slot_parameters(geom, side="outer" if outer else "inner")
    except ValueError:
        return {}
    if to_slot:
        return {pre + "B_s2": round((sp["B_s1"] + sp["B_s2"]) / 2, 3)}
    # parallel slot of width B: the parallel tooth whose slot is B wide at half depth. The slot widens by
    # 2·tan α per mm of depth into an inner stator (narrows for outer slots); b_t = cos α·(2·y·tan α − B_s1)
    a = sp["alpha_STA"]
    tw = sp["tooth_width"] + (-1.0 if outer else 1.0) * sp["H_s2"] * math.sin(a)
    return {pre + "tooth_width": round(tw, 3)}
