"""Electrically excited rotors: salient pole (field coil around the pole body) and non-salient
(cylindrical rotor with distributed field winding slots)."""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import Point

from ..shapes import (
    GRID,
    annular_sector,
    has_overlap,
    interior_point,
    intersect,
    polygon,
    reflect_about_line,
    regions,
    rotate,
    subtract,
    union,
)
from .common import rotor_core, shaft_shape
from .fillets import flank_fillet, line_fillet, radius_dims


def eesm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Salient-pole rotor. Pole shoe: ``curved`` (eccentric arc), ``sinusoidal`` (g0/cos(p*th) air
    gap) or ``concentric``. Coil clipping at the pole pitch: ``trapezoid`` or sector ``polygon``."""
    z_p = geom.get("z_p", geom.get("Zp"))
    if z_p is None:
        raise ValueError("Pole pairs (Zp) must be specified.")
    r_in, r_out = geom["r_in"], geom["r_out"]
    pole_width, pole_depth = geom["pole_width"], geom["pole_depth"]
    pole_tip_width, pole_tip_depth = geom["pole_tip_width"], geom["pole_tip_depth"]
    pole_angle = geom.get("pole_angle", 0.0)
    liner_side = geom.get("Liner_Pole_Side", 0.0)  # no liners by default
    liner_tip = geom.get("Liner_Pole_Tip", 0.0)
    coil_width = geom.get("coil_width", 8.0)
    coil_depth = geom.get("coil_depth", 28.0)
    sep_low = geom.get("seperator_low", 0.1)
    sep_up = geom.get("seperator_up", 0.9)
    clip_mode = str(geom.get("coil_clipping_mode") or "trapezoid").lower()
    shoe = str(geom.get("pole_shoe_type") or "concentric").lower()

    pitch = math.pi / z_p
    half = pitch / 2

    # Pole arc coverage
    if geom.get("alpha_pu") is not None:
        alpha_pu = geom["alpha_pu"]
        th_half = alpha_pu * half
        x_tip_nom = r_out * math.sin(th_half)
        if geom.get("pole_tip_width") is None:
            pole_tip_width = max(0.5, x_tip_nom - 0.5 * pole_width)
    else:
        x_tip_nom = 0.5 * pole_width + pole_tip_width
        th_half = math.asin(min(0.999, x_tip_nom / r_out))
        alpha_pu = th_half / half

    # eccentric shoe: drop of the tips inside the rotor circle r_out (0: the arc is the rotor circle itself)
    hps_c = geom["hps_c"] if geom.get("hps_c") is not None else 0.0
    if hps_c < 0:
        raise ValueError(f"Shoe tip drop h_ps,c = {hps_c:g} mm must not be negative (the tips would reach beyond the "
                         f"rotor radius r_out).")
    if geom.get("hps_s") is not None:
        hps_s = geom["hps_s"]
    elif geom.get("kps") is not None:
        hps_s = geom["kps"] * (2.0 * r_out / (2.0 * z_p))
    else:
        hps_s = max(0.5, pole_tip_depth - hps_c)

    # Geometry is built with the pole centred on the +y axis, rotated into place later.
    pa = math.radians(pole_angle)
    is_curved = any(k in shoe for k in ("curv", "ecc", "sin", "cos", "inv"))
    if is_curved:
        if any(k in shoe for k in ("sin", "cos", "inv")) and geom.get("air_gap", 0) > 0:
            # Sinusoidal air gap: g(th) = g0 / cos(p * th)
            g0 = geom["air_gap"]
            th_grid = np.linspace(-th_half, th_half, 60)
            g_th = g0 / np.maximum(0.01, np.cos(z_p * th_grid))
            r_th = np.maximum(r_in + 1.0, r_out + g0 - g_th)
            x67, y67 = r_th * np.sin(th_grid), r_th * np.cos(th_grid)
        else:
            # Eccentric circular arc through the pole apex and both tips. The tips lie h_ps,c inside the rotor
            # circle (measured parallel to the pole axis at x = r_out·sin θ_half): the arc stays inside r_out for
            # every h_ps,c >= 0 and the air gap widens from δ at the apex to about δ + h_ps,c at the tips.
            drop = r_out * (1.0 - math.cos(th_half)) + hps_c  # tip below the apex
            R_shoe = (x_tip_nom**2 + drop**2) / (2.0 * max(1e-9, drop))
            d_ecc = R_shoe - r_out
            beta_max = math.atan2(x_tip_nom, R_shoe - drop)  # the tip seen from the arc centre
            beta = np.linspace(-beta_max, beta_max, 60)
            x67, y67 = R_shoe * np.sin(beta), -d_ecc + R_shoe * np.cos(beta)
        x6, y6, x7, y7 = x67[0], y67[0], x67[-1], y67[-1]
        x5, y5 = x6, y6 - hps_s
        x8, y8 = x7, y7 - hps_s
        x4 = -0.5 * pole_width
        y4 = y5 - pole_tip_width * math.sin(pa)
        x9, y9 = -x4, y4
    else:
        x4 = -0.5 * pole_width
        y4 = r_out - pole_tip_depth - pole_tip_width * math.sin(pa)
        x5 = -0.5 * pole_width - pole_tip_width * math.cos(pa)
        y5 = r_out - pole_tip_depth
        x6 = x5
        if abs(x6) >= r_out:
            raise ValueError(f"The pole shoe (w_p/2 + w_pt = {abs(x6):.2f} mm) is wider than the rotor radius "
                             f"r_out = {r_out:.2f} mm.")
        y6 = math.sqrt(r_out**2 - x6**2)
        if y6 - y5 <= 0.05:
            raise ValueError(f"Pole tip depth h_pt = {pole_tip_depth:g} mm leaves no shoe at the tips: the rotor "
                             f"surface drops {r_out - y6:.2f} mm from the apex to the shoe tips – h_pt must be larger "
                             f"(or the shoe narrower).")
        a2 = math.atan2(-x6, y6)
        t_tip = np.linspace(math.pi / 2 + a2, math.pi / 2 - a2, 50)
        x67, y67 = r_out * np.cos(t_tip), r_out * np.sin(t_tip)
        x8, y8 = -x5, y5
        x9, y9 = -x4, y4

    # Pole root on the rotor yoke
    x3 = -pole_depth * math.sin(pa) - 0.5 * pole_width
    y3 = y4 - pole_depth * math.cos(pa)
    r_yoke = math.hypot(x3, y3)
    a1 = math.atan2(-x3, y3)

    # Corner radii of the left flank: under the pole shoe (p4) and on the yoke (p3); the right flank is its mirror
    r_tip, r_root = float(geom.get("r_pole_tip") or 0.0), float(geom.get("r_pole_root") or 0.0)
    tip_arc, tip_c, t_tip = line_fillet((x4, y4), (x3, y3), (x5, y5), r_tip)
    root_arc, root_c, t_root = flank_fillet((x3, y3), (math.sin(pa), math.cos(pa)), (-math.cos(pa), math.sin(pa)),
                                            r_yoke, r_root, air_outside=True)
    if t_tip + t_root > pole_depth:
        raise ValueError(f"The pole corner radii r_pt = {r_tip:g} mm and r_pr = {r_root:g} mm do not fit on the pole "
                         f"flank ({pole_depth:g} mm).")
    if t_tip > math.hypot(x5 - x4, y5 - y4):
        raise ValueError(f"Pole tip radius r_pt = {r_tip:g} mm does not fit under the pole shoe.")
    t_root_end = math.atan2(root_arc[0][1], root_arc[0][0]) if r_root > 0 else a1 + math.pi / 2
    if t_root_end >= math.pi / 2 + half:
        raise ValueError(f"Pole root radius r_pr = {r_root:g} mm reaches beyond the pole pitch.")
    flank = np.array([*root_arc[1:], *tip_arc])  # from the yoke to the shoe

    t_back = np.linspace(math.pi / 2 + half, t_root_end, 25)
    x23, y23 = r_yoke * np.cos(t_back), r_yoke * np.sin(t_back)
    x1011, y1011 = -x23[::-1], y23[::-1]
    t_sh = np.linspace(math.pi / 2 - half, math.pi / 2 + half, 50)
    x121, y121 = r_in * np.cos(t_sh), r_in * np.sin(t_sh)

    iron = polygon(
        np.concatenate([x23, flank[:, 0], [x5], x67, [x8], -flank[::-1, 0], x1011, x121]),
        np.concatenate([y23, flank[:, 1], [y5], y67, [y8], flank[::-1, 1], y1011, y121]),
    )

    # Field coil
    xc1, yc1 = x4, y4
    xc2 = x4 - (coil_depth + liner_tip) * math.sin(pa)
    yc2 = y4 - (coil_depth + liner_tip) * math.cos(pa)
    xc3 = xc2 - (coil_width + liner_side) * math.cos(pa)
    yc3 = yc2 + (coil_width + liner_side) * math.sin(pa)
    xc4 = xc3 + (coil_depth + liner_tip) * math.sin(pa)
    yc4 = yc3 + (coil_depth + liner_tip) * math.cos(pa)

    if any(k in clip_mode for k in ("4", "trap", "quad", "lin")):
        # Trapezoid: outer corners pulled onto the pole-pitch line along the coil edges
        P1, P2 = np.array([-xc1, yc1]), np.array([-xc2, yc2])
        P3, P4 = np.array([-xc3, yc3]), np.array([-xc4, yc4])
        ca, sa = math.cos(half), math.sin(half)
        dist = lambda P: P[0] * ca - P[1] * sa

        def clip(Pa, Pb):
            da, db = dist(Pa), dist(Pb)
            if db > 1e-6 and (db - da) > 1e-12:
                return Pa + min(1.0, max(0.0, -da / (db - da))) * (Pb - Pa)
            return Pb

        P3c, P4c = clip(P2, P3), clip(P1, P4)
        xs = [P1[0], P2[0], P3c[0], P4c[0]]
        ys = [P1[1], P2[1], P3c[1], P4c[1]]
        coil_right = polygon(xs, ys)
        coil_left = polygon([-x for x in xs], ys)
    else:
        # Exact clipping with the pole-pitch sector ("none" falls back to this)
        coil_left = polygon([xc1, xc2, xc3, xc4], [yc1, yc2, yc3, yc4])
        coil_right = polygon([-xc1, -xc2, -xc3, -xc4], [yc1, yc2, yc3, yc4])
        t_w = np.linspace(math.pi / 2 - half, math.pi / 2 + half, 100)
        R_clip = max(r_out * 3, 2000)
        wedge = polygon(np.concatenate([[0.0], R_clip * np.cos(t_w)]), np.concatenate([[0.0], R_clip * np.sin(t_w)]))
        coil_left, coil_right = intersect(coil_left, wedge), intersect(coil_right, wedge)

    shaft_1 = polygon(np.concatenate([[0.0], x121]), np.concatenate([[0.0], y121]))
    pole_sector = annular_sector(r_in, r_out, math.pi / 2 - half, math.pi / 2 + half, 100)

    # Rotate from the +y axis to the polar range [0, pitch]
    rot_deg = math.degrees(half - math.pi / 2) + rotate_deg
    # Construction points of the first pole in the +y frame (for dimensioning in the GUI)
    frame = {
        "rot_deg": rot_deg, "th_half": th_half,
        "points": {k: (float(x), float(y)) for k, (x, y) in {
            "p3": (x3, y3), "p4": (x4, y4), "p5": (x5, y5), "p6": (x6, y6), "p9": (x9, y9),
            "apex": (0.0, r_out), "c1": (xc1, yc1), "c2": (xc2, yc2), "c3": (xc3, yc3), "c4": (xc4, yc4)}.items()},
        "shoe": [(float(x), float(y)) for x, y in zip(x67, y67, strict=True)],
    }
    iron, shaft_1 = rotate(iron, rot_deg), rotate(shaft_1, rot_deg)
    coil_left, coil_right = rotate(coil_left, rot_deg), rotate(coil_right, rot_deg)
    pole_sector = rotate(pole_sector, rot_deg)

    # Separators between the coils of neighbouring poles. After rotation the right inter-pole
    # boundary is the x-axis (rotate_deg = 0).
    sep_right = sep_left = polygon([], [])
    pts = np.asarray(coil_right.exterior.coords)[:-1] if coil_right.geom_type == "Polygon" else np.empty((0, 2))
    if len(pts) >= 3:
        order = np.argsort(np.hypot(pts[:, 0], pts[:, 1]))
        p_bot, p_top = pts[order[0]], pts[order[-1]]
        dx, dy = p_top - p_bot

        def flank_y(x, ratio):
            if abs(dx) > 1e-12:
                k = dy / dx
                return k * x + (p_top[1] - k * p_top[0])
            return dy * ratio + p_bot[1]

        xs1 = dx * sep_low + p_bot[0]
        xs3 = dx * sep_up + p_bot[0]
        sep_right = polygon([xs1, xs1, xs3, xs3], [flank_y(xs1, sep_low), 0.0, 0.0, flank_y(xs3, sep_up)])
        sep_right = subtract(subtract(sep_right, coil_right), iron)
        sep_left = reflect_about_line(sep_right, half + math.radians(rotate_deg))
        sep_left = subtract(subtract(sep_left, coil_left), iron)

    if r_tip > 0 or r_root > 0:  # the iron gains the corners, the coil gives them up (separators: as drawn without)
        coil_left, coil_right = subtract(coil_left, iron), subtract(coil_right, iron)

    rotor_air = pole_sector
    for g in (iron, coil_left, coil_right, sep_left, sep_right):
        rotor_air = subtract(rotor_air, g)
    # Drop zero-area slivers left where arcs of different resolution meet (they break the union below)
    rotor_air = shapely.set_precision(union(*(r for r in regions(rotor_air) if r.area > 1e-4)), GRID)

    region_points = {
        "shaft": interior_point(shaft_1),
        "iron": interior_point(iron),
        "coil_left": interior_point(coil_left),
        "coil_right": interior_point(coil_right),
        "separator_left": interior_point(sep_left) if sep_left.area > 1e-4 else (math.nan, math.nan),
        "separator_right": interior_point(sep_right) if sep_right.area > 1e-4 else (math.nan, math.nan),
        # Skip slivers where arcs of different resolution meet – they are not real air pockets
        "air": [interior_point(r) for r in regions(rotor_air) if r.area > 0.01],
    }

    # Replicate poles
    n_poles = min(2 * z_p, num_poles)
    is_full = n_poles == 2 * z_p
    shifts = [k * 360.0 / (2 * z_p) for k in range(n_poles)]
    # Neighbouring poles share edges: snap so they merge without seams
    replicate = lambda g: union(*(rotate(g, s) for s in shifts), grid_size=GRID)
    shaft = shaft_shape(r_in, n_poles, pitch, math.radians(rotate_deg), is_full)
    polys = {
        "shaft": shaft,
        # The shaft arc is drawn finer than the iron's inner arc: cut it out so the two do not overlap
        "iron": subtract(replicate(iron), shaft),
        "coil_left": replicate(coil_left),
        "coil_right": replicate(coil_right),
        "separator_left": replicate(sep_left),
        "separator_right": replicate(sep_right),
    }
    # Air: what the drawn poles leave of their sectors – cut out of all poles at once, so a pocket on a pole boundary
    # is one region (copies of one pole's pocket halves can miss each other by rounding and stay two)
    air = subtract(replicate(pole_sector), union(polys["iron"], *(polys[k] for k in (
        "coil_left", "coil_right", "separator_left", "separator_right"))))
    polys["air"] = shapely.set_precision(union(*(r for r in regions(air) if r.area > 1e-4)), GRID)

    # Valid if no two solid parts share more than 0.05 mm^2 (single pole)
    valid = not has_overlap([shaft_1, iron, coil_left, coil_right, sep_left, sep_right], tol=0.05)
    to_machine = lambda q: rotate(Point(q), rot_deg).coords[0]
    para = {
        "parameters": {**geom, "z_p": z_p, "pole_pitch_rad": pitch, "alpha_pu": alpha_pu,
                       "hps_s": hps_s, "hps_c": hps_c, "pole_shoe_type": shoe,
                       "coil_clipping_mode": clip_mode},
        "region_points": region_points,
        "frame": frame,
        "dims": {"r_pole_tip": radius_dims("r_pt", r_tip, tip_c, (x4, y4), to_machine),
                 "r_pole_root": radius_dims("r_pr", r_root, root_c, (x3, y3), to_machine)},
    }
    return polys, para, valid


MIN_ROTOR_TOOTH = 0.1  # [mm] narrowest iron between two rotor slots (FEMM merges thinner pieces with the slots)


def check_rotor_teeth(slot_cut, step: float, n_slots_pole: int, B_r0: float, B_r2: float, head: float) -> None:
    """Field-winding slots of a non-salient rotor: neighbouring slots (``step`` [rad] apart; across the pole head and
    the pole boundary they are further apart) need a rotor tooth between them – else ValueError naming the inputs."""
    tooth = slot_cut.distance(rotate(slot_cut, math.degrees(step)))
    if tooth < MIN_ROTOR_TOOTH:
        raise ValueError(
            f"The rotor slots overlap: {n_slots_pole} slots per pole of width B_r2 = {B_r2:g} mm (opening B_r0 = "
            f"{B_r0:g} mm) on a slot pitch of {math.degrees(step):.2f}° leave no rotor tooth. Use fewer or narrower "
            f"slots, a smaller pole head α_ph ({math.degrees(head):.1f}°) or fewer pole pairs.")


HEAD_SHARE = (0.10, 0.70)  # pole head arc of a non-salient rotor: share of the pole pitch (room for the slots)


def pole_head_arc(alpha_deg: float, pitch: float) -> float:
    """Pole head arc [rad] of a non-salient field-wound rotor from its input α_ph [° mech]; ValueError naming the
    range if it lies outside 10–70 % of the pole pitch ``pitch`` [rad] (the slots need room on both sides)."""
    lo, hi = (math.degrees(f * pitch) for f in HEAD_SHARE)
    if not lo - 1e-3 <= alpha_deg <= hi + 1e-3:  # (1e-3°: the pole-pair scaling rounds to 3 decimals)
        raise ValueError(f"Pole head arc α_ph = {alpha_deg:g}° lies outside {100 * HEAD_SHARE[0]:.0f}–"
                         f"{100 * HEAD_SHARE[1]:.0f} % of the pole pitch ({math.degrees(pitch):.2f}°): use "
                         f"{lo:.2f}…{hi:.2f}°.")
    return math.radians(alpha_deg)


def slots_per_pole(n) -> int:
    """Rotor slots per pole of a non-salient field-wound rotor: an even number ≥ 2 (half of them on each side of
    the pole head), else ValueError."""
    if n != int(n) or int(n) < 2 or int(n) % 2:
        raise ValueError(f"Rotor slots per pole N_r = {n:g}: use an even number (≥ 2), the slots lie in equal numbers "
                         "on both sides of the pole head.")
    return int(n)


def eesm_non_salient_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """Cylindrical rotor with ``N_r_slots_per_pole`` (even) field-winding slots beside an unslotted pole
    head of ``alpha_pole_head`` [° mech], 10–70 % of the pole pitch."""
    Zp = geom.get("Zp", geom.get("z_p", 4))
    r_in, r_out = geom["r_in"], geom["r_out"]
    n_slots_pole = slots_per_pole(geom.get("N_r_slots_per_pole", 6))
    n_side = n_slots_pole // 2
    raw_head = geom.get("alpha_pole_head", 16.0)
    B_r0, H_r0 = geom.get("B_r0", 2.5), geom.get("H_r0", 1.2)
    H_r1, H_r2, B_r2 = geom.get("H_r1", 1.8), geom.get("H_r2", 20.0), geom.get("B_r2", 6.5)
    liner = geom.get("liner_thickness", 0.0)  # no liner by default

    pitch = math.pi / Zp
    n_poles = min(2 * Zp, num_poles)
    rot = math.radians(rotate_deg)
    is_full = n_poles == 2 * Zp

    head = pole_head_arc(raw_head, pitch)

    shaft = shaft_shape(r_in, n_poles, pitch, rot, is_full)
    core = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)

    # Unit slot along +x, opening at r_out
    x0 = r_out + 0.5  # cut cleanly through the outer diameter
    x1 = r_out - H_r0
    x2 = r_out - H_r0 - H_r1
    if x2 <= r_in + 3.0:
        raise ValueError(f"The rotor slot opening and tooth tips (H_r0 + H_r1 = {H_r0 + H_r1:g} mm) reach the shaft "
                         f"region: at most {r_out - r_in - 3.0:.2f} mm (3 mm of iron above the shaft r_in).")
    x3 = max(r_in + 3.0, r_out - H_r0 - H_r1 - H_r2)  # H_r2 ends 3 mm above the shaft (dimension overlay: built)
    y0 = y1 = B_r0 / 2
    y2 = y3 = B_r2 / 2
    slot_air = polygon([x0, x1, x1, x0], [-y0, -y1, y1, y0])
    slot_wedge = polygon([x1, x2, x2, x1], [-y1, -y2, y2, y1])
    yc, xc_top, xc_bot = max(0.5, y2 - liner), x2 - liner, x3 + liner
    if xc_top > xc_bot:
        slot_coil = polygon([xc_top, xc_bot, xc_bot, xc_top], [-yc, -yc, yc, yc])
    else:
        slot_coil = polygon([x2, x3, x3, x2], [-y2, -y3, y3, y2])
    slot_cut = polygon([x0, x1, x2, x3, x3, x2, x1, x0], [-y0, -y1, -y2, -y3, y3, y2, y1, y0])

    step = (pitch - head) / 2 / n_side
    check_rotor_teeth(slot_cut, step, n_slots_pole, B_r0, B_r2, head)
    angles = []
    for p in range(1, n_poles + 1):
        th_c = (p - 0.5) * pitch + rot
        for s in range(1, n_side + 1):
            angles.append(th_c + head / 2 + (s - 0.5) * step)
        for s in range(1, n_side + 1):
            angles.append(th_c - head / 2 - (s - 0.5) * step)
    place = lambda g: union(*(rotate(g, math.degrees(a)) for a in angles))

    polys = {
        "shaft": shaft,
        "coil": place(slot_coil),
        "wedge": place(slot_wedge),
        "air": place(slot_air),
    }
    polys["iron"] = subtract(core, place(slot_cut))
    valid = not polys["iron"].is_empty
    para = {
        "parameters": {**geom, "Zp": Zp, "N_r_slots_per_pole": n_slots_pole, "slot_depth": H_r0 + H_r1 + H_r2},
        "region_points": {k: interior_point(polys[k]) for k in ("shaft", "iron", "coil")},
        # first pole: slot angles (slot frame: slot along +x) and the pole head, for dimensioning
        "frame": {"slot_angles": [float(a) for a in angles[:n_slots_pole]], "pole_center": pitch / 2 + rot,
                  "head": head, "x": [x0, x1, x2, x3], "y": [y0, y1, y2, y3],
                  "coil": [xc_top, xc_bot, yc]},
    }
    return polys, para, valid
