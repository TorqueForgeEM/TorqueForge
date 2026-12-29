"""Axial section of the thermal model's frame (Geometry › Thermal): stack, rotor, winding with its end windings,
housing (with the water-jacket channels), end caps with their rings, bearings and the stepped shaft – with the
dimensions of the Thermal tab drawn on it. The drawing follows :func:`.builder.frame_dims`, the dimensions of the
network and of the 3D view.

z is horizontal (DE left, NDE right), r vertical; the section is drawn on both sides of the axis (a full
longitudinal section), the dimensions on the upper half and as diameters across the axis."""

from __future__ import annotations

import matplotlib
from matplotlib.patches import Circle, Patch, Rectangle

from .builder import SIDES, frame_dims

HOUSING_COLOR = "#8F9AA6"  # (as the 3D view)
CAP_COLOR = "#A4AEB9"
BEARING_COLOR = "#737B85"
BALL_COLOR = "#D3D8DE"
COOLANT_COLOR = "#2F8FDC"
HIGHLIGHT = "#DC2626"

# the parameter keys a dimension belongs to (hover / edit of that field highlights it)
DIM_KEYS = ("stack_length", "th_h_thick", "th_h_overhang", "th_endcap", "th_ec_rings", "th_b_d_de", "th_b_od_de",
            "th_b_w_de", "th_b_d_nde", "th_b_od_nde", "th_b_w_nde", "th_ew_overhang")


def _bearing_keys(side: str, cool: dict, what: str) -> set[str]:
    """Keys whose field sets this bearing dimension: the NDE bearing follows the DE fields while it is "like DE"."""
    keys = {f"th_b_{what}_{side.lower()}"}
    if bool(cool.get("th_b_same", True)):
        keys |= {f"th_b_{what}_de", f"th_b_{what}_nde"}
    return keys


def plot_frame_section(ax, ts, colors: dict | None = None, highlight: str = "") -> list[str]:
    """Draw the axial section of ``ts`` (a :class:`.setup.ThermalSetup`) into ``ax`` (cleared first). ``highlight``:
    the key of the hovered / edited field – its dimension is drawn emphasised. Returns the notes of
    :func:`.builder.frame_dims` (bearing inputs that had to be limited)."""
    from ..plotting import DEFAULT_COLORS

    c = {**DEFAULT_COLORS, **(colors or {})}
    ax.clear()
    fd = frame_dims(ts)
    mm = 1e3
    L = ts.L * mm
    half = L / 2
    l_oh, t_ec = fd["l_oh"] * mm, fd["t_ec"] * mm
    ri, ro = fd["r_hous_in"] * mm, fd["r_hous_out"] * mm
    rs, rb = fd["r_shaft"] * mm, fd["r_bore"] * mm
    r_sb, r_bore = ts.r_stator_back * mm, ts.r_bore * mm
    r_rg, r_rb = ts.r_rotor_gap * mm, ts.r_rotor_back * mm
    r_max = max(ro, r_sb, r_rg, r_rb)
    ink = matplotlib.rcParams["text.color"]
    edge = {"edgecolor": ink, "linewidth": 0.6}
    z_cap0, z_cap1 = half + l_oh, half + l_oh + t_ec
    legend: dict[str, Patch] = {}

    def rect(z0, z1, r0, r1, face, label=None, z=1, **kw):
        """A part of revolution: drawn above and (mirrored) below the axis."""
        for sgn in (1, -1):
            lo, hi = sorted((sgn * r0, sgn * r1))
            ax.add_patch(Rectangle((min(z0, z1), lo), abs(z1 - z0), hi - lo, facecolor=face, zorder=z,
                                   **({**edge, **kw})))
        if label and label not in legend:
            legend[label] = Patch(facecolor=face, edgecolor=ink, linewidth=0.6, label=label)

    # active part: stator lamination, rotor, the winding band and its end windings
    rect(-half, half, r_bore, r_sb, c["statorIron"], "Stator lamination")
    rect(-half, half, r_rg, r_rb, c["rotorIron"], "Rotor")
    r_sm, h_s = ts.r_slot_mid * mm, ts.slot_depth * mm
    ew = ts.ew_overhang * mm
    rect(-half - ew, half + ew, r_sm - h_s / 2, r_sm + h_s / 2, c["statorCoil"], "Winding", z=2)
    # housing (an outer rotor: the stationary hub inside the stator)
    rect(-z_cap0, z_cap0, ri, ro, HOUSING_COLOR, "Hub" if ts.outer_rotor else "Housing")
    cool = ts.cool
    if bool(cool.get("th_jacket")):
        w, h = float(cool["th_j_width"]), float(cool["th_j_height"])
        r_c = r_sb + (float(cool["th_j_wall"]) + h / 2) * (1 if not ts.outer_rotor else -1)
        n = max(1, int(cool["th_j_channels"]))
        if cool["th_j_layout"] == "spiral":
            pitch = L / n
            for k in range(n):
                zc = -half + pitch * (k + 0.5)
                ww = min(w, 0.8 * pitch)
                rect(zc - ww / 2, zc + ww / 2, r_c - h / 2, r_c + h / 2, COOLANT_COLOR, "Coolant", z=3)
        else:
            rect(-half, half, r_c - h / 2, r_c + h / 2, COOLANT_COLOR, "Coolant", z=3)
    # per side: end cap with its rings, boss, bearing, shaft end
    bear = fd["bearings"]
    for side in SIDES:
        sgn = -1.0 if side == "DE" else 1.0
        bg = bear[side]
        r_seat, r_bo, w_b = bg["r_seat"] * mm, bg["r_out"] * mm, bg["w"] * mm
        za, zb = sorted((sgn * z_cap0, sgn * z_cap1))
        zm = 0.5 * (za + zb)
        rect(za, zb, r_bo, ro, CAP_COLOR, "End cap")
        if w_b > t_ec + 0.5:
            boss = max(0.22 * r_bo, 4.0)
            rect(zm - w_b / 2, zm + w_b / 2, r_bo, min(r_bo + boss, ro), CAP_COLOR)
        for r_ring in fd["rings"][side][1:-1]:  # ring boundaries
            for s in (1, -1):
                ax.plot([za, zb], [s * r_ring * mm] * 2, color=ink, lw=0.6, ls=(0, (2, 2)), zorder=4)
        # bearing: inner and outer ring, a ball
        dr = r_bo - r_seat
        rt = 0.24 * dr
        rect(zm - w_b / 2, zm + w_b / 2, r_seat, r_seat + rt, BEARING_COLOR, "Bearing", z=5)
        rect(zm - w_b / 2, zm + w_b / 2, r_bo - rt, r_bo, BEARING_COLOR, z=5)
        d_ball = min(0.55 * dr, 0.8 * w_b)
        for s in (1, -1):
            ax.add_patch(Circle((zm, s * 0.5 * (r_seat + r_bo)), d_ball / 2, facecolor=BALL_COLOR, zorder=6, **edge))
        # shaft end: full shaft to 1 mm before the bearing, the seat diameter through it and beyond
        reach = max(2.2 * r_seat, 30.0) if side == "DE" else max(0.4 * r_seat, 6.0)
        z_out = sgn * (z_cap1 + reach)
        z_step = sgn * max(abs(zm) - w_b / 2 - 1.0, half + 0.5 * l_oh)
        z_in = 0.0
        if r_seat >= rs - 1e-6:
            rect(z_in, z_out, rb, rs, c["shaft"], "Shaft", z=1)
        else:
            rect(z_in, z_step, rb, rs, c["shaft"], "Shaft", z=1)
            rect(z_step, z_out, rb, r_seat, c["shaft"], z=1)
    ax.axhline(0.0, color=ink, lw=0.7, ls=(0, (8, 3, 2, 3)), zorder=7)  # axis

    # ------------------------------------------------------------------ dimensions
    def dim(p0, p1, text, keys, along, off, text_side=1.0, grey=False):
        """Dimension p0 – p1 (``along`` "z" or "r"), offset by ``off`` [mm] perpendicular, with extension lines."""
        hl = highlight in keys
        col = HIGHLIGHT if hl else ink
        alpha = 1.0 if hl else (0.5 if grey else 0.85)
        lw = 1.6 if hl else 0.8
        (z0, r0), (z1, r1) = p0, p1
        if along == "z":
            q0, q1 = (z0, r0 + off), (z1, r0 + off)
            ext = [((z0, r0), q0), ((z1, r1), q1)]
        else:
            q0, q1 = (z0 + off, r0), (z0 + off, r1)
            ext = [((z0, r0), q0), ((z1, r1), q1)]
        for a, b in ext:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=0.5, alpha=alpha, zorder=8)
        ax.annotate("", xy=q1, xytext=q0, zorder=9,
                    arrowprops={"arrowstyle": "<|-|>", "color": col, "lw": lw, "alpha": alpha, "shrinkA": 0, "shrinkB": 0,
                                    "mutation_scale": 7})
        mid = ((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2)
        kw = {"color": col, "alpha": alpha, "fontsize": 8.5 if hl else 7.5, "fontweight": "bold" if hl else "normal",
                  "zorder": 10, "bbox": {"boxstyle": "round,pad=0.15", "facecolor": matplotlib.rcParams["axes.facecolor"],
                                       "edgecolor": "none", "alpha": 0.75}}
        if along == "z":
            ax.text(mid[0], mid[1] + text_side * 0.012 * r_max, text, ha="center",
                    va="bottom" if text_side > 0 else "top", **kw)
        else:
            ax.text(mid[0] + text_side * 0.01 * r_max, mid[1], text, ha="left" if text_side > 0 else "right",
                    va="center", rotation=90, **kw)

    row = r_max + 0.10 * r_max  # the chain of axial dimensions above the machine
    dim((-half, r_sb), (half, r_sb), f"L_Fe = {L:g}", {"stack_length"}, "z", row - r_sb)
    dim((half, ro), (z_cap0, ro), f"{l_oh:.1f}", {"th_h_overhang"}, "z", row - ro)
    dim((z_cap0, ro), (z_cap1, ro), f"t = {t_ec:g}", {"th_endcap"}, "z", row - ro + 0.09 * r_max)
    if ew > 0:
        dim((-half, r_sm + h_s / 2), (-half - ew, r_sm + h_s / 2), f"end winding {ew:.1f}", {"th_ew_overhang"},
            "z", (ri - r_sm - h_s / 2) * 0.5, grey=True)
    dim((0.0, ri), (0.0, ro), f"{ro - ri:g}", {"th_h_thick"}, "r", 0.0, text_side=1.0)
    n_r = len(fd["rings"]["NDE"]) - 1
    r_mid = 0.5 * (fd["rings"]["NDE"][0] + fd["rings"]["NDE"][-1]) * mm
    hl_r = highlight == "th_ec_rings"
    ax.text(z_cap1 + 0.03 * r_max, r_mid, f"{n_r} ring{'s' if n_r > 1 else ''}", rotation=90, va="center",
            ha="left", color=HIGHLIGHT if hl_r else ink, fontsize=8.5 if hl_r else 7.5,
            fontweight="bold" if hl_r else "normal", zorder=10)
    for side in SIDES:
        sgn = -1.0 if side == "DE" else 1.0
        bg = bear[side]
        r_seat, r_bo, w_b = bg["r_seat"] * mm, bg["r_out"] * mm, bg["w"] * mm
        zm = sgn * 0.5 * (z_cap0 + z_cap1)
        z_far = zm + sgn * (w_b / 2)
        # diameters across the axis, outside the bearing
        dim((z_far, -r_seat), (z_far, r_seat), f"{side} d = {2 * r_seat:.0f}", _bearing_keys(side, cool, "d"),
            "r", sgn * (0.06 * r_max + 0.02 * r_max), text_side=sgn)
        dim((z_far, -r_bo), (z_far, r_bo), f"D = {2 * r_bo:.0f}", _bearing_keys(side, cool, "od"), "r",
            sgn * (0.14 * r_max), text_side=sgn)
        # width below the lower half (the free side of the section)
        dim((zm - w_b / 2, -r_bo), (zm + w_b / 2, -r_bo), f"B = {w_b:.0f}", _bearing_keys(side, cool, "w"), "z",
            -0.08 * r_max, text_side=-1.0)

    z_span = z_cap1 + max(2.2 * bear["DE"]["r_seat"] * mm, 30.0) + 0.25 * r_max
    ax.set_xlim(-z_span, z_span)
    ax.set_ylim(-r_max * 1.12, r_max * 1.32)
    ax.set_aspect("equal")
    ax.set_xlabel("z [mm]  (DE left, NDE right)")
    ax.set_ylabel("r [mm]")
    ax.set_title("Thermal model – axial section: housing, end caps, bearings")
    if legend:
        ax.legend(handles=list(legend.values()), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7,
                  framealpha=0.8)
    notes = list(fd["notes"])
    if notes:
        ax.text(0.5, 0.01, "\n".join(notes), transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
                color="#D97706", zorder=11)
    return notes
