"""Dimension overlays of a transverse-flux machine: which length a parameter controls, or which component a material /
winding / excitation input belongs to – drawn with :func:`torqueforge.dimensions.draw_dimensions` (as the radial- and
axial-flux views) while a field is hovered or edited.

The Cross-Section view (:class:`.gui_tfm.TfmSectionView`) has four pictures:

* ``"A"`` – the r–z section through the U-core (u = 0) or the claw of the +z half (CP): x = z [mm], y = r [mm];
* ``"B"`` – the r–z section through the I-core (u = τ) or the claw of the −z half;
* ``"W"`` – the θ–r section through the U-core leg / the side wall at +z, unrolled: x = u [mm], y = r [mm];
* ``"S"`` – the stator surface at the air gap, unrolled: x = u = r_δ θ [mm], y = z [mm];
* ``"M"`` – the magnets, unrolled (same axes).

Keys: the geometry parameters of :mod:`.params`, ``"group:<id>"`` of a TorqueForge material group, the winding /
excitation inputs of the TorqueForge tabs (the hoop coil) and the material inputs (their component).
"""

from __future__ import annotations

from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from torqueforge.dimensions import Dim

from .geometry import COIL, GAP, MAGNET, RIRON, SIRON, TfmModel
from .params import claw_dims, cutout, magnet_row_centre, radii

GROUP_REGIONS = {  # material group -> face kinds (GAP: the air-gap layer)
    "stator_lamination": {SIRON},
    "stator_winding": {COIL},
    "air_gap": {GAP},
    "rotor_lamination": {RIRON},
    "magnets": {MAGNET},
}
COIL_KEYS = {"turns_per_coil", "parallel_paths", "connection", "cu_fill", "current_peak", "J_cu", "current_angle",
             "phase_angle", "angle_ref", "cu_temp", "winding_conductor", "turns", "fill_factor"}
GROUP_OF_KEY = {"magnet_temp": "magnets", "core_shape": "stator_lamination"}


def region_of(key: str) -> set | None:
    """Face kinds of the component a key highlights, None for a dimension."""
    if key.startswith("group:"):
        return GROUP_REGIONS.get(key.removeprefix("group:"), set())
    if key in COIL_KEYS:
        return {COIL}
    if key in GROUP_OF_KEY:
        return GROUP_REGIONS[GROUP_OF_KEY[key]]
    from torqueforge.femm.settings import MATERIAL_GROUP_OF

    g = MATERIAL_GROUP_OF.get(key)
    return GROUP_REGIONS.get(g.id, set()) if g is not None else None


def _mm(sym: str, v: float) -> str:
    return f"{sym} = {v:.2f} mm"


def _section_boxes(m: TfmModel, u: float, kinds: set) -> list:
    """Polygons (z, r) of the faces of ``kinds`` on the r–z section at ``u``."""
    from .views import section_polys

    out = [box(-m.z_max, la.r0, m.z_max, la.r1) for la in m.layers if GAP in kinds and la.kind == GAP]
    return out + [Polygon(pts) for pts, _f in section_polys(m, u, kinds)]


def _wall_boxes(m: TfmModel, kinds: set) -> list:
    """Polygons (u, r) of the faces of ``kinds`` on the θ–r section (:func:`.views.wall_z`)."""
    from .views import section_ur_polys, wall_z

    out = [box(m.u0, la.r0, m.u1, la.r1) for la in m.layers if GAP in kinds and la.kind == GAP]
    return out + [Polygon(pts) for pts, _f in section_ur_polys(m, wall_z(m), kinds)]


def _surface_layer(m: TfmModel, which: str) -> int:
    gi = m.gap_layer()
    if which == "S":
        return gi - 1 if m.stator_inner else gi + 1
    return gi + 1 if m.stator_inner else gi - 1


def dims(m: TfmModel, view: str, key: str) -> list[Dim]:
    """Dimensions of ``key`` on the picture ``view`` ("A", "B", "S", "M") of the model ``m``."""
    p = m.params
    reg = region_of(key)
    if reg is not None:
        if view in ("A", "B"):
            boxes = _section_boxes(m, 0.0 if view == "A" else m.tau, reg)
        elif view == "W":
            boxes = _wall_boxes(m, reg)
        else:
            la = m.layers[_surface_layer(m, view)]
            boxes = [f.poly for f in la.faces if f.kind in reg]
        return [Dim("region", geom=unary_union(boxes))] if boxes else []
    if view == "W":
        return _wall_dims(m, key, p)
    return (_section_dims if view in ("A", "B") else _surface_dims)(m, view, key, p)


def _section_dims(m: TfmModel, view: str, key: str, p: dict) -> list[Dim]:
    rd = radii(p)
    inner = m.stator_inner
    s = -1.0 if inner else 1.0  # from the air gap into the stator: r = r_gs + s·d
    rs = lambda d: rd["r_gs"] + s * d
    rr = lambda d: rd["r_gr"] - s * d
    L = float(p["L_ph"])
    ucore = p["core"] in ("ui", "u", "z", "e")  # cores with legs
    rows2 = p["core"] in ("ui", "u", "e")  # magnet rows at ±z_m
    zs = -1.0 if p["core"] == "z" and view == "A" else 1.0  # Z-core: the leg at −z in the section A
    td = p["core"] == "td"
    top = float(p["h_pole"]) if ucore else claw_dims(p)["hc"]
    h_win, h_back = float(p["h_win"]), float(p["h_back"])
    c = m.coil
    zc = 0.0
    A, B = view == "A", view == "B"
    out: list[Dim] = []

    def lin(text, p1, p2):
        out.append(Dim("linear", text, p1=p1, p2=p2))

    if key == "g" and A:
        lin(_mm("g", float(p["g"])), (zc, rd["r_gs"]), (zc, rd["r_gr"]))
    elif key == "D_g":
        out.append(Dim("outline", path=[(-m.z_max, rd["r_g"]), (m.z_max, rd["r_g"])]))
        if A:
            out.append(Dim("callout", f"D_δ / 2 = r_δ = {rd['r_g']:.2f} mm", p1=(0.6 * m.z_max, rd["r_g"])))
    elif key == "L_ph" and A:
        r = rs(top + h_win + 0.5 * h_back)
        lin(_mm("L_ph", L), (-L / 2, r), (L / 2, r))
    elif key == "phase_gap" and A:
        r = rs(top + 0.5 * h_win)
        g = float(p["phase_gap"])
        lin(f"phase gap = {g:.2f} mm (to the next phase)", (L / 2, r), (L / 2 + g, r))
    elif key == "h_win" and A:
        z = 0.5 * (c["z0"] + c["z1"]) if not ucore else 0.0
        lin(_mm("h_w", h_win), (z, rs(top)), (z, rs(top + h_win)))
    elif key == "h_back" and A:
        lin(_mm("h_b", h_back), (0.0, rs(top + h_win)), (0.0, rs(top + h_win + h_back)))
    elif key in ("h_pole", "h_claw") and A:
        z = zs * (L / 2 - 0.5 * float(p["b_leg"])) if ucore else L / 2 - 0.5 * float(p["l_claw"])
        lin(_mm("h_p" if ucore else "h_c", top), (z, rs(0.0)), (z, rs(top)))
    elif key == "coil_clear" and A:
        cc = float(p["coil_clear"])
        r = 0.5 * (c["r0"] + c["r1"])
        lin(_mm("c", cc), (c["z1"], r), (c["z1"] + cc, r))
    elif key == "b_leg" and A and ucore:
        r = rs(top + 0.5 * h_win)
        lin(_mm("b_leg", float(p["b_leg"])), (zs * (L / 2 - float(p["b_leg"])), r), (zs * L / 2, r))
    elif key == "b_tip" and A and ucore:
        bt = float(p.get("b_tip") or 0.0) or float(p["b_leg"])
        r = rs(0.05 * top)
        lin(_mm("b_tip", bt), (zs * (L / 2 - bt), r), (zs * L / 2, r))
    elif key == "h_tip" and A and ucore:
        ht = min(float(p.get("h_tip") or 0.0), top)
        bt = float(p.get("b_tip") or 0.0) or float(p["b_leg"])
        z = zs * (L / 2 - bt)
        lin(_mm("h_tip", ht), (z, rs(0.0)), (z, rs(ht)))
    elif key in ("c_back", "c_back_r") and A and ucore:
        cb = float(p.get("c_back") or 0.0)
        cr = min(float(p.get("c_back_r") or 0.0) or cb, h_back)
        hs = top + h_win + h_back
        if key == "c_back":
            lin(_mm("c_back", cb), (L / 2 - cb, rs(hs)), (L / 2, rs(hs)))
        else:
            lin(_mm("c_back,r", cr), (L / 2, rs(hs - cr)), (L / 2, rs(hs)))
    elif key in ("L_I", "L_I_top") and B and p["core"] == "ui":
        li = float(p.get("L_I") or 0.0) or L
        lt = float(p.get("L_I_top") or 0.0) or li
        v, r = (li, rs(0.05 * top)) if key == "L_I" else (lt, rs(0.95 * top))
        lin(_mm("L_I" if key == "L_I" else "L_I,top", v), (-v / 2, r), (v / 2, r))
    elif key == "b_mid" and A and p["core"] == "e":
        bm = float(p.get("b_mid") or 0.0)
        r = rs(top + 0.5 * h_win)
        lin(_mm("b_mid", bm), (-bm / 2, r), (bm / 2, r))
    elif key == "l_mid" and A and p["core"] == "e":
        from .params import middle_row_length

        lmid = middle_row_length(p)
        r = rr(0.5 * float(p["h_m"]))
        lin(_mm("l_mid", lmid), (-lmid / 2, r), (lmid / 2, r))
    elif key == "h_I" and B and p["core"] == "ui":
        hi = min(float(p.get("h_I") or 0.0), top)
        li = float(p.get("L_I") or 0.0) or L
        lin(_mm("h_I", hi), (li / 2, rs(0.0)), (li / 2, rs(hi)))
    elif key == "h_tooth" and A and td:
        z = L / 2 - 0.5 * float(p["t_disc"])
        lin(_mm("h_t", top), (z, rs(0.0)), (z, rs(top)))
    elif key == "t_disc" and A and td:
        r = rs(top + 0.5 * h_win)
        tw = float(p["t_disc"])
        lin(_mm("t_d", tw), (L / 2 - tw, r), (L / 2, r))
    elif key in ("h_slot", "slot_shape") and B and td:
        cut = cutout(p)
        if cut is not None:
            z = L / 2 - 0.5 * float(p["t_disc"])
            lin(_mm("h_s", cut["h"]), (z, rs(top)), (z, rs(top + cut["h"])))
    elif key == "t_wall" and A and not ucore:
        r = rs(top + 0.5 * h_win)
        tw = float(p["t_wall"])
        lin(_mm("t_w", tw), (L / 2 - tw, r), (L / 2, r))
    elif key == "l_claw" and A and not ucore:
        r = rs(0.5 * top)
        lc = float(p["l_claw"])
        lin(_mm("l_c", lc), (L / 2 - lc, r), (L / 2, r))
    elif key == "h_cut" and B and not ucore:
        cut = cutout(p)
        if cut is not None:
            z = L / 2 - 0.5 * float(p["t_wall"])
            lin(_mm("h_cut", cut["h"]), (z, rs(top)), (z, rs(top + cut["h"])))
    elif key == "h_m" and A:
        z = -magnet_row_centre(p) if rows2 else 0.0
        lin(_mm("h_m", float(p["h_m"])), (z, rr(0.0)), (z, rr(float(p["h_m"]))))
    elif key == "h_ry" and A and p.get("rotor_type", "sm") != "fc":
        h_m, h_ry = float(p["h_m"]), float(p["h_ry"])
        lin(_mm("h_ry", h_ry), (0.0, rr(h_m)), (0.0, rr(h_m + h_ry)))
    elif key == "l_m" and A:
        lm = float(p["l_m"])
        zm = magnet_row_centre(p) if rows2 else 0.0
        r = rr(0.5 * float(p["h_m"]))
        lin(_mm("l_m", lm), (zm - lm / 2, r), (zm + lm / 2, r))
    elif key == "z_m" and A and rows2:
        zm = magnet_row_centre(p)
        r = rr(0.5 * float(p["h_m"]))
        lin(f"z_m = {zm:.2f} mm", (0.0, r), (zm, r))
    elif key == "L_r" and A:
        lr = float(p.get("L_r") or 0.0) or L
        r = rr(float(p["h_m"]) + (0.5 * float(p["h_ry"]) if p.get("rotor_type", "sm") != "fc" else -0.5 * float(
            p["h_m"])))
        lin(_mm("L_r", lr), (-lr / 2, r), (lr / 2, r))
    elif key == "rotor_split" and A:
        sp = float(p.get("rotor_split") or 0.0)
        r = rr(float(p["h_m"]) + 0.5 * float(p["h_ry"]))
        lin(_mm("split", sp), (-sp / 2, r), (sp / 2, r))
    return out


def _wall_dims(m: TfmModel, key: str, p: dict) -> list[Dim]:
    """Dimensions on the θ–r section ("W": x = u, y = r)."""
    rd = radii(p)
    s = -1.0 if m.stator_inner else 1.0
    rs = lambda d: rd["r_gs"] + s * d
    tau = m.tau
    out: list[Dim] = []

    def lin(text, p1, p2):
        out.append(Dim("linear", text, p1=p1, p2=p2))

    if p["core"] == "td":
        cut = cutout(p)
        top = claw_dims(p)["hc"]
        # the slots of the disc at +z are centred at u = ±τ (the sector side): drawn at u = τ, half of a slot inside
        ws = (1.0 - 0.5 * float(p["alpha_t"])) * tau
        if key == "alpha_t":
            bt = float(p["alpha_t"]) * tau
            lin(f"α_t·τ = {float(p['alpha_t']):.3f} × {tau:.2f} = {bt:.2f} mm", (-bt / 2, rs(0.5 * top)),
                (bt / 2, rs(0.5 * top)))
        elif key == "h_tooth":
            lin(_mm("h_t", top), (0.0, rs(0.0)), (0.0, rs(top)))
        elif key in ("h_slot", "slot_shape"):
            if cut is None:
                out.append(Dim("callout", "rectangle, h_s = 0: the slots end at the coil window",
                               p1=(tau - 0.5 * ws, rs(0.5 * top))))
            else:
                lin(_mm("h_s", cut["h"]), (tau - 0.15 * ws, rs(top)), (tau - 0.15 * ws, rs(top + cut["h"])))
        elif key == "alpha_slot" and cut is not None and cut["shape"] == "trapezoid":
            w1 = cut["w1"] * tau
            lin(f"α_slot·τ / 2 = {w1:.2f} mm", (tau - w1, rs(top + cut["h"])), (tau, rs(top + cut["h"])))
    elif p["core"] == "cp":
        cut = cutout(p)
        top = float(p["h_claw"])
        if cut is not None and key in ("h_cut", "alpha_cut", "alpha_cut_top", "cut_shape"):
            # the cut-out of the wall at +z is centred at u = ±τ (the sector side): drawn at u = τ, half of it inside
            w0, w1 = cut["w0"] * tau, (cut["w1"] or cut["w0"]) * tau
            if key in ("h_cut", "cut_shape"):
                lin(_mm("h_cut", cut["h"]), (tau - 0.15 * w0, rs(top)), (tau - 0.15 * w0, rs(top + cut["h"])))
            elif key == "alpha_cut":
                lin(f"α_cut·τ / 2 = {w0:.2f} mm (half the cut-out)", (tau - w0, rs(top + 0.1 * cut["h"])),
                    (tau, rs(top + 0.1 * cut["h"])))
            elif cut["shape"] == "trapezoid":
                lin(f"α_cut,top·τ / 2 = {w1:.2f} mm", (tau - w1, rs(top + cut["h"])), (tau, rs(top + cut["h"])))
        elif cut is None and key == "cut_shape":
            out.append(Dim("callout", "no cut-out: the side wall a full ring", p1=(0.0, rs(top + 0.5 * float(p["h_win"])))))
        elif key == "t_wall" or key == "h_claw":
            lin(_mm("h_c", top), (0.0, rs(0.0)), (0.0, rs(top)))
        elif key == "alpha_root":
            br = float(p["alpha_root"]) * tau
            lin(f"root: {float(p['alpha_root']):.3f} τ = {br:.2f} mm", (-br / 2, rs(0.5 * top)), (br / 2, rs(0.5 * top)))
    else:
        top = float(p["h_pole"])
        if key == "alpha_U":
            w = float(p["alpha_U"]) * tau
            lin(f"α_U·τ = {w:.2f} mm (at the air gap)", (-w / 2, rs(0.5 * top)), (w / 2, rs(0.5 * top)))
        elif key == "core_shape":
            out.append(Dim("callout", "parallel: constant width in mm" if p.get("core_shape", "parallel") ==
                           "parallel" else "wedge: constant angle", p1=(0.0, rs(top + 0.5 * float(p["h_win"])))))
    return out


def _surface_dims(m: TfmModel, view: str, key: str, p: dict) -> list[Dim]:
    tau = m.tau
    L = float(p["L_ph"])
    out: list[Dim] = []

    def lin(text, p1, p2):
        out.append(Dim("linear", text, p1=p1, p2=p2))

    la = m.layers[_surface_layer(m, view)]
    if view == "S":
        if key == "alpha_U" and p["core"] in ("ui", "u", "z", "e"):
            w = float(p["alpha_U"]) * tau
            z = (-1.0 if p["core"] == "z" else 1.0) * (L / 2 - 0.5 * float(p["b_leg"]))
            lin(f"α_U·τ = {float(p['alpha_U']):.3f} × {tau:.2f} = {w:.2f} mm", (-w / 2, z), (w / 2, z))
        elif key == "alpha_I" and p["core"] == "ui":
            w = float(p["alpha_I"]) * tau
            uc = tau if tau + w / 2 <= m.u1 + 1e-9 else -tau
            lin(f"α_I·τ = {float(p['alpha_I']):.3f} × {tau:.2f} = {w:.2f} mm", (uc - w / 2, 0.0), (uc + w / 2, 0.0))
        elif key in ("alpha_root", "alpha_tip") and p["core"] == "cp":
            claw = next((f for f in la.faces if f.name == "claw +z"), None)
            if claw is None:
                return out
            z = L / 2 - (0.05 if key == "alpha_root" else 0.95) * float(p["l_claw"])
            seg = claw.poly.intersection(LineString([(m.u0 - 1, z), (m.u1 + 1, z)]))
            if seg.is_empty:
                return out
            us = [c[0] for g in getattr(seg, "geoms", [seg]) for c in g.coords]
            a = float(p[key])
            lin(f"{'root' if key == 'alpha_root' else 'tip'}: {a:.3f} τ = {a * tau:.2f} mm", (min(us), z),
                (max(us), z))
        elif key == "alpha_t" and p["core"] == "td":
            w = float(p["alpha_t"]) * tau
            z = L / 2 - 0.5 * float(p["t_disc"])
            lin(f"α_t·τ = {float(p['alpha_t']):.3f} × {tau:.2f} = {w:.2f} mm", (-w / 2, z), (w / 2, z))
        elif key == "t_disc" and p["core"] == "td":
            t = float(p["t_disc"])
            lin(_mm("t_d", t), (0.0, L / 2), (0.0, L / 2 - t))
        elif key == "l_claw" and p["core"] == "cp":
            lc = float(p["l_claw"])
            lin(_mm("l_c", lc), (0.0, L / 2), (0.0, L / 2 - lc))
        elif key == "b_leg" and p["core"] in ("ui", "u", "z", "e"):
            b = float(p["b_leg"])
            uc = m.tau if p["core"] == "z" else 0.0
            lin(_mm("b_leg", b), (uc, L / 2 - b), (uc, L / 2))
    else:
        mags = [f for f in la.faces if f.kind == MAGNET]
        if not mags:
            return out
        full = max(mags, key=lambda f: f.poly.area)
        u0, z0, u1, z1 = full.poly.bounds
        if key == "alpha_m":
            zm = 0.5 * (z0 + z1)
            lin(f"α_m·τ = {float(p['alpha_m']):.3f} × {tau:.2f} = {(u1 - u0):.2f} mm", (u0, zm), (u1, zm))
        elif key == "alpha_fc":
            zm = 0.5 * (z0 + z1)
            lin(f"α_FC·τ = {float(p['alpha_fc']):.3f} × {tau:.2f} = {(u1 - u0):.2f} mm", (u0, zm), (u1, zm))
        elif key == "rotor_type":
            out.append(Dim("callout", "FC: tangential magnets between pole pieces" if p.get("rotor_type") == "fc"
                           else "SM: radial surface magnets", p1=(0.5 * (u0 + u1), 0.5 * (z0 + z1))))
        elif key == "l_m":
            uc = 0.5 * (u0 + u1)
            lin(_mm("l_m", z1 - z0), (uc, z0), (uc, z1))
        elif key == "z_m" and p["core"] in ("ui", "u"):
            zm = magnet_row_centre(p)
            lin(f"z_m = {zm:.2f} mm", (0.5 * (u0 + u1), 0.0), (0.5 * (u0 + u1), zm))
        elif key == "p":
            zm = 0.5 * (z0 + z1)
            lin(f"τ = π D_δ / (2p) = {tau:.2f} mm (p = {int(p['p'])})", (u0, zm), (u0 + tau, zm))
    return out

