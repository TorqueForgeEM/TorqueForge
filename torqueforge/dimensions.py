"""Dimension overlays for the cross-section: which length, radius or angle a geometry parameter
controls. ``dimensions(machine, key)`` describes it, ``draw_dimensions`` draws it on top of
``plot_machine`` (the GUI shows it while a parameter field is hovered or edited).

Stator dimensions refer to slot 1 (polar range [0, 2·alpha_STA]), rotor dimensions to the first
pole (polar range [0, pole pitch]) – the parts every view draws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from .geometry.machine import Machine
from .geometry.rotors.common import build_v_layer
from .geometry.rotors.pm import DOUBLE_V_DEFAULTS
from .geometry.stator import slot_profile

COLOR = "#1B4F9C"

Point = tuple[float, float]


@dataclass
class Dim:
    """One drawable dimension.

    ``linear``: arrow p1 ↔ p2 · ``radius``: arrow from ``center`` to ``p2`` · ``angle``: arc of radius
    ``r`` around ``center`` from ``th1`` to ``th2`` [rad] · ``outline``: polyline ``path`` ·
    ``region``: shapely geometry ``geom`` · ``callout``: text with an arrow pointing at ``p1``.
    """

    kind: str
    text: str = ""
    p1: Point = (0.0, 0.0)
    p2: Point = (0.0, 0.0)
    center: Point = (0.0, 0.0)
    r: float = 0.0
    th1: float = 0.0
    th2: float = 0.0
    path: list[Point] = field(default_factory=list)
    closed: bool = False
    geom: object = None


# ---------------------------------------------------------------------- helpers
def _rot(p, deg: float) -> Point:
    a = math.radians(deg)
    x, y = p
    return (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))


def _polar(r: float, th: float) -> Point:
    return (r * math.cos(th), r * math.sin(th))


def _mm(sym: str, v: float) -> str:
    return f"{sym} = {v:.2f} mm"


BUILT_TOL = 0.005  # [mm] a drawn length further than this from its input is labelled as changed


def _built(sym: str, built: float, given: float | None, note: str = "input") -> str:
    """Label of a length as drawn; when the geometry had to change the input (shortened to fit, a minimum that the
    construction exceeds), the input follows in brackets: ``l_barrier = 6.00 mm (input 7.00)``."""
    text = _mm(sym, built)
    if given is not None and abs(built - given) > BUILT_TOL:
        text += f" ({note} {given:.2f})"
    return text


def _lin(p1, p2, text) -> Dim:
    return Dim("linear", text, p1=tuple(p1), p2=tuple(p2))


def _radius(r: float, th: float, text: str, center: Point = (0.0, 0.0)) -> Dim:
    return Dim("radius", text, center=center, p2=(center[0] + r * math.cos(th), center[1] + r * math.sin(th)))


def _angle(center, r, th1, th2, text) -> Dim:
    return Dim("angle", text, center=tuple(center), r=r, th1=th1, th2=th2)


def _callout(p, text) -> Dim:
    return Dim("callout", text, p1=tuple(p))


def _outline(path, closed=False) -> Dim:
    return Dim("outline", path=[tuple(p) for p in path], closed=closed)


def _region(geom, text="", at: Point | None = None) -> list[Dim]:
    if geom is None or geom.is_empty:
        return []
    out = [Dim("region", geom=geom)]
    if text:
        c = geom.representative_point()
        out.append(_callout(at or (c.x, c.y), text))
    return out


# ---------------------------------------------------------------------- stator
STATOR_KEYS = ("slot_type", "R_out", "R_in", "air_gap", "air_gap_o", "Zp", "N_slot", "B_s0", "H_s0", "H_s1",
               "H_s2", "B_s2", "tooth_width", "R", "stator_type", "stack_length", "skew_steps", "skew_angle",
               "slot_bottom", "gap_drive",
               "gap_drive_o", "flux_path", "outer_shift")
OUTER_SLOT_PREFIX = "so_"  # slot parameters of the outer side of a double-rotor stator


def _stator(m: Machine, key: str) -> list[Dim]:
    """Stator dimensions; the slot keys refer to the slots at the inner air gap (inner runner, double
    rotor) or at the outer one (outer runner); ``so_*`` keys to the outer slots of a double-rotor stator."""
    p = m.params
    arrangement = m.stator_para.get("arrangement", "inner")
    yokeless = m.stator_para.get("side") == "yokeless"
    if key in ("gap_drive", "gap_drive_o"):  # which dimension of the air-gap chain drives
        driven = "air gap fixed – the rotor radius follows" if p.get(key, "air_gap") == "air_gap"             else "rotor radius fixed – the air gap follows"
        return _region(m.airgap, driven)
    if key == "stack_length":  # axial: no line in the cross-section, a note on the stator
        return _region(m.stator.get("iron"), f"stack length L_Fe = {p.get('stack_length', 0):g} mm (axial)")
    if key in ("skew_steps", "skew_angle"):  # axial: a note on the rotor
        n, ang = int(p.get("skew_steps", 1) or 1), float(p.get("skew_angle", 0.0) or 0.0)
        text = (f"rotor step skew: {n} segments over θ_sk = {ang:g}° (axial)" if n > 1 and ang
                else "unskewed rotor (axial skew: steps > 1 and an angle)")
        return _region(m.rotor.get("iron"), text)
    if key == "stator_type":
        text = ("yokeless, segmented: separate tooth segments" if yokeless
                else "slots on both sides, common yoke" if arrangement == "double" else "slotted stator")
        return _region(m.stator.get("iron"), text)
    if key == "flux_path":  # double rotor, yoked stator: how the two sides share the yoke
        text = ("parallel (N–N): each side closes its flux over the yoke" if p.get(key) == "parallel"
                else "series (N–S): flux straight through teeth and yoke")
        return _region(m.stator.get("iron"), text)
    if key == "outer_shift":  # outer winding and outer rotor turned against the inner side
        k = int(p.get(key, 0) or 0)
        return _region(m.stator.get("iron"), f"outer winding and rotor shifted by {k} slot pitch{'es' if abs(k) != 1 else ''}"
                       f" ({k * 360.0 / p['N_slot']:g}° mech.)")
    if yokeless and key.startswith(OUTER_SLOT_PREFIX):  # outer tooth tips of the tooth segments
        return _yokeless_outer_tips(m, key.removeprefix(OUTER_SLOT_PREFIX))
    second_side = key.startswith(OUTER_SLOT_PREFIX) and arrangement == "double"
    key = key.removeprefix(OUTER_SLOT_PREFIX)
    sp = m.stator_para["slot_params_outer" if second_side else "slot_params"]
    prof = slot_profile(sp)
    a = sp["alpha_STA"]
    S = lambda q: _rot(q, -(90.0 - math.degrees(a)))  # slot frame (+y) -> slot 1
    (xa1, ya1), (xa2, ya2) = prof["a1"], prof["a2"]
    yw2, (xc2, yc2) = prof["w2"][1], prof["c2"]
    R_in, R_out = sp["R_in"], sp["R_out"]
    sgn = -1.0 if sp.get("side") == "outer" else 1.0  # direction from the air gap into the slot
    R_gap = sp.get("R_gap", R_in)
    tooth = 2 * a if m.view.get("num_slots", 1) >= 2 else 0.0  # fully drawn tooth between slots 1 and 2
    if key == "R_out":
        return [_radius(R_out, a if arrangement == "inner" else tooth, _mm("R_out", R_out))]
    if key == "R_in":
        return [_radius(R_in, tooth if arrangement != "outer" else a, _mm("R_in", R_in))]
    if key in ("air_gap", "air_gap_o"):
        if arrangement == "outer" or key == "air_gap_o":
            r_rot = m.stator_para["r_gap_outer"]
            return [_lin(_polar(R_out, a), _polar(r_rot, a), _mm("g", r_rot - R_out))]
        return [_lin(_polar(p["r_out"], a), _polar(R_in, a), _mm("g", R_in - p["r_out"]))]
    if key == "Zp":
        return [_angle((0, 0), 0.55 * min(R_in, p.get("r_out", R_in)), 0.0, math.pi / p["Zp"],
                       f"pole pitch 180°/Z_p = {180 / p['Zp']:.1f}°  (Z_p = {p['Zp']})")]
    if key == "N_slot":
        r = R_gap + sgn * (sp["slot_depth"] + 0.5 * (R_out - R_in - sp["slot_depth"]))
        if arrangement == "double":
            r = (R_in + R_out) / 2
        return [_angle((0, 0), r, 0.0, 2 * a, f"slot pitch 360°/N = {360 / p['N_slot']:.2f}°  (N = {p['N_slot']})")]
    if key == "B_s0":
        return [_lin(S((xa1, ya1)), S((-xa1, ya1)), _mm("B_s0", sp["B_s0"]))]
    if key == "H_s0":
        return [_lin(S((xa1, ya1)), S((xa1, ya2)), _mm("H_s0", sp["H_s0"]))]
    if key == "H_s1":
        return [_lin(S((xa2, ya2)), S((xa2, yw2)), _mm("H_s1", sp["H_s1"]))]
    if key == "H_s2":  # on the centre line: the depth also of a curved bottom and with corner radii
        return [_lin(S((0.0, yw2)), S((0.0, prof["y_top"])), _mm("H_s2", sp["H_s2"]))]
    if key == "B_s2":
        return [_lin(S((xc2, yc2)), S((-xc2, yc2)), _mm("B_s2", sp["B_s2"]))]
    if key == "tooth_width":
        bt = sp["tooth_width"]
        depth = 0.5 * sp["H_s2"] if sp["slot_type"] == "parallel_tooth" else 0.0  # parallel slot: at the tips
        c = _polar(R_gap + sgn * (sp["H_s0"] + sp["H_s1"] + depth), tooth)
        t = (-math.sin(tooth) * bt / 2, math.cos(tooth) * bt / 2)
        return [_lin((c[0] - t[0], c[1] - t[1]), (c[0] + t[0], c[1] + t[1]), _mm("b_t", bt))]
    if key == "R":
        if sp["R"] > 0 and prof["fillet_center"] is not None:
            fc = prof["fillet_center"]
            mid = (prof["fillet_start"] + prof["fillet_end"]) / 2
            end = (fc[0] + sp["R"] * math.cos(mid), fc[1] + sp["R"] * math.sin(mid))
            return [_lin(S(fc), S(end), _mm("R", sp["R"]))]
        return [_callout(S((xc2, yc2)), "R = 0 (sharp slot corner)")]
    if key == "slot_bottom":
        text = ("curved slot bottom (arc concentric with the stator)" if prof["bottom"] == "curved"
                else "straight slot bottom")
        return [_callout(S((0.0, prof["y_top"])), text)]
    if key == "slot_type":
        from .geometry.stator import slot_half_outline

        half = [(xa1, ya1), (xa2, ya2), *map(tuple, slot_half_outline(prof))]
        path = half + [(-x, y) for x, y in reversed(half)]
        shape = "parallel slot (constant slot width)" if sp["slot_type"] == "parallel_slot" \
            else "parallel tooth (constant tooth width)"
        return [_outline([S(q) for q in path], closed=True), _callout(S((0.0, (yw2 + yc2) / 2)), shape)]
    return []


def _yokeless_outer_tips(m: Machine, key: str) -> list[Dim]:
    from .geometry.stator import yokeless_profile

    sp = m.stator_para["slot_params"]
    prof = yokeless_profile(sp)
    S = lambda q: _rot(q, -(90.0 - math.degrees(sp["alpha_STA"])))  # slot frame (+y) -> slot 1
    (xo1, yo1), (xo2, yo2), yw = prof["oa1"], prof["oa2"], prof["ow2"][1]
    if key == "B_s0":
        return [_lin(S((xo1, yo1)), S((-xo1, yo1)), _mm("B_s0 (outer)", sp["B_s0_o"]))]
    if key == "H_s0":
        return [_lin(S((xo1, yo1)), S((xo1, yo2)), _mm("H_s0 (outer)", sp["H_s0_o"]))]
    if key == "H_s1":
        return [_lin(S((xo2, yo2)), S((xo2, yw)), _mm("H_s1 (outer)", sp["H_s1_o"]))]
    return []


# ---------------------------------------------------------------------- rotors
def _rotor_radii(m: Machine, key: str, r_out: float) -> list[Dim]:
    pitch, rot = math.pi / m.params["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    if key == "r_in":
        return [_radius(m.params["r_in"], rot + 0.2 * pitch, _mm("r_in", m.params["r_in"]))]
    if key == "r_bore":  # hollow shaft: the bore (air) and its radius
        r_b = float(m.params.get("r_bore", 0.0) or 0.0)
        if r_b <= 0:
            return _region(m.rotor.get("shaft"), "r_bore = 0: solid shaft")
        return [*_region(m.rotor.get("bore"), "shaft bore (air)", at=_polar(r_b / 2, rot + 0.5 * pitch)),
                _radius(r_b, rot + 0.5 * pitch, _mm("r_bore", r_b))]
    if key == "r_out":
        return [_radius(r_out, rot + 0.8 * pitch, _mm("r_out", r_out))]
    return []


def _spmsm(m: Machine, key: str) -> list[Dim]:
    p = m.params
    pitch, rot = math.pi / p["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    pc = rot + pitch / 2
    r_fe, h = p["r_iron_out"], p["magnet_thickness"]
    if key == "r_iron_out":
        return [_radius(r_fe, rot + 0.8 * pitch, _mm("r_iron_out", r_fe))]
    if key == "magnet_thickness":
        return [_lin(_polar(r_fe, pc), _polar(r_fe + h, pc), _mm("h_m", h))]
    if key == "alpha_m":
        hs = p["alpha_m"] * pitch / 2
        return [_angle((0, 0), r_fe + h / 2, pc - hs, pc + hs,
                       f"α_m = {p['alpha_m']:g} (magnet arc {math.degrees(2 * hs):.1f}°)")]
    return []


def _eesm(m: Machine, key: str) -> list[Dim]:
    p = m.params
    fr = m.rotor_para.get("frame")
    if not fr:
        return []
    R = lambda q: _rot(q, fr["rot_deg"])
    pt = {k: tuple(v) for k, v in fr["points"].items()}
    pc = math.radians(fr["rot_deg"] + 90.0)  # pole centre line
    par = m.rotor_para["parameters"]
    if key == "pole_shoe_type":
        shoe = [R(q) for q in fr["shoe"]]
        return [_outline(shoe), _callout(shoe[len(shoe) // 2], f"pole shoe: {p['pole_shoe_type']}")]
    if key == "alpha_pu":
        th = fr["th_half"]
        return [_angle((0, 0), 0.92 * p["r_out"], pc - th, pc + th,
                       f"α_pu = {par['alpha_pu']:.3g} (pole arc {math.degrees(2 * th):.1f}°)")]
    if key == "hps_s":
        return [_lin(R(pt["p5"]), R(pt["p6"]), _mm("h_ps,s", par["hps_s"]))]
    if key == "hps_c":  # the tip below the rotor circle, parallel to the pole axis
        x6, y6 = pt["p6"]
        on_circle = (x6, math.sqrt(max(p["r_out"] ** 2 - x6**2, 0.0)))
        return [_lin(R(on_circle), R(pt["p6"]), _built("h_ps,c", on_circle[1] - y6, par["hps_c"]))]
    if key == "pole_width":
        return [_lin(R(pt["p4"]), R(pt["p9"]), _mm("pole width", p["pole_width"]))]
    if key == "pole_depth":
        return [_lin(R(pt["p4"]), R(pt["p3"]), _mm("pole depth", p["pole_depth"]))]
    if key == "pole_tip_width":
        return [_lin(R(pt["p4"]), R(pt["p5"]), _mm("tip width", p["pole_tip_width"]))]
    if key == "pole_tip_depth":  # below the apex along the pole axis; the tip itself is thinner (curved surface)
        x5, y5 = pt["p5"]
        apex = (x5, pt["apex"][1])
        return [_outline([R(pt["apex"]), R(apex)]),
                _lin(R(apex), R(pt["p5"]), _built("tip depth", apex[1] - y5, p["pole_tip_depth"])),
                _lin(R(pt["p5"]), R(pt["p6"]), _mm("tip thickness", pt["p6"][1] - y5))]
    if key == "pole_angle":
        (x4, y4), (x3, y3) = pt["p4"], pt["p3"]
        down = math.radians(fr["rot_deg"] - 90.0)
        side = math.atan2(*reversed(np.subtract(R(pt["p3"]), R(pt["p4"]))))
        r = 0.4 * math.hypot(x4 - x3, y4 - y3)
        return [_outline([R(pt["p4"]), R((x4, y4 - 1.2 * r))]),
                _angle(R(pt["p4"]), r, min(down, side), max(down, side), f"pole angle = {p['pole_angle']:g}°")]
    if key == "coil_width":
        return [_lin(R(pt["c2"]), R(pt["c3"]), _mm("coil width", p["coil_width"]))]
    if key == "coil_depth":
        return [_lin(R(pt["c1"]), R(pt["c2"]), _mm("coil depth", p["coil_depth"]))]
    if key == "coil_clipping_mode":
        return _region(m.rotor.get("coil_left"), f"coil clipping: {p['coil_clipping_mode']}")
    if key in ("seperator_low", "seperator_up"):
        txt = f"separator: {p['seperator_low']:.0%} … {p['seperator_up']:.0%} of the coil flank"
        return _region(m.rotor.get("separator_left"), txt) + _region(m.rotor.get("separator_right"))
    return []


def _eesm_non_salient(m: Machine, key: str) -> list[Dim]:
    p = m.params
    fr = m.rotor_para.get("frame")
    if not fr:
        return []
    S = lambda q: _rot(q, math.degrees(fr["slot_angles"][0]))  # slot frame (+x) -> first slot
    _, x1, x2, x3 = fr["x"]
    y0, y1, y2, _ = fr["y"]
    r_out = p["r_out"]
    if key == "N_r_slots_per_pole":
        n = len(fr["slot_angles"])  # (an odd input is refused by the geometry: drawn as given)
        return _region(m.rotor.get("coil"), f"{n} rotor slots per pole")
    if key == "alpha_pole_head":
        pc, h = fr["pole_center"], fr["head"]  # (drawn as given: outside 10–70 % of the pitch the geometry refuses it)
        return [_angle((0, 0), 0.97 * r_out, pc - h / 2, pc + h / 2, f"pole head = {math.degrees(h):.1f}°")]
    if key == "B_r0":
        x = r_out - p["H_r0"] / 2
        return [_lin(S((x, -y0)), S((x, y0)), _mm("B_r0", p["B_r0"]))]
    if key == "H_r0":
        return [_lin(S((r_out, y0)), S((x1, y0)), _mm("H_r0", p["H_r0"]))]
    if key == "H_r1":
        return [_lin(S((x1, y1)), S((x2, y1)), _mm("H_r1", p["H_r1"]))]
    if key == "H_r2":
        return [_lin(S((x2, 0.0)), S((x3, 0.0)), _built("H_r2", x2 - x3, p["H_r2"]))]
    if key == "B_r2":
        x = (x2 + x3) / 2
        return [_lin(S((x, -y2)), S((x, y2)), _mm("B_r2", p["B_r2"]))]
    return []


def _synrm(m: Machine, key: str) -> list[Dim]:
    p = m.params
    fr = m.rotor_para.get("frame")
    if not fr:
        return []
    rot = math.radians(fr["rot_deg"])
    thd = rot + fr["pitch"] / 2  # d-axis of the first pole
    layers = fr["layers"]
    if key == "num_layers":
        return _region(m.rotor.get("barriers"), f"{p['num_layers']} flux barrier layer(s)")
    if key == "u_ratio":
        return _region(m.rotor.get("barriers"), f"U barriers, bottom width ratio {p['u_ratio']:g}")
    name, _, idx = key.partition("_")
    if not idx.isdigit() or int(idx) > len(layers):
        return []
    i = int(idx) - 1
    lay = layers[i]
    if name == "Distance":
        r0 = p["r_out"] if i == 0 else layers[i - 1]["r_inner"]
        return [_lin(_polar(r0, thd), _polar(lay["r_outer"], thd), _mm(f"distance {i + 1}", p[key]))]
    if name == "Dicke":
        return [_lin(_polar(lay["r_outer"], thd), _polar(lay["r_inner"], thd), _mm(f"thickness {i + 1}", p[key]))]
    if name == "Bridge":
        th = rot + lay["th_outer"]
        return [_lin(_polar(p["r_out"] - lay["bridge"], th), _polar(p["r_out"], th), _mm(f"bridge {i + 1}", p[key]))]
    if name in ("Magnet", "Web"):
        x, w = (lay["r_outer"] + lay["r_inner"]) / 2, p[key]
        what = "centre magnet" if name == "Magnet" else "centre web"
        if w <= 0:
            return [_callout(_polar(x, thd), f"layer {i + 1}: no {what}")]
        P = lambda q: _rot(q, math.degrees(thd))
        return [_lin(P((x, -w / 2)), P((x, w / 2)), _mm(f"{what} {i + 1}", w))]
    if name == "MagnetSide":
        w = p[key]
        r_s = (lay["r_outer"] + p["r_out"] - lay["bridge"]) / 2
        if w <= 0:
            return [_callout(_polar(r_s, rot + lay["th_outer"]), f"layer {i + 1}: no side magnets")]
        mags = union_magnets(m)
        return _region(mags, _mm(f"side magnets {i + 1}", w))
    return []


V_KEYS = ("alpha_v", "w_m", "h_m", "r_apex", "w_web", "w_bridge", "l_barrier", "l_barrier_in", "pocket_shape",
          "l_pocket")
_DOUBLE_V_DEFAULTS = DOUBLE_V_DEFAULTS


def _v_layer(m: Machine, key: str) -> list[Dim]:
    p = m.params
    if m.type_id == "ipmsm_double_v":
        base, layer = key[:-1], key[-1:]
        if base not in V_KEYS or layer not in ("1", "2"):
            return []
        v = {k: p.get(f"{k}{layer}", d) for k, d in _DOUBLE_V_DEFAULTS[int(layer)].items()}
        min_scale, sfx = 0.2, layer
    else:
        base, sfx, min_scale = key, "", 0.3
        if base not in V_KEYS:
            return []
        v = {k: p[k] for k in V_KEYS if k in p}
    pitch, rot = math.pi / p["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    return _v_dims(base, v, rot + pitch / 2, p["r_out"], sfx, min_scale)


def _v_dims(base: str, v: dict, pc: float, r_out: float, sfx: str = "", min_scale: float = 0.3) -> list[Dim]:
    """Dimensions of one V layer (``v`` = build_v_layer arguments) of the pole at angle ``pc``."""
    pts: dict = {}
    build_v_layer(r_out, **v, min_scale=min_scale, points=pts)
    P = lambda q: _rot(q, math.degrees(pc))  # pole frame (+x = pole centre line) -> first pole
    sym = lambda s: f"{s}{sfx}"
    p = {"r_out": r_out}
    if base == "alpha_v":
        g = pts["gamma"]
        return [_angle(P((v["r_apex"], 0.0)), 0.6 * v["w_m"], pc - g, pc + g, f"{sym('α_V')} = {v['alpha_v']:g}°")]
    if base == "w_m":  # shortened to keep the magnet below the outer bridge
        return [_lin(P(pts["p2"]), P(pts["p3"]), _built(sym("w_m"), math.dist(pts["p2"], pts["p3"]), v["w_m"]))]
    if base == "h_m":
        return [_lin(P(pts["p1"]), P(pts["p2"]), _mm(sym("h_m"), v["h_m"]))]
    if base == "r_apex":
        return [_radius(v["r_apex"], pc, _mm(sym("r_apex"), v["r_apex"]))]
    if base == "w_web":
        return [_lin(P((v["r_apex"], -v["w_web"] / 2)), P((v["r_apex"], v["w_web"] / 2)),
                     _mm(sym("w_web"), v["w_web"]))]
    if base == "w_bridge":  # a minimum: a short barrier leaves more iron
        tip = np.array(pts["tip"])
        out = tip * p["r_out"] / np.linalg.norm(tip)
        return [_lin(P(tip), P(out), _built(sym("w_bridge"), p["r_out"] - float(np.linalg.norm(tip)), v["w_bridge"],
                                            "min."))]
    if base == "l_barrier":  # ends at the outer bridge at the latest
        mid = (np.array(pts["p3"]) + np.array(pts["p4"])) / 2
        return [_lin(P(mid), P(pts["tip"]), _built(sym("l_barrier"), math.dist(mid, pts["tip"]), v["l_barrier"]))]
    if base == "l_barrier_in":
        return [_lin(P(pts["web"]), P(pts["p1"]), _mm(sym("l_barrier,in"), v["l_barrier_in"]))]
    if base == "l_pocket" and "pocket_start" in pts:
        return [_lin(P(pts["pocket_start"]), P(pts["pocket_end"]), _mm(sym("l_p"), v["l_pocket"]))]
    if base == "pocket_shape":
        text = ("rounded pocket, magnet centred" if v.get("pocket_shape") == "rounded"
                else "magnet with triangular end barriers")
        return [_callout(P(pts["p3"]), text)]
    return []


def _bar_dims(base: str, fr: dict, pc: float, r_out: float, sfx: str = "", given: dict | None = None) -> list[Dim]:
    """Dimensions of a flat (I) magnet with end pockets, ``fr`` = frame of ``bar_layer``; ``given``: the inputs
    (``w_m``, ``w_bridge``, ``l_barrier``) – shown in brackets where the construction had to change them."""
    P = lambda q: _rot(q, math.degrees(pc))
    x0, x1, hw, y0, tip = fr["x0"], fr["x1"], fr["hw"], fr["y0"], fr["tip"]
    given = given or {}
    if base == "r_m":
        return [_radius(x0, pc, _mm(f"r_m{sfx}", x0))]
    if base == "w_m":
        return [_lin(P((x1, -hw)), P((x1, hw)), _built(f"w_m{sfx}", 2 * hw, given.get("w_m")))]
    if base == "h_m":
        return [_lin(P((x0, hw)), P((x1, hw)), _mm(f"h_m{sfx}", x1 - x0))]
    if base == "w_web":
        if y0 <= 0:
            return [_callout(P(((x0 + x1) / 2, 0.0)), "one magnet piece (no centre web)")]
        return [_lin(P((x0, -y0)), P((x0, y0)), _mm("w_web", 2 * y0))]
    if base == "w_bridge":
        out = np.array(tip) * r_out / math.hypot(*tip)
        return [_lin(P(tip), P(out), _built("w_bridge", r_out - math.hypot(*tip), given.get("w_bridge"), "min."))]
    if base == "l_barrier":  # the pocket's reach beyond the magnet end, across the pole axis
        return [_outline([P((x1, hw)), P((tip[0], hw))]),
                _lin(P((tip[0], hw)), P(tip), _built(f"l_barrier{sfx}", tip[1] - hw, given.get("l_barrier")))]
    return []


def _ipm_bar(m: Machine, key: str) -> list[Dim]:
    fr = m.rotor_para.get("frame")
    if not fr:
        return []
    return _bar_dims(key, fr, math.radians(fr["rot_deg"]), m.params["r_out"], given=m.params)


_DELTA_V = {"alpha_v": "alpha_v", "w_m_v": "w_m", "h_m_v": "h_m", "r_apex": "r_apex", "w_web": "w_web",
            "l_barrier_v": "l_barrier", "l_barrier_in": "l_barrier_in"}
_DELTA_BAR = {"r_m_i": "r_m", "w_m_i": "w_m", "h_m_i": "h_m", "l_barrier_i": "l_barrier", "w_bridge": "w_bridge"}


def _ipm_delta(m: Machine, key: str) -> list[Dim]:
    p, fr = m.params, m.rotor_para.get("frame")
    if not fr:
        return []
    pc = math.radians(fr["rot_deg"])
    if key in _DELTA_V:
        v = {"alpha_v": p["alpha_v"], "w_m": p["w_m_v"], "h_m": p["h_m_v"], "r_apex": p["r_apex"],
             "w_web": p["w_web"], "w_bridge": p["w_bridge"], "l_barrier": p["l_barrier_v"],
             "l_barrier_in": p["l_barrier_in"]}
        return _v_dims(_DELTA_V[key], v, pc, p["r_out"], " (V)")
    if key in _DELTA_BAR:
        given = {"w_m": p["w_m_i"], "w_bridge": p["w_bridge"], "l_barrier": p["l_barrier_i"]}
        return _bar_dims(_DELTA_BAR[key], fr, pc, p["r_out"], " (bar)", given)
    return []


def _bar_pm(m: Machine, key: str) -> list[Dim]:
    """Flat bar magnets on seats milled into the back iron."""
    p = m.params
    pitch, rot = math.pi / p["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    pc, h, w = rot + pitch / 2, p["magnet_thickness"], p["w_m"]
    a = m.rotor_para["parameters"]["seat_distance"]
    c, s = math.cos(pc), math.sin(pc)
    to = lambda x, y: (x * c - y * s, x * s + y * c)  # pole frame -> machine
    if key == "r_iron_out":
        return [_radius(p["r_iron_out"], rot + 0.85 * pitch, _mm("r_iron_out", p["r_iron_out"]))]
    if key == "magnet_thickness":
        return [_lin(to(a, 0.0), to(a + h, 0.0), _mm("h_m", h))]
    if key == "w_m":
        r_c = math.hypot(a + h, w / 2)
        return [_lin(to(a + h, -w / 2), to(a + h, w / 2), _mm("w_m", w)),
                _radius(r_c, pc + math.atan2(w / 2, a + h), f"r at the magnet corners = {r_c:.2f} mm (smallest gap)")]
    return []


def _surface_pm(m: Machine, key: str) -> list[Dim]:
    """Inset, consequent-pole, Halbach and bread-loaf rotors (magnets on the rotor surface)."""
    p = m.params
    pitch, rot = math.pi / p["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    pc, r_out, h = rot + pitch / 2, p["r_out"], p["magnet_thickness"]
    if key == "r_iron_out":
        return [_radius(p["r_iron_out"], rot + 0.8 * pitch, _mm("r_iron_out", p["r_iron_out"]))]
    if key == "magnet_thickness":
        return [_lin(_polar(r_out - h, pc), _polar(r_out, pc), _mm("h_m", h))]
    if key == "alpha_m":
        hs = p["alpha_m"] * pitch / 2
        return [_angle((0, 0), r_out - h / 2, pc - hs, pc + hs,
                       f"α_m = {p['alpha_m']:g} (magnet arc {math.degrees(2 * hs):.1f}°)")]
    if key == "alpha_iron":
        hi, pc2 = p["alpha_iron"] * pitch / 2, pc + pitch
        return [_angle((0, 0), r_out - h / 2, pc2 - hi, pc2 + hi,
                       f"α_Fe = {p['alpha_iron']:g} (iron pole arc {math.degrees(2 * hi):.1f}°)")]
    if key == "loaf_ratio":
        R_l = p["loaf_ratio"] * r_out
        return [_radius(R_l, pc, f"loaf radius = {R_l:.1f} mm ({p['loaf_ratio']:g}·r_out)",
                        center=_polar(r_out - R_l, pc))]
    if key == "segments":
        return _region(union_magnets(m), f"Halbach: {int(p['segments'])} segments per pole")
    if key == "halbach_main":
        from .geometry.rotors.extra import halbach_main_ratio

        hm = halbach_main_ratio(p) * pitch / 2
        return [_angle((0, 0), r_out - h / 2, pc - hm, pc + hm,
                       f"α_main = {halbach_main_ratio(p):g} (main magnet {math.degrees(2 * hm):.1f}°)")]
    if key in ("halbach_mode", "halbach_layout", "halbach_angles", "halbach_side_angle"):
        from .geometry.rotors.extra import halbach_text

        return _region(union_magnets(m), halbach_text(p))
    return []


def union_magnets(m: Machine):
    from shapely.ops import unary_union

    return unary_union([g for k in ("magnets_north", "magnets_south") if (g := m.rotor.get(k)) is not None])


def _salient_reluctance(m: Machine, key: str) -> list[Dim]:
    p = m.params
    pitch, rot = math.pi / p["Zp"], math.radians(m.view.get("rotate_rotor_deg", 0.0))
    pc, r_out, depth = rot + pitch / 2, p["r_out"], p["notch_depth"]
    if key == "alpha_p":
        hn = (1 - p["alpha_p"]) * pitch / 2
        return [_angle((0, 0), r_out - depth / 2, pc - hn, pc + hn,
                       f"iron pole arc α_p = {p['alpha_p']:g} (cut-out {math.degrees(2 * hn):.1f}°)")]
    if key == "notch_depth":
        return [_lin(_polar(r_out - depth, pc), _polar(r_out, pc), _mm("cut-out depth", depth))]
    return []


def _spoke(m: Machine, key: str) -> list[Dim]:
    p = m.params
    par = m.rotor_para["parameters"]
    r_out, r_in = p["r_out"], p["r_in"]
    r_start, r_end = par["r_mag_start"], par["r_mag_end"]
    hw, wn, dn = p["w_m"] / 2, p["w_notch"], p["d_notch"]
    S = lambda q: _rot(q, m.view.get("rotate_rotor_deg", 0.0))  # first spoke along +x
    y = hw / 2
    if key == "w_m":
        x = (r_start + r_end) / 2
        return [_lin(S((x, -hw)), S((x, hw)), _mm("w_m", p["w_m"]))]
    if key == "l_m":  # shortened to keep the outer bridge
        return [_lin(S((r_start, y)), S((r_end, y)), _built("l_m", r_end - r_start, p["l_m"]))]
    if key == "w_bridge_in":
        return [_lin(S((r_in, y)), S((r_start, y)), _mm("w_bridge,in", p["w_bridge_in"]))]
    if key == "w_bridge_out":
        top = r_out - dn if dn > 0 and wn > 0 else r_out  # a minimum: a shorter magnet leaves more iron
        return [_lin(S((r_end, y)), S((top, y)), _built("w_bridge,out", top - r_end, p["w_bridge_out"], "min."))]
    if key == "w_notch":
        x = r_out - dn / 2
        return [_lin(S((x, -wn / 2)), S((x, wn / 2)), _mm("w_notch", wn))]
    if key == "d_notch":
        return [_lin(S((r_out - dn, wn / 2)), S((r_out, wn / 2)), _mm("d_notch", dn))]
    return []


def region_dims(m: Machine, regions, text: str = "") -> list[Dim]:
    """Highlight of machine components: ``regions`` = (``"stator" | "rotor" | "airgap"``, polygon key)."""
    from shapely.ops import unary_union

    geoms = []
    for part, key in regions:
        g = m.airgap if part == "airgap" else (m.stator if part == "stator" else m.rotor).get(key)
        if g is not None and not g.is_empty:
            geoms.append(g)
    return _region(unary_union(geoms), text) if geoms else []


_ROTOR = {"eesm": _eesm, "eesm_non_salient": _eesm_non_salient, "synrm": _synrm, "spmsm": _spmsm,
          "ipmsm_v": _v_layer, "ipmsm_double_v": _v_layer, "ipmsm_spoke": _spoke,
          "spmsm_loaf": _surface_pm, "spmsm_bar": _bar_pm, "spmsm_inset": _surface_pm, "spmsm_cp": _surface_pm, "spmsm_halbach": _surface_pm,
          "ipmsm_i": _ipm_bar, "ipmsm_delta": _ipm_delta,
          "synrm_arc": _synrm, "synrm_u": _synrm, "synrm_flat": _synrm, "pmasynrm": _synrm, "pmasynrm_u": _synrm,
          "synrm_salient": _salient_reluctance}


def _from_specs(specs: list[dict]) -> list[Dim]:
    """Dimensions a rotor builder described itself (``rotor_para["dims"]``, outer rotors)."""
    return [Dim(**spec) for spec in specs]


def _inner_rotor(m: Machine, key: str) -> list[Dim]:
    if key in ("r_in", "r_out", "r_bore"):
        return _rotor_radii(m, key, m.params["r_out"])
    from .geometry.catalog import HESM_BASE

    return _ROTOR.get(HESM_BASE.get(m.type_id, m.type_id), lambda *_: [])(m, key)  # HESM: its EESM rotor


def _cutout_corners(m: Machine, key: str) -> list[Dim]:
    """Corner radius r_c of the rotor cut-outs: the cut-outs it rounds (``o_r_fillet``: those of the outer rotor of a
    double-rotor machine)."""
    from .geometry.shapes import regions, union

    r = float(m.params.get(key, 0.0) or 0.0)
    cut = union(*(g for k, g in m.rotor.items() if k not in ("iron", "shaft", "bore") and g is not None))
    double = _arrangement(m) == "double"
    if double:  # inner rotor inside the bore, outer rotor outside the stator
        outer = key.startswith("o_")
        cut = union(*(q for q in regions(cut) if (max(math.hypot(x, y) for x, y in q.exterior.coords)
                                                    > m.params["R_out"]) == outer))
    text = f"cut-out corners rounded, r_c = {r:g} mm" if r > 0 else "r_c = 0: sharp cut-out corners"
    return _region(cut if not cut.is_empty else m.rotor.get("iron"), text)


def _sleeve(m: Machine, key: str) -> list[Dim]:
    """Rotor sleeve: the ring (or, without one, the rotor surface it would sit on) and its thickness t_sl."""
    from .geometry.catalog import MACHINE_TYPES
    from .geometry.rotors.sleeve import sleeve_thickness

    r = MACHINE_TYPES[m.type_id].outer_radius(m.params)
    th = math.radians(m.view.get("rotate_rotor_deg", 0.0)) + math.pi / (2 * m.params["Zp"])  # middle of the first pole
    g = m.rotor.get("sleeve")
    t = sleeve_thickness(m.params)
    if g is None or g.is_empty or not t:
        return [_radius(r, th, f"sleeve on r_out = {r:.2f} mm")]
    if key == "sleeve":
        return _region(g, f"rotor sleeve t_sl = {t:g} mm")
    return [_lin(_polar(r, th), _polar(r + t, th), _mm("t_sl", t))]


def _arrangement(m: Machine) -> str:
    from .geometry.catalog import MACHINE_TYPES

    return MACHINE_TYPES[m.type_id].arrangement


def dimensions(m: Machine, key: str) -> list[Dim]:
    """Dimensions illustrating the geometry parameter ``key`` (empty if there is nothing to show)."""
    from dataclasses import replace

    from .geometry.catalog import MACHINE_TYPES

    try:
        if key in STATOR_KEYS or key.removeprefix(OUTER_SLOT_PREFIX) in STATOR_KEYS and                 key.startswith(OUTER_SLOT_PREFIX):
            return _stator(m, key)
        mt = MACHINE_TYPES[m.type_id]
        if key.removeprefix("o_") == "r_fillet":
            return _cutout_corners(m, key)
        if key in ("sleeve", "sleeve_thickness") and mt.arrangement == "inner":
            return _sleeve(m, key)
        own = m.rotor_para.get("dims", {})
        if key in own:
            return _from_specs(own[key])
        if mt.arrangement == "double":  # inner rotor: dimensions of the inner-runner type
            return _inner_rotor(replace(m, type_id=mt.rotor_parts[0], rotor_para=m.rotor_para["inner"]), key)
        if mt.arrangement == "outer":
            return []
        return _inner_rotor(m, key)
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        return []  # incomplete parameters: no overlay rather than an error


# ---------------------------------------------------------------------- drawing
def line_color() -> str:
    """The colour of the dimensions on the present background."""
    import matplotlib

    return COLOR if matplotlib.colors.to_rgb(matplotlib.rcParams["text.color"])[0] < 0.5 else "#7FB2F0"


def _formula(text: str) -> str:
    """"H_s2 = 22 mm" with the index set as one."""
    import re

    return re.sub(r"^([^\W_]+)_(\w+)", lambda m: f"$\\mathregular{{{m.group(1)}_{{{m.group(2)}}}}}$", text)


def _text(ax: Axes, xy, text: str, direction, dist: float = 16.0, leader: bool = False):
    """Label next to ``xy``, pushed ``dist`` points along ``direction`` (screen space ~ data space); ``leader``: with a
    thin line to it. It stays inside the figure."""
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    d = d / n if n > 1e-12 else np.array([0.0, 1.0])
    fig = ax.figure
    dpi = fig.dpi or 100.0
    half = np.array([0.5 * (len(text) * 5.4 + 16), 11.0])  # half the size of the label [pt]
    at = np.asarray(ax.transData.transform(xy)) * 72.0 / dpi
    box = fig.get_size_inches() * 72.0
    pos = at + d * (dist + abs(d @ half))
    low, high = half + 4, box - half - 4
    if np.all(high > low) and np.all(np.isfinite(at)) and np.all((at >= 0) & (at <= box)):
        pos = np.clip(pos, low, high)
    color = line_color()
    return ax.annotate(_formula(text), xy=xy, xytext=tuple(pos - at), textcoords="offset points", ha="center",
                       va="center", fontsize=9, color="white" if color == COLOR else "#0F1728", fontweight="bold",
                       zorder=21, bbox={"boxstyle": "round,pad=0.45,rounding_size=0.25", "fc": color, "ec": "none"},
                       arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9, "shrinkA": 0, "shrinkB": 0}
                       if leader else None)


def _arrow(ax: Axes, start, end, style: str = "<|-|>"):
    return ax.annotate("", xy=end, xytext=start, zorder=20,
                       arrowprops={"arrowstyle": style, "color": line_color(), "lw": 1.3, "shrinkA": 0, "shrinkB": 0,
                                   "mutation_scale": 11})


def draw_dimensions(ax: Axes, dims: list[Dim]) -> list:
    """Draw ``dims`` on ``ax`` (on top of everything); returns the artists for later removal."""
    from .plotting import geometry_path

    out = []
    color = line_color()
    for d in dims:
        if d.kind == "linear":
            p1, p2 = np.asarray(d.p1), np.asarray(d.p2)
            mid = (p1 + p2) / 2
            t = p2 - p1
            normal = np.array([-t[1], t[0]])
            if normal @ mid < 0:  # label on the outer side
                normal = -normal
            if np.linalg.norm(t) > 1e-9:
                out.append(_arrow(ax, tuple(p1), tuple(p2)))
                xlim = ax.get_xlim()  # the ends of the dimension: short lines across it
                tick = normal / np.linalg.norm(normal) * 0.016 * abs(xlim[1] - xlim[0])
                for q in (p1, p2):
                    out += ax.plot(*np.array([q - tick, q + tick]).T, "-", color=color, lw=1.1, zorder=20)
            out.append(_text(ax, tuple(mid), d.text, normal if np.linalg.norm(t) > 1e-9 else mid, 44.0, leader=True))
        elif d.kind == "radius":
            out.append(_arrow(ax, d.center, d.p2, "-|>"))
            out += ax.plot(*d.center, "o", color=color, ms=3, zorder=20)
            out.append(_text(ax, d.p2, d.text, np.subtract(d.p2, d.center), 24.0, leader=True))
        elif d.kind == "angle":
            th = np.linspace(d.th1, d.th2, 60)
            cx, cy = d.center
            xs, ys = cx + d.r * np.cos(th), cy + d.r * np.sin(th)
            out += ax.plot(xs, ys, "-", color=color, lw=1.5, zorder=20)
            for t_ in (d.th1, d.th2):  # radial extension lines
                out += ax.plot([cx, cx + 1.08 * d.r * math.cos(t_)], [cy, cy + 1.08 * d.r * math.sin(t_)], "--",
                               color=color, lw=0.8, zorder=20)
            if len(xs) > 2 and abs(d.th2 - d.th1) > 1e-6:
                out.append(_arrow(ax, (xs[1], ys[1]), (xs[0], ys[0]), "-|>"))
                out.append(_arrow(ax, (xs[-2], ys[-2]), (xs[-1], ys[-1]), "-|>"))
            tm = (d.th1 + d.th2) / 2
            mid = (cx + d.r * math.cos(tm), cy + d.r * math.sin(tm))
            out.append(_text(ax, mid, d.text, (math.cos(tm), math.sin(tm))))
        elif d.kind == "outline":
            pts = np.asarray(d.path + (d.path[:1] if d.closed else []))
            out += ax.plot(pts[:, 0], pts[:, 1], "-", color=color, lw=2.2, zorder=20)
        elif d.kind == "region":
            path = geometry_path(d.geom)
            if path is not None:
                # spotlight: fade everything else (a clockwise frame with the region as a hole, nonzero
                # winding), keep the region in its own colours and outline it
                (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
                dx, dy = x1 - x0, y1 - y0
                x0, x1, y0, y1 = x0 - dx, x1 + dx, y0 - dy, y1 + dy
                frame = Path([(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)],
                             [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY])
                fade = PathPatch(Path.make_compound_path(frame, path), facecolor=ax.get_facecolor(), edgecolor="none",
                                 alpha=0.65, zorder=18)
                edge = PathPatch(path, facecolor="none", edgecolor=color, lw=1.8, zorder=19)
                for patch in (fade, edge):
                    ax.add_patch(patch)
                    out.append(patch)
        elif d.kind == "callout":
            out.append(_text(ax, d.p1, d.text, (1.0, 1.0), 26.0, leader=True))
    return out
