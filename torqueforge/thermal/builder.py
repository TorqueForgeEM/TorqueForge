"""The thermal network of a machine: the cross-section (FE-reduced or analytic) in axial slices, the axial paths of
every region, the end windings, the end spaces, the housing with its end caps, the bearings, the shaft and the
coolants.

Topology (inner rotor; an outer rotor has the stator on a stationary hub and the rotor surface at the ambient):

* per slice s: the region means (capacities), the ports; stator back – (contact gap) – housing / hub; stator bore –
  (air gap, Becker–Kaye) – rotor surface; rotor back – (contact gap) – shaft. The housing – (wall) – (h·A) – water
  jacket coolant (advection from slice to slice), housing – ambient (free / forced convection + radiation, fins).
* axially, every region is a chain of Mellor T-elements (half-slice resistances to the slice centre and the −R/6
  branch to the mean node, so the mean of a slice with its own losses is right); at the stack ends the winding goes
  on into the end windings, the laminations and the magnets end in their faces to the end space.
* per side (DE / NDE): end winding (its own T-element: mean excess Q·l/(6·k·A) over the slot exits), end-space air,
  end-winding – air (h = k1·(1 + k2·v^k3)), oil spray (h·A to the oil, advection), housing overhang, the end cap in
  concentric rings (radial conduction; inside to the end-space air, outside to the ambient), the bearing (its own
  d, D, B) between the shaft end and the innermost ring, shaft end.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import correlations as cr
from . import props
from .network import Network
from .section_fe import ROTOR_REGIONS

SIDES = ("DE", "NDE")


def _air_k(t: float = 80.0) -> float:
    return props.air(t).k


def _g_gap(k: float, area: float, gap_m: float) -> float:
    """Conductance of a thin contact gap of air [W/K] (gap 0: a perfect contact, 10⁶ W/(m²·K))."""
    return area * (k / gap_m if gap_m > 0 else 1e6)


def mechanical_losses(ts, speed_rpm: float) -> tuple[float, float]:
    """(bearing friction, windage) [W] at ``speed_rpm``: ∝ n and ∝ n³ from the values at the reference speed."""
    x = abs(speed_rpm) / max(float(ts.cool["th_n_ref"]), 1.0)
    return float(ts.cool["th_p_bearing"]) * x, float(ts.cool["th_p_windage"]) * x ** 3


def slot_area(sec, region: str) -> float:
    """Area of a region for its heat capacity and axial conduction [m²]: the region of the cross-section – the
    winding of meshed conductors (FE section) the slot area of the slot fill (copper and impregnation) whose
    properties the setup gives (:meth:`ThermalSetup.region_props`), its copper area being that of the cross-section."""
    a = sec.areas[region]
    if region == "winding":
        a *= float((getattr(sec, "conductors", None) or {}).get("area_factor", 1.0))
    return a


def bearing_inputs(cool: dict, side: str) -> tuple[float, float, float]:
    """(bore d, outer diameter D, width B) [mm] of the Geometry › Thermal tab for one side (0: automatic); the NDE
    bearing is the DE one while "NDE bearing like the DE bearing" is ticked."""
    s = "de" if side == "DE" or bool(cool.get("th_b_same", True)) else "nde"
    return tuple(float(cool.get(f"th_b_{k}_{s}", 0.0) or 0.0) for k in ("d", "od", "w"))


def frame_dims(ts) -> dict:
    """Dimensions of the housing (an outer rotor: the stationary hub inside the stator), the end caps, the shaft
    ends and the bearings [m] – of the network and of the 3D view.

    ``bearings[side]``: ``r_seat`` (half the bore d, 0 = the shaft radius), ``r_out`` (half the outer diameter D,
    0 = 1.8·d, about a series 62..), ``w`` (width B, 0 = 0.3·d, at least 10 mm). ``rings[side]``: the radii of the
    concentric rings of that end cap, from the bearing seat r_out to the housing inner radius, where the end cap
    meets the housing wall (equal radial widths, ``th_ec_rings`` rings); the outermost ring also holds the rim under
    the wall (to the housing outer radius). ``notes``: inputs that had to be limited (a seat larger than the shaft, a bearing
    that does not fit into the end cap)."""
    h_ho = float(ts.cool["th_h_thick"]) * 1e-3
    if not ts.outer_rotor:  # housing around the stator
        r_hous_in = ts.r_stator_back
        r_hous_out = r_hous_in + h_ho
        r_shaft = ts.r_rotor_back
        r_bore = ts.r_shaft_bore
    else:  # stationary hub inside the stator (its "housing"); the end discs reach the rotor outer radius
        r_hous_out = ts.r_stator_back
        r_hous_in = max(r_hous_out - h_ho, 0.3 * r_hous_out)
        r_shaft = max(0.5 * r_hous_in, 5e-3)
        r_bore = 0.0
    notes: list[str] = []
    bearings, rings = {}, {}
    n_rings = max(1, int(ts.cool.get("th_ec_rings", 1) or 1))
    for side in SIDES:
        d_in, od_in, w_in = bearing_inputs(ts.cool, side)
        r_seat = d_in / 2e3 if d_in > 0 else r_shaft
        if r_seat > r_shaft * (1 + 1e-9):
            notes.append(f"{side} bearing: bore {d_in:g} mm larger than the shaft ({2e3 * r_shaft:.1f} mm) – "
                         "the shaft diameter is used.")
            r_seat = r_shaft
        lo = r_bore + 1e-3 if r_bore > 0 else 1e-3
        if r_seat < lo:
            notes.append(f"{side} bearing: bore {d_in:g} mm too small for the shaft – {2e3 * lo:.1f} mm is used.")
            r_seat = lo
        r_out = od_in / 2e3 if od_in > 0 else 1.8 * r_seat
        if r_out <= r_seat + 1e-3:
            notes.append(f"{side} bearing: outer diameter {od_in:g} mm not larger than the bore – "
                         f"{2e3 * (r_seat + 1e-3):.1f} mm is used.")
            r_out = r_seat + 1e-3
        r_max = 0.95 * r_hous_in
        if r_out > r_max:
            if od_in > 0:
                notes.append(f"{side} bearing: outer diameter {od_in:g} mm does not fit into the end cap – "
                             f"{2e3 * r_max:.1f} mm is used.")
            r_out = max(r_max, r_seat + 1e-3)
        w = w_in * 1e-3 if w_in > 0 else max(0.6 * r_seat, 10e-3)
        bearings[side] = {"r_seat": r_seat, "r_out": r_out, "w": w}
        rings[side] = [float(r) for r in np.linspace(r_out, r_hous_in, n_rings + 1)]
    return {"r_hous_in": r_hous_in, "r_hous_out": r_hous_out, "r_shaft": r_shaft, "r_bore": r_bore,
            "t_ec": float(ts.cool["th_endcap"]) * 1e-3, "l_oh": ts.housing_overhang, "bearings": bearings,
            "rings": rings, "notes": notes}


def ring_nodes(side: str, n: int) -> list[str]:
    """Node names of the rings of an end cap (inside out)."""
    return [f"end_cap.{side}.{k}" for k in range(n)]


def build(ts, sec, blocks, speed_rpm: float, losses: dict, temps: dict | None = None,
          coupling: str = "standard", slices: int | None = None,
          cu_excess: np.ndarray | None = None) -> tuple[Network, dict]:
    """The network at one operating condition; ``temps`` (a previous solution) sets the temperature-dependent
    heat-transfer coefficients (free convection, radiation, fluid properties). Returns ``(network, info)``."""
    temps = temps or {}
    n_sl = int(slices or ts.ana.get("th_slices", 4) or 1)
    n_sl = max(1, n_sl)
    L = ts.L
    ls = L / n_sl
    net = Network()
    info: dict = {"slices": n_sl}
    t_amb = float(ts.cool["th_ambient"])
    tg = lambda name, default: float(temps.get(name, default))
    omega = abs(speed_rpm) * 2 * math.pi / 60
    regions = list(sec.regions)
    ports = list(sec.ports)

    # ----------------------------------------------------------------- losses of the regions (full machine)
    l_act, l_end = L, max(ts.l_end, 0.0)
    share_act = l_act / (l_act + l_end) if l_act + l_end > 0 else 1.0
    lf_act, lf_end = L, max(ts.l_end_field, 0.0)
    share_act_f = lf_act / (lf_act + lf_end) if lf_act + lf_end > 0 else 1.0
    p_reg = {"stator_yoke": losses.get("p_fe_yoke", 0.0), "stator_teeth": losses.get("p_fe_teeth", 0.0),
             "rotor_iron": losses.get("p_fe_rot", 0.0), "magnets": losses.get("p_pm", 0.0),
             "sleeve": losses.get("p_sleeve", 0.0), "separator": losses.get("p_wedge", 0.0), "wedge": 0.0}
    p_bear, p_wind = mechanical_losses(ts, speed_rpm)
    info["p_bearing"], info["p_windage"] = p_bear, p_wind

    def copper(node: str, p_ref: float, alpha: float, t_ref: float, ctrl: str | None = None) -> None:
        """A copper loss p_ref at t_ref with R(T) of the temperature of ``ctrl`` (default: the node itself)."""
        if p_ref == 0:
            return
        if coupling == "one_way":
            net.source(node, p_ref)
        elif ctrl is None or ctrl == node:
            net.linear_source(node, p_ref, alpha, t_ref)
        else:
            net.controlled_source(node, ctrl, p_ref, alpha, t_ref)

    # the stator copper: the AC excess (p_cu_ac, within p_cu) belongs to the active part; the rest (DC) is shared by
    # the active part and the end windings by their lengths
    p_cu = losses.get("p_cu", 0.0)
    p_ac = min(max(float(losses.get("p_cu_ac", 0.0) or 0.0), 0.0), max(p_cu, 0.0))
    p_cu_act = (p_cu - p_ac) * share_act + p_ac
    p_cu_end = (p_cu - p_ac) * (1 - share_act)
    # the AC excess among the meshed conductors (FE patterns of the conductor classes): the heat a class takes
    # beyond its copper share moves from the uniform winding heat to it – sources at the regions and ports
    pat = getattr(sec, "patterns", None) or {}
    moved = None
    if pat and cu_excess is not None and p_ac > 0 and "winding" in regions:
        moved = p_ac / n_sl * (np.asarray(cu_excess, float) - np.asarray(pat["area_share"], float))  # (C,) [W]
        info["cu_pattern"] = {"moved": moved, "alpha": ts.alpha_cu, "t_ref": ts.t_cu_ref, "one_way": coupling == "one_way"}

    # ----------------------------------------------------------------- slices: cross-section
    for s in range(n_sl):
        names = [f"{r}.{s}" for r in regions] + [f"{p}.{s}" for p in ports]
        for r in regions:
            rho_cp, _ = ts.region_props(r)
            net.node(f"{r}.{s}", rho_cp * slot_area(sec, r) * ls, group=r)
        for p in ports:
            net.node(f"{p}.{s}", 0.0, group="port")
        if sec.G.size:
            net.block(names, sec.G * ls, "cross-section (FE)")
        else:
            for bn, g in blocks:
                net.block([f"{b}.{s}" for b in bn], g * ls, "cross-section (analytic)")
                for b in bn:
                    if b not in regions and b not in ports:
                        net.node(f"{b}.{s}", 0.0, group="internal")
        for r in regions:
            if r in ("winding", "field"):
                continue
            if p_reg.get(r, 0.0):
                net.source(f"{r}.{s}", p_reg[r] / n_sl)
        if "winding" in regions:
            copper(f"winding.{s}", p_cu_act / n_sl, ts.alpha_cu, ts.t_cu_ref)
            if moved is not None:
                for k, p_eq in enumerate(moved @ np.asarray(pat["e"])):
                    copper(names[k], float(p_eq), ts.alpha_cu, ts.t_cu_ref, ctrl=f"winding.{s}")
        if "field" in regions:
            copper(f"field.{s}", losses.get("p_field", 0.0) * share_act_f / n_sl, ts.alpha_field, ts.t_field_ref)

    # ----------------------------------------------------------------- axial chains (Mellor T per slice)
    ends: dict[str, tuple[str, str, float]] = {}  # region -> (DE end node, NDE end node, axial R of a half slice)
    for r in regions:
        _, k_ax = ts.region_props(r)
        area = slot_area(sec, r)
        if area <= 0 or k_ax <= 0:
            continue
        r_slice = ls / (k_ax * area)
        for s in range(n_sl):
            c = net.node(f"{r}.{s}.c", 0.0, group="internal")
            net.link(f"{r}.{s}", c, -6.0 / r_slice, "axial T (−R/6)")
            if s > 0:
                net.resistance(f"{r}.{s - 1}.c", c, r_slice, "axial")
        de = net.node(f"{r}.DE", 0.0, group="internal")
        nde = net.node(f"{r}.NDE", 0.0, group="internal")
        net.resistance(f"{r}.0.c", de, r_slice / 2, "axial (end)")
        net.resistance(f"{r}.{n_sl - 1}.c", nde, r_slice / 2, "axial (end)")
        ends[r] = (de, nde, r_slice / 2)

    # ----------------------------------------------------------------- air gap
    if "stator_gap" in ports and "rotor_gap" in ports:
        gap = abs(ts.r_bore - ts.r_rotor_gap)
        r_in, r_out = sorted((ts.r_bore, ts.r_rotor_gap))
        t_gap = 0.5 * (tg("stator_gap.0", 80.0) + tg("rotor_gap.0", 80.0))
        k_eff, gi = cr.airgap_k_eff(omega, min(ts.r_bore, ts.r_rotor_gap) if not ts.outer_rotor else ts.r_bore,
                                    gap, t_gap, float(ts.cool["th_gap_factor"]))
        info["air_gap"] = gi | {"k_eff": k_eff}
        g_gap = 2 * math.pi * ls * k_eff / math.log(r_out / r_in)
        for s in range(n_sl):
            net.link(f"stator_gap.{s}", f"rotor_gap.{s}", g_gap, "air gap")
            if p_wind:
                net.source(f"stator_gap.{s}", 0.25 * p_wind / n_sl)
                net.source(f"rotor_gap.{s}", 0.25 * p_wind / n_sl)

    # ----------------------------------------------------------------- end spaces, end windings
    k1, k2, k3 = ts.end_space_coefficients()
    r_tip = max(ts.r_rotor_gap, ts.r_bore) if ts.outer_rotor else ts.r_rotor_gap
    v_es = float(ts.cool["th_es_vfactor"]) * omega * r_tip
    h_es = cr.end_space_h(v_es, k1, k2, k3)
    f_es = {k: float(ts.cool[f"th_es_f_{k}"]) for k in ("ew", "field", "rotor", "frame")}
    if not any(f_es.values()):
        raise ValueError("End space: every factor on h is 0 – the end-space air would touch nothing")
    info["end_space"] = {"v": v_es, "h": h_es, "factors": f_es}
    oil = bool(ts.cool["th_oil"])
    hs = ts.housing
    fd = frame_dims(ts)
    t_ec, l_oh = fd["t_ec"], fd["l_oh"]
    r_hous_in, r_hous_out, r_shaft = fd["r_hous_in"], fd["r_hous_out"], fd["r_shaft"]
    a_ring = math.pi * (r_hous_out ** 2 - r_hous_in ** 2)
    a_shaft = math.pi * (r_shaft ** 2 - ts.r_shaft_bore ** 2)
    k_sh = props.SHAFT_STEEL.k
    gap_b = float(ts.cool["th_gap_bearing"]) * 1e-3 / 2  # half the equivalent gap at each ring
    info["frame"] = {"bearings": fd["bearings"], "rings": fd["rings"], "notes": fd["notes"]}
    # end winding geometry
    a_coil = slot_area(sec, "winding") if "winding" in sec.areas else 0.0
    ew_ax = ts.ew_overhang
    r_sm = ts.r_slot_mid
    h_ew = max(ts.slot_depth, 1e-3)
    a_ew = float(ts.cool["th_ew_surface"]) * (2 * (2 * math.pi * r_sm * ew_ax) + 2 * math.pi * r_sm * h_ew)
    info["end_winding"] = {"overhang": ew_ax, "surface": a_ew, "length": ts.l_end}
    for side in SIDES:
        es = net.node(f"air.{side}", 0.0, group="end space")
        if p_wind:
            net.source(es, 0.25 * p_wind)
        # end winding
        if "winding" in regions and a_coil > 0:
            rho_cp, k_ax = ts.region_props("winding")
            vol = a_coil * ts.l_end
            ew = net.node(f"end_winding.{side}", rho_cp * vol, group="end winding")
            ewc = net.node(f"end_winding.{side}.c", 0.0, group="internal")
            if ts.l_end > 0:
                net.resistance(ewc, ends["winding"][0 if side == "DE" else 1], ts.l_end / (2 * k_ax * a_coil),
                               "end winding – slot exit")
                net.link(ew, ewc, -3 * k_ax * a_coil / ts.l_end, "end winding T (−R/3)")
            else:
                net.resistance(ewc, ends["winding"][0 if side == "DE" else 1], 1e-6)
                net.resistance(ew, ewc, 1e-6)
            copper(ew, p_cu_end / 2, ts.alpha_cu, ts.t_cu_ref)
            net.link(ew, es, f_es["ew"] * h_es * a_ew, "end winding – end-space air")
            if oil:
                fl = props.fluid(ts.cool["th_oil_fluid"], float(ts.cool["th_oil_inlet"]))
                mcp = float(ts.cool["th_oil_flow"]) / 60e3 * fl.rho * fl.cp / 2
                oin = net.fixed(f"oil inlet.{side}", float(ts.cool["th_oil_inlet"]))
                on = net.node(f"oil.{side}", 0.0, group="coolant")
                net.flow(oin, on, mcp, "oil")
                net.link(ew, on, float(ts.cool["th_oil_h"]) * float(ts.cool["th_oil_wet"]) * a_ew, "oil spray")
        # field end windings
        if "field" in regions and sec.areas.get("field", 0) > 0 and ts.l_end_field > 0:
            rho_cp, k_ax = ts.region_props("field")
            af = sec.areas["field"]
            few = net.node(f"field_end.{side}", rho_cp * af * ts.l_end_field, group="field end winding")
            fc = net.node(f"field_end.{side}.c", 0.0, group="internal")
            net.resistance(fc, ends["field"][0 if side == "DE" else 1], ts.l_end_field / (2 * k_ax * af))
            net.link(few, fc, -3 * k_ax * af / ts.l_end_field, "field end T (−R/3)")
            copper(few, losses.get("p_field", 0.0) * (1 - share_act_f) / 2, ts.alpha_field, ts.t_field_ref)
            a_few = 2 * math.sqrt(af / max(ts.poles * 2, 1)) * ts.poles * 2 * (2 * ts.l_end_field)
            net.link(few, es, f_es["field"] * h_es * max(a_few, 1e-6), "field end winding – end-space air")
        elif "field" in ends:  # no end winding length: the field coil ends in its face
            r_ = ends["field"][2]
            ha = f_es["field"] * h_es * sec.areas["field"]
            net.link(ends["field"][0 if side == "DE" else 1], es, ha / (1.0 + r_ * ha), "field face")
        # faces of the laminations, magnets, wedges, sleeve, separators
        for r in regions:
            if r in ("winding", "field") or r not in ends:
                continue
            node = ends[r][0 if side == "DE" else 1]
            f = f_es["rotor" if r in ROTOR_REGIONS else "frame"]
            net.link(node, es, f * h_es * sec.areas[r], f"{r} face – end-space air")
        # housing overhang, end cap, bearing, shaft end
        fr = net.node(f"frame.{side}", hs.rho_cp * a_ring * l_oh, group="housing")
        net.link(fr, es, f_es["frame"] * h_es * 2 * math.pi * r_hous_in * l_oh, "housing inside – end-space air")
        bg = fd["bearings"][side]
        r_seat, r_bo, w_b = bg["r_seat"], bg["r_out"], bg["w"]
        # shaft end: the full shaft over the overhang, the bearing seat (d) through the end cap
        a_seat = math.pi * max(r_seat ** 2 - fd["r_bore"] ** 2, 0.0)
        sh = net.node(f"shaft.{side}", props.SHAFT_STEEL.rho_cp * (a_shaft * l_oh + a_seat * t_ec), group="shaft")
        net.link(sh, es, f_es["rotor"] * h_es * 2 * math.pi * r_shaft * l_oh, "shaft – end-space air")
        bn = net.node(f"bearing.{side}", props.SHAFT_STEEL.rho_cp * math.pi * (r_bo ** 2 - r_seat ** 2) * w_b,
                      group="bearing")
        net.link(sh, bn, _g_gap(_air_k(), 2 * math.pi * r_seat * w_b, gap_b), "shaft – bearing")
        if p_bear:
            net.source(bn, 0.5 * p_bear)
        # end cap: concentric rings (bearing seat … housing inner radius), each node at the radius that halves the
        # radial resistance of its ring (√(r_k·r_k+1)): the radial pieces add up to ln(r_hous_in/r_bo)/(2π·k·t)
        # for any number of rings. Inside face to the end-space air, outside to the ambient; the outermost ring holds
        # the rim under the housing wall, the innermost the bearing cover (outside).
        edges = fd["rings"][side]
        names = ring_nodes(side, len(edges) - 1)
        g_rad = 2 * math.pi * hs.k * t_ec
        rho = [math.sqrt(a * b) for a, b in itertools.pairwise(edges)]
        last = len(names) - 1
        for k, (name, r0, r1) in enumerate(zip(names, edges[:-1], edges[1:], strict=True)):
            r1_full = r_hous_out if k == last else r1
            net.node(name, hs.rho_cp * math.pi * (r1_full ** 2 - r0 ** 2) * t_ec, group="housing")
            a_in = math.pi * (r1 ** 2 - (r_seat if k == 0 else r0) ** 2)
            net.link(name, es, f_es["frame"] * h_es * a_in, "end cap inside – end-space air")
            a_out = math.pi * (r1_full ** 2 - (0.0 if k == 0 else r0 ** 2))
            _ambient(net, ts, name, a_out, "plate", 2 * r_hous_out, temps, t_amb, f"end cap {side}")
            if k > 0:
                net.resistance(names[k - 1], name, math.log(rho[k] / rho[k - 1]) / g_rad, "end cap radial")
        net.resistance(bn, names[0], 1.0 / _g_gap(_air_k(), 2 * math.pi * r_bo * w_b, gap_b)
                       + math.log(rho[0] / r_bo) / g_rad, "bearing – end cap")
        # the outermost ring to the housing: radially to the inner wall, then axially through the wall into the
        # overhang
        net.resistance(names[-1], fr, (l_oh / 2 + t_ec / 2) / (hs.k * a_ring)
                       + math.log(r_hous_in / rho[-1]) / g_rad, "housing – end cap")
        # overhang to the ambient
        _ambient(net, ts, fr, 2 * math.pi * r_hous_out * l_oh, "cylinder", 2 * r_hous_out, temps, t_amb,
                 f"housing overhang {side}")

    # ----------------------------------------------------------------- housing / hub and water jacket per slice
    jacket = bool(ts.cool["th_jacket"])
    for s in range(n_sl):
        hn = net.node(f"housing.{s}", hs.rho_cp * a_ring * ls, group="housing")
        a_back = 2 * math.pi * ts.r_stator_back * ls
        net.link(f"stator_back.{s}", hn, _g_gap(_air_k(), a_back, float(ts.cool["th_gap_housing"]) * 1e-3),
                 "stator – housing contact")
        if s > 0:
            net.resistance(f"housing.{s - 1}", hn, ls / (hs.k * a_ring), "housing axial")
        if not ts.outer_rotor:
            _ambient(net, ts, hn, 2 * math.pi * r_hous_out * ls, "cylinder", 2 * r_hous_out, temps, t_amb,
                     "housing")
    net.resistance("housing.0", "frame.DE", (ls / 2 + l_oh / 2) / (hs.k * a_ring), "housing – overhang")
    net.resistance(f"housing.{n_sl - 1}", "frame.NDE", (ls / 2 + l_oh / 2) / (hs.k * a_ring), "housing – overhang")
    if jacket:
        info["jacket"] = _jacket(net, ts, n_sl, ls, temps)
    # ----------------------------------------------------------------- shaft (inner rotor) / rotor back (outer)
    for s in range(n_sl):
        if not ts.outer_rotor:
            sn = net.node(f"shaft.{s}", props.SHAFT_STEEL.rho_cp * a_shaft * ls, group="shaft")
            net.link(f"rotor_back.{s}", sn, _g_gap(_air_k(), 2 * math.pi * r_shaft * ls,
                                                    float(ts.cool["th_gap_shaft"]) * 1e-3), "rotor – shaft contact")
            if s > 0:
                net.resistance(f"shaft.{s - 1}", sn, ls / (k_sh * a_shaft), "shaft axial")
        else:  # the outer rotor surface rotates in the ambient air
            if ts.cool["th_air"] != "none":
                d = 2 * ts.r_rotor_back
                t_s = tg(f"rotor_back.{s}", t_amb + 30)
                h = cr.rotating_cylinder_h(omega, d, 0.5 * (t_s + t_amb)) + cr.radiation_h(
                    float(ts.cool["th_emissivity"]), t_s, t_amb)
                net.fixed("ambient", t_amb)
                net.link(f"rotor_back.{s}", "ambient", h * math.pi * d * ls, "rotor surface – ambient")
    if not ts.outer_rotor:
        net.resistance("shaft.0", "shaft.DE", (ls / 2 + (l_oh + t_ec) / 2) / (k_sh * a_shaft), "shaft axial (end)")
        net.resistance(f"shaft.{n_sl - 1}", "shaft.NDE", (ls / 2 + (l_oh + t_ec) / 2) / (k_sh * a_shaft),
                       "shaft axial (end)")
        if ts.cool["th_shaft_cool"]:
            info["shaft_cooling"] = _shaft_cooling(net, ts, n_sl, ls, r_shaft, temps)
    else:  # the hub of an outer-rotor machine: the stator back is its "housing"; it ends in the shaft ends
        net.resistance("housing.0", "shaft.DE", 1e-3)
        net.resistance(f"housing.{n_sl - 1}", "shaft.NDE", 1e-3)
    info["losses"] = {"copper (active)": losses.get("p_cu", 0.0) * share_act,
                      "copper (end windings)": losses.get("p_cu", 0.0) * (1 - share_act),
                      "field copper": losses.get("p_field", 0.0), **{k: v for k, v in p_reg.items() if v},
                      "bearings": p_bear, "windage": p_wind}
    return net, info


def _ambient(net: Network, ts, node: str, area: float, shape: str, size: float, temps: dict, t_amb: float,
             label: str) -> None:
    mode = ts.cool["th_air"]
    if mode == "none" or area <= 0:
        return
    net.fixed("ambient", t_amb)
    t_s = float(temps.get(node, t_amb + 30.0))
    eps = float(ts.cool["th_emissivity"])
    n_f = int(ts.cool.get("th_fin_count") or 0)
    if mode == "forced":
        length = ts.L + 2 * ts.housing_overhang if shape == "cylinder" else size
        h = cr.forced_plate_h(float(ts.cool["th_air_speed"]), length, 0.5 * (t_s + t_amb))
    elif shape == "cylinder":
        h = cr.natural_cylinder_h(size, t_s, t_amb)
    else:
        h = cr.natural_plate_h(size, t_s, t_amb)
    area_eff = area
    if n_f > 0 and shape == "cylinder":
        hf = float(ts.cool["th_fin_height"]) * 1e-3
        tf = float(ts.cool["th_fin_thick"]) * 1e-3
        eta = cr.fin_efficiency(h, ts.housing.k, tf, hf)
        frac = area / (math.pi * size * max(ts.L + 2 * ts.housing_overhang, 1e-6))  # this node's axial share
        area_eff = area + eta * n_f * 2 * hf * (ts.L + 2 * ts.housing_overhang) * frac
    h_rad = cr.radiation_h(eps, t_s, t_amb)
    net.link(node, "ambient", h * area_eff + h_rad * area, f"{label} – ambient")


def _jacket(net: Network, ts, n_sl: int, ls: float, temps: dict) -> dict:
    c = ts.cool
    fl_name = c["th_j_fluid"]
    t_in = float(c["th_j_inlet"])
    t_mean = float(temps.get(f"jacket.{n_sl // 2}", t_in + 2.0))
    fl = props.fluid(fl_name, t_mean)
    flow = float(c["th_j_flow"]) / 60e3  # [m³/s]
    n = int(c["th_j_channels"])
    w, h = float(c["th_j_width"]) * 1e-3, float(c["th_j_height"]) * 1e-3
    r_ch = (ts.r_stator_back if not ts.outer_rotor else ts.r_stator_back) + (
        float(c["th_j_wall"]) * 1e-3 + h / 2) * (1 if not ts.outer_rotor else -1)
    d_h = 2 * w * h / (w + h)
    nu_fd = cr.rect_laminar_nu(min(w, h) / max(w, h))
    if c["th_j_layout"] == "spiral":  # one channel, n turns over the stack
        length = n * 2 * math.pi * r_ch
        hc, det = cr.channel_h(flow, w * h, d_h, length, fl, nu_fd)
        wet_total = 2 * (w + h) * length
    else:  # n axial channels in parallel
        length = ts.L
        hc, det = cr.channel_h(flow / n, w * h, d_h, length, fl, nu_fd)
        wet_total = n * 2 * (w + h) * length
    mcp = flow * fl.rho * fl.cp
    t_wall = float(c["th_j_wall"]) * 1e-3
    hs = ts.housing
    net.fixed("jacket inlet", t_in)
    prev = "jacket inlet"
    vol = (w * h * (length if c["th_j_layout"] == "spiral" else n * length)) / n_sl
    for s in range(n_sl):
        jn = net.node(f"jacket.{s}", fl.rho * fl.cp * vol, group="coolant")
        net.flow(prev, jn, mcp, "water jacket")
        a_wet = wet_total / n_sl
        a_wall = 2 * math.pi * ts.r_stator_back * ls
        r = 1.0 / (hc * a_wet) + t_wall / (hs.k * a_wall)
        net.resistance(f"housing.{s}", jn, r, "housing – coolant")
        prev = jn
    return det | {"h": hc, "mcp": mcp, "wetted_area": wet_total}


def _shaft_cooling(net: Network, ts, n_sl: int, ls: float, r_shaft: float, temps: dict) -> dict:
    c = ts.cool
    d = float(c["th_s_bore"]) * 1e-3 or (2 * ts.r_shaft_bore if ts.r_shaft_bore > 0 else 0.8 * r_shaft)
    t_in = float(c["th_s_inlet"])
    fl = props.fluid(c["th_s_fluid"], float(temps.get(f"shaft coolant.{n_sl // 2}", t_in + 2)))
    flow = float(c["th_s_flow"]) / 60e3
    hc, det = cr.channel_h(flow, math.pi * d * d / 4, d, ts.L, fl, 3.66)
    mcp = flow * fl.rho * fl.cp
    net.fixed("shaft coolant inlet", t_in)
    prev = "shaft coolant inlet"
    for s in range(n_sl):
        cn = net.node(f"shaft coolant.{s}", fl.rho * fl.cp * math.pi * d * d / 4 * ls, group="coolant")
        net.flow(prev, cn, mcp, "shaft coolant")
        # the shaft wall between the bore and the shaft node (half the radial thickness)
        r_wall = math.log(r_shaft / (d / 2)) / (2 * math.pi * props.SHAFT_STEEL.k * ls) / 2 if r_shaft > d / 2 else 0
        net.resistance(f"shaft.{s}", cn, 1.0 / (hc * math.pi * d * ls) + r_wall, "shaft – coolant")
        prev = cn
    return det | {"h": hc, "mcp": mcp, "d": d}
