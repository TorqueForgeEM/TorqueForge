"""Everything the thermal network needs from a session's inputs: dimensions, materials, cooling (``ThermalSetup``).

The dimensions come from the same geometry as the FEMM model (radii, stack length, slot and coil areas, the end
windings of the resistance estimate); every thermal property is an input of the Cooling tab (:mod:`.params`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import props
from .correlations import END_SPACE_MODELS
from .params import COOLING_PARAMS, THERMAL_ANALYSIS_PARAMS


def cooling_values(inp: dict) -> dict:
    """The Cooling tab with the defaults of every input not set."""
    vals = {p.key: p.default for p in COOLING_PARAMS}
    vals.update({k: v for k, v in (inp.get("cooling") or {}).items() if k in vals})
    return vals


def thermal_analysis_values(inp: dict) -> dict:
    vals = {p.key: p.default for p in THERMAL_ANALYSIS_PARAMS}
    vals.update({k: v for k, v in (inp.get("analyses") or {}).items() if k in vals})
    return vals


def magnet_class(name: str) -> str:
    n = (name or "").lower()
    if "ferrite" in n or n.startswith("y") and n[1:3].isdigit():
        return "ferrite"
    if "smco" in n or "sm2co" in n:
        return "smco"
    if "bonded" in n:
        return "bonded"
    return "ndfeb"


SLEEVES = {"cfrp": props.CARBON_SLEEVE, "carbon": props.CARBON_SLEEVE, "gfrp": props.GLASS_SLEEVE,
           "glass": props.GLASS_SLEEVE, "titanium": props.TITANIUM, "inconel": props.INCONEL,
           "stainless": props.STAINLESS, "steel": props.SHAFT_STEEL}


def sleeve_solid(name: str) -> props.Solid:
    n = (name or "").lower()
    for key, s in SLEEVES.items():
        if key in n:
            return s
    return props.CARBON_SLEEVE


@dataclass
class ThermalSetup:
    type_id: str
    outer_rotor: bool
    L: float  # stack length [m]
    r_stator_back: float  # stator surface towards the housing (inner rotor) / the hub (outer rotor) [m]
    r_bore: float  # stator surface at the air gap [m]
    r_rotor_gap: float  # rotor surface at the air gap [m]
    r_rotor_back: float  # shaft surface (inner rotor) / outer rotor surface [m]
    r_shaft_bore: float  # hollow shaft bore [m] (0: solid)
    slots: int
    poles: int
    r_slot_mid: float  # [m]
    slot_depth: float  # [m]
    l_end: float  # end-winding conductor length per side [m] (resistance estimate)
    l_end_field: float  # [m]
    cu_fill: float
    cu_fill_field: float
    liner: float  # slot liner thickness [m]
    areas: dict  # region -> area of the full machine [m²] (geometry; the FE section has its own)
    yoke_band: tuple  # [mm]
    conductor: str
    field_conductor: str
    stacking_stator: float
    stacking_rotor: float
    magnet_k: float
    magnet_rho_cp: float
    sleeve: props.Solid
    cool: dict  # Cooling tab
    ana: dict  # Thermal card
    alpha_cu: float
    alpha_field: float
    t_cu_ref: float  # temperature of the stator copper losses as computed [°C]
    t_field_ref: float
    t_magnet_ref: float  # magnet temperature of the electromagnetic results [°C]
    magnet_limit: float  # [°C]
    notes: list = field(default_factory=list)
    field_coil: tuple = ()  # (width, depth, width covered by the pole shoe) of one field coil side [m]; () unknown
    # th_model "conductors": the conductors of one slot (:func:`slot_conductor_layout`), None: homogeneous winding
    slot_fill: dict | None = None
    # faces of the small parts towards their neighbours (:func:`section_contacts`): region -> [(neighbour, s, d,
    # d_other, h_air)] in m, full machine; {} unknown (the analytic section then falls back to estimates)
    contacts: dict = field(default_factory=dict)

    @property
    def conductors_meshed(self) -> bool:
        """Every conductor of the slots meshed in the FE cross-section (th_model "conductors" with a slot fill)."""
        return self.slot_fill is not None

    # ---------------------------------------------------------------- derived properties
    @property
    def k_lam(self) -> float:
        return float(self.cool["th_k_lam"])

    def k_lam_axial(self, part: str = "stator") -> float:
        ks = self.stacking_stator if part == "stator" else self.stacking_rotor
        return props.lamination_axial_k(self.k_lam, ks, float(self.cool["th_k_interlam"]))

    @property
    def impregnation(self) -> tuple[float, float]:
        _, k, g = props.IMPREGNATIONS.get(self.cool["th_impreg"], props.IMPREGNATIONS["vpi"])
        k = float(self.cool["th_k_impreg"]) or k
        g = float(self.cool["th_goodness"]) or g
        return k, g

    def k_matrix(self, t_c: float = 80.0) -> float:
        """Conductivity between the conductors: resin where the impregnation reaches, else air (parallel mix)."""
        k, g = self.impregnation
        return g * k + (1 - g) * props.air(t_c).k

    def k_slot(self, fill: float, conductor: str = "copper") -> float:
        """Transverse conductivity of the winding (Hashin–Shtrikman / Maxwell for parallel round wires in the
        matrix): k = k_m·((1+φ)k_c + (1−φ)k_m)/((1−φ)k_c + (1+φ)k_m)."""
        kc = props.CONDUCTORS.get(conductor, props.COPPER).k
        km = self.k_matrix()
        phi = min(max(fill, 0.0), 0.9)
        return km * ((1 + phi) * kc + (1 - phi) * km) / ((1 - phi) * kc + (1 + phi) * km)

    def k_slot_axial(self, fill: float, conductor: str = "copper") -> float:
        """Along the conductors: copper and matrix in parallel."""
        kc = props.CONDUCTORS.get(conductor, props.COPPER).k
        return fill * kc + (1 - fill) * self.k_matrix()

    def rho_cp_winding(self, fill: float, conductor: str = "copper") -> float:
        c = props.CONDUCTORS.get(conductor, props.COPPER)
        _, g = self.impregnation
        return fill * c.rho_cp + (1 - fill) * g * props.RESIN.rho_cp

    @property
    def h_liner(self) -> float:
        """Contact conductance winding – lamination: slot liner and the air gap behind it [W/(m²·K)]."""
        r = self.liner / float(self.cool["th_k_liner"]) + float(self.cool["th_gap_liner"]) * 1e-3 / props.air(80).k
        return 1.0 / r if r > 0 else 1e6

    @property
    def h_magnet(self) -> float:
        t = float(self.cool["th_gap_magnet"]) * 1e-3
        return float(self.cool["th_k_bond"]) / t if t > 0 else 1e6

    @property
    def housing(self) -> props.Solid:
        s = props.HOUSINGS.get(self.cool["th_h_material"], props.HOUSINGS["aluminium"])
        k = float(self.cool["th_k_housing"]) or s.k
        return props.Solid(k, s.rho, s.cp)

    def end_space_coefficients(self) -> tuple[float, float, float]:
        m = self.cool["th_es_model"]
        if m == "custom":
            return float(self.cool["th_es_k1"]), float(self.cool["th_es_k2"]), float(self.cool["th_es_k3"])
        _, k1, k2, k3 = END_SPACE_MODELS.get(m, END_SPACE_MODELS["schubert"])
        return k1, k2, k3

    @property
    def ew_overhang(self) -> float:
        """Axial overhang of the end winding beyond the stack [m]: input, else l_end/π + 5 mm (an end turn of
        semicircular shape over the coil pitch has l = π·w/2 and reaches w/2 out)."""
        v = float(self.cool["th_ew_overhang"]) * 1e-3
        return v if v > 0 else self.l_end / math.pi + 5e-3

    @property
    def housing_overhang(self) -> float:
        v = float(self.cool["th_h_overhang"]) * 1e-3
        return v if v > 0 else self.ew_overhang + 15e-3

    @property
    def r_housing_out(self) -> float:
        return (self.r_stator_back if not self.outer_rotor else self.r_rotor_back) + float(self.cool["th_h_thick"]) * 1e-3

    def specs(self) -> dict:
        """Conductivities and contact conductances of the cross-section (input of the FE section, fingerprint)."""
        air = props.air(80.0).k
        wedge = props.WEDGE_GFK.k
        if self.conductors_meshed:  # the copper of the conductors, the impregnation between them, the liner at the wall
            out = self._specs(air, wedge)
            out["k"]["winding_slot"] = out["k"]["winding"]  # (coil sides the conductors cannot be drawn in)
            out["k"]["winding"] = props.CONDUCTORS.get(self.conductor, props.COPPER).k
            out["k"]["slot_fill"] = self.k_matrix()
            out["h_interface"]["slot_fill"] = self.h_liner
            out["conductors"] = self.slot_fill
            return out
        return self._specs(air, wedge)

    def _specs(self, air: float, wedge: float) -> dict:
        return {"k": {"stator_iron": self.k_lam, "stator_yoke": self.k_lam, "stator_teeth": self.k_lam,
                      "winding": self.k_slot(self.cu_fill, self.conductor), "wedge": wedge,
                      "rotor_iron": self.k_lam, "magnets": self.magnet_k,
                      "field": self.k_slot(self.cu_fill_field, self.field_conductor), "sleeve": self.sleeve.k,
                      "separator": wedge, "slot_air": air, "rotor_air": air},
                "h_interface": {"winding": self.h_liner, "field": self.h_liner, "magnets": self.h_magnet},
                "yoke_band": tuple(float(x) for x in self.yoke_band),
                "version": SECTION_VERSION}

    def region_props(self, region: str) -> tuple[float, float]:
        """(ρ·c_p [J/(m³·K)], axial conductivity [W/(m·K)]) of a region."""
        lam_s = props.LAMINATION.rho_cp * self.stacking_stator
        lam_r = props.LAMINATION.rho_cp * self.stacking_rotor
        mag = self.magnet_rho_cp
        table = {
            "stator_yoke": (lam_s, self.k_lam_axial("stator")), "stator_teeth": (lam_s, self.k_lam_axial("stator")),
            "winding": (self.rho_cp_winding(self.cu_fill, self.conductor),
                        self.k_slot_axial(self.cu_fill, self.conductor)),
            "wedge": (props.WEDGE_GFK.rho_cp, props.WEDGE_GFK.k),
            "rotor_iron": (lam_r, self.k_lam_axial("rotor")), "magnets": (mag, self.magnet_k),
            "field": (self.rho_cp_winding(self.cu_fill_field, self.field_conductor),
                      self.k_slot_axial(self.cu_fill_field, self.field_conductor)),
            "sleeve": (self.sleeve.rho_cp, self.sleeve.k), "separator": (props.WEDGE_GFK.rho_cp, props.WEDGE_GFK.k)}
        return table[region]


# the parts whose faces the analytic cross-section takes from the geometry: region -> (stator side, its keys,
# neighbour key -> neighbour); "gap": the air gap (directly, or through the air of a slot opening / a pole gap)
CONTACT_PARTS = {
    "wedge": (True, ("wedge",), {"iron": "stator_teeth", "coil_left": "winding", "coil_right": "winding",
                                 "slot_air": "gap"}),
    "separator": (False, ("separator_left", "separator_right", "wedge"),
                  {"iron": "rotor_iron", "coil_left": "field", "coil_right": "field", "coil": "field", "air": "gap",
                   "sleeve": "sleeve"}),
    "magnets": (False, ("magnets_north", "magnets_south"), {"iron": "rotor_iron", "sleeve": "sleeve"}),
}


def _depth(piece, seg, cooled, n_samp: int = 7) -> float:
    """Depth of heat flow into ``piece`` behind its face ``seg`` [mm]: along the inward normal at samples of the
    face, the way through the piece – halved where it ends on another cooled face (the adiabatic plane in between),
    whole where it ends on an adiabatic one; combined as faces in parallel (s / Σ ds/d)."""
    from shapely.geometry import LineString, Point

    x0, y0, x1, y1 = piece.bounds
    reach = 2 * math.hypot(x1 - x0, y1 - y0) + 1.0
    inv, ws = 0.0, 0.0
    for i in range(n_samp):
        f = (i + 0.5) / n_samp
        p = seg.interpolate(f, normalized=True)
        a = seg.interpolate(max(f - 0.02, 0.0), normalized=True)
        b = seg.interpolate(min(f + 0.02, 1.0), normalized=True)
        tx, ty = b.x - a.x, b.y - a.y
        n = math.hypot(tx, ty)
        if n < 1e-9:
            continue
        nx, ny = -ty / n, tx / n
        if not piece.contains(Point(p.x + 0.01 * nx, p.y + 0.01 * ny)):
            nx, ny = -nx, -ny
            if not piece.contains(Point(p.x + 0.01 * nx, p.y + 0.01 * ny)):
                continue
        ray = LineString([(p.x + 0.005 * nx, p.y + 0.005 * ny), (p.x + reach * nx, p.y + reach * ny)])
        hit = ray.intersection(piece.boundary)
        pts = [q for q in getattr(hit, "geoms", [hit]) if not q.is_empty]
        if not pts:
            continue
        q = min((g.representative_point() if g.geom_type != "Point" else g for g in pts),
                key=lambda g: math.hypot(g.x - p.x, g.y - p.y))
        d = math.hypot(q.x - p.x, q.y - p.y)
        if any(c.distance(q) < 0.01 for c in cooled):
            d /= 2
        inv += 1.0 / max(d, 0.02)
        ws += 1.0
    return ws / inv if inv > 0 else max(piece.area / max(seg.length, 1e-6), 0.02)


def section_contacts(m, r_bore: float, r_rotor_gap: float) -> dict:
    """Faces of the wedges, pole separators and magnets towards their neighbours, from the drawn geometry [mm in,
    m out]: region -> list of ``(neighbour, s, d, d_other, h_air)`` per face of every piece – its length ``s``, the
    depth ``d`` of the heat flow behind it (:func:`_depth`), the same of the neighbour piece (``d_other``: winding /
    field – half their depth, as they are cooled on the far side –, else 0) and the air between the face and the air gap (``h_air``: "gap" only, 0 touching it).

    The analytic section gives a face the conductance 3·k·s/d of a slab with uniform heat from its mean to the face
    (exact for a slab cooled on one face, d its thickness, and on both, d half of it). Faces towards air pockets
    (barriers, the air between magnets) count as adiabatic, as do the faces between pieces of the same part."""
    from shapely.geometry import Point
    from shapely.ops import linemerge

    eps = 1e-3
    out: dict = {}
    for region, (stator_side, keys, roles) in CONTACT_PARTS.items():
        polys = m.stator if stator_side else m.rotor
        own = [polys[k] for k in keys if k in polys and not polys[k].is_empty]
        if not own:
            continue
        r_gap = r_bore if stator_side else r_rotor_gap
        ring = Point(0, 0).buffer(r_gap + 0.02, quad_segs=512).difference(Point(0, 0).buffer(r_gap - 0.02,
                                                                                              quad_segs=512))
        nbs = [(role, polys[k2], polys[k2].buffer(eps)) for k2, role in roles.items()
               if k2 in polys and not polys[k2].is_empty and k2 not in keys]
        nbs.append(("gap", None, ring))
        faces = []
        for g in own:
            for piece in getattr(g, "geoms", [g]):
                segs = []
                for role, g2, buf in nbs:
                    if not piece.intersects(buf):
                        continue
                    inter = piece.boundary.intersection(buf)
                    if inter.is_empty or inter.length < eps:
                        continue
                    merged = linemerge(inter) if inter.geom_type == "MultiLineString" else inter
                    segs += [(role, g2, seg) for seg in getattr(merged, "geoms", [merged])
                             if seg.geom_type in ("LineString", "LinearRing") and seg.length >= 10 * eps]
                # (faces towards the air gap through air are hardly cooled: no adiabatic plane in front of them)
                cooled = [seg for role, g2, seg in segs if not (role == "gap" and g2 is not None)]
                for role, g2, seg in segs:
                    d = _depth(piece, seg, [c for c in cooled if c is not seg])
                    d_o = h_air = 0.0
                    if role in ("winding", "field"):
                        near = [q for q in getattr(g2, "geoms", [g2]) if q.distance(seg) < 10 * eps]
                        # the coil is cooled on its far side (slot bottom, pole body): half its depth
                        d_o = _depth(near[0], seg, []) / 2 if near else 0.0
                    elif role == "gap" and g2 is not None:
                        mid = seg.interpolate(0.5, normalized=True)
                        h_air = abs(math.hypot(mid.x, mid.y) - r_gap)
                    faces.append((role, seg.length * 1e-3, d * 1e-3, d_o * 1e-3, h_air * 1e-3))
        if faces:
            out[region] = faces
    return out


SECTION_VERSION = 3  # of the FE cross-section's reduction (part fingerprint: a change re-solves stored sections)


def thermal_setup(inp: dict) -> ThermalSetup:
    """The thermal setup of a session (GUI-free; raises ValueError for unsupported machines)."""
    from .. import core
    from ..femm.copper import CONDUCTORS as _C, field_turn_length, stator_turn_lengths  # noqa: F401
    from ..femm.copper import copper_resistivity
    from ..femm.materials import magnet_name
    from ..femm.model import rotor_parts
    from ..geometry import generate_machine
    from ..geometry.catalog import HESM_BASE

    type_id = inp["type_id"]
    if type_id.startswith("double_") or "yokeless" in type_id:
        raise ValueError("The thermal model covers machines with one air gap (not double-rotor / yokeless stators).")
    p = core.params(inp)
    geom = core.femm_geom(inp)
    mat = core.material_values(inp)
    exc = core.excitation_values(inp)
    loss = core.loss_values(inp)
    stack = float(core.femm_values(inp)["stack_length"])
    m = generate_machine(type_id, p, full_machine=True)
    outer = m.stator_para.get("side") == "outer" or type_id.startswith("outer_")
    gap = float(p.get("air_gap", 1.0))
    if not outer:
        r_sb, r_bore = float(p["R_out"]), float(p["R_in"])
        r_rg = float(p.get("r_out", r_bore - gap))
        r_rb = float(p.get("r_in", 0.3 * r_rg))
    else:
        r_sb, r_bore = float(p["R_in"]), float(p["R_out"])
        r_rg = r_bore + gap
        r_rb = float(p.get("r_out", r_rg + 10.0))
    sr = m.stator_para.get("slot_radii", (r_bore, r_bore))
    r_slot_mid = 0.5 * (sr[0] + sr[1])
    slot_depth = abs(sr[1] - sr[0])
    layout = core.layout_of(inp)
    end_factor = float(loss.get("cu_end_factor", 1.6))
    l_end = 0.0
    if layout is not None:
        lengths = stator_turn_lengths(type_id, geom, layout, stack, end_factor)
        l_end = sum(e for _, e in lengths) / len(lengths)
    # field winding end length (as the masses / the field resistance)
    l_end_f = 0.0
    try:
        ls = []
        for part in rotor_parts(type_id, geom):
            kind = part["type_id"].removeprefix("outer_")
            kind = HESM_BASE.get(kind, kind)
            if kind in ("eesm", "eesm_non_salient"):
                ls.append(field_turn_length(kind, part["geom"], int(geom["Zp"]), part["outer"], stack, end_factor,
                                            float(loss.get("cu_end_factor_field", 1.0))))
        if ls:
            l_end_f = max(sum(ls) / len(ls) - 2 * stack, 0.0) / 2
    except (KeyError, ZeroDivisionError):
        pass

    def area(polys, *keys):
        return sum(polys[k].area for k in keys if k in polys and not polys[k].is_empty) * 1e-6

    yoke = (min(sr[1], r_sb), max(sr[1], r_sb)) if not outer else (min(r_sb, sr[0]), max(r_sb, sr[0]))
    iron = area(m.stator, "iron")
    a_yoke = math.pi * (yoke[1] ** 2 - yoke[0] ** 2) * 1e-6
    areas = {"stator_yoke": min(a_yoke, iron), "stator_teeth": max(iron - a_yoke, 0.0),
             "winding": area(m.stator, "coil_left", "coil_right"), "wedge": area(m.stator, "wedge"),
             "rotor_iron": area(m.rotor, "iron"), "magnets": area(m.rotor, "magnets_north", "magnets_south"),
             "field": area(m.rotor, "coil_left", "coil_right", "coil"), "sleeve": area(m.rotor, "sleeve"),
             "separator": area(m.rotor, "separator_left", "separator_right", "wedge")}
    field_coil = ()
    if areas["field"] > 0 and float(p.get("coil_width", 0) or 0) > 0 and float(p.get("coil_depth", 0) or 0) > 0:
        w_c, d_c = float(p["coil_width"]), float(p["coil_depth"])
        cover = min(max(float(p.get("pole_tip_width", 0.0) or 0.0), 0.0), w_c)
        field_coil = (w_c * 1e-3, d_c * 1e-3, cover * 1e-3)
    cool = cooling_values(inp)
    ana = thermal_analysis_values(inp)
    mclass = magnet_class(magnet_name(mat.get("magnet")) if mat.get("magnet") else "")
    k_mag = float(cool["th_k_magnet"]) or props.MAGNETS[mclass].k
    demag = core.magnet_demag_data(mat) if areas["magnets"] > 0 else None
    lim = float(cool["th_lim_magnet"])
    notes = []
    if lim <= 0:
        tw = getattr(demag, "tw_max", float("nan")) if demag is not None else float("nan")
        lim = float(tw) if tw == tw and tw > 0 else 150.0
        if not (tw == tw and tw > 0) and areas["magnets"] > 0:
            notes.append("Magnet temperature limit: the grade has no maximum working temperature – 150 °C taken.")
    rho20 = copper_resistivity(20.0, loss.get("winding_conductor", "copper"))
    rho21 = copper_resistivity(21.0, loss.get("winding_conductor", "copper"))
    alpha = (rho21 - rho20) / rho20
    rf20 = copper_resistivity(20.0, loss.get("field_conductor", "copper"))
    alpha_f = (copper_resistivity(21.0, loss.get("field_conductor", "copper")) - rf20) / rf20
    try:
        contacts = section_contacts(m, r_bore, r_rg)
    except Exception:  # noqa: BLE001 (the analytic section falls back to estimates)
        contacts = {}
    slot_fill = None
    if ana.get("th_model") == "conductors":
        slot_fill, note = slot_conductor_layout(inp, type_id, geom, layout)
        if note:
            notes.append(note)
    return ThermalSetup(
        slot_fill=slot_fill, type_id=type_id, outer_rotor=outer, L=stack * 1e-3, r_stator_back=r_sb * 1e-3, r_bore=r_bore * 1e-3,
        r_rotor_gap=r_rg * 1e-3, r_rotor_back=r_rb * 1e-3, r_shaft_bore=float(p.get("r_bore", 0.0) or 0.0) * 1e-3,
        slots=int(p.get("N_slot", 0)), poles=2 * int(p.get("Zp", 1)), r_slot_mid=r_slot_mid * 1e-3,
        slot_depth=slot_depth * 1e-3, l_end=l_end * 1e-3, l_end_field=l_end_f * 1e-3,
        cu_fill=float(exc.get("cu_fill", 0.45)), cu_fill_field=float(exc.get("cu_fill_field", 0.6)),
        liner=float(exc.get("slot_liner", 0.25)) * 1e-3, areas=areas, yoke_band=yoke,
        conductor=loss.get("winding_conductor", "copper"), field_conductor=loss.get("field_conductor", "copper"),
        stacking_stator=float(mat.get("stator_stacking", 0.97)), stacking_rotor=float(mat.get("rotor_stacking", 0.97)),
        magnet_k=k_mag, magnet_rho_cp=props.MAGNETS[mclass].rho_cp, sleeve=sleeve_solid(str(mat.get("sleeve_material", ""))), cool=cool, ana=ana,
        alpha_cu=alpha, alpha_field=alpha_f, t_cu_ref=float(inp["temperature"].get("cu_temp", 100.0)),
        t_field_ref=float(inp["temperature"].get("cu_temp_field", 100.0)),
        t_magnet_ref=float(inp["temperature"].get("magnet_temp", 20.0)), magnet_limit=lim, notes=notes,
        field_coil=field_coil, contacts=contacts)


def slot_conductor_layout(inp: dict, type_id: str, geom: dict, layout) -> tuple[dict | None, str]:
    """The conductors of one slot for the FE cross-section with every conductor meshed (th_model "conductors"): the
    slot fill of the Winding view (round wires with their strands in hand, or hairpins) from the winding inputs –
    ``({"shape", "slot", "centers", "width", "height", "phi0", "pitch", "fill", "placed", "turns"}, note)``. The
    coordinates [mm] are those of the reference slot turned onto the +y axis; ``phi0`` [deg] is the centre angle of
    the first slot of the stator geometry, ``pitch`` the slot pitch. (None, why) where no slot fill can be meshed."""
    from shapely.ops import unary_union

    from ..geometry import MACHINE_TYPES
    from ..geometry.stator import generate_stator
    from ..slot_fill import HAIRPIN, ROUND, conductors, slot_section
    from ..winding import slot_turns

    why = "Thermal cross-section with meshed conductors: "
    if layout is None:
        return None, why + "no winding – the winding is homogeneous."
    exc = inp["winding"] | inp["excitation"] | inp["field"]
    n_slot = int(geom["N_slot"])
    polys, para, _ = generate_stator(geom, MACHINE_TYPES[type_id].arrangement, num_slots=1)
    section = slot_section(polys, para, n_slot)
    sides = [cs for cs in para["coil_sides"] if cs["stator_side"] == para["coil_sides"][0]["stator_side"]]
    c = unary_union([cs["geometry"] for cs in sides]).centroid
    phi0 = math.degrees(math.atan2(c.y, c.x))
    shape = inp["winding"].get("conductor_shape") or ROUND
    notes = []
    if shape == HAIRPIN and not (section.hairpin_possible and not layout.single_layer):
        shape = ROUND
        notes.append("hairpins need parallel slots and a double-layer winding – round wires meshed.")
    strands = max(1, int(exc.get("strands", 1) or 1)) if shape == ROUND else 1
    n = int(slot_turns(layout, float(exc.get("turns_per_coil", 1)))) * strands
    k_cu = float(exc.get("cu_fill", 0.45))
    from ..slot_fill import DEFAULT_ENAMEL_MM, DEFAULT_LINER_MM

    liner = float(exc.get("slot_liner", DEFAULT_LINER_MM))
    enamel = float(exc.get("wire_enamel", DEFAULT_ENAMEL_MM))
    fill = conductors(section, shape, n, k_cu, layout.single_layer, liner, enamel)
    if fill.not_drawn or not fill.placed:
        return None, why + f"{n} conductors per slot are too many to mesh – the winding is homogeneous."
    if fill.placed < fill.turns:
        notes.append(f"only {fill.placed} of {fill.turns} conductors fit into the slot (Winding view › Slot Fill) – "
                     "the copper losses are spread over those that fit.")
    a_cu = fill.placed * (math.pi / 4 * fill.width ** 2 if shape == ROUND else fill.width * fill.height)
    slot = section.slot
    rnd = lambda v: round(float(v), 6)
    # the coil side of every conductor (its layer) and its radial position in it: 0 next to the slot opening (the
    # reference slot lies on +y: the opening at small y when the yoke is up), 1 at the bottom – as the AC winding
    # losses number them (torqueforge_transient.ac_winding: side, rank)
    layers = np.asarray(fill.layers, int)[: fill.placed]
    ys = np.asarray(fill.centers, float)[: fill.placed, 1] * (1.0 if section.yoke_up else -1.0)
    pos = np.zeros(len(layers))
    for side in np.unique(layers):
        idx = np.flatnonzero(layers == side)
        rank = np.empty(len(idx))
        rank[np.argsort(ys[idx], kind="stable")] = np.arange(len(idx))
        pos[idx] = rank / max(len(idx) - 1, 1)
    out = {"shape": shape, "slot": [[rnd(x), rnd(y)] for x, y in slot.exterior.coords],
           "layers": layers.tolist(), "pos": [rnd(z) for z in pos],
           "centers": [[rnd(x), rnd(y)] for x, y in fill.centers], "width": rnd(fill.width),
           "height": rnd(fill.height), "phi0": rnd(phi0), "pitch": rnd(360.0 / n_slot),
           "fill": rnd(a_cu / max(slot.area, 1e-12)), "placed": int(fill.placed), "turns": int(fill.turns),
           "strands": strands}
    return out, (why + " ".join(n[0].upper() + n[1:] for n in notes)) if notes else ""

