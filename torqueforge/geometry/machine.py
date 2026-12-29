"""Assembly of stator, rotor and air gap into a complete machine cross-section."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from ..winding import Conductor, WindingLayout
from .catalog import MACHINE_TYPES, outer_gap_radius, outer_rotor_geom
from .rotors.shaft import check_shaft_bore
from .rotors.sleeve import MIN_CLEARANCE, sleeve_thickness
from .shapes import annular_sector, annulus, mround, overlap_pairs, regions, union
from .stator import generate_stator


@dataclass
class Machine:
    type_id: str
    name: str
    stator: dict[str, BaseGeometry]
    rotor: dict[str, BaseGeometry]
    airgap: BaseGeometry
    stator_para: dict
    rotor_para: dict
    valid: bool
    params: dict
    view: dict = field(default_factory=dict)
    # One entry per drawn coil side: {"slot", "side" ("left"/"right"), "geometry", "point"}
    coil_sides: list[dict] = field(default_factory=list)
    winding: WindingLayout | None = None

    def coil_assignment(self) -> list[dict]:
        """Phase and current direction of every drawn coil side (empty without a winding)."""
        if self.winding is None:
            return []
        from .catalog import outer_side_shift

        shift, polarity = (outer_side_shift(self.params) if self.stator_para.get("arrangement") == "double"
                           else (0, 1))
        out = []
        for cs in self.coil_sides:
            second = cs.get("stator_side") == "outer" and self.stator_para.get("arrangement") == "double"
            left, right = self.winding.slot_sides(cs["slot"] - shift if second else cs["slot"])
            c = left if cs["side"] == "left" else right
            if second and polarity < 0:
                c = Conductor(c.phase, -c.sign)
            out.append({"slot": cs["slot"], "side": cs["side"], "phase": c.label[0], "sign": c.sign,
                        "label": c.label, "point": cs["point"]})
        return out

    def to_dict(self) -> dict:
        """JSON-serialisable representation (polygons as GeoJSON, also inside the builder data ``stator_para`` /
        ``rotor_para``, e.g. dimension overlays with regions; imported parts as their own dictionaries)."""
        w = self.winding
        return jsonable({
            "winding": None if w is None else {
                "slots": w.slots, "poles": w.poles, "coil_span": w.coil_span, "kind": w.kind,
                "layout": w.layout_string, "coil_sides": self.coil_assignment(),
            },
            "type_id": self.type_id,
            "name": self.name,
            "valid": self.valid,
            "params": self.params,
            "view": self.view,
            "stator": {k: mapping(g) for k, g in self.stator.items()},
            "rotor": {k: mapping(g) for k, g in self.rotor.items()},
            "airgap": mapping(self.airgap),
            "stator_para": self.stator_para,
            "rotor_para": self.rotor_para,
        })


def jsonable(o):
    """``o`` with only JSON types: geometry as GeoJSON, tuples and arrays as lists, numpy scalars as numbers,
    objects with ``to_dict`` (imported parts) as their dictionaries; anything else as its text."""
    import numpy as np

    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple | set):
        return [jsonable(v) for v in o]
    if isinstance(o, BaseGeometry):
        return jsonable(mapping(o))
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    if o is None or isinstance(o, bool | int | float | str):
        return o
    if callable(getattr(o, "to_dict", None)):
        return jsonable(o.to_dict())
    return str(o)


def machine_name(type_id: str, geom: dict) -> str:
    """Name of the cross-section for titles and status texts: the machine type, or – with a rotor / stator imported
    from a DXF drawing – what was imported (the type then only selects the analyses that fit the imported rotor)."""
    rotor, stator = geom.get("rotor_import") is not None, geom.get("stator_import") is not None
    name = MACHINE_TYPES[type_id].name
    if rotor and stator:
        return "Imported rotor + stator (DXF)"
    if rotor:
        return "Imported rotor (DXF) + parametric stator"
    return f"{name} + imported stator (DXF)" if stator else name


def _check_gap_length(gap: float, name: str) -> None:
    """An air gap thinner than MIN_CLEARANCE leaves no room for the air-gap element of the FEMM model (below it the
    model fails its topology check for many rotor types): ValueError naming the gap."""
    if gap < MIN_CLEARANCE - 1e-9:
        raise ValueError(f"The {name} is {gap:.3g} mm: at least {MIN_CLEARANCE:g} mm is needed for the air-gap element "
                         "of the FEMM model.")


def generate_machine(
    type_id: str,
    params: dict,
    *,
    full_machine: bool = False,
    num_poles: int = 1,
    num_slots: int | None = None,
    rotate_rotor_deg: float = 0.0,
    winding: WindingLayout | None = None,
) -> Machine:
    """Generate the cross-section of a machine type with the given parameters.

    In sector view ``num_poles`` rotor poles and ``num_slots`` stator slots are drawn (slots default
    to the same angular span as the poles). The air gap is always ``R_in`` minus the rotor outer radius.
    ``winding`` assigns phases to the stator coil sides; it must match ``N_slot`` and ``2 * Zp``.
    """
    if winding is not None and (winding.slots != params["N_slot"] or winding.poles != 2 * params["Zp"]):
        raise ValueError(f"Winding is for {winding.slots} slots / {winding.poles} poles, "
                         f"the machine has {params['N_slot']} / {2 * params['Zp']}.")
    mt = MACHINE_TYPES[type_id]
    geom = dict(params)
    geom.setdefault("z_p", geom["Zp"])
    arrangement = mt.arrangement
    if arrangement != "outer":  # inner rotor (inner runner, inner rotor of a double-rotor machine)
        r_rotor = mt.outer_radius(geom)
        geom["r_out"] = r_rotor
        geom["air_gap"] = geom["R_in"] - r_rotor
        if geom["air_gap"] <= 0:
            raise ValueError(f"Rotor outer radius ({r_rotor:.2f} mm) must be smaller than the bore radius R_in.")
        _check_gap_length(geom["air_gap"], "air gap")
        t_sl = sleeve_thickness(geom) if arrangement == "inner" else 0.0
        if t_sl and geom["air_gap"] - t_sl < MIN_CLEARANCE:
            raise ValueError(f"The sleeve ({t_sl:g} mm) leaves {geom['air_gap'] - t_sl:.2f} mm of the {geom['air_gap']:.2f} mm "
                             f"air gap – at least {MIN_CLEARANCE:g} mm must remain.")
    if arrangement != "inner":  # outer rotor
        r_gap_o = outer_gap_radius(type_id, geom)
        gap_o = r_gap_o - geom["R_out"]
        geom["air_gap" if arrangement == "outer" else "air_gap_o"] = gap_o
        if gap_o <= 0:
            raise ValueError(f"Outer rotor inner radius ({r_gap_o:.2f} mm) must be larger than the stator radius R_out.")
        _check_gap_length(gap_o, "air gap" if arrangement == "outer" else "outer air gap")
        if geom["R_in"] >= geom["R_out"]:
            raise ValueError("The stator inner radius R_in must be smaller than R_out.")

    zp, n_slot_total = geom["Zp"], geom["N_slot"]
    if full_machine:
        n_poles, n_slots = 2 * zp, n_slot_total
    else:
        n_poles = num_poles
        n_slots = num_slots if num_slots else max(1, mround(n_poles * n_slot_total / (2 * zp)))

    stator, stator_para, valid_stator = generate_stator(geom, arrangement, num_slots=n_slots)
    coil_sides = stator_para.pop("coil_sides")
    stator_para.pop("cutouts", None)
    stator_para["arrangement"] = arrangement
    if arrangement != "inner":
        stator_para["r_gap_outer"] = r_gap_o
    parametric_rotor = geom.get("rotor_import") is None
    if parametric_rotor:
        _check_rotor_radii(type_id, geom)
    rotor, rotor_para, valid_rotor = mt.build_rotor(geom, num_poles=n_poles, rotate_deg=rotate_rotor_deg)
    if parametric_rotor:
        _check_rotor_extent(type_id, geom, rotor)
        # neighbouring poles must not overlap (a single pole cannot show it): two poles drawn
        two = rotor if n_poles >= 2 else mt.build_rotor(geom, num_poles=min(2, 2 * zp), rotate_deg=0.0)[0]
        valid_rotor = valid_rotor and not neighbour_overlap(two)

    span = 2 * math.pi if full_machine else max(n_poles * math.pi / zp, n_slots * 2 * math.pi / n_slot_total)

    def gap(r0, r1):
        if full_machine:
            return annulus(r0, r1, 360)
        return annular_sector(r0, r1, 0.0, span, max(30, mround(math.degrees(span))))

    gaps = []
    if arrangement != "outer":  # the mechanical gap: in front of the sleeve
        gaps.append(gap(geom["r_out"] + (sleeve_thickness(geom) if arrangement == "inner" else 0.0), geom["R_in"]))
    if arrangement != "inner":
        gaps.append(gap(geom["R_out"], outer_gap_radius(type_id, geom)))
    airgap = union(*gaps)

    return Machine(
        type_id=type_id,
        name=machine_name(type_id, geom),
        stator=stator,
        rotor=rotor,
        airgap=airgap,
        stator_para=stator_para,
        rotor_para=rotor_para,
        valid=bool(valid_stator and valid_rotor),
        params=geom,
        view={"full_machine": full_machine, "num_poles": n_poles, "num_slots": n_slots,
              "rotate_rotor_deg": rotate_rotor_deg},
        coil_sides=coil_sides,
        winding=winding,
    )


RADIAL_TOL = 1e-3  # [mm] vertices of polygonal arcs lie on their circle up to rounding
SAG_TOL = 0.02  # [mm] ... vertices cut out of a polygonal arc lie on its chords, up to this inside the circle
NEIGHBOUR_TOL = 0.01  # [mm²] overlap of two rotor parts (two poles drawn) that makes the geometry invalid
# rotor parts that are solid regions of their own (air pockets, barriers and slot openings may reach the gap)
SOLID_ROTOR_KEYS = {"shaft": "shaft", "iron": "rotor iron", "magnets_north": "magnets", "magnets_south": "magnets",
                    "coil": "field coils", "coil_left": "field coils", "coil_right": "field coils",
                    "wedge": "rotor slot wedges", "separator_left": "pole separators",
                    "separator_right": "pole separators", "sleeve": "sleeve"}


def _check_rotor_radii(type_id: str, geom: dict) -> None:
    """The rotor rings themselves: an inner rotor's shaft inside its lamination (and the bore of a hollow shaft inside
    the shaft), an outer rotor's outside beyond its radius at the air gap (ValueError naming the inputs otherwise)."""
    mt = MACHINE_TYPES[type_id]
    if mt.arrangement != "outer":  # inner runner, inner rotor of a double rotor
        r_in = geom.get("r_in")
        r_core, name = ((geom["r_iron_out"], "back-iron radius r_iron_out") if geom.get("r_iron_out")
                        else (geom["r_out"], "rotor radius r_out"))
        if r_in is not None and r_in >= r_core - RADIAL_TOL:
            raise ValueError(f"Shaft radius r_in = {r_in:g} mm must be smaller than the {name} = {r_core:.2f} mm.")
        check_shaft_bore(geom)  # hollow shaft: 0 ≤ r_bore ≤ r_in − minimum wall
    if mt.arrangement != "inner":
        og, pre = (geom, "") if mt.arrangement == "outer" else (outer_rotor_geom(geom), "o_")
        r_gap = outer_gap_radius(type_id, geom)
        r_ring_in, name = ((og["r_iron_in"], f"yoke inner radius {pre}r_iron_in") if og.get("r_iron_in")
                           else (r_gap, "radius at the air gap"))
        if og["r_out"] <= max(r_ring_in, r_gap) + RADIAL_TOL:
            raise ValueError(f"Outside radius {pre}r_out = {og['r_out']:g} mm of the outer rotor must be larger than "
                             f"its {name} ({r_ring_in:.2f} mm).")


def _extent(piece) -> tuple[float, float]:
    """Smallest and largest vertex radius: arcs are polygons whose chords FEMM replaces by the exact arcs."""
    rs = [math.hypot(x, y) for x, y in piece.exterior.coords]
    return min(rs), max(rs)


def _check_rotor_extent(type_id: str, geom: dict, rotor: dict) -> None:
    """Every solid rotor part stays inside its rotor ring: an inner rotor inside r_out (its sleeve inside
    r_out + t_sl), an outer rotor between its radius at the air gap and its outside r_out. The FEMM model is cut to
    these rings, so a part beyond them would be solved with another shape than drawn (ValueError otherwise)."""
    mt = MACHINE_TYPES[type_id]
    arr = mt.arrangement
    mid = (geom["R_in"] + geom["R_out"]) / 2  # double rotor: pieces inside belong to the inner rotor
    r_gap_o = outer_gap_radius(type_id, geom) if arr != "inner" else math.inf
    r_out_o = (geom["r_out"] if arr == "outer" else outer_rotor_geom(geom)["r_out"]) if arr != "inner" else math.inf
    t_sl = sleeve_thickness(geom) if arr == "inner" else 0.0
    for key, name in SOLID_ROTOR_KEYS.items():
        g = rotor.get(key)
        if g is None or g.is_empty:
            continue
        for piece in regions(g):
            r_min, r_max = _extent(piece)
            rp = piece.representative_point()
            inner = arr == "inner" or (arr == "double" and math.hypot(rp.x, rp.y) < mid)
            if inner:
                r_lim = geom["r_out"] + (t_sl if key == "sleeve" else 0.0)
                if r_max > r_lim + RADIAL_TOL:
                    into = "the stator" if r_max > geom["R_in"] else "the air gap"
                    raise ValueError(f"The {name} reach r = {r_max:.2f} mm, beyond the rotor radius r_out = "
                                     f"{geom['r_out']:.2f} mm (into {into}): change their size or position.")
            elif r_min < r_gap_o - SAG_TOL or r_max > r_out_o + RADIAL_TOL:
                r, lim = ((r_min, f"its radius at the air gap ({r_gap_o:.2f} mm)") if r_min < r_gap_o - SAG_TOL
                          else (r_max, f"its outside radius r_out = {r_out_o:.2f} mm"))
                raise ValueError(f"The outer rotor's {name} reach r = {r:.2f} mm, beyond {lim}: change their size or "
                                 f"position.")
    shaft = rotor.get("shaft")
    if shaft is not None and not shaft.is_empty:  # the lamination's cut-outs end at the shaft
        for key, g in rotor.items():
            if key != "shaft" and g is not None and not g.is_empty and shaft.intersection(g).area > NEIGHBOUR_TOL:
                name = SOLID_ROTOR_KEYS.get(key, "flux barriers / air pockets")
                raise ValueError(f"The {name} reach into the shaft (r_in = {geom['r_in']:g} mm): change their size or "
                                 f"position, or a smaller shaft.")


def neighbour_overlap(rotor: dict, tol: float = NEIGHBOUR_TOL) -> bool:
    """True if two solid parts of a rotor drawn with (at least) two poles share area – e.g. the magnets of
    neighbouring poles, which a single pole cannot show."""
    named = {k: g for k, g in rotor.items() if k in SOLID_ROTOR_KEYS and g is not None and not g.is_empty}
    return bool(overlap_pairs(named, tol))


# rotor dimensions that may shrink so that a rotor fits a new number of poles: magnet widths, pole arcs, pole and coil
# widths of a wound pole, barrier distances and thicknesses (a double rotor: each rotor on its own, "o_" outer rotor)
_FIT_GROUPS = (
    re.compile(r"^w_m(\d|_v|_i)?$|^pm_w$"),
    re.compile(r"^alpha_(m|pu)$"),
    re.compile(r"^(pole_width|coil_width)$"),
    re.compile(r"^(Distance|Dicke)_\d+$"),
)
_FIT_JOINT = re.compile(r"^(pm_)?alpha_v\d?$")  # V opening angle: only with the magnet widths (last resort)


def _rotor_valid(type_id: str, params: dict) -> bool:
    from .catalog import apply_gap_drives

    p = dict(params)
    try:
        p.update(apply_gap_drives(type_id, p))
        return generate_machine(type_id, p, num_poles=min(2, 2 * int(p["Zp"]))).valid
    except (KeyError, ValueError, ZeroDivisionError):
        return False


def fit_rotor_to_poles(type_id: str, params: dict, min_factor: float = 0.3) -> dict:
    """Rotor inputs that make the rotor of ``params`` (stator and rotor inputs, e.g. right after a new number of pole
    pairs) valid again: the first group of dimensions tied to the pole pitch (magnet widths, pole arcs, pole and coil
    widths, barrier distances and thicknesses – each rotor of a double rotor alone; then all of them together with
    the V opening angles) is shrunk by the
    largest common factor ≥ ``min_factor`` that removes the overlap. Empty when the rotor is valid or nothing helps."""
    if _rotor_valid(type_id, params):
        return {}
    rotor_keys = [p.key for p in MACHINE_TYPES[type_id].rotor_params if p.kind == "float" and p.key in params]
    groups, joint = [], []
    for prefix in ("", "o_"):
        side = [k for k in rotor_keys if k.startswith(prefix) and (prefix or not k.startswith("o_")) and params[k] > 0]
        for pattern in _FIT_GROUPS:
            keys = [k for k in side if pattern.match(k.removeprefix(prefix))]
            if keys:
                groups.append(keys)
        joint += [k for k in side if _FIT_JOINT.match(k.removeprefix(prefix))]
    groups.append([k for g in groups for k in g] + joint)  # all of them together, V angles included

    def scaled(keys, f):
        return {k: round(params[k] * f, 3) for k in keys}

    for keys in groups:
        if not keys or not _rotor_valid(type_id, params | scaled(keys, min_factor)):
            continue
        lo, hi = min_factor, 1.0  # lo valid, hi invalid: the largest valid factor
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if _rotor_valid(type_id, params | scaled(keys, mid)):
                lo = mid
            else:
                hi = mid
        return scaled(keys, lo)
    return {}
