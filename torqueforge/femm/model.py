"""Build a FEMM magnetostatic model (as a :class:`Sketch` plus materials/boundaries) from the
machine parameters, the winding and the excitation.

Model layout
------------
* Only the smallest symmetric sector is drawn (or the full machine): ``t = gcd(Q, p)``; if ``Q/t``
  is even the sector spans 180°/t with anti-periodic boundaries, otherwise 360°/t with periodic ones.
* Rotor and stator are coupled by an *air gap element* (AGE) between two arcs in the middle of the
  air gap. The rotor position is the AGE's inner angle (outer angle for a rotor outside the stator), so
  rotating the rotor needs no remeshing. Double-rotor machines have one AGE per air gap.
* Coil sides are homogenised: each one is a block with a source current density. The two slotted sides
  of a double-rotor stator carry the same winding in series (own materials and groups for the outer side).
* Every rotor's first pole drives flux radially *outwards* through its air gap (outer rotors included),
  so both rotors of a double-rotor machine drive the same flux through the stator.
"""

from __future__ import annotations

import functools
import itertools
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from shapely.geometry import Polygon

from ..geometry.catalog import (
    HESM_TYPES,
    MACHINE_TYPES,
    outer_rotor_geom,
    outer_rotor_turn,
    outer_side_shift,
    skew_offsets,
)
from ..geometry.rotors.shaft import BORE_KEY, shaft_bore_radius
from ..geometry.rotors.sleeve import MIN_CLEARANCE, sleeve_thickness
from ..geometry.stator import (
    calculate_stator_slot_parameters,
    generate_stator,
    generate_stator_geometry,
    is_yokeless,
    outer_side_geom,
    slot_profile,
    yokeless_profile,
    yokeless_slot_parameters,
)
from ..slot_fill import SlotSection, slot_section
from ..winding import PHASE_NAMES, Conductor, WindingLayout, parallel_path_options, series_turns, slot_turns
from .analysis import phase_a_axis_el
from .sketch import Sketch

DEFAULT_SOLVER = "own"  # field solver unless chosen otherwise: TorqueForge's own ("own") or FEMM 5 ("femm")

MU0 = 4e-7 * math.pi
# FEMM group numbers of the mesh elements (block labels). Coil sides use 10..15 (phase/sign).
ROTOR_GROUP, STATOR_GROUP = 1, 2  # air, shaft, wedges, field coils
STATOR_IRON_GROUP, ROTOR_IRON_GROUP, MAGNET_GROUP = 3, 4, 5
# field coils (EESM): own groups for the field flux linkage – (+ side, - side) per field winding ("" / outer "o")
FIELD_GROUPS = {"": (6, 7), "o": (8, 9)}
SLEEVE_GROUP = 30  # rotor sleeve (retaining ring on the rotor surface)
WEDGE_GROUP = 31  # rotor slot wedges and pole separators (field-wound rotors)
ROTOR_GROUPS = (ROTOR_GROUP, ROTOR_IRON_GROUP, MAGNET_GROUP, 6, 7, 8, 9, SLEEVE_GROUP,
                WEDGE_GROUP)  # elements moving with the rotor
AGE, AGE_OUTER = "AGE", "AGE2"  # air-gap elements of the inner and (double rotor) the outer air gap
OUTER_SIDE_GROUP_OFFSET = 10  # coil groups of the outer side of a double-rotor stator: 20..25
OUTER_SIDE_SUFFIX = " o"  # material suffix of the outer-side coils / outer field winding of a double rotor
SUPPORTED_TYPES = tuple(MACHINE_TYPES)
_FIELD_ROTORS = ("eesm", "eesm_non_salient", "outer_eesm", "outer_eesm_non_salient", *HESM_TYPES)
FIELD_WOUND_TYPES = tuple(t for t, m in MACHINE_TYPES.items()
                          if t in _FIELD_ROTORS or any(p in _FIELD_ROTORS for p in m.rotor_parts))
_MESH_FACTOR = {"coarse": 1.0, "normal": 1.6, "fine": 2.5, "very_fine": 4.0, "femm_auto": 1.6}


@dataclass(frozen=True)
class Symmetry:
    kind: str  # "full" | "periodic" | "antiperiodic"
    angle_deg: float
    n_slots: int
    n_poles: int
    repeats: int  # sectors in the full machine

    @property
    def description(self) -> str:
        if self.kind == "full":
            return "Full machine (360°)"
        return (f"{self.angle_deg:g}° sector, {self.kind} ({self.n_slots} slots, {self.n_poles} pole"
                f"{'s' if self.n_poles > 1 else ''}, ×{self.repeats})")


def model_symmetry(slots: int, poles: int, full: bool = False, antiperiodic: bool = True) -> Symmetry:
    """Smallest sector of the machine. ``antiperiodic=False`` for rotors whose neighbouring poles are
    not mirror images with opposite sign (consequent pole): then only whole pole pairs repeat."""
    p = poles // 2
    if full:
        return Symmetry("full", 360.0, slots, poles, 1)
    t = math.gcd(slots, p)
    if antiperiodic and (slots // t) % 2 == 0:  # then p/t is odd: one half-period repeats with opposite sign
        return Symmetry("antiperiodic", 180.0 / t, slots // (2 * t), p // t, 2 * t)
    if t == 1:
        return Symmetry("full", 360.0, slots, poles, 1)
    return Symmetry("periodic", 360.0 / t, slots // t, poles // t, t)


@dataclass
class CoilSide:
    slot: int
    side: str
    phase: int
    sign: int
    point: tuple[float, float]
    area_mm2: float
    material: str
    group: int


@dataclass
class FemmModel:
    sketch: Sketch
    materials: dict[str, dict]  # name -> {"library": name} | {"curve": database id} | {"mu": , "Hc": , "J": }
    boundaries: dict[str, dict]  # name -> {"format": int, "ia": float, "oa": float}
    symmetry: Symmetry
    coil_sides: list[CoilSide]
    depth_mm: float
    rotor_angle_deg: float
    precision: float
    min_angle: float
    r_age: float  # radius of the air-gap element centre line
    turns_per_side: float  # turns of one coil side (1 for J excitation)
    parallel_paths: int
    excitation: dict = field(default_factory=dict)  # summary for display
    field_excitation: dict = field(default_factory=dict)  # rotor field winding (EESM), empty otherwise
    pole_pairs: int = 1
    a_axis_el: float = 0.0  # electrical angle of the positive phase-A flux axis [deg]
    slots: int = 0
    r_yoke_inner: float = 0.0  # stator radius where the yoke begins (bore + slot depth) [mm]
    yoke_band: tuple[float, float] = (0.0, math.inf)  # radial extent of the stator yoke [mm]
    arrangement: str = "inner"  # "inner" | "outer" | "double"
    half_wave: bool = False  # field half-wave symmetric per element (see ``half_wave``): half a period suffices
    # air-gap elements: {"name", "rotor_inside", "r_in", "r_out"} (AGE arc radii) – the first one is the
    # reference for the air-gap field
    ages: list = field(default_factory=lambda: [{"name": AGE, "rotor_inside": True}])
    # outlines ((x, y), …) of the magnet pieces of the modelled section, rotor at 0° (magnet-loss segmentation)
    magnet_pieces: tuple = ()
    # outlines of the rotor wedges / pole separators of the modelled section, rotor at 0° (wedge losses)
    wedge_pieces: tuple = ()
    # rotor step skew: angles of the axial rotor segments against the unskewed rotor [° mech] (() = unskewed); every
    # analysis solves one slice per segment (``runner.run_study``)
    skew_offsets: tuple = ()


def _polar(r: float, th_deg: float) -> tuple[float, float]:
    t = math.radians(th_deg)
    return (r * math.cos(t), r * math.sin(t))


def _rot(p, deg):
    t = math.radians(deg)
    return (p[0] * math.cos(t) - p[1] * math.sin(t), p[0] * math.sin(t) + p[1] * math.cos(t))


def stator_sides(type_id: str, geom: dict) -> list[tuple[str, dict]]:
    """Slotted surfaces of the stator ``(side, slot parameters)``: "inner" = slots open at the bore R_in
    (inner runner, inner side of a double-rotor stator), "outer" = slots open at R_out."""
    arr = MACHINE_TYPES[type_id].arrangement
    if arr == "double" and is_yokeless(geom):  # tooth segments with through-slots: one surface description
        return [("yokeless", yokeless_slot_parameters(geom))]
    out = []
    if arr != "outer":
        out.append(("inner", calculate_stator_slot_parameters(geom)))
    if arr != "inner":
        out.append(("outer", calculate_stator_slot_parameters(outer_side_geom(geom) if arr == "double" else geom,
                                                              side="outer")))
    return out


def rotor_parts(type_id: str, geom: dict) -> list[dict]:
    """Rotors of the machine (inner one first): ``{"type_id", "geom", "outer", "r_gap"}`` – the rotor type
    and parameters that build it, whether it lies outside the stator and its radius at the air gap (the outside of
    the sleeve, if the rotor has one)."""
    mt = MACHINE_TYPES[type_id]
    if mt.arrangement != "double":
        r_gap = mt.outer_radius(geom) + (sleeve_thickness(geom) if mt.arrangement == "inner" else 0.0)
        return [{"type_id": type_id, "geom": geom, "outer": mt.arrangement == "outer", "r_gap": r_gap}]
    inner_id, outer_id = mt.rotor_parts
    g_o = outer_rotor_geom(geom)
    g_o.setdefault("z_p", geom["Zp"])
    return [{"type_id": inner_id, "geom": geom, "outer": False, "r_gap": MACHINE_TYPES[inner_id].outer_radius(geom)},
            {"type_id": outer_id, "geom": g_o, "outer": True, "r_gap": MACHINE_TYPES[outer_id].outer_radius(g_o)}]


def machine_gaps(type_id: str, geom: dict) -> list[tuple[float, float, bool]]:
    """Air gaps ``(r_lo, r_hi, rotor inside)`` (inner gap first); raises if a rotor touches the stator."""
    out = []
    for part in rotor_parts(type_id, geom):
        if part["outer"]:
            if part["r_gap"] <= geom["R_out"]:
                raise ValueError("The outer rotor's inner radius must be larger than the stator radius R_out.")
            out.append((geom["R_out"], part["r_gap"], False))
        else:
            if part["r_gap"] >= geom["R_in"]:
                raise ValueError("Rotor outer radius must be smaller than the bore radius.")
            t_sl = sleeve_thickness(part["geom"]) if MACHINE_TYPES[part["type_id"]].arrangement == "inner" else 0.0
            if t_sl and geom["R_in"] - part["r_gap"] < MIN_CLEARANCE:
                raise ValueError(f"The rotor sleeve leaves {geom['R_in'] - part['r_gap']:.2f} mm of air gap – at least "
                                 f"{MIN_CLEARANCE:g} mm must remain.")
            out.append((part["r_gap"], geom["R_in"], True))
    return out


def mesh_sizes(geom: dict, quality: str, type_id: str | None = None) -> dict:
    """Element sizes [mm] per region and arc resolution [deg] derived from the geometry (``type_id``:
    machine type for outer runners / double rotors; without it an inner runner is assumed)."""
    s = _MESH_FACTOR.get(quality, 1.6)
    if type_id is None:
        sides = [("inner", calculate_stator_slot_parameters(geom))]
        gaps = [(geom["r_out"], geom["R_in"], True)]
    else:
        sides, gaps = stator_sides(type_id, geom), machine_gaps(type_id, geom)
    gap = min(hi - lo for lo, hi, _ in gaps)
    h_m = geom.get("magnet_thickness", gap * 4)
    iron = min(sp["tooth_width"] for _, sp in sides) / (1.5 * s)
    out = {
        "gap": gap / (2 * s),
        "magnet": h_m / (2 * s),
        "iron": iron,
        "coil": min(min(sp["B_s1"], sp["H_s2"]) for _, sp in sides) / (2 * s),
        "shaft": 3 * iron,
        "auto": quality == "femm_auto",
    }
    out["age_deg"] = math.degrees(out["gap"] / max(hi for _, hi, _ in gaps))
    out["arc_deg"] = max(out["age_deg"], 0.25)
    return out


def _coil_material(phase: int, sign: int) -> str:
    return f"Coil {PHASE_NAMES[phase]}{'+' if sign > 0 else '-'}"


def with_phase_angle(excitation: dict, winding: WindingLayout, pole_pairs: int, rotor_angle_deg: float) -> dict:
    """Return the excitation with ``phase_angle`` (φ, relative to phase A) filled in.

    With ``angle_ref == "dq"`` the current is given in the rotor frame by its angle γ from the q-axis
    (i_d = -Î sin γ, i_q = Î cos γ); the d-axis is the centre of the first rotor pole (a hybrid excitation: the axis
    of the field winding and of its magnets, which aid it – the same d-axis as ``runner.dq_angle``)."""
    exc = dict(excitation)
    if exc.get("angle_ref") == "dq":
        theta = pole_pairs * rotor_angle_deg + 90.0 - phase_a_axis_el(winding)  # d-axis seen from phase A
        exc["phase_angle"] = (theta + 90.0 + float(exc.get("current_angle", 0.0)) + 180.0) % 360.0 - 180.0
    return exc


def field_range_problem(type_id: str, values: dict) -> str:
    """The minimum field current I_f,min (``values["field_current_min"]``) outside its limits, else "": every
    field-wound machine −I_f,max ≤ I_f,min < I_f,max – in a HESM a negative field current weakens aiding magnets, in an
    EESM it reverses the rotor field (both need a 4-quadrant field converter; an inverse-flux simulation model over
    both signs of i_f)."""
    i_min, i_max = float(values.get("field_current_min", 0.0) or 0.0), float(values.get("field_current_max", 0.0) or 0.0)
    if not (math.isfinite(i_min) and math.isfinite(i_max)) or i_max <= 0:
        return ""
    lo = -i_max
    if lo <= i_min < i_max:
        return ""
    return (f"Minimum field current I_f,min = {i_min:g} A: it needs −I_f,max ≤ I_f,min < I_f,max (here {lo:g} A ≤ "
            f"I_f,min < {i_max:g} A).")


def field_min_fraction(type_id: str, values: dict) -> float:
    """I_f,min / I_f,max of the field current range of the maps (0: the default 0 … I_f,max), limited to what the
    machine allows (:func:`field_range_problem` names a value outside): −1 … < 1."""
    i_min, i_max = float(values.get("field_current_min", 0.0) or 0.0), float(values.get("field_current_max", 0.0) or 0.0)
    if not (math.isfinite(i_min) and math.isfinite(i_max)) or i_max <= 0 or i_min == 0:
        return 0.0
    lo = i_min / i_max
    return float(min(max(lo, -1.0), 1.0 - 1e-6))


def gamma_of_phase_angle(phase_angle_deg: float, winding: WindingLayout, pole_pairs: int,
                         rotor_angle_deg: float) -> float:
    """The current angle γ (rotor frame, from the q-axis) of a current given by its phase angle φ relative to phase A
    – the inverse of :func:`with_phase_angle`."""
    theta = pole_pairs * rotor_angle_deg + 90.0 - phase_a_axis_el(winding)
    return (phase_angle_deg - theta - 90.0 + 180.0) % 360.0 - 180.0


def half_wave(winding: WindingLayout, antiperiodic: bool) -> bool:
    """True if the field is half-wave symmetric in every mesh element: half an electrical period on,
    B (A, H, J) is the negative in every stator element and the same in every rotor element (rotor frame).
    Holds when the machine repeats with opposite sign every pole pitch: alternating poles and a whole
    number of slots per pole whose winding is the negative of the previous pole's."""
    q, poles = winding.slots, winding.poles
    if not antiperiodic or q % poles:
        return False
    flip = lambda c: None if c is None else Conductor(c.phase, -c.sign)
    pitch = q // poles
    return all(winding.slot_sides(k + pitch) == tuple(flip(c) for c in winding.slot_sides(k)) for k in range(q))


def sixth_period(winding: WindingLayout, antiperiodic: bool) -> bool:
    """True if one sixth of an electrical period (60° el.) determines the whole period, i.e.
    A(θ+60°) = −B(θ), B(θ+60°) = −C(θ), C(θ+60°) = −A(θ) (``analysis.reconstruct_full_period``).

    Holds when the stator, rotated by k slot pitches, maps the winding onto itself with the phases
    permuted: the rotor is then k·p·360°/Q el. further on. Either that shift is 60° el. and the coils of
    phase A take the places of −B (B of −C, C of −A), or – for rotors whose poles alternate (``antiperiodic``:
    half a period on, all fields are reversed) – it is 240° el. and A takes the places of +B."""
    q, p = winding.slots, winding.poles // 2
    sides = [winding.slot_sides(s) for s in range(q)]
    # ψ_X(θ + shift) = Σ_s w_X(s + k)·f(s, θ): phase A must sit at slot s + k where slot s holds B
    prev = lambda c, sign: None if c is None else Conductor((c.phase - 1) % 3, sign * c.sign)
    for k in range(q):
        shift = (6 * p * k) % (6 * q)  # electrical shift in units of 60°/q
        for target, sign in ((q, -1), (4 * q, 1)):
            if shift != target or (sign > 0 and not antiperiodic):
                continue
            # slot s + k holds what slot s holds, with every phase X replaced by sign·(X − 1)
            if all(sides[(s + k) % q] == tuple(prev(c, sign) for c in sides[s]) for s in range(q)):
                return True
    return False


def phase_current_factors(phase_angle_deg: float) -> list[float]:
    """cos of the three phase currents at the given phase angle (A, B lagging 120°, C leading)."""
    return [math.cos(math.radians(phase_angle_deg - 120.0 * k)) for k in range(3)]


def build_model(type_id: str, params: dict, winding: WindingLayout | None, excitation: dict,
                settings: dict) -> FemmModel:
    geom = dict(params)
    mt = MACHINE_TYPES[type_id]
    geom.setdefault("z_p", geom["Zp"])
    if mt.arrangement != "outer":  # inner rotor: its radius at the air gap
        geom["r_out"] = mt.outer_radius(geom)
    gaps = machine_gaps(type_id, geom)
    Q, poles = geom["N_slot"], 2 * geom["Zp"]
    if winding is None:
        raise ValueError(f"No symmetric three-phase winding for Q = {Q}, 2p = {poles}.")

    excitation = with_phase_angle(excitation, winding, geom["Zp"], float(settings.get("rotor_angle", 0.0)))
    sym = model_symmetry(Q, poles, settings.get("extent") == "full", mt.antiperiodic)
    mesh = mesh_sizes(geom, settings.get("mesh", "normal"), type_id)
    auto = mesh["auto"]
    ms = (lambda key: 0.0) if auto else (lambda key: mesh[key])
    sk = Sketch()
    theta = sym.angle_deg
    full = sym.kind == "full"
    double = mt.arrangement == "double"

    # Air-gap elements between arcs at 1/3 and 2/3 of each gap
    ages = []
    for i, (lo, hi, rotor_inside) in enumerate(gaps):
        g = hi - lo
        ages.append({"name": AGE if i == 0 else AGE_OUTER, "rotor_inside": rotor_inside, "r_lo": lo, "r_hi": hi,
                     "r_in": lo + g / 3, "r_out": lo + 2 * g / 3, "deg": math.degrees(mesh["gap"] / hi)})
    age_in = next((a for a in ages if a["rotor_inside"]), None)  # gap of the inner rotor
    age_out = next((a for a in ages if not a["rotor_inside"]), None)  # gap of the outer rotor

    # Stator: slotted surfaces, the yoke between them
    sides = stator_sides(type_id, geom)
    if geom.get("stator_import") is not None:  # imported from a DXF drawing (torqueforge.dxf_import)
        imp = geom["stator_import"]
        _draw_imported_stator(sk, imp, sym, mesh)
        depth = imp.slot_params["slot_depth"]
        yoke = ((geom["R_in"], geom["R_out"] - depth) if imp.side == "outer"
                else (geom["R_in"] + depth, geom["R_out"]))
    elif sides[0][0] == "yokeless":  # separate tooth segments, no yoke
        _draw_yokeless_stator(sk, sides[0][1], sym, mesh)
        yoke = (math.inf, -math.inf)
    else:
        back = None if double else (geom["R_out"] if mt.arrangement == "inner" else geom["R_in"])
        depth = {side: sp["slot_depth"] for side, sp in sides}
        for _, sp in sides:
            _draw_stator(sk, sp, sym, mesh, back)
        yoke = (geom["R_in"] + depth.get("inner", 0.0), geom["R_out"] - depth.get("outer", 0.0))
        sk.label(*_polar(sum(yoke) / 2, 180.0 / Q), "Stator iron", mesh_size=ms("iron"), group=STATOR_IRON_GROUP)
    if full and mt.arrangement == "outer":  # inside the stator (A0 at R_in): not part of the problem
        sk.label(0.0, 0.0, "<No Mesh>")

    # Rotors
    field_exc = {}
    magnets: list = []  # outlines of the magnet pieces (magnet-loss segmentation)
    wedges: list = []  # outlines of the rotor wedges (wedge losses)
    parts = rotor_parts(type_id, geom)
    for part in parts:
        r_age = age_out["r_out"] if part["outer"] else age_in["r_in"]
        suffix = OUTER_SIDE_SUFFIX.strip() if double and part["outer"] else ""
        if part["type_id"] == "spmsm" and part["geom"].get("rotor_import") is None:  # exact arcs (magnets on circles)
            _draw_spmsm_rotor(sk, part["geom"], sym, mesh, r_age, settings, magnets)
            sk.label(*_polar((r_age + part["r_gap"]) / 2, theta / 2), "Air", mesh_size=ms("gap"), group=ROTOR_GROUP)
        else:
            turn = outer_rotor_turn(geom) if double and part["outer"] else (0.0, False)
            fe = _draw_generic_rotor(sk, part["type_id"], part["geom"], sym, mesh, excitation, r_age,
                                     outer=part["outer"], field_suffix=suffix, magnets=magnets, wedges=wedges,
                                     turn=turn)
            if fe:
                field_exc[suffix] = fe

    # Air-gap element arcs; the stator side of each gap is labelled here (the rotors label their side)
    for a in ages:
        g_in, g_out = (ROTOR_GROUP, STATOR_GROUP) if a["rotor_inside"] else (STATOR_GROUP, ROTOR_GROUP)
        sk.arc((0, 0), a["r_in"], 0, theta, a["deg"], boundary=a["name"], group=g_in)
        sk.arc((0, 0), a["r_out"], 0, theta, a["deg"], boundary=a["name"], group=g_out)
        if full:  # the closed ring between the AGE arcs is handled by the AGE and must not be meshed
            sk.label(*_polar((a["r_in"] + a["r_out"]) / 2, 0.0), "<No Mesh>")
        r_air = (a["r_out"] + a["r_hi"]) / 2 if a["rotor_inside"] else (a["r_lo"] + a["r_in"]) / 2
        sk.label(*_polar(r_air, theta / 2), "Air", mesh_size=ms("gap"), group=STATOR_GROUP)
    if not full:  # sector edges through rotor(s) and stator
        s_lo = age_in["r_out"] if age_in else geom["R_in"]
        s_hi = age_out["r_in"] if age_out else geom["R_out"]
        for ang in (0.0, theta):
            if age_in:
                sk.line((0, 0), _polar(age_in["r_in"], ang), group=ROTOR_GROUP)
            sk.line(_polar(s_lo, ang), _polar(s_hi, ang), group=STATOR_GROUP)
            if age_out:
                sk.line(_polar(age_out["r_out"], ang), _polar(parts[-1]["geom"]["r_out"], ang), group=ROTOR_GROUP)

    # Coil sides with source current density
    coil_sides, exc_summary, turns_side = _coil_sides(sk, type_id, geom, sym, winding, excitation, mesh, auto)

    sk.finalize()
    for part in parts:  # pockets closed by a rotor sleeve
        t_sl = sleeve_thickness(part["geom"]) if not part["outer"] and mt.arrangement == "inner" else 0.0
        if t_sl:
            label_sleeve_pockets(sk, part["r_gap"] - t_sl, mesh)
    problems = sk.region_report()
    if problems and sk.repair():
        problems = sk.region_report()
    if problems:
        raise ValueError("Model topology check failed: " + "; ".join(problems[:4])
                         + (f" (+{len(problems) - 4} more)" if len(problems) > 4 else ""))
    boundaries = {"A0": {"format": 0}}
    if not full:
        fmt = 4 if sym.kind == "periodic" else 5
        for name in sk.pair_periodic(0.0, theta, "PB"):
            boundaries[name] = {"format": fmt}
    rotor_angle = float(settings.get("rotor_angle", 0.0))
    for a in ages:  # the rotor side of each AGE carries the rotor position
        boundaries[a["name"]] = {"format": 7 if sym.kind == "antiperiodic" else 6,
                                 "ia": rotor_angle if a["rotor_inside"] else 0.0,
                                 "oa": 0.0 if a["rotor_inside"] else rotor_angle}

    materials = _materials(settings, coil_sides, exc_summary)
    for suffix, fe in field_exc.items():
        for sign in (1, -1):
            materials[f"Field {suffix}{'+' if sign > 0 else '-'}"] = {"mu": 1.0, "Hc": 0.0, "J": sign * fe["J"]}
    field_summary = dict(field_exc.get("", field_exc.get("o", {})))
    if "" in field_exc and "o" in field_exc:  # double rotor: the outer field winding in series
        field_summary |= {"J_outer": field_exc["o"]["J"], "side_area_outer_mm2": field_exc["o"]["side_area_mm2"]}
    # the field current range [I_f,min, I_f,max] of the maps: only set when I_f,min ≠ 0, so the model of the
    # default (0 … I_f,max) is the same as before
    lo = field_min_fraction(type_id, excitation) if field_summary and field_summary.get("mode") != "current_density" \
        else 0.0
    if lo:
        field_summary["min_fraction"] = lo
    model = FemmModel(
        field_excitation=field_summary,
        pole_pairs=int(geom["Zp"]),
        a_axis_el=phase_a_axis_el(winding),
        slots=int(Q),
        r_yoke_inner=yoke[0],
        yoke_band=yoke,
        arrangement=mt.arrangement,
        half_wave=half_wave(winding, mt.antiperiodic),
        ages=[{k: a[k] for k in ("name", "rotor_inside", "r_in", "r_out")} for a in ages],
        sketch=sk, materials=materials, boundaries=boundaries, symmetry=sym, coil_sides=coil_sides,
        depth_mm=float(settings.get("stack_length", 100.0)), rotor_angle_deg=rotor_angle,
        precision=float(settings.get("precision", 1e-8)), min_angle=float(settings.get("min_angle", 30.0)),
        r_age=(ages[0]["r_in"] + ages[0]["r_out"]) / 2, turns_per_side=turns_side,
        parallel_paths=int(excitation.get("parallel_paths", 1)) if excitation.get("mode", "turns_current") == "turns_current" else 1,
        excitation=exc_summary,
        magnet_pieces=tuple(magnets),
        wedge_pieces=tuple(wedges),
        skew_offsets=skew_offsets(geom),
    )
    return model


# ---------------------------------------------------------------------- stator
def _draw_stator(sk: Sketch, sp: dict, sym: Symmetry, mesh: dict, back_radius: float | None) -> None:
    """Slots of one slotted surface (``sp["side"]``: at the bore or at R_out) and the tooth tips on that
    surface; ``back_radius``: the stator's other surface, drawn as the A0 boundary (None: double rotor)."""
    prof = slot_profile(sp)
    Q = sp["N_slot"]
    R_gap = sp.get("R_gap", sp["R_in"])
    alpha_deg = math.degrees(sp["alpha_STA"])
    pitch = 360.0 / Q
    G = STATOR_GROUP
    beta = math.degrees(math.asin(sp["B_s0"] / 2 / R_gap))  # half opening angle at the air gap
    arc_deg = mesh["arc_deg"]

    for k in range(sym.n_slots):
        rot = -(90.0 - alpha_deg) + k * pitch
        T = lambda p, rot=rot: _rot(p, rot)
        M = lambda p: (-p[0], p[1])
        a1, a2, w2, tw, tb = prof["a1"], prof["a2"], prof["w2"], prof["t_wall"], prof["t_bottom"]
        top, bot = (0.0, prof["y_top"]), (0.0, w2[1])
        wedge = abs(w2[1] - a2[1]) > sk.tol  # tooth-tip height H_s1 = 0: no wedge, the coil meets the opening
        for side in (lambda p: p, M):
            sk.polyline([T(side(a1)), T(side(a2)), T(side(w2)), T(side(tw))], group=G)
        if wedge:
            sk.line(T(a2), T(M(a2)), group=G)  # opening / wedge
        sk.polyline([T(w2), T(bot), T(M(w2))], group=G)  # wedge / coil
        sk.line(T(bot), T(top), group=G)  # between the two coil sides
        if prof["fillet_center"] is not None:  # corner fillets (CCW; mirrored: angle a -> 180° − a)
            fc, s0, s1 = prof["fillet_center"], math.degrees(prof["fillet_start"]), math.degrees(prof["fillet_end"])
            sk.arc(T(fc), sp["R"], s0 + rot, s1 + rot, 2.0, group=G)
            sk.arc(T(M(fc)), sp["R"], 180.0 - s1 + rot, 180.0 - s0 + rot, 2.0, group=G)
        if prof["bottom"] == "curved":  # arc concentric with the stator, split at the centre line
            a_b = math.degrees(math.atan2(tb[1], tb[0]))
            rho = abs(prof["y_top"])
            sk.arc((0.0, 0.0), rho, 90.0 + rot, a_b + rot, arc_deg, group=G)
            sk.arc((0.0, 0.0), rho, 180.0 - a_b + rot, 90.0 + rot, arc_deg, group=G)
        else:
            sk.polyline([T(tb), T(top), T(M(tb))], group=G)
        if wedge:  # wedge (non-magnetic) label
            sk.label(*T((0.0, (a2[1] + w2[1]) / 2)), "Air", mesh_size=0.0 if mesh["auto"] else mesh["gap"] * 2,
                     group=G)

    # Tooth tips on the air-gap surface between the slot openings
    centers = [(k + 0.5) * pitch for k in range(sym.n_slots)]
    span = 360.0 if sym.kind == "full" else sym.angle_deg
    if sym.kind == "full":
        for k, c in enumerate(centers):
            nxt = centers[(k + 1) % Q] + (360.0 if k == Q - 1 else 0.0)
            sk.arc((0, 0), R_gap, c + beta, nxt - beta, arc_deg, group=G)
    else:
        sk.arc((0, 0), R_gap, 0.0, centers[0] - beta, arc_deg, group=G)
        for c, nxt in itertools.pairwise(centers):
            sk.arc((0, 0), R_gap, c + beta, nxt - beta, arc_deg, group=G)
        sk.arc((0, 0), R_gap, centers[-1] + beta, sym.angle_deg, arc_deg, group=G)
    if back_radius is not None:
        sk.arc((0, 0), back_radius, 0, span, 2.0, boundary="A0", group=G)


def _draw_imported_stator(sk: Sketch, imp, sym: Symmetry, mesh: dict) -> None:
    """Stator imported from a DXF drawing (:class:`torqueforge.dxf_import.ImportedStator`): the outlines of its
    regions in the modelled sector (the sector edges are drawn by :func:`build_model`), chords on the air-gap circle
    and on a round back as exact arcs; the back of the stator carries the A0 boundary. Iron and slot air / wedges
    are labelled here, the coil sides by :func:`_coil_sides`."""
    import shapely

    from ..geometry.shapes import interior_point, regions

    full = sym.kind == "full"
    theta = sym.angle_deg
    polys, para, _ = imp.build(imp.n_slot if full else sym.n_slots, 0.0)
    G = STATOR_GROUP
    r_gap, r_back = imp.r_gap, imp.r_back
    radii = (r_gap, r_back)
    depth = imp.slot_params["slot_depth"]
    outward = imp.side == "inner"  # the back lies outside the gap side
    back = lambda a, b: ((math.hypot((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) > r_gap + depth + 1e-6) if outward else
                         (math.hypot((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) < r_gap - depth - 1e-6))
    parts = ([("iron", q) for q in _clean(polys["iron"])]
             + [("air", q) for k in ("wedge", "slot_air") for q in _clean(polys[k])]
             + [("coil", cs["geometry"]) for cs in para["coil_sides"]])
    # the outer contour only (exterior rings): a seam or hole inside the stator never carries A0
    outline = shapely.MultiLineString([q.exterior for q in shapely.get_parts(
        shapely.union_all([q for _, q in parts], grid_size=1e-7))])
    chords = {R: [] for R in radii}
    for _, poly in parts:
        for ring in (poly.exterior, *poly.interiors):
            pts = [_snap_point(c, radii) for c in list(ring.coords)[:-1]]
            for a, b in itertools.pairwise([*pts, pts[0]]):
                if not full and (_on_ray(a, b, 0.0) or _on_ray(a, b, theta)):
                    continue
                R = _chord_radius(a, b, radii)
                if R is not None:
                    chords[R].append((a, b))
                    continue
                on_back = back(a, b) and outline.distance(shapely.Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)) < 1e-6
                sk.line(a, b, boundary="A0" if on_back else "", group=G)
    for R, cs in chords.items():
        for lo, hi in _merge_chord_spans(cs):
            sk.arc((0, 0), R, lo, hi, mesh["arc_deg"], boundary="A0" if R == r_back and R != r_gap else "", group=G)
    size = (lambda key: 0.0) if mesh["auto"] else (lambda key: mesh[key])
    for role, poly in parts:
        if role == "coil":
            continue
        for q in regions(poly.buffer(-1e-5)) or [poly]:  # pockets joined by a zero-width neck: one label each
            if q.area < _MIN_REGION_AREA:
                continue
            if role == "iron":
                sk.label(*interior_point(q), "Stator iron", mesh_size=size("iron"), group=STATOR_IRON_GROUP)
            else:
                sk.label(*interior_point(q), "Air", mesh_size=0.0 if mesh["auto"] else mesh["gap"] * 2, group=G)


def _draw_yokeless_stator(sk: Sketch, sp: dict, sym: Symmetry, mesh: dict) -> None:
    """Yokeless, segmented stator: through-slots from the inner to the outer air gap (tooth tips on both
    sides, coil sides between them), every tooth segment a separate iron region with its own label."""
    prof = yokeless_profile(sp)
    Q = sp["N_slot"]
    R_in, R_out = sp["R_in"], sp["R_out"]
    alpha_deg = math.degrees(sp["alpha_STA"])
    pitch = 360.0 / Q
    G = STATOR_GROUP
    arc_deg = mesh["arc_deg"]
    size = (lambda key: 0.0) if mesh["auto"] else (lambda key: mesh[key])
    a1, a2, w2, ow2, oa2, oa1 = (prof[k] for k in ("a1", "a2", "w2", "ow2", "oa2", "oa1"))
    for k in range(sym.n_slots):
        rot = -(90.0 - alpha_deg) + k * pitch
        T = lambda p, rot=rot: _rot(p, rot)
        M = lambda p: (-p[0], p[1])
        bot, top = (0.0, w2[1]), (0.0, ow2[1])
        for side in (lambda p: p, M):  # tooth flanks with both tips
            sk.polyline([T(side(q)) for q in (a1, a2, w2, ow2, oa2, oa1)], group=G)
        sk.polyline([T(w2), T(bot), T(M(w2))], group=G)  # inner wedge / coil
        sk.line(T(bot), T(top), group=G)  # between the two coil sides
        sk.polyline([T(ow2), T(top), T(M(ow2))], group=G)  # coil / outer wedge
        for tip, end in ((a2, w2), (oa2, ow2)):  # wedges (non-magnetic); none for a tooth-tip height of 0
            if abs(end[1] - tip[1]) > sk.tol:
                sk.line(T(tip), T(M(tip)), group=G)  # opening / wedge
                sk.label(*T((0.0, (tip[1] + end[1]) / 2)), "Air", mesh_size=0.0 if mesh["auto"] else mesh["gap"] * 2,
                         group=G)

    centers = [(k + 0.5) * pitch for k in range(sym.n_slots)]
    for R, b_half in ((R_in, sp["B_s0"] / 2), (R_out, sp["B_s0_o"] / 2)):  # tooth tips on both gap surfaces
        beta = math.degrees(math.asin(b_half / R))
        if sym.kind == "full":
            for k, c in enumerate(centers):
                nxt = centers[(k + 1) % Q] + (360.0 if k == Q - 1 else 0.0)
                sk.arc((0, 0), R, c + beta, nxt - beta, arc_deg, group=G)
        else:
            sk.arc((0, 0), R, 0.0, centers[0] - beta, arc_deg, group=G)
            for c, nxt in itertools.pairwise(centers):
                sk.arc((0, 0), R, c + beta, nxt - beta, arc_deg, group=G)
            sk.arc((0, 0), R, centers[-1] + beta, sym.angle_deg, arc_deg, group=G)

    # one label per tooth segment (on its centre line; the cut teeth at the sector edges just inside)
    r_mid = (R_in + R_out) / 2
    inset = 0.25 * math.degrees(sp["tooth_width"] / r_mid)
    if sym.kind == "full":
        angles = [k * pitch for k in range(Q)]
    else:
        angles = [inset] + [k * pitch for k in range(1, sym.n_slots)] + [sym.angle_deg - inset]
    for ang in angles:
        sk.label(*_polar(r_mid, ang), "Stator iron", mesh_size=size("iron"), group=STATOR_IRON_GROUP)


# ---------------------------------------------------------------------- rotor
def _draw_spmsm_rotor(sk: Sketch, geom: dict, sym: Symmetry, mesh: dict, r_age_in: float, settings: dict,
                      magnets: list | None = None) -> None:
    G = ROTOR_GROUP
    r_in, r_io, h = geom["r_in"], geom["r_iron_out"], geom["magnet_thickness"]
    r_out = r_io + h
    t_sl = sleeve_thickness(geom)
    pitch = 180.0 / geom["Zp"]
    half = geom["alpha_m"] * pitch / 2
    theta = sym.angle_deg
    arc_deg = mesh["arc_deg"]
    auto = mesh["auto"]

    sk.arc((0, 0), r_in, 0, theta, 2.0, group=G)
    sk.arc((0, 0), r_io, 0, theta, arc_deg, group=G)
    radial = settings.get("magnetization") == "radial"
    for k in range(sym.n_poles):
        c = (k + 0.5) * pitch
        t0, t1 = c - half, c + half
        sk.line(_polar(r_io, t0), _polar(r_out, t0), group=G)
        sk.line(_polar(r_io, t1), _polar(r_out, t1), group=G)
        sk.arc((0, 0), r_out, t0, t1, arc_deg, group=G)
        north = k % 2 == 0
        if radial:
            magdir = "theta" if north else "theta+180"
        else:
            magdir = c if north else c + 180.0
        sk.label(*_polar((r_io + r_out) / 2, c), "Magnet", magdir=magdir,
                 mesh_size=0.0 if auto else mesh["magnet"], group=MAGNET_GROUP)
        if magnets is not None:
            arc = [t0 + (t1 - t0) * i / 64 for i in range(65)]
            magnets.append(tuple([_polar(r_io, t) for t in arc] + [_polar(r_out, t) for t in reversed(arc)]))

    if t_sl:  # sleeve: closed ring r_out … r_out + t_sl; the gaps between the magnets below it are separate air
        sk.arc((0, 0), r_out, 0, theta, arc_deg, group=G)
        sk.arc((0, 0), r_out + t_sl, 0, theta, arc_deg, group=G)
        sk.label(*_polar(r_out + t_sl / 2, theta / 2), "Sleeve", mesh_size=0.0 if auto else min(mesh["gap"], t_sl / 2),
                 group=SLEEVE_GROUP)
        gap_deg = pitch / 2 - half  # half width of the gap between two magnets [deg]
        if gap_deg > 1e-6:
            angles = ([k * pitch for k in range(sym.n_poles)] if sym.kind == "full" else
                      [gap_deg / 2] + [k * pitch for k in range(1, sym.n_poles)] + [theta - gap_deg / 2])
            for ang in angles:
                sk.label(*_polar((r_io + r_out) / 2, ang), "Air", mesh_size=0.0 if auto else mesh["magnet"], group=G)
    r_b = shaft_bore_radius(geom)
    if r_b > 0:  # hollow shaft: the bore is an air region of its own
        sk.arc((0, 0), r_b, 0, theta, 2.0, group=G)
        sk.label(*_polar(r_b / 2, theta / 2), "Air", mesh_size=0.0 if auto else bore_mesh_size(mesh, r_b), group=G)
        shaft_pt = _polar((r_b + r_in) / 2, theta / 2)
    else:
        shaft_pt = (r_in / 2, 0.0) if sym.kind == "full" else _polar(r_in / 2, theta / 2)
    sk.label(*shaft_pt, "Shaft", mesh_size=0.0 if auto else mesh["shaft"], group=G)
    sk.label(*_polar((r_in + r_io) / 2, theta / 2), "Rotor iron", mesh_size=0.0 if auto else mesh["iron"],
             group=ROTOR_IRON_GROUP)


def bore_mesh_size(mesh: dict, r_bore: float) -> float:
    """Element size in the bore of a hollow shaft: that of the shaft, at most r_bore / 10 – a small bore keeps its round
    shape in the mesh (the element chords on its circle miss below 1 % of its area, also in the 3D mesh at twice the
    size)."""
    return min(mesh["shaft"], r_bore / 10)


# ---------------------------------------------------------------------- generic rotor
# Preview geometry key -> FEMM role of the solid rotor parts. Everything else inside the rotor
# (flux barriers, liners, slot openings, inter-pole space) becomes air. Wedges and pole separators of field-wound
# rotors are one material ("Wedge", Materials tab: μr, conductivity and mechanics).
_ROTOR_ROLES = {
    "iron": "iron",
    "shaft": "shaft",
    "magnets_north": "magnet",
    "magnets_south": "magnet",
    "coil_left": "field",
    "coil_right": "field",
    "coil": "field",
    "sleeve": "sleeve",
    "wedge": "wedge",
    "separator_left": "wedge",
    "separator_right": "wedge",
    BORE_KEY: "bore",  # the bore of a hollow shaft: air with a label of its own
}
_MIN_REGION_AREA = 0.05  # mm²; smaller pieces are slivers between differently discretised arcs
_MIN_REGION_WIDTH = 0.02  # mm; mean width 2·area/perimeter of a small piece that is a real pocket, not a sliver
_EMPTY = Polygon()


def _region_of_its_own(q) -> bool:
    """A piece of the rotor gets its own FEMM label: from 0.05 mm², or smaller if it is not hair-thin (mean width
    2·A/L ≥ 0.02 mm) – e.g. the 0.03 mm² air pocket between field coil, pole separator and pole boundary of an EESM
    at Z_p = 4, which left unlabelled made the FEMM model fail. Slivers between differently discretised arcs are
    hair-thin and stay dropped."""
    return q.area >= _MIN_REGION_AREA or (q.area > 1e-4 and 2.0 * q.area / q.length >= _MIN_REGION_WIDTH)


def _drop_collinear(coords, tol: float = 1e-7) -> list:
    """Remove ring vertices lying on the line through their neighbours (straight-through points and
    zero-width spikes left by boolean operations). ``tol`` [mm] is far below any arc sag."""
    pts = list(coords)[:-1]
    i = 0
    while len(pts) > 3 and i < len(pts):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
        ac = math.dist(a, c)
        if ac == 0:
            dist = math.dist(a, b)
        else:
            dist = abs((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / ac
        if dist < tol:
            del pts[i]
            i = max(i - 1, 0)
        else:
            i += 1
    return pts


def _clean(g) -> list:
    """Polygons of ``g`` without degenerate spikes left by boolean operations."""
    import shapely
    from shapely.geometry import Polygon

    from ..geometry.shapes import regions

    out = []
    for q in regions(g):
        p = Polygon(_drop_collinear(q.exterior.coords), [_drop_collinear(r.coords) for r in q.interiors])
        out += regions(p if p.is_valid else shapely.make_valid(p))
    return out


def _snap_point(p, radii: tuple[float, ...], tol: float = 0.02) -> tuple[float, float]:
    """Move a vertex within ``tol`` of one of the circles exactly onto it. Vertices of coarsely
    discretised preview arcs lie up to a few µm inside their circle."""
    x, y = p
    r = math.hypot(x, y)
    for R in radii:
        if r > 0 and abs(r - R) < tol:
            return (x * R / r, y * R / r)
    return (x, y)


def _on_one_circle(q, radii: tuple[float, ...], tol: float = 0.02) -> bool:
    """All vertices of ``q`` belong to one of the circles (:func:`_snap_point`): the sliver between two polygons of the
    same circle. Long ones exceed the smallest region area, but nothing is left of them once the circle is an arc."""
    rs = [math.hypot(x, y) for x, y in q.exterior.coords]
    return not q.interiors and any(max(abs(r - R) for r in rs) < tol for R in radii)


def _chord_radius(a, b, radii, max_deg: float = 5.0) -> float | None:
    """Radius of the circle this edge approximates (both ends on it, short), else None."""
    ra, rb = math.hypot(*a), math.hypot(*b)
    for R in radii:
        if abs(ra - R) < 1e-6 and abs(rb - R) < 1e-6:
            da = math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))
            if da < max_deg:
                return R
    return None


def _merge_chord_spans(chords: list[tuple]) -> list[tuple[float, float]]:
    """Angular intervals [deg, CCW] covered by the chords, merged; wrap-around at 0° is split."""
    ivs = []
    for a, b in chords:
        ta = math.degrees(math.atan2(a[1], a[0])) % 360
        d = (math.degrees(math.atan2(b[1], b[0])) - ta) % 360
        if d > 180:  # chord listed clockwise
            ta, d = (ta + d) % 360, 360 - d
        if ta + d > 360 + 1e-9:
            ivs += [(ta, 360.0), (0.0, ta + d - 360)]
        else:
            ivs.append((ta, ta + d))
    merged: list[list[float]] = []
    for lo, hi in sorted(ivs):
        if merged and lo <= merged[-1][1] + 1e-7:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged if hi - lo > 1e-9]


def _on_ray(a, b, angle_deg: float, tol: float = 1e-6) -> bool:
    u = (math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg)))
    return all(abs(p[0] * u[1] - p[1] * u[0]) <= tol and p[0] * u[0] + p[1] * u[1] >= -tol for p in (a, b))


def _pole_of(poly, pitch: float, start: float = 0.0) -> tuple[int, float]:
    """Index of the pole a region belongs to and its angular offset from that pole's centre [rad]; ``start``: where
    pole 0 begins [rad] (a turned rotor)."""
    c = poly.centroid
    ang = (math.atan2(c.y, c.x) - start) % (2 * math.pi)
    k = int(ang // pitch)
    return k, ang - (k + 0.5) * pitch


def _magnet_direction(poly, pitch: float, start: float = 0.0) -> float:
    """Parallel magnetisation perpendicular to the magnet's longest edge, pointing into its pole for
    north poles (even pole index) and out of it for south poles. Returns degrees. ``start``: as for
    :func:`_pole_of`."""
    import numpy as np

    pts = np.asarray(poly.exterior.coords)
    edges = np.diff(pts, axis=0)
    e = edges[np.argmax(np.hypot(edges[:, 0], edges[:, 1]))]
    n = np.array([-e[1], e[0]]) / math.hypot(*e)
    k, _ = _pole_of(poly, pitch, start)
    d_axis = np.array([math.cos((k + 0.5) * pitch + start), math.sin((k + 0.5) * pitch + start)])
    if n @ d_axis < 0:
        n = -n
    if k % 2:
        n = -n
    return math.degrees(math.atan2(n[1], n[0]))


def _explicit_direction(poly, magnet_dirs) -> float | None:
    """Magnetisation given by the rotor builder for the piece inside (else nearest to) ``poly``."""
    if not magnet_dirs:
        return None
    from shapely.geometry import Point

    best = min(magnet_dirs, key=lambda d: poly.distance(Point(d[0])))
    return float(best[1]) if poly.distance(Point(best[0])) < 1.0 else None


def _radial_direction(poly, angle: float, radial_points) -> float | str:
    """A radially magnetised magnet piece (one of ``radial_points``, given by the rotor builder with its direction
    ``angle`` at the magnet centre): the FEMM formula "theta" (outwards, as the north poles of the inner SPMSM) or
    "theta+180" (inwards) – radial at every point of the piece. Other pieces keep ``angle``."""
    if not radial_points:
        return angle
    from shapely.geometry import Point

    pt = min(radial_points, key=lambda q: poly.distance(Point(q)))
    if poly.distance(Point(pt)) >= 1.0:
        return angle
    outwards = math.cos(math.radians(angle) - math.atan2(pt[1], pt[0])) > 0.0
    return "theta" if outwards else "theta+180"


def _thickness(poly) -> float:
    return 2 * poly.area / max(poly.length, 1e-9)


def _draw_generic_rotor(sk: Sketch, type_id: str, geom: dict, sym: Symmetry, mesh: dict, excitation: dict,
                        r_age_in: float, roles: dict | None = None, outer: bool = False,
                        field_suffix: str = "", magnets: list | None = None, wedges: list | None = None,
                        turn: tuple[float, bool] = (0.0, False)) -> dict:
    """Rotor drawn from the preview geometry of the modelled sector.

    Solid parts (iron, shaft, magnets, field coils) become labelled regions; everything else up to the
    air-gap element arc ``r_age_in`` (barriers, slot openings, liners, inter-pole space, the rotor side of
    the air gap) becomes air. Polygon edges approximating the shaft or rotor circle are replaced by exact
    arcs. ``outer``: a rotor outside the stator – its domain is the ring from the AGE arc to its outside
    ``r_out``, which carries the A0 boundary. ``field_suffix`` names the field-coil materials
    ("Field <suffix>+/-", the outer rotor of a double-rotor machine). ``turn``: ``(angle [deg], reversed)`` – the
    outer rotor of a double-rotor machine turned against the stator and, with parallel flux, its magnets and field
    winding reversed (:func:`~torqueforge.geometry.catalog.turned_rotor`).
    """
    import numpy as np

    from ..geometry.catalog import turned_rotor
    from ..geometry.shapes import annular_sector, disk, interior_point, intersect, polygon, regions, subtract

    G = ROTOR_GROUP
    mt = MACHINE_TYPES[type_id]
    polys, para, _ = turned_rotor(mt.build_rotor, geom, sym.n_poles, 0.0, *turn)
    start = math.radians(para.get("pole_offset_deg", 0.0))  # where pole 0 (north) begins
    polarity = -1 if para.get("reversed") else 1
    # explicit magnetisation (arc segments, Halbach, magnets in curved barriers): ((x, y), angle)
    magnet_dirs = para.get("magnet_dirs", [])
    theta = sym.angle_deg
    full = sym.kind == "full"
    if outer:
        r_gap, r_out = mt.outer_radius(geom), geom["r_out"]
        # circles drawn as exact arcs: air-gap surface, outside (A0) and the yoke of surface-magnet rotors
        arc_radii = tuple(dict.fromkeys(r for r in (r_gap, r_out, geom.get("r_iron_in"))
                                        if r and r_gap - 1e-9 < r < r_out + 1e-9))
        r_in = r_gap
        t_sl = 0.0  # outer rotors have no sleeve
        r_b = 0.0  # ... and no shaft
    else:
        r_in, r_out = geom["r_in"], geom["r_out"]
        t_sl = sleeve_thickness(geom)
        # circles drawn as exact arcs: shaft, rotor surface, the back iron of surface-magnet rotors and the sleeve
        arc_radii = tuple(dict.fromkeys(r for r in (r_in, r_out, geom.get("r_iron_out")) if r and r < r_out + 1e-9))
        arc_radii += (r_out + t_sl,) if t_sl else ()
        r_b = shaft_bore_radius(geom) if polys.get(BORE_KEY) is not None else 0.0
        arc_radii += (r_b,) if r_b > 0 else ()  # the bore of a hollow shaft
        r_gap = r_out + t_sl
    radii = (*arc_radii, r_age_in)
    pitch = math.pi / geom["Zp"]
    auto = mesh["auto"]
    size = lambda s: 0.0 if auto else s

    parts = []
    clip = subtract(disk(r_out, 7200), disk(r_gap, 7200)) if outer else disk(r_out, 7200)
    roles = roles or _ROTOR_ROLES
    # wedges and both halves of a pole separator: one region per wedge (pieces that touch are one wedge)
    wedge_keys = [k for k, r in roles.items() if r == "wedge" and polys.get(k) is not None and not polys[k].is_empty]
    polys = dict(polys)
    if len(wedge_keys) > 1:
        import shapely

        polys[wedge_keys[0]] = shapely.union_all([polys[k] for k in wedge_keys], grid_size=1e-7)
        for k in wedge_keys[1:]:
            polys[k] = None
    for key, role in roles.items():
        g = polys.get(key)
        if g is None or g.is_empty:
            continue
        rs = [math.hypot(x, y) for p in regions(g) for x, y in p.exterior.coords]
        if role != "sleeve" and (max(rs) > r_out + 1e-6 or (outer and min(rs) < r_gap - 1e-6)):
            g = intersect(g, clip)  # e.g. open rotor slots of the non-salient EESM
        parts += [(role, q) for q in _clean(g) if _region_of_its_own(q)]

    # Air: the rest of the rotor domain up to the air-gap element
    if outer:
        domain = (subtract(disk(r_out, 7200), disk(r_age_in, 7200)) if full else
                  annular_sector(r_age_in, r_out, 0.0, math.radians(theta), max(8, int(theta * 20))))
    elif full:
        domain = disk(r_age_in, 7200)
    else:
        th = np.linspace(0.0, math.radians(theta), max(8, int(theta * 20)))
        domain = polygon(np.concatenate([[0.0], r_age_in * np.cos(th)]), np.concatenate([[0.0], r_age_in * np.sin(th)]))
    # Snapped to a 1e-7 mm grid (far below the sketch's node tolerance): corners of neighbouring parts
    # that come from different boolean operations differ in the last digits and would otherwise leave
    # zero-width channels that join separate air pockets into one region.
    import shapely

    solid = shapely.union_all([p for _, p in parts], grid_size=1e-7)
    leftover = shapely.difference(domain, solid, grid_size=1e-7)
    for q in _clean(leftover):
        if _region_of_its_own(q) and not _on_one_circle(q, radii):
            parts.append(("air", q))
        else:  # (a pocket with a hair-thin tail: what is left of it without the tail can be a region)
            sk.parts.append((q, {"material": "Air", "mesh_size": size(mesh["gap"]), "group": G}))

    chords = {R: [] for R in arc_radii}
    for _, poly in parts:
        for ring in (poly.exterior, *poly.interiors):
            pts = [_snap_point(c, radii) for c in list(ring.coords)[:-1]]
            for a, b in itertools.pairwise([*pts, pts[0]]):
                R = _chord_radius(a, b, radii)
                if R is not None:  # replaced by exact arcs (the AGE arc is drawn separately)
                    if R in chords:
                        chords[R].append((a, b))
                    continue
                if not full and (_on_ray(a, b, 0.0) or _on_ray(a, b, theta)):
                    continue
                sk.line(a, b, group=G)
    for R, cs in chords.items():
        boundary = "A0" if outer and R == r_out else ""  # outside of an outer rotor
        for lo, hi in _merge_chord_spans(cs):
            sk.arc((0, 0), R, lo, hi, 2.0 if not outer and R in (r_in, r_b) else mesh["arc_deg"],
                   boundary=boundary, group=G)

    field_area = {}
    for role, poly in parts:
        x, y = interior_point(poly)
        t = _thickness(poly)
        if role == "iron":
            sk.label(x, y, "Rotor iron", mesh_size=size(mesh["iron"]), group=ROTOR_IRON_GROUP)
            sk.parts.append((poly, {"material": "Rotor iron", "mesh_size": size(mesh["iron"]), "group": ROTOR_IRON_GROUP}))
        elif role == "shaft":
            sk.label(x, y, "Shaft", mesh_size=size(mesh["shaft"]), group=G)
        elif role == "bore":  # hollow shaft: air
            sk.label(x, y, "Air", mesh_size=size(bore_mesh_size(mesh, r_b)), group=G)
        elif role == "air":
            rs = [math.hypot(*c) for c in poly.exterior.coords]
            touches_gap = min(rs) < r_gap - 1e-6 if outer else max(rs) > r_out + 1e-6
            air = mesh["gap"] if touches_gap else min(mesh["iron"], max(mesh["gap"], t / 2))
            sk.parts.append((poly, {"material": "Air", "mesh_size": size(air), "group": G}))
            # pockets joined only by a zero-width neck are separate regions in the sketch: label each
            pockets = [q for q in regions(poly.buffer(-1e-5)) if q.area >= _MIN_REGION_AREA] or [poly]
            if t_sl:  # sleeve: the air in front of it here; the pockets below it are labelled from the drawn regions
                above = regions(subtract(poly, disk(r_out + t_sl / 2, 7200)).buffer(-1e-5))
                pockets = [(q, mesh["gap"]) for q in above if q.area >= _MIN_REGION_AREA]
            else:
                pockets = [(q, air) for q in pockets]
            for q, h in pockets:
                sk.label(*interior_point(q), "Air", mesh_size=size(h), group=G)
        elif role == "magnet":
            magdir = para.get("magdir_expr") or _explicit_direction(poly, magnet_dirs)  # ideal Halbach: formula
            if magdir is not None and not isinstance(magdir, str):
                magdir = _radial_direction(poly, magdir, para.get("radial_magnets"))
            if magdir is None:
                magdir = (_magnet_direction(poly, pitch, start) + (180.0 if polarity < 0 else 0.0)) % 360.0
            sk.label(x, y, "Magnet", magdir=magdir,
                     mesh_size=size(min(mesh["iron"], max(mesh["gap"], t / 2))), group=MAGNET_GROUP)
            if magnets is not None:
                magnets.append(tuple(map(tuple, list(poly.exterior.coords)[:-1])))
        elif role == "wedge":  # rotor wedges and pole separators: own material (μr), insulated conductors
            h_w = mesh["wedge"] if "wedge" in mesh else min(mesh["iron"], max(mesh["gap"], t / 2))
            sk.label(x, y, "Wedge", mesh_size=size(h_w), group=WEDGE_GROUP)
            if wedges is not None:
                wedges.append(tuple(map(tuple, list(poly.exterior.coords)[:-1])))
        elif role == "sleeve":  # non-magnetic, conductive ring on the rotor surface
            sk.label(x, y, "Sleeve", mesh_size=size(min(mesh["gap"], max(t / 2, 0.02))), group=SLEEVE_GROUP)
        else:  # field coil: CCW side of a north pole carries +J
            k, offset = _pole_of(poly, pitch, start)
            sign = (1 if offset > 0 else -1) * (1 if k % 2 == 0 else -1) * polarity
            sk.label(x, y, f"Field {field_suffix}{'+' if sign > 0 else '-'}", mesh_size=size(mesh["coil"]),
                     group=FIELD_GROUPS[field_suffix][0 if sign > 0 else 1])
            field_area[(k, offset > 0)] = field_area.get((k, offset > 0), 0.0) + poly.area

    if not field_area:
        return {}
    return field_excitation(excitation, max(field_area.values()))


def label_sleeve_pockets(sk: Sketch, r_out: float, mesh: dict) -> None:
    """Air pockets the sleeve closes (between the poles, open rotor slots, the gaps between surface magnets) that have
    no label yet: one "Air" label per drawn region inside the rotor surface ``r_out``. Call once everything is
    drawn (the regions are taken from the sketch itself)."""
    for f in sk.unlabeled_faces():
        p = f.representative_point()
        if math.hypot(p.x, p.y) < r_out:
            h = 0.0 if mesh["auto"] else min(mesh["iron"], max(mesh["gap"], _thickness(f) / 2))
            sk.label(p.x, p.y, "Air", mesh_size=h, group=ROTOR_GROUP)


def field_side_area(type_id: str, geom: dict, rotor: int = 0) -> float:
    """Field coil area on one side of one rotor pole [mm²] (from the preview geometry). ``rotor``: index
    of the rotor (double rotor: 0 inner, 1 outer)."""
    parts = rotor_parts(type_id, geom)
    if rotor >= len(parts):
        return 0.0
    part = parts[rotor]
    values = tuple(part["geom"].items())
    if all(v is None or isinstance(v, (int, float, str)) for _, v in values):
        return _field_side_area(part["type_id"], values, geom["Zp"])
    return _field_side_area.__wrapped__(part["type_id"], values, geom["Zp"])  # (an imported rotor)


@functools.lru_cache(maxsize=64)  # (an input change asks for the same pole many times)
def _field_side_area(type_id: str, values: tuple, pole_pairs: int) -> float:
    polys, _, _ = MACHINE_TYPES[type_id].build_rotor(dict(values), num_poles=1, rotate_deg=0.0)
    pitch = math.pi / pole_pairs
    area = 0.0
    for key in ("coil_left", "coil_right", "coil"):
        for poly in _clean(polys.get(key, None) or _EMPTY):
            if poly.area >= _MIN_REGION_AREA and _pole_of(poly, pitch)[1] > 0:
                area += poly.area
    return area


def field_excitation(excitation: dict, side_area_mm2: float) -> dict:
    """Rotor field current density. ``field_turns`` are the turns per pole; all conductors of one
    side of a pole share the coil area ``side_area_mm2``."""
    mode = excitation.get("field_mode", "turns_current")
    if mode == "current_density":
        j = float(excitation.get("field_J", 0.0))
        theta = j * side_area_mm2
        value, unit = j, "A/mm²"
    else:
        value, unit = float(excitation.get("field_current", 0.0)), "A"
        theta = int(excitation.get("field_turns", 0)) * value
        j = theta / side_area_mm2 if side_area_mm2 > 0 else 0.0  # (inputs that leave no room for the coil)
    # value/unit: the field current as entered (I_f or J_f) – the maximum of the flux-map field levels
    turns = int(excitation.get("field_turns", 0)) if mode != "current_density" else 1
    # drive limit: the highest field level of the maps (turns & current only; else the value set)
    limit = float(excitation.get("field_current_max", value)) if mode != "current_density" else value
    return {"mode": mode, "J": j, "ampere_turns_per_pole": theta, "side_area_mm2": side_area_mm2,
            "value": value, "unit": unit, "turns_per_pole": turns, "limit": limit}


# ---------------------------------------------------------------------- coils
_PLAIN = (bool, int, float, str, type(None))
_AREA_CACHE: OrderedDict = OrderedDict()  # exact inputs -> coil side areas (the GUI asks for them many times per edit)
_AREA_LOCK = threading.Lock()


def _plain_key(value):
    """``value`` as an exact, hashable key (type and repr of every scalar: 1 / 1.0 / True, 0.0 / -0.0 stay apart);
    None for anything else (e.g. an imported DXF stator): such inputs are not cached."""
    if isinstance(value, _PLAIN):
        return type(value).__name__, repr(value)
    if isinstance(value, tuple):
        items = tuple(_plain_key(v) for v in value)
        return None if None in items else ("tuple", items)
    return None


def stator_coil_areas(type_id: str, geom: dict) -> dict[str, float]:
    """Coil side area [mm²] per slotted stator surface ("inner" / "outer", the first one is the reference).
    Kept for the last inputs: the same inputs give the same areas without building the stator again."""
    items = tuple((k, _plain_key(v)) for k, v in sorted(geom.items()))
    key = None if any(v is None for _, v in items) else (type_id, items)
    if key is not None:
        with _AREA_LOCK:
            hit = _AREA_CACHE.get(key)
            if hit is not None:
                _AREA_CACHE.move_to_end(key)
                return dict(hit)
    _, para, _ = generate_stator(geom, MACHINE_TYPES[type_id].arrangement, num_slots=1)
    areas: dict[str, float] = {}
    for cs in para["coil_sides"]:
        areas.setdefault(cs["stator_side"], cs["geometry"].area)
    if key is not None:
        with _AREA_LOCK:
            _AREA_CACHE[key] = dict(areas)
            while len(_AREA_CACHE) > 32:
                _AREA_CACHE.popitem(last=False)
    return areas


def stator_slot_section(type_id: str, geom: dict) -> SlotSection:
    """One slot of the reference stator surface with its surroundings, to draw the conductors into."""
    polys, para, _ = generate_stator(geom, MACHINE_TYPES[type_id].arrangement, num_slots=1)
    return slot_section(polys, para, geom["N_slot"])


def coil_excitation(geom: dict, winding: WindingLayout, excitation: dict, coil_side_area: float | None = None,
                    type_id: str | None = None, areas: dict[str, float] | None = None) -> dict:
    """Current density in the homogenised coil sides and related quantities (peak values).

    The turns are given per coil (``turns_per_coil`` N_c); a slot holds N_slot = 2·N_c (double layer) or N_c
    (single layer) conductors. A coil side of the model is one half of a slot and carries N_slot/2 turns for
    single and double layer alike. With ``parallel_paths`` a each turn carries Î/a; series turns per phase
    N_s = Q·N_slot/(6·a).

    Double-rotor stators (``type_id`` or ``areas`` with two sides): the winding of the outer slots is in
    series with the inner one (same turns per coil); its current density ``J_peak_outer`` follows from its
    own coil side area, the series turns per phase double.
    """
    if areas is None:
        if coil_side_area is not None:
            areas = {"inner": coil_side_area}
        elif type_id is not None:
            areas = stator_coil_areas(type_id, geom)
        else:
            _, para, _ = generate_stator_geometry(geom, num_slots=1)
            areas = {"inner": para["coil_sides"][0]["geometry"].area}
    side_areas = list(areas.values())
    area = side_areas[0]
    # the phase currents of the single operating point: the sinusoid or its current waveform (torqueforge.waveform)
    from ..waveform import KEYS as WAVE_KEYS
    from ..waveform import waveform_of

    wave = waveform_of(excitation)
    phi = float(excitation.get("phase_angle", 0.0))
    factors = phase_current_factors(phi) if wave is None else wave.check().factors(phi)
    mode = excitation.get("mode", "turns_current")
    if mode == "current_density":
        turns_side = 1.0
        j_amp = float(excitation.get("J_peak", 0.0))
        ampere_turns = j_amp * area
    else:
        n_slot = slot_turns(winding, float(excitation.get("turns_per_coil", 10)))
        a = int(excitation.get("parallel_paths", 1))
        turns_side = n_slot / 2
        ampere_turns = turns_side * float(excitation.get("current_peak", 0.0)) / a
        j_amp = ampere_turns / area
    out = {
        "mode": mode,
        "phase_angle": float(excitation.get("phase_angle", 0.0)),
        "current_peak": float(excitation.get("current_peak", 0.0)),
        # drive limit: the reference current of the maps (flux / loss maps, angle sweep, demagnetisation)
        "current_limit": float(excitation.get("current_max", excitation.get("current_peak", 0.0)) or 0.0),
        "coil_side_area_mm2": area,
        "turns_per_side": turns_side,
        "J_peak": j_amp,
        "ampere_turns_peak": ampere_turns,
        "phase_J": [j_amp * f for f in factors],
        "phase_factors": factors,
        "stator_sides": len(side_areas),
    }
    if wave is not None:  # (the FEMM runner and the AC-loss solver feed the single operating point with it)
        out["waveform"] = {k: excitation.get(k) for k in WAVE_KEYS}
    if len(side_areas) > 1:  # outer slots of a double-rotor stator (same ampere-turns, own area)
        out |= {"coil_side_area_outer_mm2": side_areas[1], "J_peak_outer": ampere_turns / side_areas[1],
                "phase_J_outer": [ampere_turns / side_areas[1] * f for f in factors]}
    if mode == "turns_current":
        out["phase_currents"] = [float(excitation.get("current_peak", 0.0)) * f for f in factors]
        a = int(excitation.get("parallel_paths", 1))
        st = series_turns(winding, float(excitation.get("turns_per_coil", 10)), a)
        n_sides = len(side_areas)  # the windings of both sides of a double-rotor stator in series
        out |= {"turns_per_slot": st["turns_per_slot"], "turns_per_coil": st["turns_per_coil"],
                "coils_per_phase": n_sides * st["coils_per_phase"], "parallel_paths": a,
                "turns_per_phase": n_sides * st["series_turns"], "total_turns_per_phase": n_sides * st["total_turns"],
                "parallel_ok": a in parallel_path_options(winding), "parallel_options": parallel_path_options(winding)}
    return out


def _coil_sides(sk, type_id, geom, sym, winding, excitation, mesh, auto):
    arrangement = MACHINE_TYPES[type_id].arrangement
    _, para, _ = generate_stator(geom, arrangement, num_slots=sym.n_slots)
    areas: dict[str, float] = {}
    for cs in para["coil_sides"]:  # all coil sides of one stator surface have the same area
        areas.setdefault(cs["stator_side"], cs["geometry"].area)
    summary = coil_excitation(geom, winding, excitation, areas=areas)
    turns_side = summary["turns_per_side"]

    shift, polarity = outer_side_shift(geom) if arrangement == "double" else (0, 1)
    sides = []
    for cs in para["coil_sides"]:
        second = arrangement == "double" and cs["stator_side"] == "outer"  # own materials and groups
        # the outer winding of a yoked double stator: turned by `shift` slots, reversed with parallel flux
        left, right = winding.slot_sides(cs["slot"] - shift if second else cs["slot"])
        c = left if cs["side"] == "left" else right
        if second and polarity < 0:
            c = Conductor(c.phase, -c.sign)
        mat = _coil_material(c.phase, c.sign) + (OUTER_SIDE_SUFFIX if second else "")
        group = 10 + 2 * c.phase + (0 if c.sign > 0 else 1) + (OUTER_SIDE_GROUP_OFFSET if second else 0)
        sk.label(*cs["point"], mat, mesh_size=0.0 if auto else mesh["coil"], group=group)
        sides.append(CoilSide(cs["slot"], cs["side"], c.phase, c.sign, cs["point"], areas[cs["stator_side"]], mat,
                              group))
    return sides, summary, turns_side


def _materials(settings: dict, coil_sides: list[CoilSide], exc: dict) -> dict:
    def iron(part):  # B–H curve of the lamination grade (Materials tab), or a constant μr, with its stacking factor
        from .materials import iron_spec, lamination

        bh, mu_r, loss = lamination(settings, part)
        k_h = float(settings.get(f"cal_bh_{part}", 1.0))  # calibration: H of the B–H curve × k_H
        if bh is None:
            return {"mu": mu_r / k_h, "Hc": 0.0, "J": 0.0, "lam_fill": loss.stacking}
        return iron_spec(bh, loss.stacking, k_h)

    mats = {"Air": {"library": "Air"}, "Stator iron": iron("stator"), "Rotor iron": iron("rotor")}
    from ..materials import soft_materials
    from .materials import iron_spec, magnet_properties

    mag = magnet_properties(settings)  # B_r at the magnet temperature, with the calibration factor
    mats["Magnet"] = {"mu": mag["mu_r"], "Hc": mag["hc"], "J": 0.0}
    shaft = settings.get("shaft", "Air")
    mats["Shaft"] = iron_spec(shaft, 1.0) if shaft in soft_materials() else {"library": shaft}
    mats["Sleeve"] = {"mu": 1.0, "Hc": 0.0, "J": 0.0}  # non-magnetic (eddy currents in post-processing)
    from .wedge import wedge_material

    # rotor wedges / pole separators: constant μr (magnetic wedges), eddy currents in post-processing
    mats["Wedge"] = {"mu": wedge_material(settings).mu_r, "Hc": 0.0, "J": 0.0}
    for cs in coil_sides:
        phase_j = exc["phase_J_outer"] if cs.material.endswith(OUTER_SIDE_SUFFIX) else exc["phase_J"]
        mats[cs.material] = {"mu": 1.0, "Hc": 0.0, "J": cs.sign * phase_j[cs.phase]}
    return mats
