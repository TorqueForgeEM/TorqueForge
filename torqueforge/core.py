"""GUI-free session logic shared by the main window and the scripting API (``torqueforge.api``).

A session is described by the *inputs* dict that a project file stores (see ``MainWindow._collect_inputs``)::

    {"type_id": ..., "stator": {...}, "rotor": {...}, "coil_span": y | None, "winding": {...},
     "resistance": {...}, "excitation": {...}, "field": {...}, "temperature": {...},
     "materials": {group id: {...}}, "femm": {...}, "analyses": {...}, "operating": {...},
     "calibration": {...}, "display": {...}, "done": {...}}

This module completes such a dict with the defaults, derives the views the solvers need (geometry, winding,
excitation, materials, FEMM settings, analysis plan), and evaluates the quantities that are computed from the
FEMM data without a new run (iron losses, torque–speed curve, efficiency maps, mechanics).
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .femm.copper import field_loss_coefficient, phase_resistance
from .femm.efficiency import efficiency_maps
from .femm.fluxmap import torque_speed
from .femm.losses import iron_losses
from .femm.magnet_losses import magnet_losses
from .femm.materials import grade_key, lamination, laminations
from .femm.model import FIELD_WOUND_TYPES, MAGNET_GROUP, field_side_area, half_wave, sixth_period, stator_coil_areas
from .femm.settings import (
    AC_PARAMS,
    ANALYSIS_PARAMS,
    CALIBRATION_PARAMS,
    COIL_TEMP_PARAMS,
    FEMM_PARAMS,
    FIELD_EXCITATION_PARAMS,
    HESM_FIELD_TYPES,
    LOSS_MODEL_PARAMS,
    MATERIAL_GROUPS,
    OPERATING_PARAMS,
    RESISTANCE_PARAMS,
    STATOR_EXCITATION_PARAMS,
    WINDING_PARAMS,
    analysis_plan,
    core_loss,
    default_current_angle,
    default_values,
    demag_coercivity,
    efficiency_strategies,
    field_range,
    iron_loss_model,
    magnet_demag_data,
    magnet_loss_data,
    sleeve_loss_data,
    wedge_loss_data,
)
from .femm.sleeve import sleeve_losses
from .femm.wedge import wedge_losses
from .geometry.catalog import (
    MACHINE_TYPES,
    Param,
    air_gaps,
    apply_gap_drives,
    default_params,
    gap_chains,
    outer_gap_radius,
    skew_magnet_segments,
    skew_offsets,
    stator_params_for,
)
from .geometry.rotors.shaft import SHAFT_BORE_KEY
from .loadprofile import LOAD_PROFILE_PARAMS
from .thermal.params import COOLING_PARAMS
from .waveform import KEYS as WAVEFORM_KEYS
from .waveform import waveform_of
from .winding import (
    WindingLayout,
    coil_span_options,
    generate_winding,
    is_balanced,
    slot_turns,
)

LAMINATION_PARTS = ("stator", "rotor")
# Inputs that do NOT invalidate FEMM results: they only enter quantities that are recomputed live from the
# FEMM data (iron-loss data, conductor resistivity, yield strength) or are derived displays (current
# densities coupled to the currents). The hysteresis exponent stays: the loss-map integrals use it.
# Loss data of the laminations (the grade / B–H curve / μr enter the signature through their effective FEMM
# material, see result_signature; α is fixed by a loss-map run). Not the stacking factor: it is the lamination
# fill of the FEMM steel and changes the field.
# which of two coupled inputs is driving (air gap / rotor radius, current / current density; hidden in the GUI, where
# a click on the greyed one switches): only the values enter the results
DRIVE_KEYS = frozenset({"gap_drive", "gap_drive_o", "current_drive", "field_current_drive", "current_max_drive",
                        "field_current_max_drive"})
LIVE_KEYS = frozenset(f"{p}_{k}" for p in LAMINATION_PARTS for k in (
    "thickness", "conductivity", "density", "p_ref", "b_ref", "f_ref", "k_e", "steel", "bh", "mu_r")) | {
    "mech_yield", "winding_conductor", "field_conductor", "J_cu", "J_f_cu", "J_cu_max", "J_f_cu_max",
    "rs_mode", "r_phase", "cu_end_factor", "cu_end_factor_field", "cu_temp", "cu_temp_field",  # resistance / temperatures: evaluated live
    "cu_fill",  # stator fill factor: resistance and copper mass only (FEMM gets the ampere-turns of the slot).
    # (Not the field fill factor: the field coils load the rotor in the mechanics.)
    "connection",  # star / delta: voltage limit and line quantities only
    "strands",  # strands in hand: the drawn slot fill only
    "slot_liner", "wire_enamel",  # insulation: the fit check and the drawn slot fill only (k_Cu stays copper)
    "cal_fe_stator", "cal_fe_rotor", "cal_rs", "cal_rf", "cal_pm", "cal_ac",  # calibration of losses, resistances: live
    "iron_loss_method", "lavers_k",  # iron-loss evaluation: live (the efficiency map: in its own signature)
    # mechanical losses (friction, windage): a loss over the speed only, added live to every total
    "fw_model", "fw_bearings", "fw_bearing_d", "fw_f0", "fw_nu", "fw_windage_k", "fw_table",
    "magnet_sigma", "magnet_seg_width", "magnet_seg_axial",  # magnet losses: evaluated live
    "magnet_hcj", "magnet_alpha_hcj", "magnet_knee",  # coercivity of the demagnetisation check: live
    # the sleeve is non-magnetic: its material only enters the losses (live) and the mechanics (own signature)
    "sleeve_material", "sleeve_sigma", "sleeve_rho", "sleeve_E", "sleeve_nu", "sleeve_strength", "sleeve_kind",
    "sleeve_interference", "cal_sl",
    *DRIVE_KEYS}
# Inputs of the centrifugal-stress model only (not of the magnetic model): they make the mechanics stale (its part
# signature) instead of discarding every result. The custom wedge's μr and σ stay model / loss inputs.
MECH_KEYS = frozenset({"mech_E_iron", "mech_magnet", "wedge_rho", "wedge_E", "wedge_nu", "wedge_strength",
                       "mech_shaft", "mech_shaft_interference"})
LIVE_KEYS = LIVE_KEYS | MECH_KEYS | {"mech_shaft_yield"}  # (the shaft's strength: its safety factor only)
# FEMM settings that change the model / solution (not: window, number of instances)
MODEL_FEMM_KEYS = ("extent", "rotor_angle", "mesh", "precision", "min_angle", "field_solver")  # stack length: geometry
# FEMM parts of a run (keys of analysis_plan) and the StudyResult field each one fills
PARTS = ("static", "rotation", "open_circuit", "fluxmap", "angle_sweep", "effmap", "effmap_temps", "demag", "demag_crit",
         "demag_map", "demag_scmap", "mechanics", "thermal", "simmodel", "ac_rotation", "ac_open_circuit", "ac_map")
# the AC losses of the stator winding: not FEMM solutions (own 2D FE with the conductors drawn, torqueforge_transient)
AC_PARTS = ("ac_rotation", "ac_open_circuit", "ac_map")
RESULT_FIELD = {"static": "static", "rotation": "rotation", "open_circuit": "open_circuit", "fluxmap": "fluxmap",
                "angle_sweep": "angle_sweep", "effmap": "lossmap", "effmap_temps": "lossmap_temps", "demag": "demag", "demag_crit": "demag_crit",
                "demag_map": "demag_map",
                "demag_scmap": "demag_scmap", "mechanics": "mechanics", "thermal": "thermal", "simmodel": "simmodel",
                "ac_rotation": "ac_rotation", "ac_open_circuit": "ac_open_circuit", "ac_map": "ac_map"}
# the currents an analysis is solved at: the single operating point (the single position and the rotation; the open
# circuit only its field current) or the drive limits (the maps, the angle sweep, the demagnetisation analyses). They
# are not part of the model fingerprint (result_signature): a changed current discards only the parts solved at it.
# (the waveform of the stator currents, torqueforge.waveform: of the single operating point only)
OPERATING_POINT_KEYS = ("current_peak", "current_angle", "phase_angle", "angle_ref", "field_current", *WAVEFORM_KEYS)
DRIVE_LIMIT_KEYS = ("current_max", "field_current_max")
PART_CURRENT_KEYS = {"static": OPERATING_POINT_KEYS, "rotation": OPERATING_POINT_KEYS, "open_circuit": ("field_current",),
                     "fluxmap": DRIVE_LIMIT_KEYS, "angle_sweep": DRIVE_LIMIT_KEYS, "effmap": DRIVE_LIMIT_KEYS,
                     "effmap_temps": DRIVE_LIMIT_KEYS,
                     "demag": DRIVE_LIMIT_KEYS, "demag_crit": DRIVE_LIMIT_KEYS, "demag_map": DRIVE_LIMIT_KEYS,
                     "demag_scmap": DRIVE_LIMIT_KEYS,
                     "mechanics": (), "thermal": (), "simmodel": DRIVE_LIMIT_KEYS,
                     # the AC losses: at the operating point, at no load (the field current), at the map points (the
                     # calibration of the map at the operating point current: its settings fingerprint)
                     "ac_rotation": OPERATING_POINT_KEYS, "ac_open_circuit": ("field_current",),
                     "ac_map": DRIVE_LIMIT_KEYS}
CURRENT_KEYS = frozenset(OPERATING_POINT_KEYS + DRIVE_LIMIT_KEYS)
# the lower end of the field current range of the maps (I_f,min): in the fingerprints of the parts it changes
# (the plan), not in the model fingerprint – changing it keeps the single operating point
FIELD_RANGE_KEYS = ("field_current_min",)
# Solver version of a part, in its fingerprint (part_signature): raise it when a change of the solver gives other
# results for the same inputs – stored results of that part (projects, scripts) are stale then, not current.
PART_VERSION = {"mechanics": 2, "demag": 3, "demag_scmap": 2}
# the settings of the critical current only (not of the check: its shares are evaluated live with the coercivity)
CRIT_ONLY_SETTINGS = ("coercivity", "refine", "tol")
PART_NAMES = {"static": "single position", "rotation": "rotation", "open_circuit": "open circuit",
              "fluxmap": "flux maps", "angle_sweep": "current angle sweep", "effmap": "loss maps",
              "effmap_temps": "loss maps at T_mag ± ΔT (thermal coupling)",
              "demag": "demagnetisation check", "demag_crit": "critical current (demagnetisation)",
              "demag_map": "demagnetisation map",
              "demag_scmap": "short-circuit map", "mechanics": "centrifugal stresses",
              "thermal": "thermal cross-section",
              "simmodel": "simulation model maps", "ac_rotation": "AC winding losses (operating point)",
              "ac_open_circuit": "AC winding losses (open circuit)", "ac_map": "AC winding losses (efficiency map)"}

_TEMPS = {p.key: p for p in COIL_TEMP_PARAMS}


# ---------------------------------------------------------------------------------------------- sections
def section_params(type_id: str) -> dict[str, tuple[Param, ...]]:
    """Every input section of a machine type with its parameters, in the order of the GUI steps. Material
    groups are the sections ``materials.<group id>``. The temperatures appear in the "excitation" / "field"
    sections (where the GUI shows them) and, as the canonical copy, in "temperature"."""
    mt = MACHINE_TYPES[type_id]
    out: dict[str, tuple[Param, ...]] = {
        "stator": stator_params_for(type_id),
        "rotor": mt.rotor_params,
        "winding": WINDING_PARAMS + AC_PARAMS,  # (the AC winding losses: one setting for every analysis)
        "resistance": RESISTANCE_PARAMS,
        "excitation": (*STATOR_EXCITATION_PARAMS, _TEMPS["cu_temp"]),
        "field": (*FIELD_EXCITATION_PARAMS, _TEMPS["cu_temp_field"]),
        "temperature": COIL_TEMP_PARAMS,
    }
    out |= {f"materials.{g.id}": g.params for g in MATERIAL_GROUPS if g.params}
    out |= {"operating": OPERATING_PARAMS, "load_profile": LOAD_PROFILE_PARAMS, "cooling": COOLING_PARAMS,
            "analyses": ANALYSIS_PARAMS,
            "calibration": CALIBRATION_PARAMS, "losses": LOSS_MODEL_PARAMS, "femm": FEMM_PARAMS}
    return out


# data of a section that is not an input field (kept by :func:`complete`): the loss curve of the mechanical losses
SECTION_DATA = {"losses": {"fw_table": []}}  # key -> default


def section_values(inputs: dict, section: str) -> dict:
    """The value dict of a section (``materials.<id>`` reaches into the material groups)."""
    if section.startswith("materials."):
        return inputs["materials"].setdefault(section.split(".", 1)[1], {})
    return inputs.setdefault(section, {})


def default_inputs(type_id: str) -> dict:
    """A complete session with the default values of a machine type (as a new GUI session)."""
    if type_id not in MACHINE_TYPES:
        raise ValueError(f"Unknown machine type '{type_id}'. Known types: {', '.join(MACHINE_TYPES)}")
    inp: dict = {"type_id": type_id, "coil_span": None, "materials": {}}
    for name, params in section_params(type_id).items():
        section_values(inp, name).update(default_values(params) | copy.deepcopy(SECTION_DATA.get(name, {})))
    geometry_defaults(inp)
    inp["excitation"]["current_angle"] = default_current_angle(type_id)  # reluctance machines: 45°
    inp["display"] = {}
    inp["done"] = {}
    update_derived(inp)
    return inp


def geometry_defaults(inp: dict) -> None:
    """Default stator and rotor of the machine type (``coil_span`` back to the best one), as a topology change
    in the GUI: the other inputs stay."""
    tid = inp["type_id"]
    p = default_params(tid)
    inp["stator"] = {q.key: p[q.key] for q in stator_params_for(tid)}
    inp["rotor"] = {q.key: p[q.key] for q in MACHINE_TYPES[tid].rotor_params}
    inp["coil_span"] = None


def complete(inputs: dict) -> dict:
    """A copy of ``inputs`` with every missing value filled in with its default. Unknown keys inside the input sections
    are dropped; unknown top-level sections (:func:`extra_sections`) are kept. A current angle given as φ relative to
    phase A becomes γ from the q-axis (:func:`resolve_phase_angle`)."""
    tid = inputs.get("type_id")
    if tid not in MACHINE_TYPES:
        raise ValueError(f"Unknown machine type '{tid}' in the project.")
    inp = default_inputs(tid)
    src = copy.deepcopy(inputs)
    for name, params in section_params(tid).items():
        given = (src.get("materials", {}).get(name.split(".", 1)[1], {}) if name.startswith("materials.")
                 else src.get(name, {}))
        if not isinstance(given, dict):
            raise ValueError(f"The section '{name}' of the inputs is not a table of values.")  # noqa: TRY004 – input data
        target = section_values(inp, name)
        target.update({p.key: given[p.key] for p in params if p.key in given})
        target.update({k: copy.deepcopy(given.get(k, d)) for k, d in SECTION_DATA.get(name, {}).items()})
    sync_temperatures(inp, inp["temperature"])
    inp["coil_span"] = src.get("coil_span")
    resolve_phase_angle(inp)
    inp["display"] = dict(src.get("display", {}))
    inp["done"] = dict(src.get("done", {}))
    if any((src.get("dxf") or {}).values()):  # imported rotor / stator (plain data)
        inp["dxf"] = {k: v for k, v in src["dxf"].items() if v}
    if any((src.get("load_data") or {}).values()):  # imported drive cycle / load profile (plain data)
        inp["load_data"] = {k: v for k, v in src["load_data"].items() if v}
    if any((src.get("waveform_data") or {}).values()):  # tables of the current waveform (plain data)
        inp["waveform_data"] = {k: [list(r) for r in v] for k, v in src["waveform_data"].items() if v}
    # sections this version does not read – the axial- / transverse-flux machine and the 3D view of TorqueForge 3D
    # ("afm", "tfm", "view3d"), or those of a later version – are kept unchanged: saved again with the project
    inp |= {k: v for k, v in src.items() if k not in inp and k not in _READ_KEYS}
    update_derived(inp)
    return inp


# top-level keys of the inputs that ``complete`` reads (and rebuilds); every other key is carried over unchanged
_READ_KEYS = frozenset({"type_id", "coil_span", "materials", "display", "done", "dxf", "load_data", "waveform_data",
                        "stator", "rotor",
                        "operating", "analyses", "temperature", "excitation", "field", "winding", "resistance",
                        "calibration", "losses", "femm", "load_profile", "cooling",
                        "result_inputs"})  # (the inputs of the stored results: Reset Settings of the GUI)


def extra_sections(inputs: dict) -> dict:
    """The top-level sections of ``inputs`` the radial-flux model does not read (e.g. "afm", "tfm", "view3d" of
    TorqueForge 3D): kept unchanged by every path that opens and saves a project."""
    return {k: copy.deepcopy(v) for k, v in (inputs or {}).items() if k not in _READ_KEYS}


def machine_class(inputs: dict) -> str:
    """The machine class of a project: "radial" (the TorqueForge model), "axial" or "transverse" (an axial- /
    transverse-flux machine of TorqueForge 3D, held in the sections "afm" / "tfm")."""
    cls = ((inputs or {}).get("afm") or {}).get("machine_class", "radial")
    return cls if cls in ("axial", "transverse") else "radial"


def resolve_phase_angle(inp: dict) -> None:
    """A current angle given as φ relative to phase A (``angle_ref`` "phase_a") as γ from the q-axis, in place."""
    exc = inp["excitation"]
    if exc.get("angle_ref") != "phase_a":
        return
    from .femm.model import gamma_of_phase_angle

    try:
        gamma = gamma_of_phase_angle(float(exc.get("phase_angle", 0.0)), layout_of(inp), int(inp["stator"]["Zp"]),
                                     float(inp["femm"].get("rotor_angle", 0.0)))
        exc.update({"angle_ref": "dq", "current_angle": round(gamma, 6)})
    except Exception:  # noqa: BLE001,S110 – no winding: φ stays (scripts can still use it)
        pass


def sync_temperatures(inp: dict, temps: dict) -> None:
    """Write the temperatures into "temperature" and the excitation sections that show them."""
    inp["temperature"].update(temps)
    for key, section in (("cu_temp", "excitation"), ("cu_temp_field", "field")):
        if key in temps:
            inp[section][key] = temps[key]


# ---------------------------------------------------------------------------------------------- views
def params(inp: dict) -> dict:
    """Geometry parameters (stator + rotor), as ``generate_machine`` / ``build_model`` take them – with an imported
    rotor / stator (``imported``) instead of the parametric one."""
    p = {**inp["stator"], **inp["rotor"]}
    for part in ("stator", "rotor"):
        imp = imported(inp, part)
        if imp is not None:
            p |= imp.geometry_overrides()
    return p


# ---------------------------------------------------------------------------------------------- DXF imports
_IMPORTS: dict[int, tuple] = {}  # id of the plain data -> (data, object): built once per inputs


def imported(inp: dict, part: str):
    """The rotor / stator imported from a DXF drawing (``inp["dxf"][part]``, :mod:`torqueforge.dxf_import`), None
    for a parametric one."""
    data = (inp.get("dxf") or {}).get(part)
    if not data:
        return None
    hit = _IMPORTS.get(id(data))
    if hit is not None and hit[0] is data:
        return hit[1]
    from .dxf_import import from_dict

    obj = from_dict(data)
    if len(_IMPORTS) > 32:
        _IMPORTS.clear()
    _IMPORTS[id(data)] = (data, obj)
    return obj


def imported_rotor_type(rotor) -> str:
    """Machine type whose analyses fit an imported rotor (its geometry replaces the type's): magnets and field
    coils – hybrid excitation; magnets – PMSM (consequent pole if its poles do not alternate); field coils – EESM;
    neither – SynRM."""
    roles = rotor.roles()
    magnets, coils = "magnet" in roles, "coil" in roles
    if magnets and coils:
        if rotor.outer:
            raise ValueError("Rotors with magnets and field coils (hybrid excitation) can only be inner rotors.")
        base = "hesm_v"
    elif magnets:
        base = "ipmsm_v" if rotor.data.get("antiperiodic", True) else "spmsm_cp"
    elif coils:
        base = "eesm"
    else:
        base = "synrm"
    return ("outer_" if rotor.outer else "") + base


def _scale_lengths(values: dict, params: tuple, k: float, skip: tuple = ("stack_length",)) -> None:
    for q in params:
        if q.key in values and q.key not in skip and q.kind == "float" and "[mm]" in q.label:
            values[q.key] = round(values[q.key] * k, 4)


def _air_gap(inp: dict) -> float:
    p, mt = params(inp), MACHINE_TYPES[inp["type_id"]]
    if mt.arrangement == "outer":
        return outer_gap_radius(inp["type_id"], p) - p["R_out"]
    return p["R_in"] - mt.outer_radius(p)


def apply_import(inp: dict, result: dict) -> dict:
    """Inputs with the rotor and / or stator imported by ``result`` (``dxf_import.import_drawing``). An imported
    rotor sets the machine type (:func:`imported_rotor_type`) and the pole pairs, an imported stator the slots and
    radii. The part that stays parametric is scaled to keep the air gap (its proportions stay). Results are
    dropped."""
    rot, sta = result.get("rotor"), result.get("stator")
    out = copy.deepcopy(inp)
    old_type, old_mt = inp["type_id"], MACHINE_TYPES[inp["type_id"]]
    gap = _air_gap(inp)
    rot_eff = rot if rot is not None else imported(inp, "rotor")
    sta_eff = sta if sta is not None else imported(inp, "stator")
    arr = ("outer" if rot_eff.outer else "inner") if rot_eff is not None else (
        "outer" if sta_eff is not None and sta_eff.side == "outer" else old_mt.arrangement)
    if sta_eff is not None and arr != ("outer" if sta_eff.side == "outer" else "inner"):
        raise ValueError("Rotor and stator do not fit: one is an inner runner, the other an outer runner.")
    if arr == "double":
        raise ValueError("Double-rotor machines cannot be imported.")
    if rot is not None:
        new_type = imported_rotor_type(rot)
    elif old_mt.arrangement == arr:
        new_type = old_type
    else:  # an imported outer-runner stator: the same rotor design as an outer runner (if there is one)
        base = old_type.removeprefix("outer_").removeprefix("double_")
        new_type = next(t for t in (("outer_" if arr == "outer" else "") + base, "outer_spmsm" if arr == "outer"
                                     else "spmsm") if t in MACHINE_TYPES)
    if new_type != old_type:
        stator = out["stator"]
        out["type_id"] = new_type
        geometry_defaults(out)
        keep = (out["stator"] if MACHINE_TYPES[new_type].arrangement == old_mt.arrangement else
                {k: None for k in ("Zp", "N_slot", "stack_length")})
        out["stator"].update({k: stator[k] for k in keep if k in stator})
    dxf = {k: v for k, v in (out.get("dxf") or {}).items() if v}
    if rot is not None:
        dxf["rotor"] = rot.to_dict()
        out["stator"]["Zp"] = rot.zp
    if sta is not None:
        dxf["stator"] = sta.to_dict()
        out["stator"].update({k: v for k, v in sta.geometry_overrides().items() if k in out["stator"]})
    out["dxf"] = dxf
    out["coil_span"] = None
    mt = MACHINE_TYPES[out["type_id"]]
    outer = mt.arrangement == "outer"
    if rot is not None and sta_eff is None:  # parametric stator scaled around / into the imported rotor
        key = "R_out" if outer else "R_in"
        _scale_lengths(out["stator"], stator_params_for(out["type_id"]),
                       (rot.r_gap - gap if outer else rot.r_gap + gap) / out["stator"][key])
        out["stator"]["gap_drive"] = "rotor"
    if sta is not None and rot_eff is None:  # parametric rotor scaled into / around the imported stator
        p = params(out)
        r_now = outer_gap_radius(out["type_id"], p) if outer else mt.outer_radius(p)
        _scale_lengths(out["rotor"], mt.rotor_params, (sta.r_gap + gap if outer else sta.r_gap - gap) / r_now)
        out["stator"]["gap_drive"] = "air_gap"
        out["stator"]["air_gap"] = round(gap, 4)
    apply_gap_drives_to(out)
    out["done"] = {}
    update_derived(out)
    return out


def remove_import(inp: dict, part: str = "both") -> dict:
    """Inputs without the imported rotor / stator ("both"): the parametric part comes back – a rotor with the
    default design of its type, scaled into the air gap; a stator with the radii and slots of the import."""
    out = copy.deepcopy(inp)
    parts = ("rotor", "stator") if part == "both" else (part,)
    gap = _air_gap(inp)
    dxf = {k: v for k, v in (out.get("dxf") or {}).items() if v and k not in parts}
    if "rotor" in parts and imported(inp, "rotor") is not None:
        tid = out["type_id"]
        mt = MACHINE_TYPES[tid]
        dflt = default_params(tid)
        out["rotor"] = {q.key: dflt[q.key] for q in mt.rotor_params}
        out.pop("dxf", None)
        if dxf:
            out["dxf"] = dxf
        p = params(out)
        outer = mt.arrangement == "outer"
        r_now = outer_gap_radius(tid, p) if outer else mt.outer_radius(p)
        target = p["R_out"] + gap if outer else p["R_in"] - gap
        _scale_lengths(out["rotor"], mt.rotor_params, target / r_now)
        out["stator"]["gap_drive"] = "air_gap"
        out["stator"]["air_gap"] = round(gap, 4)
    out.pop("dxf", None)
    if dxf:
        out["dxf"] = dxf
    apply_gap_drives_to(out)
    out["done"] = {}
    update_derived(out)
    return out


def femm_geom(inp: dict) -> dict:
    p = params(inp)
    mt = MACHINE_TYPES[inp["type_id"]]
    if mt.arrangement != "outer":  # inner rotor: its radius at the air gap
        p["r_out"] = mt.outer_radius(p)
    return p


def material_values(inp: dict) -> dict:
    """Materials, with the calibration factors and the magnet temperature (they act on the materials)."""
    out: dict = {}
    for g in MATERIAL_GROUPS:
        out |= inp["materials"].get(g.id, {})
    out |= inp["calibration"]
    out |= inp.get("losses") or {}  # the iron-loss method (Loss Models tab)
    out["magnet_temp"] = inp["temperature"]["magnet_temp"]
    if "magnet_seg_axial" in out:  # a skewed rotor: the magnets are cut at the skew steps
        out["magnet_seg_axial"] = skew_magnet_segments(inp["stator"], out["magnet_seg_axial"])
    return out


def excitation_values(inp: dict) -> dict:
    """Winding and excitation (the AC winding losses, also kept with the winding, are analysis settings: not part of
    the FEMM model – :func:`analysis_values`)."""
    winding = {k: v for k, v in inp["winding"].items() if not k.startswith("ac_") and k != "conductor_shape"}
    # the tables of the current waveform (``inputs["waveform_data"]``) as excitation entries (tuples: hashable)
    data = inp.get("waveform_data") or {}
    wave = {"waveform_table": tuple(tuple(float(x) for x in r) for r in data.get("table") or ()),
            "waveform_harmonics": tuple(tuple(float(x) for x in r) for r in data.get("harmonics") or ())}
    return winding | inp["excitation"] | wave | inp["field"]


def femm_values(inp: dict) -> dict:
    """FEMM settings including the materials and the stack length."""
    return inp["femm"] | material_values(inp) | {"stack_length": float(inp["stator"].get("stack_length", 100.0))}


def loss_values(inp: dict) -> dict:
    return inp["resistance"] | inp["temperature"] | material_values(inp)


def winding_layout(slots: int, poles: int, coil_span: int | None = None) -> WindingLayout | None:
    """The winding of a slot/pole combination: ``coil_span`` if it is one of the useful spans, else the one with
    the best fundamental winding factor; None without a symmetric three-phase winding."""
    if not is_balanced(slots, poles):
        return None
    spans = [y for y, _ in coil_span_options(slots, poles)]
    if not spans:
        return None
    return generate_winding(slots, poles, coil_span if coil_span in spans else spans[0])


def layout_of(inp: dict) -> WindingLayout | None:
    return winding_layout(int(inp["stator"]["N_slot"]), 2 * int(inp["stator"]["Zp"]), inp.get("coil_span"))


def is_half_wave(inp: dict) -> bool:
    w = layout_of(inp)
    return w is not None and half_wave(w, MACHINE_TYPES[inp["type_id"]].antiperiodic)


def is_sixth_period(inp: dict) -> bool:
    """Whether 60° el. of a rotation determine the whole period (``model.sixth_period``)."""
    w = layout_of(inp)
    return w is not None and sixth_period(w, MACHINE_TYPES[inp["type_id"]].antiperiodic)


def waveform_symmetries(inp: dict) -> tuple[bool, bool]:
    """(half wave, 1/6 period) symmetry of the current waveform of the single operating point (True for the
    sinusoid): without them its rotation is solved over the full period (``settings.analysis_plan``)."""
    try:
        w = waveform_of(excitation_values(inp))
    except ValueError:
        return True, True
    return (True, True) if w is None else (w.half_wave_symmetric, w.sixth_symmetric)


def analysis_values(inp: dict) -> dict:
    """Analyses plus the operating point and the symmetries of the field (half wave, 1/6 period). The drive-cycle
    losses run the efficiency map (they come from it)."""
    forced = {"run_effmap": True} if inp["analyses"].get("run_cycle_losses") else {}
    ac = {k: v for k, v in inp["winding"].items() if k.startswith("ac_")}  # the AC winding losses (Windings tab)
    return (inp["analyses"] | forced | ac | inp["operating"]
            | {"half_wave": is_half_wave(inp), "sixth_period": is_sixth_period(inp), "type_id": inp["type_id"],
               # the current waveform of the single operating point (rotation): its own symmetries
               **dict(zip(("op_wave_half", "op_wave_sixth"), waveform_symmetries(inp), strict=True)),
               # the field current range of the maps I_f,min … I_f,max
               "field_current_min": float(inp["field"].get("field_current_min", 0.0) or 0.0),
               "field_current_max": float(inp["field"].get("field_current_max", 0.0) or 0.0),
               "skew_slices": max(1, len(skew_offsets(inp["stator"]))),
               # the rotor positions follow the slot harmonics (settings.resolution_for_slots)
               "slots": int(inp["stator"]["N_slot"]), "pole_pairs": int(inp["stator"]["Zp"])})


def plan_of(inp: dict, memo: dict | None = None) -> dict:
    """The analysis plan of the inputs (``settings.analysis_plan``) with the loss exponent α. ``memo``: an empty dict
    shared by calls that differ in the analysis settings only."""
    plan = analysis_plan(analysis_values(inp) | {"type_id": inp["type_id"]})
    plan["loss_alpha"] = core_loss(material_values(inp)).alpha
    add_thermal_inputs(plan, inp)
    add_coupling_inputs(plan, inp)
    add_ac_inputs(plan, inp)
    return add_demag_inputs(plan, inp, memo)


def add_thermal_inputs(plan: dict, inp: dict) -> dict:
    """What the thermal cross-section is solved with (conductivities, contacts: its part fingerprint)."""
    if plan.get("thermal"):
        try:
            from .thermal.evaluate import thermal_spec

            plan["thermal_spec"] = thermal_spec(inp)
            plan["thermal_key"] = repr(sorted((k, repr(v)) for k, v in plan["thermal_spec"].items()))
        except ValueError as e:  # machines the thermal model does not cover
            plan["thermal"], plan["thermal_error"] = False, str(e)
    return plan


def coupling_temperatures(inp: dict) -> dict[float, float]:
    """Magnet temperature [°C] -> coercivity H_c [A/m] of the extra loss maps of the thermal coupling both ways:
    T_mag − ΔT and T_mag + ΔT (ΔT: Thermal card), from the magnet data of the Materials tab (B_r(T), k_Br)."""
    from .femm.materials import magnet_properties

    mat = material_values(inp)
    t0 = float(inp["temperature"]["magnet_temp"])
    dt = float(inp["analyses"].get("th_full_dt", 40.0))
    return {t: float(magnet_properties(mat | {"magnet_temp": t})["hc"]) for t in (t0 - dt, t0 + dt)}


def add_coupling_inputs(plan: dict, inp: dict) -> dict:
    """The coercivities of the extra loss maps (thermal coupling both ways): they enter their fingerprint."""
    if plan.get("effmap_temps") or plan.get("counts", {}).get("effmap_temps"):
        plan["effmap_temps_hc"] = coupling_temperatures(inp)
    return plan


def add_ac_inputs(plan: dict, inp: dict) -> dict:
    """Inputs of the AC losses of the stator winding that are not analysis settings (part of their fingerprints):
    the resolved winding (conductor shape, k_Cu, strands, σ at the winding temperature, R_end of the resistance
    estimate), the speed of the Operating Point, n_max, R_s and the connection; for a calibrated map also the
    current of the Operating Point. Nothing without an AC part in ``plan``."""
    if not any(plan.get(p) for p in AC_PARTS):
        return plan
    from torqueforge_transient.ac_multistatic import winding_detail

    a, cu = analysis_values(inp), copper_of(inp)
    st = plan["ac_settings"]
    wd = winding_detail(inp, {"ac_paths": st["paths"], "ac_strands": st.get("strands", "transposed"),
                              "ac_per_delta": st["per_delta"],
                              "ac_mesh_order": st["mesh_order"]})
    exc = excitation_values(inp)
    plan["ac_inputs"] = {"winding": wd, "winding_key": wd.key(), "speed_rpm": float(a["speed_rpm"]),
                         "n_max": float(a["n_max"]), "r_phase": 0.0 if cu["error"] else float(cu["R_s"]),
                         "connection": inp["winding"]["connection"],
                         "op_current": (round(float(exc.get("current_peak", 0.0)), 9),
                                        round(float(exc.get("current_angle", 0.0)), 9), exc.get("angle_ref"),
                                        round(float(exc.get("phase_angle", 0.0)), 9))
                         + ((repr([exc.get(k) for k in WAVEFORM_KEYS]),) if waveform_of(exc) is not None else ())}
    return plan


AC_BASIS = {"ac_rotation": "rotation", "ac_open_circuit": "open_circuit", "ac_map": "effmap"}  # FEMM part of each


def ac_method_of(part: str, plan: dict) -> str:
    """The method of an AC part ("off" if none)."""
    st = plan.get("ac_settings") or {}
    return st.get({"ac_rotation": "rotation", "ac_open_circuit": "open_circuit", "ac_map": "map_method"}[part], "off")


def ac_from_femm(part: str, plan: dict) -> bool:
    """The AC part takes the field of its FEMM part's solutions (A, B with the source "femm" and a full period)."""
    st = plan.get("ac_settings") or {}
    if st.get("source", "femm") != "femm" or ac_method_of(part, plan) not in ("hybrid", "submodel"):
        return False
    span = {"ac_rotation": plan.get("span_el"), "ac_open_circuit": plan.get("oc_span_el")}.get(part, 360.0)
    return float(span or 0.0) > 359


def ac_key(part: str, plan: dict) -> tuple:
    """Settings fingerprint of an AC part (:func:`part_signature`; from FEMM it also takes its FEMM part's)."""
    st, ai = plan.get("ac_settings") or {}, plan.get("ac_inputs") or {}
    method = ac_method_of(part, plan)
    femm = ac_from_femm(part, plan)
    common = (st.get("paths"), None if femm else st.get("samples"), st.get("per_delta"),
              st.get("mesh_order"), repr(ai.get("winding_key")), "femm" if femm else "own")
    if part == "ac_map":
        arr = lambda a: None if a is None else tuple(round(float(x), 9) for x in a)
        cal = st.get("calibration", "off")
        return (method, st.get("map_freqs") if method == "submodel" else None, cal,
                ai.get("op_current") if cal != "off" else (None if femm else ai.get("op_current")),
                ai.get("n_max"), common, arr(plan.get("em_current_fractions")), arr(plan.get("em_gammas")),
                arr(plan.get("em_field_fractions")))
    # A, B: one field solution, evaluated at any speed up to max(speed, n_max) – the speed of the Operating Point is
    # evaluated live; B+, C: solved at the speed of the Operating Point
    speed = ai.get("speed_rpm")
    top = max(float(speed or 0.0), float(ai.get("n_max") or 0.0))
    return (method, (None, top) if method in ("hybrid", "submodel") else (speed, None), common)


def add_demag_inputs(plan: dict, inp: dict, memo: dict | None = None) -> dict:
    """Inputs of the demagnetisation analyses that are not analysis settings: R_s (short circuit) and the magnet
    temperature of the solutions, for the short-circuit map the efficiency map of its strategy and its live inputs
    (all part of their settings fingerprints). ``memo``: an empty dict shared by calls with the same ``inp`` (several
    plans of one input state): what follows from ``inp`` alone is computed once."""
    if plan.get("demag") or plan.get("demag_crit"):
        memo = {} if memo is None else memo
        if "copper" not in memo:
            memo["copper"], memo["analysis"] = copper_of(inp), analysis_values(inp)
            memo["coercivity"] = demag_coercivity(material_values(inp))
        cu, a = memo["copper"], memo["analysis"]
        plan["demag_settings"] = plan["demag_settings"] | {  # the base speed needs the voltage limit too
            "r_phase": 0.0 if cu["error"] else round(float(cu["R_s"]), 9),
            "temp": float(inp["temperature"]["magnet_temp"]), "u_dc": float(a["u_dc"]),
            "connection": inp["winding"]["connection"],
            # the coercivity of the magnets: the critical current is re-solved with it – part of its settings,
            # so a new grade, H_cJ or knee makes the critical current stale (the check: evaluated live); the winding
            # temperature for the cold-winding note
            "coercivity": memo["coercivity"],
            "winding_temp": float(inp["temperature"].get("cu_temp", 20.0))}
        if plan.get("demag_scmap"):  # its operating points: the efficiency map of the chosen strategy
            strategy = plan["demag_scmap_strategy"]
            if ("effmap", strategy) not in memo:
                memo["effmap", strategy] = demag_effmap_fn(inp, strategy)
            plan["demag_effmap"] = memo["effmap", strategy]
            plan["demag_scmap_key"] = (round(float(a["u_dc"]), 9), round(float(cu["c_f"]), 9), a["n_max"],
                                       a["em_k_rotor"], inp["winding"]["connection"])
    return plan


def demag_effmap_fn(inp: dict, strategy: str):
    """Callable ``loss map -> EfficiencyMap`` of ``strategy`` with the current inputs (operating points of the
    short-circuit map, also for loss maps the same run computes)."""
    a, mat, cu, conn = analysis_values(inp), material_values(inp), copper_of(inp), inp["winding"]["connection"]
    if strategy == "weighted" and inp["type_id"] not in FIELD_WOUND_TYPES:  # no loss shifting without a field winding
        strategy = "me"

    def make(lossmap):
        maps = efficiency_maps(lossmap.motor_part(), a["u_dc"], 0.0 if cu["error"] else cu["R_s"], 0.0 if cu["error"] else cu["c_f"],
                               core_loss(mat), a["n_max"], (strategy,), k_rotor=a["em_k_rotor"], connection=conn,
                               magnet=magnet_loss_data(mat), sleeve=sleeve_loss_data(mat),
                               wedge=wedge_loss_data(mat))
        return maps[strategy]

    return make


def prepare_ac(plan: dict, inp: dict, study, done: dict | None = None) -> None:
    """Stored FEMM results for the AC parts that take their field from FEMM (``plan["ac_basis"]``: AC part -> the
    stored rotation / open circuit / loss map whose fingerprint, ``done``, is the one it would be solved with now):
    an AC part pending alone needs no FEMM run then. ``study``: the current results of the inputs (or None)."""
    plan["ac_basis"] = {}
    if study is None or not any(plan.get(p) for p in AC_PARTS):
        return
    done = done or {}
    mat, ana = material_values(inp), inp["analyses"]
    for part in AC_PARTS:
        if not (plan.get(part) and ac_from_femm(part, plan)):
            continue
        b = AC_BASIS[part]
        obj = getattr(study, RESULT_FIELD[b], None)
        if obj is not None and done.get(b) == part_signature(b, plan, mat, ana):
            plan["ac_basis"][part] = obj


def prepare_demag(plan: dict, inp: dict, study, done: dict | None = None) -> None:
    """Flux data and loss maps of stored results (``study``: the current results of the inputs, ``done`` their
    fingerprints; or None) for the short circuits of the demagnetisation analyses, the fingerprints of that flux basis
    (``plan["demag_basis_sig"]`` / ``["demag_scmap_basis_sig"]``, part of the demagnetisation fingerprints) and the
    operating points of the short-circuit map. Call it with the whole plan (before it is cut down to the pending
    parts): flux maps the run solves are the basis then.

    The load cases of a stored check or critical current whose settings are current (``done``: their fingerprints
    as they would be solved now) are passed as ``plan["demag_cases"]``: a pending check or critical current takes
    them instead of solving them again (the critical current alone after the check: only its re-solved solutions)."""
    plan.pop("demag_cases", None)
    if not (plan.get("demag") or plan.get("demag_crit")):
        return
    set_demag_basis(plan, inp, study, done)
    done = done or {}
    stored = {p: getattr(study, RESULT_FIELD[p], None) if study is not None and p in done else None
              for p in ("demag", "demag_crit")}
    if any(v is not None for v in stored.values()):
        mat, ana = material_values(inp), inp["analyses"]
        for p in ("demag", "demag_crit"):  # (the check first: it holds the cases only)
            if stored[p] is not None and done[p] == part_signature(p, plan, mat, ana):
                plan["demag_cases"] = stored[p]
                break
    # HESM: the d-q demagnetisation map is solved at the field current of the stored check (its more demagnetising
    # end of I_f,min … I_f,max, as i_f / I_f,max); without one the map finds it itself
    check = stored["demag"] or stored["demag_crit"]
    f_check = getattr(check, "field_current", None)
    f_max = float(analysis_values(inp).get("field_current_max", 0.0) or 0.0)
    plan["demag_field"] = f_check / f_max if f_check is not None and f_max else None
    if plan.get("demag_scmap"):
        plan["demag_lossmap"] = None if study is None else study.lossmap
        plan.setdefault("demag_effmap", demag_effmap_fn(inp, plan["demag_scmap_strategy"]))


def set_demag_basis(plan: dict, inp: dict, study, done: dict | None) -> None:
    """The flux basis of the short circuits (as ``femm.runner`` takes it: ``plan["demag_basis"]``, else the flux maps,
    else the current angle sweep of the run) and its fingerprint: current flux maps of the stored results, else the
    flux maps the plan solves, else a current angle sweep (stored, else solved). ``plan["demag_basis"]`` is the stored
    object (None: the run's own)."""
    plan.pop("demag_basis_sig", None)
    plan.pop("demag_scmap_basis_sig", None)
    plan["demag_basis"] = None
    if not (plan.get("demag") or plan.get("demag_crit")):
        return
    done = done or {}
    mat, ana = material_values(inp), inp["analyses"]
    stored = lambda part: (study is not None and getattr(study, RESULT_FIELD[part], None) is not None
                           and part in done)
    obj, sig = None, None
    for part in ("fluxmap", "angle_sweep"):
        if stored(part):
            obj, sig = getattr(study, RESULT_FIELD[part]), (part, done[part])
            break
        if plan.get(part):
            sig = (part, part_signature(part, plan, mat, ana))
            break
    plan["demag_basis"] = obj
    if sig is not None and plan["demag_settings"].get("short_circuit"):
        plan["demag_basis_sig"] = repr(sig)
    if sig is not None and sig[0] == "fluxmap":  # the short-circuit map: flux maps, else the loss map's fluxes
        plan["demag_scmap_basis_sig"] = repr(sig)


def demag_basis(study):
    """Flux data of stored results the short circuit of a demagnetisation check can use (flux maps, else the
    current angle sweep), None without."""
    return None if study is None else (study.fluxmap or study.angle_sweep)


def instances_of(femm: dict) -> int:
    """Parallel FEMM processes: 0 = automatic, else the number set manually."""
    return int(femm["instances"]) if femm.get("instances_mode") == "manual" else 0


# ---------------------------------------------------------------------------------------------- derived inputs
def gap_values(type_id: str, p: dict) -> dict:
    """Air-gap lengths that follow from the stator and rotor radii."""
    return air_gaps(type_id, p)


def apply_gap_drives_to(inp: dict) -> None:
    """The air-gap chains (geometry.catalog.gap_chains): the derived dimension of each follows its driving ones –
    by default the rotor radius at the gap from the stator radius and the fixed air gap."""
    tid = inp["type_id"]
    for k, v in apply_gap_drives(tid, params(inp)).items():
        (inp["stator"] if k in inp["stator"] else inp["rotor"])[k] = v


def conductor_areas(type_id: str, geom: dict, exc: dict, winding: WindingLayout | None) -> dict:
    """Copper cross-section of one turn [mm²]: stator k_Cu·A_slot/N_slot, field k_Cu,f·A_f/N_f (0 if unknown, also
    the stator without a winding: N_slot follows from its layers)."""
    out = {"stator": 0.0, "field": 0.0}
    try:
        if winding is not None:
            slot_area = 2 * next(iter(stator_coil_areas(type_id, geom).values()))
            out["stator"] = float(exc["cu_fill"]) * slot_area / max(slot_turns(winding, int(exc["turns_per_coil"])), 1)
        if type_id in FIELD_WOUND_TYPES and int(exc["field_turns"]) > 0:
            out["field"] = float(exc["cu_fill_field"]) * field_side_area(type_id, geom) / int(exc["field_turns"])
    except Exception:  # noqa: BLE001,S110 – invalid geometry: reported elsewhere
        pass
    return out


def update_derived(inp: dict) -> None:
    """Recompute the derived inputs: air gaps from the radii, conductor current densities from the currents."""
    tid = inp["type_id"]
    try:
        apply_gap_drives_to(inp)
    except (KeyError, ValueError, ZeroDivisionError):  # incomplete parameters
        pass
    exc = excitation_values(inp)
    areas = conductor_areas(tid, femm_geom(inp) if _valid_geom(inp) else params(inp), exc, layout_of(inp))
    area = {"excitation": int(exc["parallel_paths"]) * areas["stator"],  # copper of all parallel turns
            "field": areas["field"]}
    couple_currents(inp, area)


def couple_currents(sections: dict, area: dict) -> None:
    """Currents and current densities of ``sections`` ("excitation", "field"): the driving one stays, the other follows
    from the copper cross-section ``area`` {section: mm²} (0: unknown, both stay)."""
    for section, drive, current, density in CURRENT_CHAINS:
        vals, a = sections[section], area[section]
        if a <= 0 or current not in vals:
            continue
        if vals.get(drive) == "density":
            vals[current] = float(vals.get(density, 0.0)) * a
        else:
            vals[density] = float(vals[current]) / a


# the coupled current inputs: (section, driver key, current key, current density key)
# (the single operating point, and the drive limits Î_max, I_f,max)
CURRENT_CHAINS = (("excitation", "current_drive", "current_peak", "J_cu"),
                  ("field", "field_current_drive", "field_current", "J_f_cu"),
                  ("excitation", "current_max_drive", "current_max", "J_cu_max"),
                  ("field", "field_current_max_drive", "field_current_max", "J_f_cu_max"))


def derived_keys(inp: dict) -> set[str]:
    """The inputs that currently follow from others (the derived side of each coupled pair, left out of scripts):
    per air-gap chain the rotor radius or the air gap, per winding the current or the current density."""
    out = set()
    try:
        p = params(inp)
        out |= {c["rotor"] if p.get(c["drive"], "air_gap") == "air_gap" else c["gap"]
                for c in gap_chains(inp["type_id"], p)}
    except (KeyError, ValueError, ZeroDivisionError):  # incomplete parameters
        pass
    for section, drive, current, density in CURRENT_CHAINS:
        out.add(current if inp[section].get(drive) == "density" else density)
    return out


def _valid_geom(inp: dict) -> bool:
    try:
        femm_geom(inp)
        return True
    except Exception:  # noqa: BLE001
        return False


def lamination_mechanics(grade: str) -> dict:
    """Mechanical data a rotor lamination grade brings along (Materials values ``mech_yield`` [MPa],
    ``mech_E_iron`` [GPa]); only what the material database has (empty for linear / custom)."""
    grade = grade_key(grade)
    if grade not in laminations():
        return {}
    raw = laminations()[grade].material.raw
    out = {"mech_yield": raw.get("yield_strength_mpa"), "mech_E_iron": raw.get("youngs_modulus_gpa")}
    return {k: float(v) for k, v in out.items() if v}


def lamination_stacking(grade: str) -> float | None:
    """Stacking factor a lamination grade brings along (None for linear / custom)."""
    grade = grade_key(grade)
    return laminations()[grade].loss.stacking if grade in laminations() else None


# ---------------------------------------------------------------------------------------------- copper
def copper(type_id: str, geom: dict, winding: WindingLayout | None, exc: dict, loss: dict, stack: float) -> dict:
    """Phase resistance and field copper-loss coefficient (estimated or manual): ``{"R_s", "c_f", "R_f"?, "info",
    "error"}``. ``loss`` are the resistance, temperature, material and calibration values."""
    out = {"R_s": float(loss["r_phase"]), "c_f": 0.0, "info": [], "error": "",
           # copper fill factors: the current density in the conductors from the coil-side value (results table)
           "k_cu": float(exc.get("cu_fill", 0.0) or 0.0), "k_cu_field": float(exc.get("cu_fill_field", 0.0) or 0.0)}
    try:
        if loss["rs_mode"] == "estimate":
            if winding is None:
                raise ValueError("no valid winding")
            rs = phase_resistance(geom, winding, exc, stack, exc["cu_fill"], loss["cu_temp"], loss["cu_end_factor"],
                                  loss["winding_conductor"], type_id=type_id)
            k_r = float(loss.get("cal_rs", 1.0))  # calibration factor
            out["R_s"] = rs["R_s"] * k_r
            cal = f" (× k<sub>R</sub> = {k_r:g})" if k_r != 1.0 else ""
            out["info"].append(
                f"R<sub>s</sub> ≈ <b>{out['R_s'] * 1e3:.1f} mΩ</b>{cal} per phase at {loss['cu_temp']:g} °C "
                f"({rs['series_turns']:.4g} series turns, wire {rs['wire_area_mm2']:.2f} mm², mean turn "
                f"{rs['turn_length_mm']:.0f} mm incl. 2 × {rs['end_winding_mm']:.0f} mm end winding)")
        if type_id in FIELD_WOUND_TYPES:
            fc = field_loss_coefficient(type_id, geom, exc, stack, exc["cu_fill_field"], loss["cu_temp_field"],
                                        loss["cu_end_factor"], loss["field_conductor"],
                                        field_end_factor=float(loss.get("cu_end_factor_field", 1.0)))
            k_rf = float(loss.get("cal_rf", 1.0))  # calibration factor
            out["c_f"] = fc["c"] * k_rf
            out["R_f"] = fc["R_f"] * k_rf
            cal = f" (× k<sub>Rf</sub> = {k_rf:g})" if k_rf != 1.0 else ""
            out["info"].append(
                (f"R<sub>f</sub> ≈ <b>{out['R_f']:.3g} Ω</b>{cal} (field, all poles in series)"
                 if fc["unit"] == "A"
                 else f"Field copper loss = {out['c_f']:.3g} W/(A/mm²)²·J<sub>f</sub>²")
                + f", mean turn {fc['turn_length_mm']:.0f} mm")
    except Exception as e:  # noqa: BLE001 – reported with the results
        out["error"] = str(e)
    return out


def copper_of(inp: dict) -> dict:
    return copper(inp["type_id"], femm_geom(inp), layout_of(inp), excitation_values(inp), loss_values(inp),
                  float(femm_values(inp)["stack_length"]))


# ---------------------------------------------------------------------------------------------- mechanical losses
_FRICTION_GEOMETRY: dict[str, object] = {}  # repr of the geometry inputs -> FrictionGeometry (built once)


def friction_geometry(inp: dict):
    """What the mechanical-loss estimate takes from the machine (``femm.friction.FrictionGeometry``): the shaft
    diameter (inner rotors: the shaft at the lamination; outer runners: the stator bore, the stationary axle), the
    rotor radius and length of every air gap, the radii of the rotating end faces and the stack length [mm]. None if
    the geometry cannot be built."""
    from .femm.friction import FrictionGeometry
    from .geometry import generate_machine
    from .geometry.catalog import air_gaps

    type_id, p = inp["type_id"], params(inp)
    length = float(inp["stator"].get("stack_length", 100.0))
    key = repr((type_id, sorted(p.items()), length, sorted((inp.get("dxf") or {}).keys())))
    hit = _FRICTION_GEOMETRY.get(key)
    if hit is not None:
        return hit
    try:
        m = generate_machine(type_id, p)
    except Exception:  # noqa: BLE001 – no estimate then
        return None

    def radii(polys: dict, keys=None) -> tuple[float, float]:
        lo, hi = math.inf, 0.0
        for k, g in polys.items():
            if (keys is not None and k not in keys) or g is None or g.is_empty:
                continue
            for poly in getattr(g, "geoms", [g]):
                if poly.geom_type != "Polygon":
                    continue
                for ring in (poly.exterior, *poly.interiors):
                    r = np.hypot(*np.asarray(ring.coords).T)
                    lo, hi = min(lo, float(r.min())), max(hi, float(r.max()))
        return lo, hi

    mt = MACHINE_TYPES[type_id]
    r_lo, r_hi = radii(m.rotor)
    _, r_shaft = radii(m.rotor, ("shaft",))
    if mt.arrangement == "outer" or r_shaft <= 0:  # no shaft drawn: the bore of the rotor iron, else the stator's
        r_shaft = r_lo if mt.arrangement != "outer" else radii(m.stator, ("iron",))[0]
    gaps_len = air_gaps(type_id, p)
    gaps = []
    if mt.arrangement in ("inner", "double"):
        gaps.append((float(mt.outer_radius(p)), float(gaps_len["air_gap"])))
    if mt.arrangement in ("outer", "double"):
        from .geometry.catalog import outer_gap_radius

        gaps.append((float(outer_gap_radius(type_id, p)), float(gaps_len.get("air_gap_o", gaps_len["air_gap"]))))
    r_in_face = r_shaft if mt.arrangement != "outer" else r_lo
    out = FrictionGeometry(shaft_diameter=2.0 * float(r_shaft), gaps=tuple(gaps),
                           end_faces=(float(r_in_face), float(r_hi)), length=length)
    if len(_FRICTION_GEOMETRY) > 32:
        _FRICTION_GEOMETRY.clear()
    _FRICTION_GEOMETRY[key] = out
    return out


def friction_of(inp: dict, materials: dict | None = None):
    """The mechanical-loss model of the inputs (``femm.friction.FrictionModel``; its geometry only for the estimate)."""
    from .femm.friction import friction_model

    values = material_values(inp) if materials is None else materials
    geom = friction_geometry(inp) if values.get("fw_model") == "estimate" else None
    return friction_model(values, geom)


# ---------------------------------------------------------------------------------------------- masses
def _polar_moment(g) -> float:
    """∫ r² dA of a (multi)polygon about the machine axis [mm⁴]."""
    from shapely.geometry.polygon import orient

    total = 0.0
    for poly in getattr(g, "geoms", [g]):
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        poly = orient(poly, 1.0)  # exterior counter-clockwise, holes clockwise: their integrals subtract
        for ring in (poly.exterior, *poly.interiors):
            x, y = np.asarray(ring.coords).T
            x1, y1 = np.roll(x, -1), np.roll(y, -1)
            cross = x * y1 - x1 * y
            total += float(np.sum(cross * (x * x + x * x1 + x1 * x1 + y * y + y * y1 + y1 * y1))) / 12.0
    return total


def masses_of(inp: dict) -> dict:
    """Active masses of the whole machine from the geometry: ``{"masses": {part: kg}, "inertia": kg·m², "notes"}``.
    Laminations: k_s·ρ·A·L; magnets: grade density; windings: conductor share (fill factor) times the mean turn
    length of the resistance estimate (end windings included). Rotor inertia: lamination, magnets, field coils, pole
    separators and sleeve of the active length. Shaft (its length is not an input), housing and insulation are not
    included."""
    from shapely.ops import unary_union

    from .femm.copper import CONDUCTOR_DENSITY, field_turn_length, stator_turn_lengths
    from .femm.materials import magnet_density
    from .femm.model import rotor_parts
    from .femm.wedge import wedge_material
    from .geometry import generate_machine
    from .geometry.catalog import HESM_BASE

    type_id = inp["type_id"]
    p, geom, mat = params(inp), femm_geom(inp), material_values(inp)
    exc, loss = excitation_values(inp), loss_values(inp)
    stack = float(femm_values(inp)["stack_length"])
    m = generate_machine(type_id, p, full_machine=True)
    lam = core_loss(mat)
    end = float(loss.get("cu_end_factor", 1.6))
    vol = lambda area_mm2, length_mm=stack: area_mm2 * length_mm * 1e-9  # [m³]
    region = lambda polys, *keys: unary_union([polys[k] for k in keys if k in polys and not polys[k].is_empty])
    masses: dict[str, float] = {}
    inertia = 0.0  # [kg·m²]
    notes: list[str] = []

    def rotor_part(name: str, g, rho: float) -> None:
        nonlocal inertia
        if g.is_empty or g.area < 1e-6:
            return
        masses[name] = masses.get(name, 0.0) + rho * vol(g.area)
        inertia += rho * _polar_moment(g) * 1e-12 * stack * 1e-3

    masses["Stator lamination"] = lam.stator.stacking * lam.stator.density * vol(m.stator["iron"].area)
    coils = region(m.stator, "coil_left", "coil_right")
    layout = layout_of(inp)
    if layout is not None and coils.area > 0:
        lengths = stator_turn_lengths(type_id, geom, layout, stack, end)
        l_turn = sum(lt for lt, _ in lengths) / len(lengths)
        conductor = loss.get("winding_conductor", "copper")
        masses[f"Stator winding ({conductor}, incl. end windings)"] = (
            CONDUCTOR_DENSITY[conductor] * float(exc.get("cu_fill", 0.45)) * vol(coils.area, l_turn / 2))
    else:
        notes.append("Stator winding mass: no valid winding.")
    rotor_part("Rotor lamination", m.rotor["iron"], lam.rotor.stacking * lam.rotor.density)
    rotor_part("Magnets", region(m.rotor, "magnets_north", "magnets_south"), magnet_density(mat))
    field = region(m.rotor, "coil_left", "coil_right", "coil")
    if field.area > 0:
        conductor = loss.get("field_conductor", "copper")
        fill = float(exc.get("cu_fill_field", 0.6))
        try:
            ls = []
            for part in rotor_parts(type_id, geom):
                kind = part["type_id"].removeprefix("outer_")
                kind = HESM_BASE.get(kind, kind)
                if kind in ("eesm", "eesm_non_salient"):
                    ls.append(field_turn_length(kind, part["geom"], int(geom["Zp"]), part["outer"], stack, end,
                                                float(loss.get("cu_end_factor_field", 1.0))))
            l_turn = sum(ls) / len(ls) if ls else 2 * stack
        except (KeyError, ZeroDivisionError):
            l_turn = 2 * stack
        masses[f"Field winding ({conductor}, incl. end windings)"] = (
            CONDUCTOR_DENSITY[conductor] * fill * vol(field.area, l_turn / 2))
        # inertia of the active part of the coils (the end windings sit at about the same radius)
        inertia += CONDUCTOR_DENSITY[conductor] * fill * _polar_moment(field) * 1e-12 * l_turn / 2 * 1e-3
    sep = region(m.rotor, "separator_left", "separator_right", "wedge")
    if sep.area > 1e-6:
        rotor_part("Pole separators / wedges", sep, wedge_material(mat).density)
    sleeve = region(m.rotor, "sleeve")
    if sleeve.area > 1e-6:  # over the active length (it rotates with the rotor)
        from .femm.sleeve import sleeve_material

        rotor_part("Sleeve", sleeve, sleeve_material(mat).density)
    return {"masses": masses, "inertia": inertia, "notes": notes}


# ---------------------------------------------------------------------------------------------- live evaluation
def set_live(study, speed_rpm: float, connection: str) -> None:
    """Speed and connection of the rotations (they only change the evaluation, not the FEMM data)."""
    for sweep in (study.rotation, getattr(study, "open_circuit", None)):
        if sweep is not None:
            for sw in (sweep, *(getattr(sweep, "skew_slices", None) or ())):  # a skewed rotor: its slices' losses too
                sw.speed_rpm = speed_rpm
                sw.connection = connection


def copper_losses(rotation, cu: dict | None) -> tuple[float | None, float | None, list[str]]:
    """DC copper losses of a rotation (whole machine): ``(stator, rotor field winding, notes)`` [W]. Stator:
    R_s·mean(i_a² + i_b² + i_c²) over the rotation (= 3/2·R_s·Î² for sinusoidal currents); rotor (EESM, HESM):
    c_f·i_f² of the field winding (None without one). None where the resistance is not known."""
    if cu is None:
        return None, None, []
    if cu.get("error"):
        return None, None, [f"Copper losses not included: {cu['error']}"]
    notes, p_s, p_r = [], None, None
    if getattr(rotation, "current_unit", "A") == "A":
        i = np.asarray(rotation.currents, dtype=float)
        p_s = float(cu["R_s"]) * float(np.mean(np.sum(i**2, axis=1))) if i.size else 0.0
    else:
        notes.append("Stator copper losses need a current excitation in A (not a current density).")
    fe = getattr(rotation.model, "field_excitation", None) or {}
    if fe:
        p_r = float(cu.get("c_f", 0.0)) * float(fe.get("value", 0.0)) ** 2
    return p_s, p_r, notes


def losses_of(study, materials: dict, cu: dict | None = None):
    """Losses of a full-period rotation: ``(IronLossResult | None, note)``; the magnet losses are its ``magnets``
    (None without magnets), the copper losses (``cu``: :func:`copper`) its ``copper_stator`` / ``copper_rotor``. A
    skewed rotor: the losses of every slice (``rotation.skew_slices``) averaged (``femm.skew``)."""
    if study.rotation is None or study.rotation.span_el < 359:
        return None, "run a rotation over a full electrical period to get them."
    slices = getattr(study.rotation, "skew_slices", None)
    if slices:
        from types import SimpleNamespace

        from .femm.skew import mean_deep

        parts = [losses_of(SimpleNamespace(rotation=sl), materials, cu) for sl in slices]
        if any(r is None for r, _ in parts):
            return next((r, note) for r, note in parts if r is None)
        res = mean_deep([r for r, _ in parts])
        res.skew_parts = [r for r, _ in parts]  # every slice's own losses (its loss densities in the field views)
        res.warnings = list(dict.fromkeys(w for r, _ in parts for w in r.warnings))
        res.warnings.append(f"Skewed rotor: the losses are the mean of the {len(slices)} slices (one per segment).")
        add_ac_losses(res, getattr(study, "ac_rotation", None), study.rotation.speed_rpm, ac_factor(materials))
        add_mechanical_losses(res, friction_from(materials))
        return res, ""
    try:
        res = iron_losses(study.rotation, core_loss(materials))
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    res.copper_stator, res.copper_rotor, notes = copper_losses(study.rotation, cu)
    res.warnings.extend(notes)
    try:
        res.magnets = magnet_losses(study.rotation, magnet_loss_data(materials))
    except Exception as e:  # noqa: BLE001 – the iron losses stay
        res.warnings.append(f"Magnet losses: {e}")
    try:
        res.sleeve = sleeve_losses(study.rotation, sleeve_loss_data(materials))
    except Exception as e:  # noqa: BLE001
        res.warnings.append(f"Sleeve losses: {e}")
    try:
        res.wedges = wedge_losses(study.rotation, wedge_loss_data(materials))
    except Exception as e:  # noqa: BLE001
        res.warnings.append(f"Wedge losses: {e}")
    add_ac_losses(res, getattr(study, "ac_rotation", None), study.rotation.speed_rpm, ac_factor(materials))
    add_mechanical_losses(res, friction_from(materials))
    return res, ""


def friction_from(materials: dict | None):
    """The mechanical-loss model of ``materials``: the one :func:`with_friction` put in (with the machine's
    geometry), else built from the values alone (a loss curve works, the estimate needs the geometry: off)."""
    from .femm.friction import friction_model

    materials = materials or {}
    hit = materials.get("_friction")
    return hit if hit is not None else friction_model(materials)


def with_friction(materials: dict, inp: dict) -> dict:
    """``materials`` with the mechanical-loss model of the inputs (key ``_friction``), as the evaluations of the losses
    and efficiency maps take it (:func:`friction_from`)."""
    return materials | {"_friction": friction_of(inp, materials)}


def add_mechanical_losses(res, model) -> None:
    """The mechanical losses (friction, windage) of ``model`` at the speed of the losses ``res``
    (``res.mechanical``, by source ``res.mechanical_parts``; nothing while off)."""
    if model is None or not model.active:
        return
    parts = {k: float(v) for k, v in model.parts(res.speed_rpm).items()}
    res.mechanical, res.mechanical_parts, res.mechanical_model = sum(parts.values()), parts, model.describe()


def ac_factor(materials: dict | None) -> float:
    """The calibration factor k_AC,cal on the AC excess of the stator winding (Calibration tab; 1: none)."""
    return float((materials or {}).get("cal_ac", 1.0))


def calibrated_ac_map(ac, materials: dict | None):
    """The AC losses at the loss-map points ``ac`` (``AcMapData`` or None) with the calibration factor k_AC,cal of
    ``materials`` (a copy; set, not multiplied: applying it twice changes nothing)."""
    if ac is None:
        return None
    import dataclasses

    k = ac_factor(materials)
    return ac if float(getattr(ac, "scale", 1.0)) == k else dataclasses.replace(ac, scale=k)


def add_ac_losses(res, ac, speed_rpm: float, factor: float = 1.0) -> None:
    """The AC losses of the stator winding (``ac``: an ``AcOperatingPoint`` of the Operating Point, None: none) in
    the losses ``res``: the stator copper loss of the resistance estimate (DC, end windings included) plus the AC
    excess P_active − P_DC,active of the active part at ``speed_rpm`` (``res.copper_ac``, the method:
    ``res.copper_ac_method``), times the calibration factor ``factor`` (k_AC,cal). A and B follow the speed; B+ and
    C hold at their run speed only (else a note)."""
    if ac is None:
        return
    from torqueforge_transient.ac_losses import METHOD_NAMES

    name = METHOD_NAMES.get(ac.method, ac.method)
    excess = ac.excess_at(speed_rpm)
    if not np.isfinite(excess):
        res.warnings.append(f"AC winding losses ({name}) were solved at {ac.speed_rpm:.0f} rpm, not at "
                            f"{speed_rpm:.0f} rpm – not included; run the analysis again.")
        return
    excess *= factor
    res.copper_ac = float(excess)
    res.copper_ac_method = ac.method
    circ = ac.circulating_at(speed_rpm) * factor if hasattr(ac, "circulating_at") else float("nan")
    res.copper_ac_circulating = float(circ) if np.isfinite(circ) else None
    cal = f", × k_AC,cal = {factor:g}" if factor != 1.0 else ""
    if res.copper_stator is not None:
        res.copper_stator += excess
        k = (res.copper_stator / (res.copper_stator - excess)) if res.copper_stator - excess > 0 else float("nan")
        res.warnings.append(f"Stator copper incl. AC losses ({name}{cal}): AC excess of the active part {excess:.4g} W "
                            f"at {speed_rpm:.0f} rpm (k_AC of the whole winding {k:.3f}; 2D – the end windings DC).")
    else:
        res.warnings.append(f"AC winding losses ({name}{cal}): AC excess of the active part {excess:.4g} W – not in "
                            "the totals (the resistance is unknown).")
    res.warnings.extend(ac.notes)


def torque_speed_basis(study, source: str):
    """Flux data for the torque–speed estimate: of ``source`` ("fluxmap" or "angle_sweep", see
    ``settings.torque_speed_source``), else whatever the last run produced."""
    basis = study.fluxmap if source == "fluxmap" else study.angle_sweep
    return basis or study.torque_speed_basis


def torque_speed_of(basis, analyses: dict, r_s: float, connection: str):
    try:
        return torque_speed(basis, analyses["u_dc"], r_s, analyses["n_max"], connection=connection,
                            strategy=analyses.get("ts_strategy", "mtpa")), ""
    except Exception as e:  # noqa: BLE001
        return None, f"Torque–speed: {e}"


def _effmap_args(analyses: dict, cu: dict, materials: dict, connection: str) -> dict:
    return {"u_dc": analyses["u_dc"], "r_phase": 0.0 if cu["error"] else cu["R_s"],
            "field_coefficient": 0.0 if cu["error"] else cu["c_f"], "core": core_loss(materials),
            "n_max": analyses["n_max"], "k_rotor": analyses["em_k_rotor"], "connection": connection,
            "magnet": magnet_loss_data(materials), "sleeve": sleeve_loss_data(materials),
            "wedge": wedge_loss_data(materials), "friction": friction_from(materials)}


def efficiency_maps_of(lossmap, analyses: dict, cu: dict, materials: dict, connection: str, ac=None):
    """Efficiency maps of the ticked strategies: ``({strategy: EfficiencyMap} | None, note)``. A loss map with
    generator points also gives every map its generator part (``EfficiencyMap.generator_map``). ``ac``: the AC
    losses of the stator winding at the loss-map points (``AcMapData``; None: DC copper losses only), with the
    calibration factor k_AC,cal of ``materials``."""
    ac_note = ""
    ac = calibrated_ac_map(ac, materials)
    if ac is not None and not ac.matches(lossmap):
        ac, ac_note = None, ("AC winding losses not included: their points differ from the loss map's – run the "
                             "analysis again.")
    try:
        args = _effmap_args(analyses, cu, materials, connection)
        strategies = efficiency_strategies(analyses)
        em = efficiency_maps(lossmap.motor_part(), strategies=strategies, **args,
                             ac=None if ac is None else ac.motor_part())
        if lossmap.has_generator:
            gen = efficiency_maps(lossmap.generator_part(), strategies=strategies, generator=True, **args,
                                  ac=None if ac is None else ac.generator_part())
            for key, m in em.items():
                m.generator_map = gen[key]
    except Exception as e:  # noqa: BLE001
        return None, f"Efficiency map: {e}"
    if cu["error"]:
        for m in em.values():
            m.notes.append(f"Copper losses not included: {cu['error']}")
    if (not lossmap.has_magnets and not getattr(lossmap, "flux_only", False)
            and any(lb.group == MAGNET_GROUP for lb in lossmap.model.sketch.labels)):
        for m in em.values():
            m.notes.append("Magnet losses not included: the loss map holds no loss data of the magnets.")
    if ac_note:
        for m in em.values():
            m.notes.append(ac_note)
    return em, ""


def load_profile_input(inp: dict, inertia: float | None = None):
    """The load profile of the inputs (``loadprofile.LoadProfile``) or None while it is off: ``(profile, note)``.
    ``inertia``: rotor inertia [kg·m²] (None: from the geometry)."""
    from .loadprofile import profile_of

    values = inp.get("load_profile") or {}
    if not values.get("lp_on"):
        return None, ""
    try:
        if inertia is None and values.get("lp_source", "cycle") == "cycle":
            inertia = float(masses_of(inp).get("inertia") or 0.0)
        return profile_of(values, inp.get("load_data"), inertia or 0.0), ""
    except Exception as e:  # noqa: BLE001 – shown, not raised
        return None, f"Load profile: {e}"


def _profile_strategy(effmaps: dict, analyses: dict) -> str:
    """The strategy (key of ``effmaps``) a load profile is evaluated with: ``analyses["cl_strategy"]`` if it was
    computed, else maximum efficiency, else the first map (maximum efficiency not computed)."""
    want = analyses.get("cl_strategy", "me")
    return want if want in effmaps else "me" if "me" in effmaps else next(iter(effmaps))


def profile_strategy_note(effmaps: dict, analyses: dict) -> str:
    """Note when the strategy chosen for the drive-cycle losses was not computed and another map is taken ("" if
    the chosen one is used)."""
    from .femm.efficiency import STRATEGIES

    want = analyses.get("cl_strategy", "me")
    if not effmaps or want in effmaps:
        return ""
    got = _profile_strategy(effmaps, analyses)
    return (f"Drive-cycle losses: the strategy chosen ({STRATEGIES.get(want, want)}) is not ticked under Efficiency "
            f"map – evaluated with {STRATEGIES.get(got, got)} instead.")


def limit_comparison_of(torque_speed, effmaps: dict | None, analyses: dict | None = None) -> str:
    """The deviation of the torque–speed estimate from the torque limit of the efficiency map the load profile is
    evaluated with (:func:`efficiency.limit_comparison_note`; "" without both results or within 2 %)."""
    from .femm.efficiency import limit_comparison_note

    if torque_speed is None or not effmaps:
        return ""
    try:
        em = effmaps[_profile_strategy(effmaps, analyses or {})]
        return limit_comparison_note(em, torque_speed.speed_rpm, torque_speed.torque)
    except Exception:  # noqa: BLE001 – a note only
        return ""


def profile_maps(effmaps: dict, lossmap, analyses: dict, cu: dict, materials: dict, connection: str, ac=None):
    """The motor and generator map a load profile is evaluated with: the maximum-efficiency map (else the first
    strategy) and its generator part – solved generator points, or else the motor operation mirrored at the
    d-axis. Returns ``(motor map, generator map, generator model)``. ``analyses["cl_strategy"]``: the strategy to
    take (if it was computed)."""
    key = _profile_strategy(effmaps, analyses)
    motor = effmaps[key]
    if motor.generator_map is not None:
        return motor, motor.generator_map, "generator map (solved generator points)"
    args = _effmap_args(analyses, cu, materials, connection)
    ac = calibrated_ac_map(ac, materials)
    if ac is not None and not ac.matches(lossmap):
        ac = None
    gen = efficiency_maps(lossmap.motor_part(), strategies=(key,), generator=True, **args,
                          ac=None if ac is None else ac.motor_part())[key]
    return motor, gen, "motor operation mirrored at the d-axis"


def load_profile_of(profile, effmaps: dict | None, lossmap, analyses: dict, cu: dict, materials: dict,
                    connection: str, ac=None):
    """Losses along ``profile`` (``loadprofile.ProfileResult``): ``(result | None, note)``."""
    from .loadprofile import evaluate as evaluate_profile

    if profile is None:
        return None, ""
    if not effmaps or lossmap is None:
        return None, "Drive-cycle losses: they need the efficiency map (Analyses › Efficiency map)."
    try:
        motor, gen, model = profile_maps(effmaps, lossmap, analyses, cu, materials, connection, ac)
        res = evaluate_profile(profile, motor, gen, model)
        fallback = profile_strategy_note(effmaps, analyses)
        if fallback:
            res.notes.append(fallback)
        return res, ""
    except Exception as e:  # noqa: BLE001
        return None, f"Load profile losses: {e}"


def demag_of(demag, materials: dict, analyses: dict, dmap=None, scmap=None, crit=None):
    """Margins and demagnetised shares of the load cases of a demagnetisation check (and its d-q / short-circuit maps)
    with the coercivity data of the Materials tab and the tolerated demagnetised share of the Analyses tab; with the
    critical current (``crit``: its result – the cases and the solutions along them) also the critical currents."""
    from .femm.demag import evaluate_demag

    return evaluate_demag(crit if crit is not None else demag, magnet_demag_data(materials),
                          float(analyses.get("demag_tol", 1.0)) / 100.0, dmap=dmap, scmap=scmap,
                          critical=crit is not None)


def mechanics_of(mech, analyses: dict, materials: dict) -> dict:
    """Key figures of the centrifugal stresses at k·n_max."""
    k = float(analyses["mech_overspeed"])
    from .femm.sleeve import sleeve_material
    from .femm.wedge import wedge_material

    return mech.evaluate(k * float(analyses["n_max"]), float(materials["mech_yield"]) * 1e6,
                         sleeve_material(materials), wedge_material(materials),
                         shaft_strength=float(materials.get("mech_shaft_yield", 300.0)) * 1e6) | {"overspeed": k}


def drive_of(analyses: dict) -> dict:
    """The drive limits the results table checks the single operating point against: ``{"u_dc", "n_max"}``."""
    return {k: float(analyses[k]) for k in ("u_dc", "n_max") if analyses.get(k) is not None}


# ---------------------------------------------------------------------------------------------- result bookkeeping
def result_signature(type_id: str, geometry: dict, winding: WindingLayout | None, excitation: dict,
                     materials: dict, femm: dict) -> str:
    """Fingerprint of every input that changes the FEMM results: topology, geometry, winding, excitation,
    model materials and FEMM model settings (not the live inputs in ``LIVE_KEYS``, not the analyses, not the currents
    of ``CURRENT_KEYS``: they belong to single parts, see :func:`current_signatures`)."""
    parts = {
        "type": type_id,
        # the step skew enters only by its segment angles: an angle without steps (N_sk = 1) changes nothing;
        # the bore of a hollow shaft only when there is one (r_bore = 0: a solid shaft)
        "geometry": {k: v for k, v in geometry.items() if k not in LIVE_KEYS and k not in ("skew_steps", "skew_angle")
                     and not (k == SHAFT_BORE_KEY and not v)} | {"skew": skew_offsets(geometry)},
        "winding": None if winding is None else (winding.slots, winding.poles, winding.coil_span),
        "excitation": {k: v for k, v in excitation.items()
                       if k not in LIVE_KEYS and k not in CURRENT_KEYS and k not in FIELD_RANGE_KEYS},
        "materials": {k: v for k, v in materials.items() if k not in LIVE_KEYS},
        # what the FEMM model gets from each lamination: its B–H curve or μr (grades with the same B–H
        # curve keep the results, their loss data are evaluated live)
        "laminations": [lamination(materials, p)[:2] for p in LAMINATION_PARTS],
        "femm": {k: femm[k] for k in MODEL_FEMM_KEYS},
    }
    return repr(sorted((k, repr(v)) for k, v in parts.items()))


def current_signatures(excitation: dict) -> dict[str, str]:
    """Part -> fingerprint of the currents it is solved at (``PART_CURRENT_KEYS``)."""
    def norm(v):  # (GUI and project values alike: 50 == 50.0)
        return round(float(v), 9) if isinstance(v, int | float) and not isinstance(v, bool) else v

    # the current waveform only when it is not the sinusoid (the settings of another shape change nothing then)
    try:
        sine = waveform_of(excitation) is None
    except ValueError:
        sine = False
    skip = frozenset(WAVEFORM_KEYS) if sine else frozenset()
    return {part: repr([(k, norm(excitation.get(k))) for k in keys if k not in skip])
            for part, keys in PART_CURRENT_KEYS.items()}


def stamp_currents(done: dict, sigs: dict[str, str], parts=None) -> dict:
    """``done`` with the current fingerprint (key ``"currents:<part>"``) of every done part that has none yet (or of
    ``parts``: just solved)."""
    for part in PARTS:
        if part in done and (parts is not None and part in parts or f"currents:{part}" not in done):
            done[f"currents:{part}"] = sigs[part]
    return done


def drop_changed_currents(study, done: dict, sigs: dict[str, str]):
    """The stored results without the parts whose currents changed since they were solved (the single position and
    the rotation after a new operating point, the maps after new drive limits): ``(study | None, done, dropped
    parts)``; the study is a copy when parts are dropped, None when nothing is left."""
    import dataclasses

    stale = [p for p in PARTS if p in done and done.get(f"currents:{p}", sigs[p]) != sigs[p]]
    if not stale or study is None:
        return study, done, stale
    done = {k: v for k, v in done.items() if k not in stale and k.removeprefix("currents:") not in stale}
    study = dataclasses.replace(study, **{RESULT_FIELD[p]: None for p in stale})
    if not any(getattr(study, RESULT_FIELD[p], None) is not None for p in PARTS):
        return None, {}, stale
    return study, done, stale


def signature_of(inp: dict) -> str:
    return result_signature(inp["type_id"], params(inp), layout_of(inp), excitation_values(inp), material_values(inp),
                            inp["femm"])


_BIDIRECTIONAL = "i_f: -I_f,max ... I_f,max, magnet axis"  # the key of the full range


def _field_range_key(plan: dict) -> tuple:
    """The field current range I_f,min … I_f,max of the maps in their fingerprint: nothing for the default
    0 … I_f,max, a key of its own for −I_f,max … I_f,max, else I_f,min / I_f,max."""
    lo = float((plan.get("field_range") or (0.0, 1.0))[0])
    if lo == 0:
        return ()
    return (_BIDIRECTIONAL,) if lo == -1.0 else (("field range I_f,min / I_f,max", round(lo, 9)),)


def _demag_key(plan: dict, part: str) -> tuple:
    """Settings key of the demagnetisation check (``part`` "demag": the load cases, the rotor positions, the magnet
    temperature, the inputs of the short circuit; a HESM also the tolerance – it chooses the field current end) or of
    the critical current ("demag_crit": all of them, with the tolerance and the coercivity data it is re-solved at)."""
    ds = plan["demag_settings"]
    if part == "demag":
        drop = set(CRIT_ONLY_SETTINGS) - ({"tol"} if ds.get("field_ends") else set())
        ds = {k: v for k, v in ds.items() if k not in drop}
    key = (repr(sorted(ds.items())), plan.get("n_max"))
    if plan.get("demag_basis_sig") is not None:
        key += (plan["demag_basis_sig"],)
    return key


def _iron_model_key(materials: dict) -> tuple:
    """The iron-loss method in the efficiency-map signature: nothing for the harmonic model, else the method (and
    k_L of the Lavers correction) – the map's loss integrals depend on it."""
    m = iron_loss_model(materials)
    return () if not m.time_domain else (("iron", m.method) + ((round(m.lavers_k, 9),) if m.method == "lavers" else ()),)


def part_signature(part: str, plan: dict, materials: dict, analyses: dict) -> str:
    """Fingerprint of the settings of one part (with the model fingerprint, it decides whether a stored result
    can be reused) and of the solver version of the part (``PART_VERSION``)."""
    arr = lambda a: None if a is None else tuple(round(float(x), 9) for x in a)
    if part == "rotation":
        key = (plan["span_el"], plan["steps_per_60"])
    elif part == "open_circuit":
        key = (plan["oc_span_el"], plan["oc_steps_per_60"])
    elif part == "fluxmap":
        axes = ((arr(plan["current_fractions"]), arr(plan["map_gammas"])) if plan["map_grid"] == "polar"
                else (arr(plan["id_fractions"]), arr(plan["iq_fractions"])))
        key = (plan["map_grid"], axes, arr(plan["field_fractions"]), plan["map_span_el"], plan["map_positions"])
        if plan.get("fluxmap_adaptive"):  # the levels come from the probes of the run: their counts and range
            key = (plan["map_grid"], "adaptive", repr(sorted(plan["fluxmap_adaptive"].items())),
                   arr(plan["map_gammas"]) if plan["map_grid"] == "polar" else None, plan["map_span_el"],
                   plan["map_positions"])
        key += _field_range_key(plan)
    elif part == "simmodel":  # its own i_d × i_q maps (the models ticked and the mirror only shape the export)
        key = (arr(plan["sim_id_fractions"]), arr(plan["sim_iq_fractions"]), arr(plan["sim_field_fractions"]),
               plan["sim_span_el"], plan["sim_positions"])
        key += _field_range_key(plan)
    elif part == "angle_sweep":  # (HESM, or a field current range not from 0: also its field levels)
        key = arr(plan["gammas"])
        if plan.get("ts_field_fractions") is not None:
            key = (key, arr(plan["ts_field_fractions"]))
    elif part == "effmap":
        key = (arr(plan["em_current_fractions"]), arr(plan["em_gammas"]), arr(plan["em_field_fractions"]),
               plan["em_positions"], core_loss(materials).alpha) + _iron_model_key(materials)
        if plan.get("effmap_adaptive"):  # the levels come from the probes of the run: their counts and range
            key = ("adaptive", repr(sorted(plan["effmap_adaptive"].items())), arr(plan["em_gammas"]),
                   plan["em_positions"], core_loss(materials).alpha) + _iron_model_key(materials)
        key += _field_range_key(plan)
    elif part == "effmap_temps":  # the loss maps' settings at the coercivities of T_mag ± ΔT
        key = (part_signature("effmap", plan, materials, analyses), plan.get("effmap_temps_dt"),
               repr(sorted((round(t, 6), round(h, 3)) for t, h in (plan.get("effmap_temps_hc") or {}).items())))
    elif part in ("demag", "demag_crit"):  # the case settings; the short circuit also R_s, U_dc and its flux basis
        key = _demag_key(plan, part)
    elif part == "demag_map":
        key = (arr(plan["demag_map_fractions"]), arr(plan["demag_map_gammas"]), plan["demag_settings"]["positions"],
               plan["demag_settings"].get("temp"))
        if plan["demag_settings"].get("field_ends"):  # HESM: at the more demagnetising end of ±I_f,max
            key += (tuple(plan["demag_settings"]["field_ends"]),)
    elif part == "demag_scmap":  # the points follow the efficiency map: its live inputs too
        key = (repr(sorted(plan["demag_settings"].items())), plan["demag_scmap_ns"], plan["demag_scmap_nt"],
               plan["demag_scmap_strategy"], plan.get("demag_scmap_key"),
               part_signature("effmap", plan, materials, analyses))
        if plan.get("demag_scmap_basis_sig") is not None:
            key += (plan["demag_scmap_basis_sig"],)
    elif part in AC_PARTS:  # the AC settings, the resolved winding (k_Cu, strands, σ(T), R_end) and the speeds; from
        key = ac_key(part, plan)  # FEMM also the fingerprint of the FEMM part whose solutions it takes
        if ac_from_femm(part, plan):
            key += (part_signature(AC_BASIS[part], plan, materials, analyses),)
    elif part == "mechanics":  # mesh, lamination density (iron-loss data) and stiffness, the bond of the magnets, the
        # sleeve's and the wedges' mechanics and the mass of the field conductor (a live input for the resistance)
        # enter the solution; the strengths (yield, sleeve, wedges) only its evaluation
        from .femm.materials import magnet_density
        from .femm.sleeve import sleeve_material
        from .femm.wedge import wedge_material

        sl, wd = sleeve_material(materials), wedge_material(materials)
        key = (analyses["mech_mesh"], analyses["mech_rotor"], core_loss(materials).rotor.density,
               magnet_density(materials),
               (sl.density, sl.E_gpa, sl.nu, float(materials.get("sleeve_interference", 0.0))),
               (wd.density, wd.E_gpa, wd.nu), materials.get("field_conductor", "copper"),
               float(materials.get("mech_E_iron", 200.0)), materials.get("mech_magnet", "load"))
        from .femm.mechanics import DEFAULT_SHAFT_JOINT

        joint = materials.get("mech_shaft", DEFAULT_SHAFT_JOINT)  # the shaft–hub joint and its interference
        key += (joint, float(materials.get("mech_shaft_interference", 0.0)) if joint == "press" else 0.0)
    elif part == "thermal":  # the conductivities and contacts of the cross-section (Cooling tab)
        key = plan.get("thermal_key")
    else:
        key = ()
    version = PART_VERSION.get(part, 1)
    return repr((part, key)) if version == 1 else repr((part, key, f"v{version}"))


def pending_parts(plan: dict, study, current: bool, done: dict, part_sig) -> list[str]:
    """Parts the plan needs that have no result for the current inputs yet. ``current``: the stored ``study``
    belongs to the current inputs; ``done``: part -> settings fingerprint of the stored result."""
    return [p for p in PARTS if plan[p] and not (current and study is not None
                                                 and getattr(study, RESULT_FIELD[p]) is not None
                                                 and done.get(p) == part_sig(p, plan))]


# the analyses that solve a part when it is not ticked now: a stored part is checked against the settings it would be
# solved with (the flux maps: their own tick or the torque–speed estimate's maps; the loss maps: the efficiency map
# or the short-circuit map)
PART_TICKS = {"static": ({"run_static": True},), "rotation": ({"run_rotation": True},),
              "open_circuit": ({"run_open_circuit": True},),
              "fluxmap": ({"run_fluxmap": True}, {"run_torque_speed": True}),
              "angle_sweep": ({"run_torque_speed": True, "run_fluxmap": False},),
              "effmap": ({"run_effmap": True}, {"run_demag": True, "demag_scmap": True}),
              "effmap_temps": ({"run_effmap": True, "run_thermal": True, "th_coupling": "full"},),
              "demag": ({"run_demag": True},), "demag_crit": ({"run_demag": True, "run_demag_crit": True},),
              "demag_map": ({"run_demag": True, "demag_map": True},),
              "demag_scmap": ({"run_demag": True, "demag_scmap": True},), "mechanics": ({"run_mech": True},),
              "thermal": ({"run_thermal": True, "th_model": "hybrid"},),
              "simmodel": ({"run_simmodel": True},),
              "ac_rotation": ({"run_rotation": True},),
              "ac_open_circuit": ({"run_open_circuit": True},),
              "ac_map": ({"run_effmap": True},)}
STALE_PREFIX = "Stale – re-run"


def stale_notice(names) -> str:
    """The one notice for results whose inputs or settings changed since they were solved (or evaluated): they are
    not current until Run Analysis brings them up to date (the GUI keeps those on show greyed). ``names``: what is stale ("" without)."""
    names = list(dict.fromkeys(names))
    if not names:
        return ""
    return (f"{STALE_PREFIX}: {', '.join(names)}. Inputs or settings changed since they were computed – press Run "
            "Analysis to update them (the GUI shows them greyed, with Reset Settings).")


def field_range_of(inp: dict) -> tuple[float, float] | None:
    """The field current range I_f,min … I_f,max of the maps [A] (as the plan limits it), None without a field
    winding."""
    if inp["type_id"] not in FIELD_WOUND_TYPES:
        return None
    a = analysis_values(inp)
    lo, _ = field_range(a)
    return lo * a["field_current_max"], a["field_current_max"]


def field_range_notice(type_id: str, study, stale, want: tuple[float, float] | None = None) -> str:
    """Why stale results of a field-wound machine must be solved again, where their field current range differs
    from the range I_f,min … I_f,max the inputs give now (``want`` [A], :func:`field_range_of`): maps over another
    range, and a current angle sweep at I_f,max only (the range from 0 of an EESM) when the range starts elsewhere now.
    "" if none of ``stale`` (part keys) is such a part."""
    if type_id not in FIELD_WOUND_TYPES or study is None or want is None:
        return ""
    hesm = type_id in HESM_FIELD_TYPES
    lo, hi = float(want[0]), float(want[1])
    tol = 1e-6 * max(abs(hi), 1e-12)
    other, single = [], []
    for p in stale:
        obj = getattr(study, RESULT_FIELD.get(p, ""), None)
        if obj is None:
            continue
        if p == "angle_sweep":
            levels = getattr(obj, "field_levels", None)
            if levels is None:
                if abs(lo) > tol:
                    single.append(p)
                continue
            i_f = levels.i_f
        elif p in ("demag", "demag_crit", "demag_map"):
            if not hesm:
                continue
            i_f = list(getattr(obj, "field_screen", None) or {}) or list(getattr(obj, "field_range", ()) or ())
            if not i_f:
                continue
        else:
            i_f = getattr(obj, "i_f", None)  # flux maps over the field levels, loss maps
            if i_f is None or len(np.atleast_1d(i_f)) < 2:
                continue
        i_f = np.asarray(i_f, dtype=float)
        if not np.isfinite(i_f).all():
            continue
        if abs(float(i_f.min()) - lo) > tol or abs(float(i_f.max()) - hi) > tol:
            other.append((p, float(i_f.min()), float(i_f.max())))
    texts = []
    for p, a, b in other:
        texts.append(f"{PART_NAMES[p]} were solved for the field current range i_f = {a:.4g} … {b:.4g} A; it is now "
                     f"I_f,min … I_f,max = {lo:.4g} … {hi:.4g} A.")
    if single:
        texts.append(f"The {PART_NAMES['angle_sweep']} was solved at I_f,max only; it now sweeps the field current "
                     f"over I_f,min … I_f,max = {lo:.4g} … {hi:.4g} A.")
    if texts:
        texts.append("Run them again.")
    return " ".join(texts)


def current_results(inp: dict, study, done: dict):
    """The stored results that belong to the current inputs: ``(study | None, done, stale parts)``. A part is
    current when its currents (operating point / drive limits) and its settings fingerprint (:func:`part_signature`,
    the flux basis of the demagnetisation analyses included) match – checked with the settings the part would be
    solved with now (ticked or not). The study is a copy without the stale parts (None when nothing is left); the
    model fingerprint (:func:`signature_of`) is the caller's check. Stored results stay untouched: going back to the
    earlier inputs makes the parts current again."""
    import dataclasses

    if study is None:
        return None, {}, []
    have = [p for p in PARTS if getattr(study, RESULT_FIELD[p], None) is not None]
    if not have:
        return None, {}, []
    sigs = current_signatures(excitation_values(inp))
    mat, ana = material_values(inp), inp["analyses"]
    base = plan_of(inp)
    plans: dict = {}

    def plan_for(over: dict) -> dict:
        key = repr(sorted(over.items()))
        if key not in plans:
            plans[key] = plan_of(inp | {"analyses": inp["analyses"] | over})
        return plans[key]

    keep = lambda d, parts: {k: v for k, v in d.items() if k.removeprefix("currents:") not in PARTS
                             or k.removeprefix("currents:") in parts}
    ok: dict[str, bool] = {}

    def candidates(p: str) -> list[dict]:
        cands = [base] if base.get(p) else [plan_for(o) for o in PART_TICKS[p]]
        if p.startswith("demag"):
            basis = dataclasses.replace(study, **{RESULT_FIELD[q]: None for q in have if not ok.get(q)})
            basis_done = keep(done, [q for q in have if ok.get(q)])
            cands = [dict(pl) for pl in cands]
            for pl in cands:
                set_demag_basis(pl, inp, basis, basis_done)
        return cands

    # the demagnetisation analyses last: their flux basis is a current flux map / angle sweep
    order = sorted(have, key=lambda q: q.startswith("demag"))
    for p in order:
        if done.get(f"currents:{p}", sigs[p]) != sigs[p] or done.get(p) is None:
            ok[p] = False
            continue
        ok[p] = any(done[p] == part_signature(p, pl, mat, ana) for pl in candidates(p))
    stale = [p for p in have if not ok[p]]
    current = [p for p in have if ok[p]]
    if not current:
        return None, {}, stale
    done = keep(done, current)
    if stale:
        study = dataclasses.replace(study, **{RESULT_FIELD[p]: None for p in stale})
    return study, done, stale


def part_signatures(inp: dict, parts=PARTS) -> dict[str, str]:
    """The fingerprints ``parts`` get when they are solved now with ``inp`` (ticked or not, as
    :func:`current_results` checks them; the demagnetisation analyses with the flux basis of their own run)."""
    base = plan_of(inp)
    mat, ana = material_values(inp), inp["analyses"]
    out = {}
    for p in parts:
        pl = dict(base if base.get(p) else plan_of(inp | {"analyses": inp["analyses"] | PART_TICKS[p][0]}))
        set_demag_basis(pl, inp, None, {})
        out[p] = part_signature(p, pl, mat, ana)
    return out


def merge_results(old, new):
    """Results of the new run plus every analysis of the old one the new run did not repeat."""
    if old is None:
        return new
    for name in RESULT_FIELD.values():
        if getattr(new, name, None) is None and getattr(old, name, None) is not None:
            setattr(new, name, getattr(old, name))
    return new


def json_clean(o):
    """Make data strict JSON: NaN -> null, tuples -> lists, numpy scalars -> Python, shapely geometry -> GeoJSON."""
    if hasattr(o, "__geo_interface__") and not isinstance(o, dict):  # e.g. a region of the dimensions
        return json_clean(o.__geo_interface__)
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [json_clean(v) for v in o]
    if hasattr(o, "item"):  # numpy scalar
        o = o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    return o
