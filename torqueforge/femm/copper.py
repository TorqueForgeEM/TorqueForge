"""Copper losses: phase and field winding resistance estimated from the winding geometry.

Phase winding: every coil of ``N_c`` turns has the mean turn length l = 2·L + 2·k_ew·w, with the
coil pitch w measured on the arc through the middle of the slot (``k_ew`` ≈ π/2: semicircular end
windings). The conductor cross-section follows from the coil side area and the copper fill factor.
With ``a`` parallel paths: R_s = ρ·N_c·n_coils·l / (A_wire·a²).

Field winding (EESM): ``N_f`` turns per pole, all poles in series, wound around the pole body
(salient) or in the rotor slots beside the pole head (non-salient); the field end-winding factor k_ew,f scales
the part of the mean turn beyond 2·L.
"""

from __future__ import annotations

import math

from ..geometry.catalog import HESM_BASE
from ..geometry.stator import calculate_stator_slot_parameters
from ..winding import WindingLayout
from .model import coil_excitation, field_excitation, field_side_area, rotor_parts, stator_sides

RHO_CU_20 = 1.72e-8  # resistivity of annealed copper at 20 °C [Ω·m]
ALPHA_CU = 0.00393  # temperature coefficient [1/K]
# conductor -> (resistivity at 20 °C [Ω·m], temperature coefficient [1/K])
CONDUCTORS = {"copper": (RHO_CU_20, ALPHA_CU), "aluminium": (2.82e-8, 0.00403)}
CONDUCTOR_DENSITY = {"copper": 8900.0, "aluminium": 2700.0}  # [kg/m³], mass of a field coil in the rotor mechanics
RESIN_DENSITY = 1200.0  # [kg/m³], what fills a coil besides the conductor


def coil_density(conductor: str, fill: float) -> float:
    """Density of a coil [kg/m³]: conductor (share ``fill``, the copper fill factor) in resin."""
    return CONDUCTOR_DENSITY[conductor] * fill + RESIN_DENSITY * (1 - fill)


def copper_resistivity(temp_c: float, conductor: str = "copper") -> float:
    rho, alpha = CONDUCTORS[conductor]
    return rho * (1 + alpha * (temp_c - 20.0))


def stator_turn_lengths(type_id: str | None, geom: dict, winding: WindingLayout, stack_mm: float,
                        end_factor: float = 1.6) -> list[tuple[float, float]]:
    """Mean turn length and end-winding length [mm] of a coil on each slotted stator surface: l = 2·L + 2·k_ew·w
    with the coil pitch w on the arc through the middle of the slot."""
    sides = stator_sides(type_id, geom) if type_id else [("inner", calculate_stator_slot_parameters(geom))]
    out = []
    for _, sp in sides:
        r_mid = sp.get("R_gap", sp["R_in"]) + (-1 if sp.get("side") == "outer" else 1) * (
            sp["H_s0"] + sp["H_s1"] + sp["H_s2"] / 2)
        pitch = winding.coil_span * 2 * math.pi * r_mid / geom["N_slot"]  # [mm]
        out.append((2 * stack_mm + 2 * end_factor * pitch, end_factor * pitch))
    return out


def phase_resistance(geom: dict, winding: WindingLayout, excitation: dict, stack_mm: float, fill: float = 0.45,
                     temp_c: float = 100.0, end_factor: float = 1.6, conductor: str = "copper",
                     type_id: str | None = None) -> dict:
    """Estimated phase resistance and its ingredients (turns & current excitation only). ``type_id``:
    machine type (outer runner: slots at R_out; double rotor: both windings in series)."""
    if excitation.get("mode", "turns_current") != "turns_current":
        raise ValueError("The phase resistance needs 'Turns & phase current' excitation.")
    exc = coil_excitation(geom, winding, excitation, type_id=type_id)
    lengths = stator_turn_lengths(type_id, geom, winding, stack_mm, end_factor)
    areas = [exc["coil_side_area_mm2"], exc.get("coil_side_area_outer_mm2", exc["coil_side_area_mm2"])]
    a = int(excitation.get("parallel_paths", 1))
    rho = copper_resistivity(temp_c, conductor)
    turns_side = exc["total_turns_per_phase"] / len(lengths)  # all turns of one phase on one slotted surface
    r, l_turns, ends = 0.0, [], []
    for (l_turn, end), area in zip(lengths, areas, strict=False):
        a_wire = fill * area / exc["turns_per_side"]  # [mm²] (half slot, N_slot/2 turns)
        # all turns (N_c · coils) split into a parallel branches: R = ρ·l·N_total / (A·a²)
        r += rho * turns_side * l_turn * 1e-3 / (a_wire * 1e-6) / a**2
        l_turns.append(l_turn)
        ends.append(end)
    return {"R_s": r, "turn_length_mm": sum(l_turns) / len(l_turns),
            "wire_area_mm2": fill * areas[0] / exc["turns_per_side"], "end_winding_mm": sum(ends) / len(ends),
            "series_turns": exc["turns_per_phase"]}


def field_turn_length(kind: str, g: dict, zp: int, outer: bool, stack_mm: float, end_factor: float = 1.6,
                      field_end_factor: float = 1.0) -> float:
    """Mean turn length [mm] of a field coil: around the pole body (salient, ``kind`` "eesm") or concentric around
    the pole head at mid slot depth (non-salient). ``field_end_factor`` k_ew,f scales the end-winding part (what lies
    beyond 2·L); 1 = the geometric turn."""
    if kind == "eesm":  # rectangular turn around the pole body (L × pole width), at mid coil
        c = g["coil_width"]
        return 2 * stack_mm + field_end_factor * 2 * (g["pole_width"] + 2 * c)
    depth = g["H_r0"] + g["H_r1"] + g["H_r2"] / 2
    r_mid = g["r_in"] + depth if outer else g["r_out"] - depth
    pitch = math.pi / zp
    head = math.radians(g["alpha_pole_head"])  # [° mech] (as the rotor geometry reads it)
    return 2 * stack_mm + field_end_factor * 2 * end_factor * r_mid * (pitch + head) / 2


def field_loss_coefficient(type_id: str, geom: dict, excitation: dict, stack_mm: float, fill: float = 0.6,
                           temp_c: float = 100.0, end_factor: float = 1.6, conductor: str = "copper",
                           field_end_factor: float = 1.0) -> dict:
    """EESM field copper loss P_f = c·i_f² (i_f in A for turns & current, in A/mm² for J excitation).
    Double-rotor machines with two field-wound rotors: both field windings in series (sum). ``field_end_factor``:
    k_ew,f on the end-winding part of the field turn (:func:`field_turn_length`)."""
    poles = 2 * geom["Zp"]
    rho = copper_resistivity(temp_c, conductor)
    out = {"R_f": 0.0, "c": 0.0, "turn_length_mm": 0.0}
    l_turns = []
    for idx, part in enumerate(rotor_parts(type_id, geom)):
        g, kind = part["geom"], part["type_id"].removeprefix("outer_")
        kind = HESM_BASE.get(kind, kind)  # hybrid excitation: the field winding of its EESM rotor
        if kind not in ("eesm", "eesm_non_salient"):
            continue
        area = field_side_area(type_id, geom, idx)  # one side of one pole [mm²]
        if area <= 0:
            raise ValueError("The rotor geometry leaves no room for the field coils.")
        fe = field_excitation(excitation, area)
        l_turn = field_turn_length(kind, g, geom["Zp"], part["outer"], stack_mm, end_factor, field_end_factor)
        l_turns.append(l_turn)
        out["unit"] = fe["unit"]
        if fe["mode"] == "turns_current":
            n_f = int(excitation.get("field_turns", 0))
            if n_f <= 0:
                raise ValueError("Field turns per pole must be > 0.")
            r_f = rho * poles * n_f**2 * l_turn * 1e-3 / (fill * area * 1e-6)
            out["R_f"] += r_f
            out["c"] += r_f
        else:  # homogenised J over the coil area: copper current density J/k_fill
            out["R_f"] = math.nan
            out["c"] += rho * 1e6 * area * l_turn * 1e-3 * poles / fill
    if not l_turns:
        raise ValueError("The machine has no field winding.")
    out["turn_length_mm"] = sum(l_turns) / len(l_turns)
    return out
