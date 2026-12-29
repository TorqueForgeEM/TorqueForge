"""Machine types, their parameters (labels, defaults, limits) and rotor builders.

The GUI is generated from these definitions, so adding a parameter or a machine type here is
enough to make it appear in the UI.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import rotors
from .rotors.fillets import with_fillets
from .rotors.shaft import SHAFT_BORE_KEY, SHAFT_MIN_WALL, with_shaft_bore
from .rotors.sleeve import MIN_CLEARANCE, SLEEVE_KEYS, with_sleeve


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: Any
    kind: str = "float"  # "float" | "int" | "choice" | "bool"
    choices: tuple[tuple[str, str], ...] = ()  # (value, display label) for kind="choice"
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    visible: Callable[[dict], bool] | None = None  # shown only if this returns True for the params
    decimals: int = 3  # displayed decimals of float editors
    help: str = ""  # short explanation shown below the editor
    groups: tuple = ()  # choice: ((header, (value, …)), …) – the list shows the values under group headers

    def __post_init__(self):
        if self.kind == "float" and self.minimum is None and "[mm]" in self.label:  # a length is never negative
            object.__setattr__(self, "minimum", 0.0)
        lo, hi = ANGLE_RATIO_RANGES.get(self.key.removeprefix("o_"), (None, None)) if self.kind == "float" else (
            None, None)
        if self.minimum is None and lo is not None:
            object.__setattr__(self, "minimum", lo)
        if self.maximum is None and hi is not None:
            object.__setattr__(self, "maximum", hi)


# Ranges of the ratio and angle inputs (keys without the outer-rotor prefix "o_"): shares of the pole pitch up to the
# whole pitch (the pole shoe of a salient pole leaves a gap for the field coil), V opening angles up to a straight
# bar, flank inclinations of a salient pole
ANGLE_RATIO_RANGES: dict[str, tuple[float, float]] = {
    "alpha_m": (0.05, 1.0), "alpha_iron": (0.05, 1.0), "pm_alpha": (0.05, 1.0), "alpha_pu": (0.05, 0.95),
    "alpha_v": (10.0, 180.0), "alpha_v1": (10.0, 180.0), "alpha_v2": (10.0, 180.0), "pm_alpha_v": (10.0, 180.0),
    "alpha_pole_head": (0.0, 180.0), "pole_angle": (-45.0, 45.0),
    "seperator_low": (0.0, 1.0), "seperator_up": (0.0, 1.0),
}


@dataclass(frozen=True)
class MachineType:
    id: str
    label: str
    name: str  # short name used in status texts / exports
    rotor_tab: str
    rotor_params: tuple[Param, ...]
    stator_defaults: dict
    build_rotor: Callable
    metric: Callable[[dict], str]
    # Parameters that define the rotor outer radius (kept consistent with the air gap)
    outer_radius_keys: tuple[str, ...] = ("r_out",)
    outer_radius: Callable[[dict], float] = field(default=lambda p: p["r_out"])
    set_outer_radius: Callable[[dict, float], None] = field(default=lambda p, r: p.__setitem__("r_out", r))
    magnets: bool = False  # permanent magnets in the rotor
    # "inner" (inner runner), "outer" (outer runner) or "double" (rotor inside and outside the stator)
    arrangement: str = "inner"
    # double rotor: (inner type id, outer type id); outer-rotor parameters carry the prefix "o_"
    rotor_parts: tuple = ()
    # the field of neighbouring poles is equal and opposite (half-period antiperiodicity); not for
    # consequent-pole rotors, whose magnet and iron poles alternate
    antiperiodic: bool = True

    def __post_init__(self):
        """Rotors with cut-outs in the lamination get the corner radius r_c (double rotors inherit it from their two
        rotors, with their own value each); inner runners get the optional rotor sleeve."""
        if self.arrangement != "double" and self.id.removeprefix("outer_") not in NO_CUTOUT_CORNERS:
            object.__setattr__(self, "rotor_params", (*self.rotor_params, FILLET_PARAM))
            object.__setattr__(self, "build_rotor", with_fillets(self.build_rotor))
        if self.arrangement == "inner":
            params = tuple(q for q in self.rotor_params if q.key not in SLEEVE_KEYS)
            object.__setattr__(self, "rotor_params", (*params, *SLEEVE_PARAMS))
            object.__setattr__(self, "build_rotor", with_sleeve(self.build_rotor, self.outer_radius))
            keys = [q.key for q in self.rotor_params]
            if "r_in" in keys and SHAFT_BORE_KEY not in keys:  # hollow shaft: its bore right after the shaft radius
                i = keys.index("r_in") + 1
                object.__setattr__(self, "rotor_params", (*self.rotor_params[:i], SHAFT_BORE_PARAM,
                                                          *self.rotor_params[i:]))
            object.__setattr__(self, "build_rotor", with_shaft_bore(self.build_rotor))
        if self.arrangement != "double":  # a rotor imported from a DXF drawing replaces the parametric one
            object.__setattr__(self, "build_rotor", with_import(self.build_rotor))
            object.__setattr__(self, "outer_radius", with_import_radius(self.outer_radius))


def with_import(build: Callable) -> Callable:
    """Rotor builder that uses the imported rotor of the geometry (key ``rotor_import``, see
    :mod:`torqueforge.dxf_import`) instead of the parametric design when there is one."""

    def built(geom, num_poles=1, rotate_deg=0.0, *args, **kw):
        imported = geom.get("rotor_import")
        if imported is not None:
            return imported.build(num_poles, rotate_deg)
        return build(geom, num_poles, rotate_deg, *args, **kw)

    return built


def with_import_radius(radius: Callable) -> Callable:
    """Rotor radius at the air gap: the imported rotor's, when there is one."""
    return lambda p: p["rotor_import"].r_gap if p.get("rotor_import") is not None else radius(p)


_main = lambda p: p.get("halbach_layout", "equal") == "main"
_main_seg = lambda p: _main(p) and p.get("halbach_mode", "segmented") != "ideal"
# Halbach arrays (inner, outer and double rotors)
HALBACH_PARAMS = (
    Param("segments", "Segments per Pole N_seg", 4, "int", minimum=2, maximum=8,
          help="Magnet segments per pole (with a main magnet: the main magnet and N_seg − 1 side magnets). The "
               "magnetisation turns from segment to segment (radial at the pole centre, tangential between the "
               "poles), concentrating the field in the air gap."),
    Param("halbach_layout", "Segment Layout", "equal", "choice",
          (("equal", "Equal segments"), ("main", "Radial main magnet + side magnets")),
          help="<b>Equal segments</b>: N_seg segments of equal width per pole, the first starting at the pole "
               "boundary (even N_seg: the pole axis lies between two segments).<br><b>Radial main magnet</b>: a "
               "radially magnetised main magnet centred on every pole axis (arc α_main of the pole pitch) and "
               "N_seg − 1 equal side magnets in the gap to the next pole – the classic array with unequal widths "
               "(N_seg = 2: radial main magnets and tangential side magnets)."),
    Param("halbach_main", "Main Magnet Arc Ratio α_main [-]", 0.5, minimum=0.05, maximum=0.95, step=0.05,
          visible=_main, help="Arc of the radial main magnet relative to the pole pitch; the side magnets share "
                              "the rest equally."),
    Param("halbach_mode", "Magnetisation", "segmented", "choice",
          (("segmented", "Segmented – uniform per segment (discrete angles)"),
           ("ideal", "Ideal – continuous rotation inside the magnets")),
          help="<b>Segmented</b>: every segment is magnetised uniformly at a discrete angle. With equal segments "
               "the magnetisation turns by 180°/N_seg from segment to segment relative to the local radial "
               "direction (N_seg = 2: 90°, N_seg = 4: 45°). In a fixed frame the angles are not round because the "
               "rotor is curved.<br><b>Ideal</b>: the magnetisation turns continuously with the position "
               "(θ_M = θ ± p·(θ − θ_pole)), the limit of infinitely many segments – a reference."),
    Param("halbach_angles", "Side Magnet Angles", "steps", "choice",
          (("steps", "Equal steps of 180°/N_seg"), ("law", "Ideal law at the segment centre"),
           ("custom", "Given angle β of the first side magnet")),
          visible=_main_seg,
          help="Magnetisation of the side magnets relative to the local radial direction. <b>Equal steps</b>: "
               "180°/N_seg per segment (N_seg = 3: 60°, 120°). <b>Ideal law</b>: the angle of the continuous array "
               "at the segment centre – depends on α_main. <b>Given</b>: the first side magnet at β, the others "
               "evenly up to 180° − β (N_seg = 3 with β = 45°: 45°, 135°). With N_seg = 2 the side magnet sits on "
               "the pole boundary and is always tangential (90°)."),
    Param("halbach_side_angle", "Side Magnet Angle β [deg]", 45.0, minimum=0.0, maximum=90.0, step=5.0,
          visible=lambda p: _main_seg(p) and p.get("halbach_angles", "steps") == "custom",
          help="Magnetisation of the side magnet next to the main magnet, relative to the local radial direction "
               "(90° = tangential)."),
)


def _tw(r_gap: float, n_slot: int) -> float:
    """Default tooth width: half the slot pitch angle at the air-gap radius (the former ratio 0.5)."""
    return round(2 * r_gap * math.sin(0.5 * math.pi / n_slot), 3)


_SLOT_SHAPES = (("parallel_tooth", "Parallel Tooth"), ("parallel_slot", "Parallel Slot"))
_SLOT_BOTTOMS = (("straight", "Straight"), ("curved", "Curved (concentric arc)"))
_SHAPE_HELP = ("<b>Parallel Tooth</b>: the tooth has the constant width b_t, the slot widens with the depth. "
               "<b>Parallel Slot</b>: the slot has the constant width B_s2, the tooth narrows towards the air gap.")
_BOTTOM_HELP = ("Shape of the slot bottom: <b>straight</b> (flat) or <b>curved</b> – an arc concentric with the "
                "stator, so the yoke has a constant thickness. H_s2 is the depth on the slot centre line in both cases.")
_R_HELP = "Fillet between slot wall and slot bottom; it lies inside the slot depth (H_s2 stays the depth)."
_tooth = lambda key: lambda p: p.get(key, "parallel_tooth") != "parallel_slot"
_slot = lambda key: lambda p: p.get(key, "parallel_tooth") == "parallel_slot"

# ---------------------------------------------------------------------- help texts of the main dimensions
# stator (inner runner, outer runner, double-rotor stator; the slot texts hold for slots opening to either side)
_GAP_EFFECT = ("A smaller gap needs less magnet or magnetising current for the same flux; a larger one lowers slot "
               "harmonics, rotor surface losses and the demands on tolerances. Typically a few tenths of a "
               f"millimetre up to about 1.5 mm. At least {MIN_CLEARANCE:g} mm: the air-gap element of the FEMM model "
               "needs room.")
_GAP_HELP = ("Radial length δ of the air gap between the stator bore R_in and the rotor surface, where the rotor "
             "comes closest (salient pole: the pole centre; bar magnets: their corners). Normally the rotor radius "
             "follows (R_in − δ); with the rotor radius as the driving dimension the gap follows from it. " + _GAP_EFFECT)
_GAP_OUTER_HELP = ("Radial length δ of the air gap between the stator radius R_out and the inner surface of the outer "
                   "rotor. Normally the rotor radius follows (R_out + δ); with the rotor radius as the driving "
                   "dimension the gap follows from it. " + _GAP_EFFECT)
_GAP_DOUBLE_IN_HELP = ("Inner air gap δ_i between the inner rotor and the stator radius R_in (the inner rotor radius "
                       "follows: R_in − δ_i, unless the rotor radius drives). " + _GAP_EFFECT)
_GAP_DOUBLE_OUT_HELP = ("Outer air gap δ_o between the stator radius R_out and the outer rotor (its inner radius "
                        "follows: R_out + δ_o, unless the rotor radius drives). " + _GAP_EFFECT)
_TORQUE_RADIUS = ("The air-gap diameter and the active length set the torque the machine can produce for a given "
                  "electric and magnetic loading.")
_R_OUT_STATOR_HELP = ("Outer radius of the stator lamination. With the bore R_in and the slot depth (H_s0 + H_s1 + "
                      "H_s2) it sets the yoke behind the slots, which carries half the flux of a pole: a thin yoke "
                      "saturates (iron losses, magnetising current), a thick one adds mass. At least 0.5 mm of yoke "
                      "must remain.")
_R_IN_STATOR_HELP = ("Stator bore radius: the inner radius of the lamination at the tooth tips, facing the rotor across "
                     "the air gap (rotor radius R_in − δ). " + _TORQUE_RADIUS)
_R_OUT_OUTER_STATOR_HELP = ("Outer radius of the stator at the tooth tips, facing the outer rotor across the air gap "
                            "(rotor radius R_out + δ). " + _TORQUE_RADIUS)
_R_IN_OUTER_STATOR_HELP = ("Inner radius of the stator lamination (hub or mounting bore). With R_out and the slot depth "
                           "(H_s0 + H_s1 + H_s2) it sets the yoke below the slots, which carries half the flux of a "
                           "pole: a thin yoke saturates, a thick one adds mass. At least 0.5 mm of yoke must remain.")
_R_IN_DOUBLE_HELP = ("Inner radius of the stator ring at the tips of the inner teeth, facing the inner rotor across "
                     "the inner air gap δ_i.")
_R_OUT_DOUBLE_HELP = ("Outer radius of the stator ring at the tips of the outer teeth, facing the outer rotor across "
                      "the outer air gap δ_o. The ring R_out − R_in holds the inner and the outer slots (and, yoked, "
                      "the common yoke: at least 0.5 mm).")
_ZP_HELP = ("Number of pole pairs (2·Z_p poles). It sets the electrical frequency f = Z_p·n/60 at the speed n: more "
            "poles give thinner yokes and shorter end windings but a higher frequency (iron losses, inverter). "
            "Rotor widths tied to the pole pitch (e.g. the magnets of bar and V rotors) follow a change.")
_NSLOT_HELP = ("Number of stator slots Q. It must suit the winding: phases m and pole pairs, slots per pole and phase "
               "q = Q/(2·Z_p·m). A change scales the tooth width b_t with the slot pitch (the teeth keep their share "
               "of it).")
_NSLOT_DOUBLE_HELP = ("Number of slots Q on each side of the stator (both sides have the same count and carry the same "
                      "winding). It must suit the winding: q = Q/(2·Z_p·m). A change scales the tooth widths with the "
                      "slot pitch.")
_BS0_HELP = ("Width of the slot opening at the air gap (between the two tooth tips). A narrow opening lowers slot "
             "harmonics, cogging torque and rotor surface losses but raises the slot leakage; it must stay wider than "
             "the conductor (with insulation) that is inserted through it.")
_HS0_HELP = ("Depth of the parallel-sided slot opening (width B_s0), from the air gap to the start of the tooth-tip "
             "taper. It gives the tooth tips their strength at the opening; a deeper opening adds slot leakage.")
_HS1_HELP = ("Height of the tapered tooth tips (the zone of the slot wedge): over this height the slot widens from the "
             "opening B_s0 to its width B_s1 at the start of the winding area. Thin tooth tips saturate and let flux "
             "leak across the slot; thick ones cost winding area.")
_HS2_HELP = ("Depth of the winding area: from the end of the tooth-tip taper to the slot bottom, on the slot centre "
             "line (the corner radius R lies inside it). With the slot width it sets the copper area – current "
             "loading and resistance – and the yoke that remains.")
_TOOTH_HELP = ("Width b_t of the parallel-sided teeth (slot shape Parallel Tooth), perpendicular to the tooth axis. A "
               "tooth carries the flux of one slot pitch: narrow teeth saturate (typically designed for about "
               "1.5–1.8 T), wide teeth leave less slot area.")
_BS2_HELP = ("Constant width B_s2 of the winding area (slot shape Parallel Slot); the tooth width then changes with "
             "the radius. Wider slots give more copper area (lower resistance) at the cost of tooth width (higher "
             "tooth flux density).")

# rotor: radii
_SHAFT_HELP = ("Radius of the shaft, the inner radius of the rotor lamination. The iron between the shaft and the "
               "poles, magnets or barriers is the rotor yoke and carries the pole flux: a larger shaft (stiffer, more "
               "torque capacity) leaves less yoke.")
_SHAFT_BORE_HELP = ("Inner radius of a hollow shaft: the central bore 0 … r_bore is air in every model (cross-section, "
                    "FEMM model, mechanics, 3D); the shaft material (Materials › Shaft) fills the ring r_bore … r_in. "
                    "0 = solid shaft. A steel shaft carries less flux with a bore; a non-magnetic one changes only the "
                    "mechanics (the shaft is a ring with a free inner surface instead of a solid disc). At most "
                    f"r_in − {SHAFT_MIN_WALL:g} mm (minimum wall).")
_SHAFT_FLUID_HELP = (_SHAFT_HELP + " The fluid-shaped barriers follow the flux lines of a solid rotor with this "
                     "shaft, so it also shapes them.")
_R_OUT_ROTOR_HELP = ("Outer radius of the rotor at the air gap. Normally it follows from the stator bore and the air "
                     "gap (r_out = R_in − δ); with the rotor radius as the driving dimension the air gap follows.")
_R_OUT_EESM_HELP = ("Rotor radius at the pole centre (apex of the pole shoe), where the air gap is smallest. Normally "
                    "it follows from the stator bore and the air gap (r_out = R_in − δ); with the rotor radius as the "
                    "driving dimension the air gap follows.")
_R_IRON_OUT_HELP = ("Outer radius of the rotor back iron that carries the magnets; the rotor radius at the air gap is "
                    "r_iron_out + h_m. Normally it follows from the stator bore, the air gap and the magnet thickness "
                    "(R_in − δ − h_m).")
_R_GAP_OUTER_HELP = ("Inner radius of the outer rotor, facing the stator across the air gap. Normally it follows from "
                     "the stator radius R_out and the air gap (R_out + δ); with the rotor radius as the driving "
                     "dimension the air gap follows.")
_R_OUT_OUTER_HELP = ("Outside radius of the rotor ring. The yoke behind the poles, magnets or barriers carries the "
                     "flux between neighbouring poles (too thin: saturation) and holds the ring together against the "
                     "centrifugal force.")
_R_IRON_IN_HELP = ("Inner radius of the rotor yoke, on which the magnets sit; the rotor radius at the air gap is "
                   "r_iron_in − h_m. Normally it follows from the stator radius, the air gap and the magnet thickness "
                   "(R_out + δ + h_m).")

# rotor: magnets
_HM_EFFECT = ("Thicker magnets give more air-gap flux and a higher working point on the demagnetisation curve (more "
              "margin against demagnetisation by the stator current), at the cost of magnet volume.")
_HM_SURFACE_HELP = "Radial thickness h_m of the surface magnets. " + _HM_EFFECT
_HM_LOAF_HELP = ("Magnet thickness on the pole axis (centre of the loaf); towards the edges the magnets get thinner, "
                 "set by the loaf radius. " + _HM_EFFECT)
_HM_BAR_SURFACE_HELP = ("Thickness h_m of the flat bar magnet, from its seat on the back iron to its outer face (along "
                        "the pole axis). " + _HM_EFFECT)
_HM_INSET_HELP = ("Radial thickness h_m of the magnets sunk into the rotor at the air gap; the iron between them "
                  "reaches the gap. " + _HM_EFFECT)
_HM_FLAT_HELP = "Thickness h_m of the flat magnet along the pole axis (its magnetisation direction). " + _HM_EFFECT
_HM_V_HELP = "Thickness h_m of the V magnets, across the leg (their magnetisation direction). " + _HM_EFFECT
_ALPHA_M_HELP = ("Magnet arc per pole as a fraction of the pole pitch; the rest is air between the magnets. Smaller "
                 "arcs save magnet and can lower cogging and back-EMF harmonics, larger arcs give more flux per pole.")
_ALPHA_M_INSET_HELP = "Magnet arc per pole; the rest is iron reaching the rotor surface (q-axis saliency)."
_ALPHA_M_CP_HELP = ("Arc of the magnet poles as a fraction of the pole pitch. Every other pole is a magnet pole (all "
                    "magnetised alike); the poles between them are iron poles of arc α_Fe.")
_ALPHA_IRON_HELP = "Arc of the iron (consequent) poles between the magnet poles."
_MAGNETIZATION_HELP = ("Magnetisation of the arc magnets: <b>parallel</b> – uniform, along the pole axis; "
                       "<b>radial</b> – along the radius.")

# rotor: interior magnets (V, flat bar, spoke)
_BRIDGE_EFFECT = ("Thin bridges saturate early and let little magnet flux leak past the barrier; thick bridges are "
                  "stronger against the centrifugal force but short-circuit more flux. Typically about 0.5–2 mm.")
_BRIDGE_OUT_HELP = ("Minimum iron between the flux-barrier tips and the rotor surface at the air gap, also the rib "
                    "between the pockets of neighbouring poles. " + _BRIDGE_EFFECT)
_BRIDGE_GAP_HELP = ("Minimum iron between the flux-barrier tips and the rotor surface at the air gap, also the rib "
                    "between the pockets of neighbouring poles. Thin bridges let little magnet flux leak past the "
                    "barrier; in an outer rotor the centrifugal force presses the magnets outwards against the yoke, "
                    "not onto these bridges.")
_ALPHA_V_HELP = ("Opening angle α_V between the two magnets of the V, which opens towards the air gap (180° = one "
                 "straight bar across the pole). A smaller angle (deeper V) gives room for longer magnets, more flux "
                 "concentration and more saliency (reluctance torque).")
_W_M_V_HELP = ("Length w_m of each V magnet along its leg (its long side; magnetised across it). It is shortened "
               "automatically, within limits, where it would reach into the bridge (the dimension shows the length as "
               "drawn, the input in brackets). Longer magnets carry more flux.")
_R_APEX_HELP = ("Radius of the V apex on the pole axis, where the two legs meet at the centre web. It sets how deep "
                "the V sits below the rotor surface: deeper gives room for longer magnets and a larger pole piece, "
                "limited by the rotor yoke towards the shaft.")
_R_APEX_OUTER_HELP = ("Radius of the V apex on the pole axis, deep in the rotor ring (the legs run inwards towards the "
                      "gap). A larger radius sets the V deeper, limited by the yoke towards the rotor outside r_out.")
_WEB_V_HELP = ("Width of the iron web on the pole axis between the two pockets of the V. It holds the pole piece "
               "against the centrifugal force; a wider web is stronger but short-circuits more magnet flux.")
_L_IN_HELP = ("Length of the air notch between the centre web and the inner end of each magnet, along the leg. It "
              "keeps the magnet off the web and lengthens the leakage path through it.")
_TIP_HELP = ("Length of the flux barrier beyond the magnet. It should reach the outer bridge: "
             "a thick bridge short-circuits the magnet flux inside the rotor. It ends at the bridge at the latest "
             "(the dimension shows the length as drawn, the input in brackets when shortened).")
_TIP_OUTER_HELP = ("Length of the barrier from the magnet end towards the gap; it ends at the gap-side bridge at the "
                   "latest. A barrier that stops short of the bridge short-circuits the magnet flux inside the rotor.")
_R_M_HELP = ("Distance of the flat magnet's inner (shaft-side) face from the rotor centre, on the pole axis; the "
             "magnet extends outwards by h_m. A deeper magnet leaves a larger pole piece above it and room for a "
             "wider magnet below the bridges.")
_R_M_OUTER_HELP = ("Distance of the flat magnet's face towards the air gap from the rotor centre, on the pole axis; the "
                   "magnet extends outwards by h_m, away from the gap.")
_W_M_FLAT_HELP = ("Overall width of the flat magnet across the pole axis (both pieces and a centre web between them). "
                  "It is trimmed where it would reach the bridge or the neighbouring pole.")
_END_POCKET_HELP = "Air pockets at the magnet ends, reaching the outer bridge."
_END_POCKET_OUTER_HELP = ("Length of the air pockets beyond the magnet ends; they run towards the air gap and end at "
                          "the gap-side bridge, limiting the leakage around the magnet ends.")
_W_SPOKE_HELP = ("Tangential thickness w_m of the spoke magnets (their magnetisation direction): neighbouring spokes "
                 "magnetise the pole piece between them, concentrating the flux. " + _HM_EFFECT)
_L_SPOKE_HELP = ("Radial length of the spoke magnets, from the inner bridge outwards; limited by the outer bridge and "
                 "the notch (shortened to fit). Longer magnets put more flux into each pole.")
_BRIDGE_IN_SPOKE_HELP = ("Iron between the shaft and the inner end of the spoke magnets. It holds the pole pieces "
                         "together but short-circuits part of the magnet flux; keep it as thin as the mechanics "
                         "allow.")
_BRIDGE_OUT_SPOKE_HELP = ("Minimum iron between the outer end of the spoke magnets and the bottom of the notch at the "
                          "rotor surface: the magnet ends at r_in + w_bridge,in + l_m, so a shorter magnet leaves a "
                          "wider bridge (the dimension shows the bridge as drawn); a longer one is shortened to keep "
                          "it. It holds the pole pieces against the centrifugal force and is a leakage path for the "
                          "magnet flux. Typically about 0.5–2 mm.")
_BRIDGE_GAP_SPOKE_HELP = ("Iron between the bottom of the gap-side notch and the magnet's end towards the gap: a "
                          "leakage path for the magnet flux, keep it thin.")
_BRIDGE_BACK_SPOKE_HELP = ("Iron between the outer ends of the spoke magnets and the outside of the rotor ring: it "
                           "joins the pole pieces (mechanics) and is a leakage path for the magnet flux.")
_W_NOTCH_HELP = ("Width of the air notch in the rotor surface at the air gap over each spoke (on the pole boundary). "
                 "It reduces the leakage flux across the bridge and shapes the air-gap field between the poles "
                 "(cogging, back-EMF harmonics). 0 = no notch.")
_D_NOTCH_HELP = ("Radial depth of the notch from the rotor surface at the air gap; 0 = no notch. The bridge lies "
                 "behind the notch, so a deeper notch takes room from the magnets.")

# rotor: field-wound (salient and non-salient)
_SHOE_HELP = ("Shape of the pole shoe surface facing the air gap. <b>Eccentric arc</b>: a circular arc through the "
              "pole apex (at r_out) and the two shoe tips, which lie h_ps,c inside the rotor circle – the gap widens towards the tips. "
              "<b>Sinusoidal air gap</b>: δ(θ) = δ/cos(Z_p·θ), for a nearly sinusoidal no-load field. "
              "<b>Concentric</b>: constant radius r_out (constant gap); the shoe is set by w_pt and h_pt.")
_SHOE_OUTER_HELP = ("Shape of the pole shoe surface facing the air gap. <b>Eccentric arc</b>: a circular arc closest "
                    "to the gap at the pole centre (r_in) and receding by h_ps,c at the tips – the gap widens towards "
                    "them. <b>Concentric</b>: constant radius r_in (constant gap).")
_ALPHA_PU_HELP = ("Arc of the pole shoe (tip to tip, seen from the rotor centre) as a fraction of the pole pitch. "
                  "Wider shoes collect more flux but raise the leakage between neighbouring shoes and narrow the "
                  "interpolar gap; typically about 0.6–0.75.")
_HPS_S_HELP = ("Thickness of the pole shoe at its tips, from the shoe surface to its underside. Thin tips saturate "
               "early and limit the leakage between the shoes; thick tips are stronger and carry more flux.")
_HPS_C_HELP = ("Eccentric shoe: how far the shoe surface at the tips lies inside the rotor circle r_out (parallel to "
               "the pole axis); the arc runs through the pole apex and both tips, so the air gap widens from δ at the "
               "pole centre to about δ + h_ps,c at the tips (0: concentric). A larger drop gives a more sinusoidal "
               "air-gap field (fewer harmonics, less torque ripple) at the cost of some fundamental flux.")
_HPS_C_OUTER_HELP = ("Eccentric shoe: how far the shoe surface at the tips lies behind the pole apex – the drop of the "
                     "arc through apex and tips, along the pole axis. A larger drop widens the gap towards the tips: a "
                     "more sinusoidal air-gap field (fewer harmonics, less torque ripple) at the cost of some "
                     "fundamental flux.")
_POLE_WIDTH_HELP = ("Width w_p of the pole body (the part inside the field coil), between its flanks. It carries the "
                    "pole flux plus the leakage between the shoes: too narrow saturates, wider leaves less room for "
                    "the field coil.")
_POLE_DEPTH_HELP = ("Length h_p of the pole body flanks, from the underside of the pole shoe to the rotor yoke. Deeper "
                    "poles give more room for the field coil (ampere-turns) but leave a thinner yoke towards the "
                    "shaft.")
_POLE_DEPTH_OUTER_HELP = ("Length h_p of the pole body, from the back of the pole shoe outwards to the rotor yoke. "
                          "Deeper poles give more room for the field coil; at least 2 mm of yoke must remain up to "
                          "r_out.")
_POLE_TIP_WIDTH_HELP = ("Concentric shoe: overhang w_pt of the pole shoe beyond the pole body on each side, "
                        "perpendicular to the pole axis. It sets the pole arc of the concentric shoe.")
_POLE_TIP_DEPTH_HELP = ("Concentric shoe: depth h_pt of the shoe's underside below the pole apex (r_out), along the pole "
                        "axis; the tips are slightly thinner because the surface curves.")
_POLE_ANGLE_HELP = ("Inclination α_pole of the pole flanks against the pole axis: 0 = parallel-sided pole body; a "
                    "positive angle widens the body towards the yoke, and the underside of the shoe and the field "
                    "coil tilt with it.")
_COIL_WIDTH_HELP = ("Width w_c of the field-coil cross-section beside the pole body, perpendicular to the flank; cut "
                    "at the pole boundary where it would reach over it (coil clipping mode). With the coil depth it "
                    "sets the copper area: field ampere-turns and copper losses.")
_COIL_WIDTH_OUTER_HELP = ("Width w_c of the field-coil cross-section beside the pole body (cut at the pole boundary). "
                          "With the coil depth it sets the copper area: field ampere-turns and copper losses.")
_COIL_DEPTH_HELP = ("Length h_c of the field coil along the pole flank, from the underside of the pole shoe towards the "
                    "yoke; it should not exceed the pole body depth h_p.")
_COIL_DEPTH_OUTER_HELP = ("Radial length h_c of the field coil along the pole body, from the rotor yoke towards the pole "
                          "shoe (it ends at the shoe at the latest).")
_CLIP_HELP = ("How the field coil is cut at the pole boundary where it would reach into the neighbouring pole: "
              "<b>trapezoid</b> – its outer corners are pulled onto the boundary along the coil edges (4 corners); "
              "<b>exact</b> – the coil is clipped by the pole sector (polygon).")
_SEP_HELP = ("Pole separators: wedges in the interpolar gap between the field coils of neighbouring poles (material: "
             "rotor wedges and pole separators, Materials tab). k_sep,low and k_sep,up give where the separator "
             "starts and ends along the coil, as fractions of the coil's radial extent from its innermost (0) to its "
             "outermost corner (1).")
_NR_SLOTS_HELP = ("Field-winding slots per pole, half on each side of the unslotted pole head, evenly spaced over the "
                  "rest of the pole pitch (an even number). More slots give a more sinusoidal field "
                  "distribution; fewer leave wider rotor teeth.")
_POLE_HEAD_HELP = ("Arc of the unslotted pole head on the pole axis [° mech], between 10 % and 70 % of the pole pitch; "
                   "it keeps its share of the pole pitch when the pole pairs change. The pole head carries the main "
                   "flux; the slots share the rest of the pole pitch.")
_BR0_HELP = ("Width of the rotor slot opening at the air gap. A narrow opening gives less slot ripple in the air-gap "
             "field.")
_HR0_HELP = "Depth of the parallel-sided slot opening (width B_r0), from the air gap into the rotor."
_HR1_HELP = ("Height of the slot wedge below the opening: over it the slot widens from B_r0 to the coil width B_r2. "
             "The wedge holds the field coil in the slot (material in the Materials tab).")
_HR2_HELP = ("Depth of the coil part of the rotor slot, from the wedge to the slot bottom (at least 3 mm of rotor iron "
             "remains behind it). With B_r2 it sets the copper area of the field winding.")
_BR2_HELP = ("Width of the parallel-sided coil part of the rotor slot. Wider slots hold more copper but leave narrower "
             "rotor teeth (saturation).")

# rotor: reluctance (flux barriers, salient poles)
_LAYERS_HELP = ("Number of flux barriers per pole. More layers give a higher saliency (more reluctance torque, better "
                "power factor) with diminishing returns; each layer adds bridges (leakage) and needs room between "
                "the air gap and the shaft.")
_DIST_HELP = ("Distance on the pole axis from {ref} to this barrier: the width of the iron flux guide in front of it. "
              "Too thin a guide saturates.")
_THICK_HELP = ("Thickness t of the barrier on the pole axis. Thicker barriers block the flux across them better (more "
               "saliency) but leave less iron for the flux guides.")
_BRIDGE_LAYER_HELP = ("Width of the iron bridge between the barrier ends and the rotor surface at the air gap. Thin "
                      "bridges let less flux leak around the barrier (more saliency, better power factor) but must "
                      "hold the iron beyond the barrier against the centrifugal force. Typically about 0.5–1.5 mm.")
_U_RATIO_OUTER_HELP = ("Half length of the bottom segment of the layer nearest to the air gap, relative to the half "
                       "pole width at its depth. The deeper layers enclose it; their legs run towards the gap, parallel "
                       "to the pole axis.")
_U_RATIO_PM_HELP = "Half length of the bottom segment (holding the magnet) relative to the half pole width at its depth."
_ALPHA_P_HELP = ("Arc of the iron poles as a fraction of the pole pitch. The iron poles reach the air gap on the pole "
                 "boundaries; the cut-outs (arc 1 − α_p) are centred on the pole axes, the low-permeance axis.")
_NOTCH_DEPTH_HELP = ("Radial depth of the cut-outs from the rotor surface at the air gap. Deeper cut-outs give more "
                     "saliency until the remaining iron saturates.")

# corner radius of the rotor cut-outs (rotors/fillets.py); surface-magnet rotors have no cut-out corners in the iron,
# the salient poles of the EESM their own two radii (POLE_RADII)
NO_CUTOUT_CORNERS = ("spmsm", "spmsm_loaf", "spmsm_halbach", "eesm")
FILLET_PARAM = Param(
    "r_fillet", "Cut-out Corner Radius r_c [mm]", 0.0, minimum=0.0, maximum=50.0, step=0.1,
    help="Rounds every corner of the cut-outs in the rotor lamination (flux barriers, magnet pockets, notches, rotor "
         "slots) with this radius – the notch corners where the centrifugal stresses peak. The iron gains the corner; "
         "magnets, barrier air and coils are clipped by the rounded cut-out. Corners that open into the air gap or a "
         "sector edge stay sharp. 0 = sharp corners. Barriers thinner than about 2·r_c cannot be rounded (error). "
         "Salient field-wound poles have their own radii r_pt and r_pr.")
POLE_RADII = (
    Param("r_pole_tip", "Pole Tip Corner Radius r_pt [mm]", 0.0, minimum=0.0, maximum=50.0, step=0.1,
          help="Radius between the pole body and the underside of the pole shoe, the corner the field coil sits in. "
               "The centrifugal load of shoe and coil concentrates here. The iron gains the corner, the coil loses it: "
               "its area, and with it the conductor cross-section, shrinks slightly. 0 = sharp corner (an idealisation: "
               "the stress of a sharp corner grows with mesh refinement)."),
    Param("r_pole_root", "Pole Root Corner Radius r_pr [mm]", 0.0, minimum=0.0, maximum=50.0, step=0.1,
          help="Radius between the pole body and the rotor yoke, tangent to both. The whole pole hangs on this section. "
               "The iron gains the corner; a coil reaching down to the yoke loses it. 0 = sharp corner (an idealisation: "
               "the stress of a sharp corner grows with mesh refinement)."),
)

# Rotor step skew (every rotor type; edited in the Active Length box of the Geometry step, stored with the stator)
_skewed = lambda p: int(p.get("skew_steps", 1) or 1) > 1
SKEW_PARAMS = (
    Param("skew_steps", "Rotor skew: number of steps N_sk", 1, "int", minimum=1, maximum=12,
          help="Step skew of the rotor: the rotor stack in N<sub>sk</sub> axial segments of equal length, each turned "
               "against the next (1 = unskewed). Every analysis solves one 2D slice per segment (N<sub>sk</sub> times "
               "the FEMM solutions, exact for a step skew: no skew factor); torque and flux linkages are their mean, "
               "the losses the mean of the slices' losses. The magnets are split axially into the segments (their "
               "axial segmentation follows), and the 3D model shows the turned segments."),
    Param("skew_angle", "Skew angle θ_sk [° mech]", 0.0, minimum=0.0, maximum=90.0, step=0.5, visible=_skewed,
          help="Total skew: segment k is turned by θ<sub>k</sub> = θ<sub>sk</sub>·((k + ½)/N<sub>sk</sub> − ½), "
               "symmetric about the unskewed position – the step approximation of a continuous skew by θ<sub>sk</sub> "
               "(one slot pitch 360°/Q cancels the slot harmonics of the continuous skew). A <b>step</b> skew by one "
               "slot pitch can fail with a fractional-slot winding: when the step θ<sub>sk</sub>/N<sub>sk</sub> is a "
               "whole number of cogging periods 360°/lcm(Q, 2p), every segment sees the same cogging torque (e.g. "
               "12 slots / 10 poles, N<sub>sk</sub> = 5, θ<sub>sk</sub> = 30°: no reduction; a warning is shown). "
               "Recommended: θ<sub>sk</sub> = one cogging period 360°/lcm(Q, 2p) – with any number of steps "
               "N<sub>sk</sub> ≥ 2 it cancels the fundamental of the cogging torque (its harmonics of the orders "
               "N<sub>sk</sub>, 2N<sub>sk</sub> … remain)."),
)


def skew_magnet_segments(params: dict, segments: int) -> int:
    """Axial magnet segments of a skewed rotor: the magnets are cut at the skew steps, so the number is a multiple
    of the steps N_sk, at least N_sk – ``segments`` rounded to the nearest multiple (finer segments within each
    step)."""
    n = skew_segment_step(params)
    segments = max(1, int(segments or 1))
    return max(n, n * round(segments / n))


def skew_segment_step(params: dict) -> int:
    """Smallest axial magnet segmentation of a skewed rotor (its steps N_sk; 1 without skew)."""
    return max(1, len(skew_offsets(params)))


def skew_offsets(params: dict) -> tuple[float, ...]:
    """Rotor angles of the skew segments relative to the unskewed rotor [° mech]; () without skew."""
    n = int(params.get("skew_steps", 1) or 1)
    angle = float(params.get("skew_angle", 0.0) or 0.0)
    if n <= 1 or angle == 0.0:
        return ()
    return tuple(angle * ((k + 0.5) / n - 0.5) for k in range(n))


# hollow shaft (rotors/shaft.py): inserted after the shaft radius r_in of every inner rotor (and with it the inner rotor
# of a double-rotor machine); outer rotors have no shaft
SHAFT_BORE_PARAM = Param(SHAFT_BORE_KEY, "Shaft Bore Radius r_bore [mm]", 0.0, minimum=0.0, step=1.0,
                         help=_SHAFT_BORE_HELP)

SLEEVE_PARAMS = (
    Param("sleeve", "Rotor sleeve", False, "bool",
          help="Retaining sleeve (bandage) on the rotor surface: a non-magnetic ring from the rotor outer radius "
               "r<sub>out</sub> to r<sub>out</sub> + t<sub>sl</sub>. Rotor and stator bore stay – the sleeve takes "
               "part of the air gap (magnetic gap R<sub>in</sub> − r<sub>out</sub>, mechanical gap reduced by "
               "t<sub>sl</sub>). Its material (Materials tab) sets the eddy-current losses and the mechanics "
               "(stresses, interference fit)."),
    Param("sleeve_thickness", "Sleeve Thickness t_sl [mm]", 0.5, minimum=0.05, maximum=50.0, step=0.1,
          visible=lambda p: bool(p.get("sleeve")),
          help=f"Radial thickness of the sleeve. At least {MIN_CLEARANCE:g} mm of mechanical air gap must remain."),
)

# which dimension of an air-gap chain drives (set in the GUI by clicking the derived field): see gap_chains
_GAP_DRIVE = lambda key: Param(key, "Air gap: driving dimension" if key == "gap_drive" else "Outer air gap: driving "
                               "dimension", "air_gap", "choice", (("air_gap", "Air gap"), ("rotor", "Rotor radius")),
                               visible=lambda p: False)

STATOR_PARAMS: tuple[Param, ...] = (
    Param("slot_type", "Slot Shape", "parallel_tooth", "choice", _SLOT_SHAPES, help=_SHAPE_HELP),
    Param("slot_bottom", "Slot Bottom", "straight", "choice", _SLOT_BOTTOMS, help=_BOTTOM_HELP),
    Param("R_out", "Stator Outer Radius R_out [mm]", 130.0, help=_R_OUT_STATOR_HELP),
    Param("R_in", "Stator Bore Radius R_in [mm]", 87.5, help=_R_IN_STATOR_HELP),
    Param("air_gap", "Air Gap Length δ [mm]", 1.0, minimum=MIN_CLEARANCE, help=_GAP_HELP),
    _GAP_DRIVE("gap_drive"),
    Param("Zp", "Pole Pairs Z_p", 3, "int", minimum=1, maximum=24, help=_ZP_HELP),
    Param("N_slot", "Stator Slots N_slot", 54, "int", minimum=3, maximum=120, help=_NSLOT_HELP),
    Param("stack_length", "Active Length L_Fe [mm]", 100.0, minimum=0.1, maximum=1e4,
          help="Axial length of the lamination stack (depth of the 2D FEMM model; torque, flux linkage, losses and resistance scale with it)."),
    *SKEW_PARAMS,
    Param("B_s0", "Slot Opening Width B_s0 [mm]", 2.5, help=_BS0_HELP),
    Param("H_s0", "Slot Opening Depth H_s0 [mm]", 1.2, help=_HS0_HELP),
    Param("H_s1", "Tooth Tip Height H_s1 [mm]", 1.8, help=_HS1_HELP),
    Param("H_s2", "Slot Depth H_s2 [mm]", 25.0, help=_HS2_HELP),
    Param("tooth_width", "Tooth Width b_t [mm]", _tw(87.5, 54), minimum=0.1, visible=_tooth("slot_type"),
          help=_TOOTH_HELP),
    Param("B_s2", "Slot Width B_s2 [mm]", 8.0, visible=_slot("slot_type"), help=_BS2_HELP),
    Param("R", "Slot Corner Radius R [mm]", 0.0, minimum=0.0, help=_R_HELP),
)


def _stator(R_out, R_in, Zp, N_slot, B_s0, H_s0, H_s1, H_s2, B_s2=8.0):
    return {"slot_type": "parallel_tooth", "slot_bottom": "straight", "R_out": R_out, "R_in": R_in, "air_gap": 1.0,
            "Zp": Zp, "N_slot": N_slot, "B_s0": B_s0, "H_s0": H_s0, "H_s1": H_s1, "H_s2": H_s2, "B_s2": B_s2,
            "tooth_width": _tw(R_in, N_slot), "R": 0.0}


STATOR_EESM = _stator(130.0, 87.5, 3, 54, 2.5, 1.2, 1.8, 25.0)
STATOR_PM = _stator(115.0, 73.0, 3, 54, 2.2, 1.0, 1.5, 22.0)
STATOR_SYNRM = _stator(110.0, 66.0, 3, 54, 2.0, 1.0, 1.5, 20.0)

SHOE_CURVED_OR_SIN = lambda p: p.get("pole_shoe_type") in ("curved", "sinusoidal")


def _layer(i: int) -> Callable[[dict], bool]:
    return lambda p: p.get("num_layers", 1) >= i


def _synrm_layer_params() -> tuple[Param, ...]:
    defaults = {1: (8.0, 5.0, 1.0), 2: (10.0, 5.0, 1.0), 3: (5.0, 5.0, 1.0), 4: (4.0, 7.0, 1.0)}
    out = []
    for i, (dist, thick, bridge) in defaults.items():
        out += [
            Param(f"Distance_{i}", f"Layer {i}: Distance d_{i} [mm]", dist, visible=_layer(i),
                  help=_DIST_HELP.format(ref="the rotor surface at the air gap" if i == 1
                                         else f"the barrier of layer {i - 1}")),
            Param(f"Dicke_{i}", f"Layer {i}: Thickness t_{i} [mm]", thick, visible=_layer(i), help=_THICK_HELP),
            Param(f"Bridge_{i}", f"Layer {i}: Bridge Width b_{i} [mm]", bridge, visible=_layer(i),
                  help=_BRIDGE_LAYER_HELP),
            Param(f"Web_{i}", f"Layer {i}: Centre Web Width w_web,{i} [mm]", 0.0, minimum=0.0, visible=_layer(i),
                  help="Iron rib across the barrier on the pole axis (mechanical support); 0 = no centre web."),
        ]
    return tuple(out)


def _pmasynrm_magnet_params(u_shape: bool = False) -> tuple[Param, ...]:
    """Centre magnets of a PMa-SynRM; side magnets in the legs only for U barriers (rectangular magnets need the
    straight legs – fluid barriers are curved)."""
    out = []
    # U barriers: the long straight bottom of the first layer holds a wider magnet
    for i, w in ((1, 20.0 if u_shape else 12.0), (2, 16.0), (3, 16.0), (4, 16.0)):
        out.append(Param(
            f"Magnet_{i}", f"Layer {i}: Centre Magnet Width w_m,{i} [mm]", w, minimum=0.0, visible=_layer(i),
            help=("Rectangular magnet on the straight bottom of the U (fills its thickness), magnetised along the "
                  "pole axis; at most as wide as the straight bottom, split by a centre web. 0 = no centre magnet."
                  if u_shape else
                  "Magnet in the middle of the barrier (fills its thickness), magnetised along the pole axis; split "
                  "by a centre web. 0 = no centre magnet.")))
        if u_shape:
            out.append(Param(
                f"MagnetSide_{i}", f"Layer {i}: Side Magnet Width w_s,{i} [mm]", 0.0, minimum=0.0, visible=_layer(i),
                help="One rectangular magnet in each leg of the U (symmetric): the full leg thickness, its ends "
                     "perpendicular to the barrier, this long along the leg and centred on its straight part (at "
                     "most as long as that); magnetised across the leg towards the pole axis. 0 = no side magnets."))
    return tuple(out)


# Surface-type rotors whose outer radius is back iron + magnet
def _bar_radius_dict():
    from .rotors.extra import bar_iron_radius, bar_seat

    return {"outer_radius_keys": ("r_iron_out", "magnet_thickness", "w_m"),
            "outer_radius": lambda p: bar_seat(p)[1],  # the magnet corners: the smallest air gap
            # (rounded to 1e-9 mm: no floating-point rest such as 67.25999999999999 in the inputs)
            "set_outer_radius": lambda p, r: p.__setitem__("r_iron_out", round(bar_iron_radius(p, r), 9))}


_SURFACE_RADIUS = {
    "outer_radius_keys": ("r_iron_out", "magnet_thickness"),
    "outer_radius": lambda p: p["r_iron_out"] + p["magnet_thickness"],
    "set_outer_radius": lambda p, r: p.__setitem__("r_iron_out", r - p["magnet_thickness"]),
}


# shape of the V pockets (single and double V): magnet with triangular end barriers, or a rounded pocket
_POCKET_SHAPES = (("standard", "Magnet with triangular end barriers"), ("rounded", "Rounded pocket (semicircular ends)"))
_POCKET_HELP = ("<b>Triangular end barriers</b>: the pocket is the magnet plus a triangular air barrier at each end "
                "(inner notch l_in, barrier tip l_barrier).<br><b>Rounded pocket</b>: a slot of the magnet thickness "
                "with semicircular ends and its own length l_p; the magnet is centred in it and may be shorter.")
_POCKET_SHAPE = lambda sfx: Param(f"pocket_shape{sfx}", "Pocket Shape" if not sfx else f"Layer {sfx}: Pocket Shape",
                                  "standard", "choice", _POCKET_SHAPES, help=_POCKET_HELP)
_rounded = lambda sfx: lambda p: p.get(f"pocket_shape{sfx}", "standard") == "rounded"
_standard = lambda sfx: lambda p: p.get(f"pocket_shape{sfx}", "standard") != "rounded"


def _double_v_params() -> tuple[Param, ...]:
    # Layer 1 = outer (small V close to the surface), layer 2 = inner (wide V). The barrier tips reach
    # the outer bridges; otherwise the iron beside the tips short-circuits the magnet flux.
    spec = [
        ("alpha_v", "V Angle α_V,{i} [°]", 100.0, 115.0, _ALPHA_V_HELP),
        ("w_m", "Magnet Width w_m,{i} [mm]", 12.0, 23.0, _W_M_V_HELP),
        ("h_m", "Magnet Thickness h_m,{i} [mm]", 4.0, 5.0, _HM_V_HELP),
        ("r_apex", "Apex Radius r_apex,{i} [mm]", 63.0, 53.0, _R_APEX_HELP),
        ("w_web", "Centre Web Width w_web,{i} [mm]", 2.0, 2.0, _WEB_V_HELP),
        ("w_bridge", "Outer Bridge Width w_bridge,{i} [mm]", 1.5, 1.5, _BRIDGE_OUT_HELP),
        ("l_barrier", "Barrier Tip Length l_barrier,{i} [mm]", 5.0, 8.0, _TIP_HELP),
        ("l_barrier_in", "Inner Barrier Notch l_in,{i} [mm]", 1.0, 1.2, _L_IN_HELP),
    ]
    out = []
    for i in (1, 2):
        for key, label, d1, d2, hlp in spec:
            vis = _standard(str(i)) if key in ("l_barrier", "l_barrier_in") else None
            out.append(Param(f"{key}{i}", f"Layer {i}: {label.format(i=i)}", (d1, d2)[i - 1], visible=vis, help=hlp))
        out += [_POCKET_SHAPE(str(i)),
                Param(f"l_pocket{i}", f"Layer {i}: Pocket Length l_p,{i} [mm]", (14.0, 32.0)[i - 1], minimum=0.1,
                      visible=_rounded(str(i)), help="Total length of the rounded pocket, the magnet centred in it.")]
    return tuple(out)


MACHINE_TYPES: dict[str, MachineType] = {
    m.id: m
    for m in (
        MachineType(
            id="eesm",
            label="EESM (Salient Pole)",
            name="EESM",
            rotor_tab="Rotor (EESM)",
            stator_defaults=STATOR_EESM,
            build_rotor=rotors.eesm_rotor,
            metric=lambda p: f"Shoe: {p['pole_shoe_type']} | Pole Width: {p['pole_width']:.1f} mm",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 30.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 86.5, help=_R_OUT_EESM_HELP),
                Param("pole_shoe_type", "Pole Shoe Shape", "curved", "choice",
                      (("curved", "Eccentric Circular Arc"), ("sinusoidal", "Sinusoidal Air Gap"),
                       ("concentric", "Concentric (Constant Radius)")), help=_SHOE_HELP),
                Param("alpha_pu", "Pole Arc Ratio α_pu [-]", 0.70, visible=SHOE_CURVED_OR_SIN, help=_ALPHA_PU_HELP),
                Param("hps_s", "Shoe Edge Thickness h_ps,s [mm]", 2.0, visible=SHOE_CURVED_OR_SIN, help=_HPS_S_HELP),
                Param("hps_c", "Shoe Tip Drop h_ps,c [mm]", 1.25,
                      visible=lambda p: p.get("pole_shoe_type") == "curved", help=_HPS_C_HELP),
                Param("pole_width", "Pole Body Width w_p [mm]", 30.0, help=_POLE_WIDTH_HELP),
                Param("pole_depth", "Pole Body Depth h_p [mm]", 30.5, help=_POLE_DEPTH_HELP),
                Param("pole_tip_width", "Pole Tip Width w_pt [mm]", 10.0,
                      visible=lambda p: p.get("pole_shoe_type") == "concentric", help=_POLE_TIP_WIDTH_HELP),
                Param("pole_tip_depth", "Pole Tip Depth h_pt [mm]", 4.0,
                      visible=lambda p: p.get("pole_shoe_type") == "concentric", help=_POLE_TIP_DEPTH_HELP),
                Param("pole_angle", "Pole Angle α_pole [°]", 0.0, help=_POLE_ANGLE_HELP),
                *POLE_RADII,
                Param("coil_width", "Coil Width w_c [mm]", 10.0, help=_COIL_WIDTH_HELP),
                Param("coil_depth", "Coil Depth h_c [mm]", 28.0, help=_COIL_DEPTH_HELP),
                Param("coil_clipping_mode", "Coil Clipping Mode", "trapezoid", "choice",
                      (("trapezoid", "4-Corner Trapezoid (Linear)"), ("polygon", "Exact Sector Polygon")),
                      help=_CLIP_HELP),
                Param("seperator_low", "Separator Lower Ratio k_sep,low [-]", 0.1, help=_SEP_HELP),
                Param("seperator_up", "Separator Upper Ratio k_sep,up [-]", 0.9, help=_SEP_HELP),
            ),
        ),
        MachineType(
            id="eesm_non_salient",
            label="EESM (Non-Salient, no Anisotropy)",
            name="EESM (Non-Salient)",
            rotor_tab="Rotor (Non-Salient)",
            stator_defaults=STATOR_EESM,
            build_rotor=rotors.eesm_non_salient_rotor,
            metric=lambda p: f"Rotor Slots/Pole: {p['N_r_slots_per_pole']} | Pole Head: {p['alpha_pole_head']:.1f}°",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 86.5, help=_R_OUT_ROTOR_HELP),
                Param("N_r_slots_per_pole", "Rotor Slots per Pole N_r", 6, "int", minimum=2, maximum=16, step=2,
                      help=_NR_SLOTS_HELP),
                Param("alpha_pole_head", "Pole Head Arc α_ph [°]", 20.0, help=_POLE_HEAD_HELP),
                Param("B_r0", "Slot Opening Width B_r0 [mm]", 2.0, help=_BR0_HELP),
                Param("H_r0", "Slot Opening Depth H_r0 [mm]", 1.0, help=_HR0_HELP),
                Param("H_r1", "Tooth Tip Height H_r1 [mm]", 1.5, help=_HR1_HELP),
                Param("H_r2", "Slot Depth H_r2 [mm]", 16.0, help=_HR2_HELP),
                Param("B_r2", "Slot Width B_r2 [mm]", 5.5, help=_BR2_HELP),
            ),
        ),
        MachineType(
            id="synrm",
            label="SynRM (Synchronous Reluctance)",
            name="SynRM",
            rotor_tab="Rotor (SynRM)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.synrm_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']}",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_FLUID_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 2, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                *_synrm_layer_params(),
            ),
        ),
        MachineType(
            id="spmsm",
            label="SPMSM (Surface Mounted PMSM)",
            name="SPMSM",
            rotor_tab="Rotor (SPMSM)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_rotor,
            metric=lambda p: f"Magnets: Surface | Coverage: {p['alpha_m'] * 100:.1f}%",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_iron_out", "Back-Iron Radius r_iron_out [mm]", 68.0, help=_R_IRON_OUT_HELP),
                Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_SURFACE_HELP),
                Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.82, help=_ALPHA_M_HELP),
            ),
            magnets=True,
            **_SURFACE_RADIUS,
        ),
        MachineType(
            id="ipmsm_v",
            label="IPMSM (Single V-Shape PMSM)",
            name="IPMSM (Single V)",
            rotor_tab="Rotor (IPMSM-V)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.ipmsm_v_rotor,
            metric=lambda p: f"Magnets: Single V | V-Angle: {p['alpha_v']:.1f}°",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                Param("alpha_v", "V Angle α_V [°]", 125.0, help=_ALPHA_V_HELP),
                Param("w_m", "Magnet Width w_m [mm]", 24.0, help=_W_M_V_HELP),
                Param("h_m", "Magnet Thickness h_m [mm]", 5.0, help=_HM_V_HELP),
                Param("r_apex", "Apex Radius r_apex [mm]", 52.0, help=_R_APEX_HELP),
                Param("w_web", "Centre Web Width w_web [mm]", 2.0, help=_WEB_V_HELP),
                Param("w_bridge", "Outer Bridge Width w_bridge [mm]", 1.5, help=_BRIDGE_OUT_HELP),
                _POCKET_SHAPE(""),
                Param("l_pocket", "Pocket Length l_p [mm]", 32.0, minimum=0.1, visible=_rounded(""),
                      help="Total length of the rounded pocket (tip to tip, semicircular ends of radius h_m/2); the "
                           "magnet (w_m) is centred in its straight part and may be shorter."),
                Param("l_barrier", "Barrier Tip Length l_barrier [mm]", 7.0, visible=_standard(""), help=_TIP_HELP),
                Param("l_barrier_in", "Inner Barrier Notch l_in [mm]", 1.5, visible=_standard(""), help=_L_IN_HELP),
            ),
            magnets=True,
        ),
        MachineType(
            id="ipmsm_double_v",
            label="IPMSM (Double V-Shape PMSM)",
            name="IPMSM (Double V)",
            rotor_tab="Rotor (Double-V)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.ipmsm_double_v_rotor,
            metric=lambda p: f"Magnets: Double V | V1: {p['alpha_v1']:.1f}°, V2: {p['alpha_v2']:.1f}°",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                *_double_v_params(),
            ),
            magnets=True,
        ),
        MachineType(
            id="ipmsm_spoke",
            label="IPMSM (Spoke Type PMSM)",
            name="IPMSM (Spoke)",
            rotor_tab="Rotor (Spoke)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.ipmsm_spoke_rotor,
            metric=lambda p: f"Magnets: Spoke | Thickness: {p['w_m']:.1f} mm",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                Param("w_m", "Magnet Thickness w_m [mm]", 8.0, help=_W_SPOKE_HELP),
                Param("l_m", "Magnet Radial Length l_m [mm]", 30.0, help=_L_SPOKE_HELP),
                Param("w_bridge_in", "Inner Bridge Width w_bridge_in [mm]", 2.0, help=_BRIDGE_IN_SPOKE_HELP),
                Param("w_bridge_out", "Outer Bridge Width w_bridge_out [mm]", 1.5, help=_BRIDGE_OUT_SPOKE_HELP),
                Param("w_notch", "Notch Width w_notch [mm]", 1.2, help=_W_NOTCH_HELP),
                Param("d_notch", "Notch Depth d_notch [mm]", 1.0, help=_D_NOTCH_HELP),
            ),
            magnets=True,
        ),
        # ------------------------------------------------------------ further surface PM rotors
        MachineType(
            id="spmsm_loaf",
            label="SPMSM (Bread-Loaf Magnets)",
            name="SPMSM (Bread-Loaf)",
            rotor_tab="Rotor (Bread-Loaf)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_loaf_rotor,
            metric=lambda p: f"Magnets: Bread-loaf | Coverage: {p['alpha_m'] * 100:.0f}%",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_iron_out", "Back-Iron Radius r_iron_out [mm]", 68.0, help=_R_IRON_OUT_HELP),
                Param("magnet_thickness", "Magnet Thickness at Centre h_m [mm]", 4.0, help=_HM_LOAF_HELP),
                Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.8, help=_ALPHA_M_HELP),
                Param("loaf_ratio", "Loaf Radius Ratio k_loaf [-]", 0.8, minimum=0.2, maximum=1.0, step=0.05,
                      help="Radius of the magnets' outer arc relative to the rotor radius; smaller values give "
                           "thinner magnet edges and a more sinusoidal air-gap field (1 = concentric arc)."),
            ),
            magnets=True,
            **_SURFACE_RADIUS,
        ),
        MachineType(
            id="spmsm_bar",
            label="SPMSM (Bar Magnets)",
            name="SPMSM (Bar)",
            rotor_tab="Rotor (Bar Magnets)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_bar_rotor,
            metric=lambda p: f"Magnets: Flat Bars | Width: {p['w_m']:.1f} mm",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_iron_out", "Back-Iron Radius r_iron_out [mm]", 67.26,
                      help="Radius of the round back iron between the magnets; each magnet sits on a flat seat "
                           "milled into it (the chord over the magnet width)."),
                Param("magnet_thickness", "Magnet Thickness h_m [mm]", 5.0, help=_HM_BAR_SURFACE_HELP),
                Param("w_m", "Magnet Width w_m [mm]", 44.0, minimum=1.0,
                      help="Width of the flat rectangular magnet. Its outer corners set the rotor radius at the air "
                           "gap: the air gap entered is the smallest one, at the corners; towards the pole centre "
                           "and between the magnets the gap is larger."),
            ),
            magnets=True,
            **_bar_radius_dict(),
        ),
        MachineType(
            id="spmsm_inset",
            label="Inset PMSM (Magnets Sunk into the Rotor)",
            name="Inset PMSM",
            rotor_tab="Rotor (Inset)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_inset_rotor,
            metric=lambda p: f"Magnets: Inset | Coverage: {p['alpha_m'] * 100:.0f}%",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_INSET_HELP),
                Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.75, help=_ALPHA_M_INSET_HELP),
            ),
            magnets=True,
        ),
        MachineType(
            id="spmsm_cp",
            label="Consequent-Pole PMSM",
            name="Consequent-Pole PMSM",
            rotor_tab="Rotor (Consequent Pole)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_consequent_rotor,
            metric=lambda p: f"Magnets: every other pole | Coverage: {p['alpha_m'] * 100:.0f}%",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_iron_out", "Back-Iron Radius r_iron_out [mm]", 68.0, help=_R_IRON_OUT_HELP),
                Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_SURFACE_HELP),
                Param("alpha_m", "Magnet Pole Arc Ratio α_m [-]", 0.85, help=_ALPHA_M_CP_HELP),
                Param("alpha_iron", "Iron Pole Arc Ratio α_Fe [-]", 0.7, help=_ALPHA_IRON_HELP),
            ),
            magnets=True,
            antiperiodic=False,
            **_SURFACE_RADIUS,
        ),
        MachineType(
            id="spmsm_halbach",
            label="Halbach-Array PMSM",
            name="Halbach PMSM",
            rotor_tab="Rotor (Halbach)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.spmsm_halbach_rotor,
            metric=lambda p: f"Magnets: Halbach, {int(p['segments'])} segments/pole"
                             + (" (main + side)" if p.get("halbach_layout") == "main" else ""),
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_iron_out", "Back-Iron Radius r_iron_out [mm]", 68.0, help=_R_IRON_OUT_HELP),
                Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_SURFACE_HELP),
                *HALBACH_PARAMS,
            ),
            magnets=True,
            **_SURFACE_RADIUS,
        ),
        # ------------------------------------------------------------ further interior PM rotors
        MachineType(
            id="ipmsm_i",
            label="IPMSM (Single Bar Magnet, I-Type)",
            name="IPMSM (Single Bar)",
            rotor_tab="Rotor (IPMSM-I)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.ipmsm_i_rotor,
            metric=lambda p: f"Magnets: 1 bar per pole | Width: {p['w_m']:.1f} mm",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                Param("r_m", "Magnet Inner-Face Radius r_m [mm]", 60.0, help=_R_M_HELP),
                Param("w_m", "Magnet Width w_m [mm]", 40.0, help=_W_M_FLAT_HELP),
                Param("h_m", "Magnet Thickness h_m [mm]", 5.0, help=_HM_FLAT_HELP),
                Param("w_web", "Centre Web Width w_web [mm]", 0.0, minimum=0.0, help="0 = the magnet is one piece."),
                Param("w_bridge", "Outer Bridge Width w_bridge [mm]", 1.5, help=_BRIDGE_OUT_HELP),
                Param("l_barrier", "End Barrier Length l_barrier [mm]", 6.0, help=_END_POCKET_HELP),
            ),
            magnets=True,
        ),
        MachineType(
            id="ipmsm_delta",
            label="IPMSM (V + Bar, Δ-Type)",
            name="IPMSM (V + Bar)",
            rotor_tab="Rotor (IPMSM-Δ)",
            stator_defaults=STATOR_PM,
            build_rotor=rotors.ipmsm_delta_rotor,
            metric=lambda p: f"Magnets: V ({p['alpha_v']:.0f}°) + bar",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 35.0, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 72.0, help=_R_OUT_ROTOR_HELP),
                Param("alpha_v", "V Layer: V Angle α_V [°]", 110.0, help=_ALPHA_V_HELP),
                Param("w_m_v", "V Layer: Magnet Width w_m,V [mm]", 21.0, help=_W_M_V_HELP),
                Param("h_m_v", "V Layer: Magnet Thickness h_m,V [mm]", 5.0, help=_HM_V_HELP),
                Param("r_apex", "V Layer: Apex Radius r_apex [mm]", 50.0, help=_R_APEX_HELP),
                Param("w_web", "V Layer: Centre Web Width w_web [mm]", 2.0, help=_WEB_V_HELP),
                Param("l_barrier_v", "V Layer: Barrier Tip Length l_barrier,V [mm]", 26.0, help=_TIP_HELP),
                Param("l_barrier_in", "V Layer: Inner Barrier Notch l_in [mm]", 1.5, help=_L_IN_HELP),
                Param("r_m_i", "Bar Layer: Magnet Inner-Face Radius r_m,I [mm]", 65.0, help=_R_M_HELP),
                Param("w_m_i", "Bar Layer: Magnet Width w_m,I [mm]", 22.0, help=_W_M_FLAT_HELP),
                Param("h_m_i", "Bar Layer: Magnet Thickness h_m,I [mm]", 4.0, help=_HM_FLAT_HELP),
                Param("l_barrier_i", "Bar Layer: End Barrier Length l_barrier,I [mm]", 4.0, help=_END_POCKET_HELP),
                Param("w_bridge", "Outer Bridge Width w_bridge [mm]", 1.5,
                      help=_BRIDGE_OUT_HELP + " Common to the V and the bar layer."),
            ),
            magnets=True,
        ),
        # ------------------------------------------------------------ further reluctance rotors
        MachineType(
            id="synrm_arc",
            label="SynRM (Circular-Arc Barriers)",
            name="SynRM (Arc Barriers)",
            rotor_tab="Rotor (SynRM Arc)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.synrm_arc_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']} (circular arcs)",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 3, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                *_synrm_layer_params(),
            ),
        ),
        MachineType(
            id="synrm_u",
            label="SynRM (U-Shaped Barriers)",
            name="SynRM (U Barriers)",
            rotor_tab="Rotor (SynRM U)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.synrm_u_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']} (U-shaped)",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 3, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                Param("u_ratio", "U Bottom Width Ratio k_u [-]", 0.3, minimum=0.05, maximum=0.95, step=0.05,
                      help="Half length of the bottom segment of the layer nearest to the air gap, relative to the "
                           "half pole width at its depth. The deeper layers enclose it; their legs run parallel to "
                           "the pole boundaries and are spaced like the bottoms (uniform iron paths)."),
                *_synrm_layer_params(),
            ),
        ),
        MachineType(
            id="synrm_flat",
            label="SynRM (Straight Barriers)",
            name="SynRM (Straight Barriers)",
            rotor_tab="Rotor (SynRM Straight)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.synrm_flat_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']} (straight)",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 2, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                *_synrm_layer_params(),
            ),
        ),
        MachineType(
            id="synrm_salient",
            label="Salient-Pole Reluctance Rotor",
            name="Salient-Pole Reluctance",
            rotor_tab="Rotor (Salient Reluctance)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.synrm_salient_rotor,
            metric=lambda p: f"Pole Arc: {p['alpha_p'] * 100:.0f}% | Cut-out: {p['notch_depth']:.1f} mm",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("alpha_p", "Pole Arc Ratio α_p [-]", 0.55, minimum=0.1, maximum=0.95, step=0.05,
                      help=_ALPHA_P_HELP),
                Param("notch_depth", "Cut-Out Depth d_cut [mm]", 14.0, help=_NOTCH_DEPTH_HELP),
            ),
        ),
        MachineType(
            id="pmasynrm",
            label="PM-Assisted SynRM (Fluid Barriers)",
            name="PMa-SynRM",
            rotor_tab="Rotor (PMa-SynRM)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.pmasynrm_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']} with magnets",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_FLUID_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 2, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                *_synrm_layer_params(),
                *_pmasynrm_magnet_params(),
            ),
            magnets=True,
        ),
        MachineType(
            id="pmasynrm_u",
            label="PM-Assisted SynRM (U Barriers)",
            name="PMa-SynRM (U)",
            rotor_tab="Rotor (PMa-SynRM U)",
            stator_defaults=STATOR_SYNRM,
            build_rotor=rotors.pmasynrm_u_rotor,
            metric=lambda p: f"Barrier Layers: {p['num_layers']} (U) with magnets",
            rotor_params=(
                Param("r_in", "Shaft Radius r_in [mm]", 22.5, help=_SHAFT_HELP),
                Param("r_out", "Rotor Outer Radius r_out [mm]", 65.0, help=_R_OUT_ROTOR_HELP),
                Param("num_layers", "Barrier Layers N_layer", 2, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
                Param("u_ratio", "U Bottom Width Ratio k_u [-]", 0.35, minimum=0.05, maximum=0.95, step=0.05,
                      help=_U_RATIO_PM_HELP),
                *_synrm_layer_params(),
                *_pmasynrm_magnet_params(u_shape=True),
            ),
            magnets=True,
        ),
    )
}


# ---------------------------------------------------------------------- hybrid excitation (HESM)
# EESM rotor (salient or non-salient) with permanent magnets: (arrangement, label, magnet parameters with the
# defaults (salient, non-salient) that fit the default rotors)
_HESM_ARRANGEMENTS = (
    ("spoke", "Spoke magnets (q-axis)", (
        ("pm_r", "Magnets: Spoke Outer Radius r_s [mm]", (48.0, 66.0)),
        ("pm_l", "Magnets: Radial Length l_m [mm]", (14.0, 20.0)),
        ("pm_w", "Magnets: Width w_m [mm]", (5.0, 4.0)))),
    ("bar", "Interior bar magnet", (
        ("pm_r", "Magnets: Inner Face Radius r_m [mm]", (70.0, 74.0)),
        ("pm_w", "Magnets: Width w_m [mm]", (16.0, 16.0)),
        ("pm_h", "Magnets: Thickness h_m [mm]", (4.0, 4.0)))),
    ("v", "Interior V magnets", (
        ("pm_alpha_v", "Magnets: V Angle α_V [°]", (100.0, 140.0)),
        ("pm_r", "Magnets: Apex Radius r_apex [mm]", (62.0, 72.0)),
        ("pm_web", "Magnets: Centre Web Width w_web [mm]", (2.0, 2.0)),
        ("pm_w", "Magnets: Width w_m [mm]", (9.0, 7.0)),
        ("pm_h", "Magnets: Thickness h_m [mm]", (3.0, 3.0)))),
    ("surface", "Surface magnets (inset in the pole)", (
        ("pm_alpha", "Magnets: Arc Ratio α_m [-]", (0.5, 0.3)),
        ("pm_h", "Magnets: Thickness h_m [mm]", (2.5, 3.0)))),
)
_PM_HELP = {
    "pm_r": "Radial position of the magnets in the pole (spoke: its outer end; V: the apex on the d-axis).",
    "pm_alpha": "Arc of the surface magnets as a fraction of the pole pitch (within the pole surface).",
    "pm_alpha_v": "Opening angle between the two legs of the V (180° = one straight bar).",
    "pm_l": "Radial length of the spoke magnets on the q-axis between two poles, from their outer end r_s inwards.",
    "pm_w": ("Spoke: the tangential magnet thickness (its magnetisation direction); bar: the width across the pole "
             "axis; V: the length of each leg."),
    "pm_h": ("Magnet thickness in the magnetisation direction (bar: along the pole axis; V: across the leg; surface: "
             "the radial thickness of the band below the pole surface). " + _HM_EFFECT),
    "pm_web": ("Width of the iron web on the pole axis between the two legs of the V: it holds the iron outside the V "
               "together; a wider web short-circuits more magnet flux."),
}
# The magnets of a HESM always aid the field winding at positive field current (the d-axis is the axis of both);
# a negative field current weakens them (Drive Limits › I_f,min < 0). Magnets opposing the
# field winding are the same machine at negative field current.


def _hesm_type(base_id: str, arrangement: str, label: str, params, salient: bool) -> MachineType:
    base = MACHINE_TYPES[base_id]
    idx = 0 if salient else 1
    pm = tuple(Param(k, lab, d[idx], minimum=ANGLE_RATIO_RANGES.get(k, (0.0, None))[0], help=_PM_HELP.get(k, ""))
               for k, lab, d in params)
    kind = "Salient" if salient else "Non-Salient"
    return MachineType(
        id=f"hesm_{arrangement}" if salient else f"hesm_ns_{arrangement}",
        label=f"HESM ({kind}, {label})", name=f"HESM ({kind}, {arrangement.capitalize()})",
        # the base without its corner radius: the HESM type rounds its cut-outs (magnet pockets included) itself
        rotor_params=(*(q for q in base.rotor_params if q.key != FILLET_PARAM.key), *pm),
        rotor_tab=f"Rotor (HESM {kind})", stator_defaults=base.stator_defaults,
        build_rotor=rotors.hybrid_rotor(getattr(base.build_rotor, "__wrapped__", base.build_rotor), arrangement),
        metric=lambda p, lab=label, m=base.metric: f"{m(p)} | Magnets: {lab}", magnets=True)


for _arr, _lab, _pm in _HESM_ARRANGEMENTS:
    for _salient, _base in ((True, "eesm"), (False, "eesm_non_salient")):
        _t = _hesm_type(_base, _arr, _lab, _pm, _salient)
        MACHINE_TYPES[_t.id] = _t
HESM_TYPES = tuple(t for t in MACHINE_TYPES if t.startswith("hesm"))
HESM_BASE = {t: ("eesm" if t.startswith("hesm_") and not t.startswith("hesm_ns_") else "eesm_non_salient")
             for t in HESM_TYPES}


# ---------------------------------------------------------------------- outer runners
STATOR_OUTER_PARAMS: tuple[Param, ...] = (
    Param("slot_type", "Slot Shape", "parallel_tooth", "choice", _SLOT_SHAPES, help=_SHAPE_HELP),
    Param("slot_bottom", "Slot Bottom", "straight", "choice", _SLOT_BOTTOMS, help=_BOTTOM_HELP),
    Param("R_out", "Stator Outer Radius at Air Gap R_out [mm]", 70.0, help=_R_OUT_OUTER_STATOR_HELP),
    Param("R_in", "Stator Inner Radius at Hub R_in [mm]", 32.0, help=_R_IN_OUTER_STATOR_HELP),
    Param("air_gap", "Air Gap Length δ [mm]", 1.0, minimum=MIN_CLEARANCE, help=_GAP_OUTER_HELP),
    _GAP_DRIVE("gap_drive"),
    Param("Zp", "Pole Pairs Z_p", 3, "int", minimum=1, maximum=40, help=_ZP_HELP),
    Param("N_slot", "Stator Slots N_slot", 54, "int", minimum=3, maximum=120, help=_NSLOT_HELP),
    Param("stack_length", "Active Length L_Fe [mm]", 100.0, minimum=0.1, maximum=1e4,
          help="Axial length of the lamination stack (depth of the 2D FEMM model; torque, flux linkage, losses and resistance scale with it)."),
    *SKEW_PARAMS,
    Param("B_s0", "Slot Opening Width B_s0 [mm]", 2.2, help=_BS0_HELP),
    Param("H_s0", "Slot Opening Depth H_s0 [mm]", 1.0, help=_HS0_HELP),
    Param("H_s1", "Tooth Tip Height H_s1 [mm]", 1.5, help=_HS1_HELP),
    Param("H_s2", "Slot Depth H_s2 [mm]", 16.0, help=_HS2_HELP),
    Param("tooth_width", "Tooth Width b_t [mm]", _tw(70.0, 54), minimum=0.1, visible=_tooth("slot_type"),
          help=_TOOTH_HELP),
    Param("B_s2", "Slot Width B_s2 [mm]", 4.0, visible=_slot("slot_type"), help=_BS2_HELP),
    Param("R", "Slot Corner Radius R [mm]", 0.5, minimum=0.0, help=_R_HELP),
)
STATOR_OUTER = {q.key: q.default for q in STATOR_OUTER_PARAMS}

_OUT_SURFACE = {
    "outer_radius_keys": ("r_iron_in", "magnet_thickness"),
    "outer_radius": lambda p: p["r_iron_in"] - p["magnet_thickness"],
    "set_outer_radius": lambda p, r: p.__setitem__("r_iron_in", r + p["magnet_thickness"]),
}
_OUT_PLAIN = {"outer_radius_keys": ("r_in",), "outer_radius": lambda p: p["r_in"],
              "set_outer_radius": lambda p, r: p.__setitem__("r_in", r)}


def _gap_r(label="Rotor Inner Radius at Air Gap r_in [mm]", d=71.0):
    return Param("r_in", label, d, help=_R_GAP_OUTER_HELP)


def _r_out(d):
    return Param("r_out", "Rotor Outer Radius r_out [mm]", d, help=_R_OUT_OUTER_HELP)


def _with_defaults(params: tuple[Param, ...], values: dict) -> tuple[Param, ...]:
    from dataclasses import replace as _replace

    return tuple(_replace(q, default=values[q.key]) if q.key in values else q for q in params)


def _outer_layers(n_default):
    # the thinner outer rotor: shallower layers than the inner rotor
    return (Param("num_layers", "Barrier Layers N_layer", n_default, "int", minimum=1, maximum=4, help=_LAYERS_HELP),
            *_with_defaults(_synrm_layer_params(), {"Distance_1": 5.0, "Dicke_1": 4.0, "Distance_2": 6.0, "Dicke_2": 4.0}))


def _outer_surface_base():
    return (Param("r_iron_in", "Yoke Inner Radius r_iron_in [mm]", 75.0, help=_R_IRON_IN_HELP),
            Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_SURFACE_HELP), _r_out(83.0))


OUTER_TYPES = (
    # id, label, name, builder, params, magnets, extra kwargs
    ("outer_eesm_non_salient", "EESM outer rotor (non-salient)", "Outer EESM (Non-Salient)",
     rotors.outer_eesm_non_salient_rotor,
     (_gap_r(), _r_out(94.0), Param("N_r_slots_per_pole", "Rotor Slots per Pole N_r", 6, "int", minimum=2, maximum=16,
                                     step=2, help=_NR_SLOTS_HELP),
      Param("alpha_pole_head", "Pole Head Arc α_ph [°]", 20.0, help=_POLE_HEAD_HELP),
      Param("B_r0", "Slot Opening Width B_r0 [mm]", 2.0, help=_BR0_HELP),
      Param("H_r0", "Slot Opening Depth H_r0 [mm]", 1.0, help=_HR0_HELP),
      Param("H_r1", "Tooth Tip Height H_r1 [mm]", 1.5, help=_HR1_HELP),
      Param("H_r2", "Slot Depth H_r2 [mm]", 12.0, help=_HR2_HELP),
      Param("B_r2", "Slot Width B_r2 [mm]", 5.5, help=_BR2_HELP)), False, _OUT_PLAIN),
    ("outer_eesm", "EESM outer rotor (salient pole)", "Outer EESM", rotors.outer_eesm_rotor,
     (_gap_r(), _r_out(100.0),
      Param("pole_shoe_type", "Pole Shoe Shape", "curved", "choice",
            (("curved", "Eccentric Circular Arc"), ("concentric", "Concentric (Constant Radius)")),
            help=_SHOE_OUTER_HELP),
      Param("alpha_pu", "Pole Arc Ratio α_pu [-]", 0.70, help=_ALPHA_PU_HELP),
      Param("hps_s", "Shoe Edge Thickness h_ps,s [mm]", 2.0, help=_HPS_S_HELP),
      Param("hps_c", "Shoe Tip Drop h_ps,c [mm]", 3.0, visible=lambda p: p.get("pole_shoe_type") == "curved",
            help=_HPS_C_OUTER_HELP),
      Param("pole_width", "Pole Body Width w_p [mm]", 24.0, help=_POLE_WIDTH_HELP),
      Param("pole_depth", "Pole Body Depth h_p [mm]", 15.0, help=_POLE_DEPTH_OUTER_HELP),
      *POLE_RADII,
      Param("coil_width", "Coil Width w_c [mm]", 9.0, help=_COIL_WIDTH_OUTER_HELP),
      Param("coil_depth", "Coil Depth h_c [mm]", 13.0, help=_COIL_DEPTH_OUTER_HELP)),
     False, _OUT_PLAIN),
    ("outer_spmsm", "SPMSM outer rotor (arc magnets)", "Outer SPMSM", rotors.outer_spmsm_rotor,
     (*_outer_surface_base(), Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.82, help=_ALPHA_M_HELP),
      Param("magnetization", "Magnetisation", "parallel", "choice",
            (("parallel", "Parallel (pole axis)"), ("radial", "Radial")), help=_MAGNETIZATION_HELP)),
     True, _OUT_SURFACE),
    ("outer_spmsm_loaf", "SPMSM outer rotor (bread-loaf magnets)", "Outer SPMSM (Bread-Loaf)",
     rotors.outer_spmsm_loaf_rotor,
     (*_outer_surface_base(), Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.8, help=_ALPHA_M_HELP),
      Param("loaf_ratio", "Loaf Radius Ratio k_loaf [-]", 1.5, minimum=1.0, maximum=20.0, step=0.1,
            help="Radius of the magnets' face towards the gap relative to the air-gap radius (>= 1; 1 = concentric "
                 "arc magnets); larger values give a flatter face and thinner magnet edges.")), True, _OUT_SURFACE),
    ("outer_spmsm_bar", "SPMSM outer rotor (bar magnets)", "Outer SPMSM (Bar)", rotors.outer_spmsm_bar_rotor,
     (*_outer_surface_base(), Param("w_m", "Magnet Width w_m [mm]", 44.0, minimum=1.0,
                                    help="Width of the flat rectangular magnet. Its face towards the gap is flat: "
                                         "the air gap entered is the smallest one, at the pole centre.")),
     True, _OUT_SURFACE),
    ("outer_spmsm_inset", "Inset PMSM outer rotor", "Outer Inset PMSM", rotors.outer_spmsm_inset_rotor,
     (_gap_r(), _r_out(85.0), Param("magnet_thickness", "Magnet Thickness h_m [mm]", 4.0, help=_HM_INSET_HELP),
      Param("alpha_m", "Pole Arc Ratio α_m [-]", 0.75, help=_ALPHA_M_INSET_HELP)), True, _OUT_PLAIN),
    ("outer_spmsm_cp", "Consequent-pole PMSM outer rotor", "Outer Consequent-Pole PMSM",
     rotors.outer_spmsm_consequent_rotor,
     (*_outer_surface_base(), Param("alpha_m", "Magnet Pole Arc Ratio α_m [-]", 0.85, help=_ALPHA_M_CP_HELP),
      Param("alpha_iron", "Iron Pole Arc Ratio α_Fe [-]", 0.7, help=_ALPHA_IRON_HELP)), True,
     {**_OUT_SURFACE, "antiperiodic": False}),
    ("outer_spmsm_halbach", "Halbach-array PMSM outer rotor", "Outer Halbach PMSM", rotors.outer_spmsm_halbach_rotor,
     (*_outer_surface_base(), *HALBACH_PARAMS), True,
     _OUT_SURFACE),
    ("outer_ipmsm_i", "IPMSM outer rotor (single bar)", "Outer IPMSM (Single Bar)", rotors.outer_ipmsm_i_rotor,
     (_gap_r(), _r_out(90.0), Param("r_m", "Magnet Gap-Side-Face Radius r_m [mm]", 75.0, help=_R_M_OUTER_HELP),
      Param("w_m", "Magnet Width w_m [mm]", 40.0, help=_W_M_FLAT_HELP),
      Param("h_m", "Magnet Thickness h_m [mm]", 5.0, help=_HM_FLAT_HELP),
      Param("w_web", "Centre Web Width w_web [mm]", 0.0, minimum=0.0, help="0 = the magnet is one piece."),
      Param("w_bridge", "Gap-Side Bridge Width w_bridge [mm]", 1.5, help=_BRIDGE_GAP_HELP),
      Param("l_barrier", "End Barrier Length l_barrier [mm]", 6.0, help=_END_POCKET_OUTER_HELP)), True, _OUT_PLAIN),
    ("outer_ipmsm_v", "IPMSM outer rotor (single V)", "Outer IPMSM (Single V)", rotors.outer_ipmsm_v_rotor,
     (_gap_r(), _r_out(92.0), Param("alpha_v", "V Angle α_V [°]", 80.0, help=_ALPHA_V_HELP),
      Param("w_m", "Magnet Width w_m [mm]", 20.0, help=_W_M_V_HELP),
      Param("h_m", "Magnet Thickness h_m [mm]", 5.0, help=_HM_V_HELP),
      Param("r_apex", "Apex Radius r_apex [mm]", 87.0, help=_R_APEX_OUTER_HELP),
      Param("w_web", "Centre Web Width w_web [mm]", 2.0, help=_WEB_V_HELP),
      Param("w_bridge", "Gap-Side Bridge Width w_bridge [mm]", 1.5, help=_BRIDGE_GAP_HELP),
      Param("l_barrier", "Barrier Tip Length l_barrier [mm]", 20.0, help=_TIP_OUTER_HELP),
      Param("l_barrier_in", "Inner Barrier Notch l_in [mm]", 1.5, help=_L_IN_HELP)),
     True, _OUT_PLAIN),
    ("outer_ipmsm_double_v", "IPMSM outer rotor (double V)", "Outer IPMSM (Double V)",
     rotors.outer_ipmsm_double_v_rotor,
     (_gap_r(), _r_out(98.0), *(Param(f"{k}{i}", f"Layer {i}: {lab.format(i=i)}", (d1, d2)[i - 1], help=hlp)
                                 for i in (1, 2) for k, lab, d1, d2, hlp in (
                                     ("alpha_v", "V Angle α_V,{i} [°]", 100.0, 115.0, _ALPHA_V_HELP),
                                     ("w_m", "Magnet Width w_m,{i} [mm]", 9.0, 17.0, _W_M_V_HELP),
                                     ("h_m", "Magnet Thickness h_m,{i} [mm]", 4.0, 5.0, _HM_V_HELP),
                                     ("r_apex", "Apex Radius r_apex,{i} [mm]", 80.0, 93.0, _R_APEX_OUTER_HELP),
                                     ("w_web", "Centre Web Width w_web,{i} [mm]", 2.0, 2.0, _WEB_V_HELP),
                                     ("w_bridge", "Gap-Side Bridge Width w_bridge,{i} [mm]", 1.5, 1.5, _BRIDGE_GAP_HELP),
                                     ("l_barrier", "Barrier Tip Length l_barrier,{i} [mm]", 20.0, 20.0, _TIP_OUTER_HELP),
                                     ("l_barrier_in", "Inner Barrier Notch l_in,{i} [mm]", 1.0, 1.2, _L_IN_HELP)))),
     True, _OUT_PLAIN),
    ("outer_ipmsm_delta", "IPMSM outer rotor (V + bar, Δ)", "Outer IPMSM (V + Bar)", rotors.outer_ipmsm_delta_rotor,
     (_gap_r(), _r_out(93.0), Param("alpha_v", "V Layer: V Angle α_V [°]", 110.0, help=_ALPHA_V_HELP),
      Param("w_m_v", "V Layer: Magnet Width w_m,V [mm]", 20.0, help=_W_M_V_HELP),
      Param("h_m_v", "V Layer: Magnet Thickness h_m,V [mm]", 5.0, help=_HM_V_HELP),
      Param("r_apex", "V Layer: Apex Radius r_apex [mm]", 88.0, help=_R_APEX_OUTER_HELP),
      Param("w_web", "V Layer: Centre Web Width w_web [mm]", 2.0, help=_WEB_V_HELP),
      Param("l_barrier_v", "V Layer: Barrier Tip Length l_barrier,V [mm]", 9.0, help=_TIP_OUTER_HELP),
      Param("l_barrier_in", "V Layer: Inner Barrier Notch l_in [mm]", 1.5, help=_L_IN_HELP),
      Param("r_m_i", "Bar Layer: Magnet Gap-Side-Face Radius r_m,I [mm]", 75.0, help=_R_M_OUTER_HELP),
      Param("w_m_i", "Bar Layer: Magnet Width w_m,I [mm]", 22.0, help=_W_M_FLAT_HELP),
      Param("h_m_i", "Bar Layer: Magnet Thickness h_m,I [mm]", 4.0, help=_HM_FLAT_HELP),
      Param("l_barrier_i", "Bar Layer: End Barrier Length l_barrier,I [mm]", 4.0, help=_END_POCKET_OUTER_HELP),
      Param("w_bridge", "Gap-Side Bridge Width w_bridge [mm]", 1.5,
            help=_BRIDGE_GAP_HELP + " Common to the V and the bar layer.")), True, _OUT_PLAIN),
    ("outer_ipmsm_spoke", "IPMSM outer rotor (spoke)", "Outer IPMSM (Spoke)", rotors.outer_ipmsm_spoke_rotor,
     (_gap_r(), _r_out(92.0), Param("w_m", "Magnet Thickness w_m [mm]", 8.0, help=_W_SPOKE_HELP),
      Param("l_m", "Magnet Radial Length l_m [mm]", 19.0,
            help="Radial magnet length, limited by the outer bridge. Iron left behind the magnets connects the "
                 "poles and short-circuits the magnet flux."),
      Param("w_bridge_in", "Gap-Side Bridge Width w_bridge_in [mm]", 1.5, help=_BRIDGE_GAP_SPOKE_HELP),
      Param("w_bridge_out", "Outer Bridge Width w_bridge_out [mm]", 2.0, help=_BRIDGE_BACK_SPOKE_HELP),
      Param("w_notch", "Notch Width w_notch [mm]", 1.2, help=_W_NOTCH_HELP),
      Param("d_notch", "Notch Depth d_notch [mm]", 1.0, help=_D_NOTCH_HELP)), True, _OUT_PLAIN),
    ("outer_synrm", "SynRM outer rotor (fluid barriers)", "Outer SynRM", rotors.outer_synrm_rotor,
     (_gap_r(), _r_out(99.0), *_outer_layers(2)), False, _OUT_PLAIN),
    ("outer_synrm_arc", "SynRM outer rotor (circular-arc barriers)", "Outer SynRM (Arc)", rotors.outer_synrm_arc_rotor,
     (_gap_r(), _r_out(99.0), *_outer_layers(2)), False, _OUT_PLAIN),
    ("outer_synrm_u", "SynRM outer rotor (U barriers)", "Outer SynRM (U)", rotors.outer_synrm_u_rotor,
     (_gap_r(), _r_out(99.0), Param("u_ratio", "U Bottom Width Ratio k_u [-]", 0.3, minimum=0.05, maximum=0.95, step=0.05,
                                    help=_U_RATIO_OUTER_HELP),
      *_outer_layers(2)), False, _OUT_PLAIN),
    ("outer_synrm_flat", "SynRM outer rotor (straight barriers, inverted)", "Outer SynRM (Straight)",
     rotors.outer_synrm_flat_rotor, (_gap_r(), _r_out(99.0), *_outer_layers(2)), False, _OUT_PLAIN),
    ("outer_synrm_salient", "Salient-pole reluctance outer rotor", "Outer Salient Reluctance",
     rotors.outer_synrm_salient_rotor,
     (_gap_r(), _r_out(90.0), Param("alpha_p", "Pole Arc Ratio α_p [-]", 0.55, minimum=0.1, maximum=0.95, step=0.05,
                                    help=_ALPHA_P_HELP),
      Param("notch_depth", "Cut-Out Depth d_cut [mm]", 8.0, help=_NOTCH_DEPTH_HELP)), False, _OUT_PLAIN),
    ("outer_pmasynrm", "PMa-SynRM outer rotor (fluid barriers)", "Outer PMa-SynRM", rotors.outer_pmasynrm_rotor,
     (_gap_r(), _r_out(99.0), *_outer_layers(2), *_pmasynrm_magnet_params()), True, _OUT_PLAIN),
    ("outer_pmasynrm_u", "PMa-SynRM outer rotor (U barriers)", "Outer PMa-SynRM (U)", rotors.outer_pmasynrm_u_rotor,
     (_gap_r(), _r_out(99.0), Param("u_ratio", "U Bottom Width Ratio k_u [-]", 0.35, minimum=0.05, maximum=0.95, step=0.05,
                                    help=_U_RATIO_PM_HELP),
      *_outer_layers(2), *_pmasynrm_magnet_params(u_shape=True)), True, _OUT_PLAIN),
)

def _outer_tab(type_id: str) -> str:
    """Rotor tab of an outer runner: that of the inner rotor of the same design, e.g. "Outer Rotor (SPMSM)"."""
    inner = MACHINE_TYPES.get(type_id.removeprefix("outer_"))
    return inner.rotor_tab.replace("Rotor (", "Outer Rotor (", 1) if inner else "Outer Rotor"


for _id, _label, _name, _builder, _params, _mag, _kw in OUTER_TYPES:
    MACHINE_TYPES[_id] = MachineType(
        id=_id, label=_label, name=_name, rotor_tab=_outer_tab(_id), rotor_params=_params,
        stator_defaults=STATOR_OUTER, build_rotor=_builder, metric=lambda p, n=_name: f"{n} | outer runner",
        magnets=_mag, arrangement="outer", **_kw)


# ---------------------------------------------------------------------- double rotor
_YOKED = lambda p: p.get("stator_type", "yoked") != "yokeless"  # slot bodies of the yoked double stator
STATOR_DOUBLE_PARAMS: tuple[Param, ...] = (
    Param("R_in", "Stator Inner Radius at Inner Gap R_in [mm]", 60.0, help=_R_IN_DOUBLE_HELP),
    Param("R_out", "Stator Outer Radius at Outer Gap R_out [mm]", 100.0, help=_R_OUT_DOUBLE_HELP),
    Param("air_gap", "Inner Air Gap Length δ_i [mm]", 1.0, minimum=MIN_CLEARANCE,
          help=_GAP_DOUBLE_IN_HELP),
    Param("air_gap_o", "Outer Air Gap Length δ_o [mm]", 1.0, minimum=MIN_CLEARANCE,
          help=_GAP_DOUBLE_OUT_HELP),
    _GAP_DRIVE("gap_drive"),
    _GAP_DRIVE("gap_drive_o"),
    Param("Zp", "Pole Pairs Z_p", 3, "int", minimum=1, maximum=40, help=_ZP_HELP),
    Param("N_slot", "Stator Slots per Side N_slot", 54, "int", minimum=3, maximum=120, help=_NSLOT_DOUBLE_HELP),
    Param("stack_length", "Active Length L_Fe [mm]", 100.0, minimum=0.1, maximum=1e4,
          help="Axial length of the lamination stack (depth of the 2D FEMM model; torque, flux linkage, losses and resistance scale with it)."),
    *SKEW_PARAMS,
    Param("stator_type", "Stator Construction", "yoked", "choice",
          (("yoked", "Slots on both sides, common yoke"), ("yokeless", "Yokeless, segmented (tooth segments)")),
          help="<b>Yokeless, segmented</b>: separate parallel-sided tooth segments reach from the inner to the outer "
               "air gap (tooth tips on both sides, inner: B_s0/H_s0/H_s1, outer: so_*); the slots run through and "
               "hold one winding. The flux passes radially from rotor to rotor through the teeth – no yoke iron, "
               "less iron loss and mass; tooth-coil windings (coil span 1) suit it best.",
          visible=lambda p: False),  # chosen in the Topology step
    Param("flux_path", "Magnetic Circuit of the Two Sides", "series", "choice",
          (("series", "Series – N facing S, flux straight through the yoke"),
           ("parallel", "Parallel – N facing N, each side closes its flux over the yoke")),
          visible=_YOKED,
          help="<b>Series</b> (N–S): opposite poles of the two rotors face the stator, the flux passes radially from "
               "rotor to rotor through teeth and yoke; in the yoke the two sides cancel circumferentially (thin "
               "yoke, the arrangement of the yokeless stator). <b>Parallel</b> (N–N): equal poles face the stator, "
               "every side closes its flux circumferentially over the yoke – the sides are decoupled, the yoke "
               "carries the flux of both. Parallel reverses the outer rotor's magnets (and field winding) and the "
               "outer winding, so the voltages of both sides still add."),
    Param("outer_shift", "Outer Side: Shift [slots]", 0, "int", minimum=-120, maximum=120, visible=_YOKED,
          help="Turns the outer winding <i>and</i> the outer rotor together by this many slot pitches "
               "(counter-clockwise) against the inner side. The outer side stays a rigid machine – its voltage "
               "stays in phase with the inner one – only the position of its poles to the inner poles changes. An "
               "odd number of pole pitches (Q/2p slots for integral-slot windings) turns series into parallel "
               "flux; in between the sides are staggered (e.g. half a pole pitch: their cogging and torque "
               "ripple partly cancel)."),
    Param("slot_type", "Inner Slots: Shape", "parallel_tooth", "choice", _SLOT_SHAPES, visible=_YOKED,
          help=_SHAPE_HELP),
    Param("slot_bottom", "Inner Slots: Bottom", "straight", "choice", _SLOT_BOTTOMS, visible=_YOKED,
          help=_BOTTOM_HELP),
    Param("B_s0", "Inner Slots: Opening Width B_s0 [mm]", 2.2, help=_BS0_HELP),
    Param("H_s0", "Inner Slots: Opening Depth H_s0 [mm]", 1.0, help=_HS0_HELP),
    Param("H_s1", "Inner Slots: Tooth Tip Height H_s1 [mm]", 1.5, help=_HS1_HELP),
    Param("H_s2", "Inner Slots: Depth H_s2 [mm]", 12.0, visible=_YOKED, help=_HS2_HELP),
    # the yokeless stator has parallel-sided teeth of this width
    Param("tooth_width", "Inner Slots: Tooth Width b_t [mm]", _tw(60.0, 54), minimum=0.1,
          visible=lambda p: not _YOKED(p) or _tooth("slot_type")(p),
          help=_TOOTH_HELP + " The yokeless stator: the width of its parallel-sided tooth segments."),
    Param("B_s2", "Inner Slots: Width B_s2 [mm]", 6.0, visible=lambda p: _YOKED(p) and _slot("slot_type")(p),
          help=_BS2_HELP),
    Param("R", "Inner Slots: Corner Radius R [mm]", 0.0, minimum=0.0, visible=_YOKED, help=_R_HELP),
    Param("so_slot_type", "Outer Slots: Shape", "parallel_tooth", "choice", _SLOT_SHAPES, visible=_YOKED,
          help=_SHAPE_HELP),
    Param("so_slot_bottom", "Outer Slots: Bottom", "straight", "choice", _SLOT_BOTTOMS, visible=_YOKED,
          help=_BOTTOM_HELP),
    Param("so_B_s0", "Outer Slots: Opening Width B_s0 [mm]", 2.5, help=_BS0_HELP),
    Param("so_H_s0", "Outer Slots: Opening Depth H_s0 [mm]", 1.0, help=_HS0_HELP),
    Param("so_H_s1", "Outer Slots: Tooth Tip Height H_s1 [mm]", 1.5, help=_HS1_HELP),
    Param("so_H_s2", "Outer Slots: Depth H_s2 [mm]", 14.0, visible=_YOKED, help=_HS2_HELP),
    Param("so_tooth_width", "Outer Slots: Tooth Width b_t [mm]", _tw(100.0, 54), minimum=0.1,
          visible=lambda p: _YOKED(p) and _tooth("so_slot_type")(p), help=_TOOTH_HELP),
    Param("so_B_s2", "Outer Slots: Width B_s2 [mm]", 6.0, visible=lambda p: _YOKED(p) and _slot("so_slot_type")(p),
          help=_BS2_HELP),
    Param("so_R", "Outer Slots: Corner Radius R [mm]", 0.5, minimum=0.0, visible=_YOKED, help=_R_HELP),
)
STATOR_DOUBLE = {q.key: q.default for q in STATOR_DOUBLE_PARAMS}
DOUBLE_INNER_GAP_R, DOUBLE_OUTER_GAP_R = 59.0, 101.0  # rotor radii at the gaps for the default stator
DOUBLE_OUTER_K = 1.1  # scale of the outer runner's rotor dimensions for the outer rotor


def _unprefixed(visible: Callable[[dict], bool], prefix: str) -> Callable[[dict], bool]:
    """Visibility test of an outer-rotor parameter: evaluated on the keys without ``prefix``."""
    return lambda p: visible({k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)})


# radii that place a feature (not corner radii): moved with the air gap by :func:`_scaled` with ``about``
_POSITION_RADII = {"r_in", "r_out", "r_iron_in", "r_apex", "r_apex1", "r_apex2", "r_m", "r_m_i"}


def _scaled(params: tuple[Param, ...], k: float, prefix: str = "", label_prefix: str = "",
            about: tuple[float, float] | None = None) -> tuple[Param, ...]:
    """Parameters with every length ("[mm]" in the label) scaled by ``k``, keys prefixed (outer rotor).
    ``about`` = (old, new) air-gap radius: the radii that place features keep their distance from the gap,
    scaled by ``k`` (r -> new + k (r - old)) instead of growing with the radius."""
    from dataclasses import replace as _replace

    out = []
    for q in params:
        d = q.default
        if q.kind == "float" and "[mm]" in q.label:
            if about is not None and q.key in _POSITION_RADII:
                d = round(about[1] + k * (d - about[0]), 2)
            else:
                d = round(d * k, 2)
        vis = q.visible
        if prefix and vis is not None:  # visibility refers to the unprefixed keys of the outer rotor
            vis = _unprefixed(vis, prefix)
        out.append(_replace(q, key=prefix + q.key, label=label_prefix + q.label, default=d, visible=vis))
    return tuple(out)


def outer_rotor_geom(geom: dict) -> dict:
    """Parameters of the outer rotor of a double-rotor machine (prefix ``o_`` removed)."""
    g = {k[2:]: v for k, v in geom.items() if k.startswith("o_")}
    for k in ("Zp", "z_p", "N_slot", "R_in", "R_out", "air_gap"):
        if k in geom:
            g[k] = geom[k]
    return g


def outer_side_shift(geom: dict) -> tuple[int, int]:
    """``(k, sign)`` of the outer side of a double-rotor machine with a yoked stator: its winding and its rotor are
    turned by ``k`` slot pitches (counter-clockwise) and, with parallel flux, the outer winding and the outer rotor's
    magnets / field winding are reversed (``sign`` −1). ``(0, 1)`` for the yokeless stator (series flux only)."""
    if geom.get("stator_type", "yoked") == "yokeless":
        return 0, 1
    return round(float(geom.get("outer_shift", 0) or 0)), (-1 if geom.get("flux_path") == "parallel" else 1)


def outer_rotor_turn(geom: dict) -> tuple[float, bool]:
    """``(angle [deg], reversed)`` of the outer rotor of a double-rotor machine (see :func:`outer_side_shift`)."""
    k, sign = outer_side_shift(geom)
    return k * 360.0 / int(geom["N_slot"]), sign < 0


def turned_rotor(build, geom: dict, num_poles: int, rotate_deg: float, turn_deg: float, reverse: bool):
    """Rotor of ``build`` turned by ``turn_deg`` and (``reverse``) with reversed magnets, in the window of
    ``num_poles`` pole pitches from ``rotate_deg`` (the whole rotor if it has no more poles). The poles keep their
    identity: pole 0 (north) moves to ``turn_deg``. ``para["pole_offset_deg"]``: where pole 0 starts relative to
    ``rotate_deg`` modulo two pole pitches; ``para["reversed"]``."""
    zp = int(geom.get("Zp", geom.get("z_p", 1)))
    tau = 180.0 / zp
    off = turn_deg % (2 * tau)
    if not off and not reverse:
        return build(geom, num_poles, rotate_deg)
    if num_poles >= 2 * zp:
        polys, para, ok = build(geom, num_poles, rotate_deg + off)
    else:  # two more poles from two pole pitches back (pole −2 is north), cut to the window
        import shapely

        from .shapes import interior_point, intersect, polygon

        polys, para, ok = build(geom, min(num_poles + 2, 2 * zp), rotate_deg + off - 2 * tau)
        r = 1e4
        th = [math.radians(rotate_deg + num_poles * tau * j / 64) for j in range(65)]
        wedge = polygon([0.0, *(r * math.cos(t) for t in th)], [0.0, *(r * math.sin(t) for t in th)])
        polys = {k: intersect(g, wedge) if g is not None else g for k, g in polys.items()}
        para = dict(para)
        para["magnet_dirs"] = [d for d in para.get("magnet_dirs", []) if wedge.contains(shapely.Point(d[0]))]
        para["region_points"] = {k: interior_point(g) for k, g in polys.items() if g is not None and not g.is_empty}
    para = dict(para)
    if reverse:
        polys = dict(polys)
        if "magnets_north" in polys or "magnets_south" in polys:
            polys["magnets_north"], polys["magnets_south"] = polys.get("magnets_south"), polys.get("magnets_north")
        para["magnet_dirs"] = [(pt, (ang + 180.0) % 360) for pt, ang in para.get("magnet_dirs", [])]
        if para.get("magdir_law"):
            from .rotors.extra import halbach_expression

            c, th_c, o = para["magdir_law"]
            para["magdir_law"] = (c, th_c, o + 180.0)
            para["magdir_expr"] = halbach_expression(c, th_c, o + 180.0)
    para["pole_offset_deg"], para["reversed"] = off, reverse
    return polys, para, ok


def _double_builder(inner_id: str, outer_id: str):
    def build(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
        pi, para_i, vi = MACHINE_TYPES[inner_id].build_rotor(geom, num_poles, rotate_deg)
        po, para_o, vo = turned_rotor(MACHINE_TYPES[outer_id].build_rotor, outer_rotor_geom(geom), num_poles,
                                      rotate_deg, *outer_rotor_turn(geom))
        from .shapes import union as _union

        polys = {k: _union(pi.get(k), po.get(k)) for k in set(pi) | set(po)}
        dims = {**para_i.get("dims", {}), **{f"o_{k}": v for k, v in para_o.get("dims", {}).items()}}
        para = {"inner": para_i, "outer": para_o, "dims": dims,
                "magnet_dirs": list(para_i.get("magnet_dirs", [])) + list(para_o.get("magnet_dirs", [])),
                "region_points": {**para_i.get("region_points", {}),
                                  **{f"{k}_outer": v for k, v in para_o.get("region_points", {}).items()}},
                "parameters": {**para_i.get("parameters", {}), **{f"o_{k}": v for k, v in
                                                                    para_o.get("parameters", {}).items()}}}
        return polys, para, bool(vi and vo)
    return build


# Scaled defaults that do not fit the narrower poles of the double-rotor stator (8 poles, smaller inner rotor)
DOUBLE_DEFAULTS: dict[str, dict] = {
    "synrm_u": {"Dicke_1": 3.0, "Dicke_2": 3.0},
    "pmasynrm_u": {"Dicke_1": 3.0, "Dicke_2": 3.0},
}
# the same for the outer rotor (keys with the prefix o_): the wider shoe needs a deeper rotor
DOUBLE_OUTER_DEFAULTS: dict[str, dict] = {"outer_eesm": {"o_r_out": 137.0}}


INNER_OF_OUTER = {mid: mid[len("outer_"):] for mid in (t[0] for t in OUTER_TYPES)}
for _outer_id, _inner_id in INNER_OF_OUTER.items():
    _mi, _mo = MACHINE_TYPES[_inner_id], MACHINE_TYPES[_outer_id]
    _k_in = DOUBLE_INNER_GAP_R / _mi.outer_radius({p.key: p.default for p in _mi.rotor_params} | _mi.stator_defaults)
    _gap_out = _mo.outer_radius({p.key: p.default for p in _mo.rotor_params})
    _params = (*_with_defaults(_scaled(tuple(q for q in _mi.rotor_params if q.key not in SLEEVE_KEYS), _k_in,
                                       label_prefix="Inner Rotor › "),
                               DOUBLE_DEFAULTS.get(_inner_id, {})),
               # the outer rotor keeps about the thickness of the outer runner's (widths a little larger: the
               # wider poles at the larger radius)
               *_with_defaults(_scaled(_mo.rotor_params, DOUBLE_OUTER_K, prefix="o_", label_prefix="Outer Rotor › ",
                                       about=(_gap_out, DOUBLE_OUTER_GAP_R)), DOUBLE_OUTER_DEFAULTS.get(_outer_id, {})))
    _did = "double_" + _inner_id
    MACHINE_TYPES[_did] = MachineType(
        id=_did, label=f"Double rotor – {_mi.label}", name=f"Double-Rotor {_mi.name}", rotor_tab="Rotors (inner + outer)",
        rotor_params=_params, stator_defaults=STATOR_DOUBLE, build_rotor=_double_builder(_inner_id, _outer_id),
        metric=lambda p, n=_mi.name: f"Double rotor: {n} inside and outside", magnets=_mi.magnets,
        outer_radius_keys=_mi.outer_radius_keys, outer_radius=_mi.outer_radius, set_outer_radius=_mi.set_outer_radius,
        antiperiodic=_mi.antiperiodic and _mo.antiperiodic, arrangement="double", rotor_parts=(_inner_id, _outer_id))


def outer_gap_radius(type_id: str, geom: dict) -> float:
    """Radius of the outer rotor at the (outer) air gap: outer runners and double-rotor machines."""
    mt = MACHINE_TYPES[type_id]
    if mt.arrangement == "outer":
        return mt.outer_radius(geom)
    if mt.arrangement == "double":
        return MACHINE_TYPES[mt.rotor_parts[1]].outer_radius(outer_rotor_geom(geom))
    raise ValueError("Inner runners have no outer rotor.")


def set_outer_gap_radius(type_id: str, geom: dict, r: float) -> None:
    mt = MACHINE_TYPES[type_id]
    if mt.arrangement == "outer":
        mt.set_outer_radius(geom, r)
        return
    og = outer_rotor_geom(geom)
    MACHINE_TYPES[mt.rotor_parts[1]].set_outer_radius(og, r)
    for k, v in og.items():
        if "o_" + k in geom:
            geom["o_" + k] = v


def stator_params_for(type_id: str) -> tuple[Param, ...]:
    arr = MACHINE_TYPES[type_id].arrangement
    return {"inner": STATOR_PARAMS, "outer": STATOR_OUTER_PARAMS, "double": STATOR_DOUBLE_PARAMS}[arr]


def air_gaps(type_id: str, geom: dict) -> dict:
    """Air gap lengths of a parameter set: ``air_gap`` (inner gap, or the gap of an outer runner) and, for
    double-rotor machines, ``air_gap_o``."""
    mt = MACHINE_TYPES[type_id]
    if mt.arrangement == "inner":
        return {"air_gap": geom["R_in"] - mt.outer_radius(geom)}
    if mt.arrangement == "outer":
        return {"air_gap": mt.outer_radius(geom) - geom["R_out"]}
    return {"air_gap": geom["R_in"] - mt.outer_radius(geom), "air_gap_o": outer_gap_radius(type_id, geom) - geom["R_out"]}


# HESM in the topology tree: the two EESM designs, each with the four magnet arrangements
_HESM_TREE = ("HESM – hybrid excited (field winding + magnets)", (
    ("Isotropic (non-salient)", tuple((f"hesm_ns_{a}", lab) for a, lab, _ in _HESM_ARRANGEMENTS)),
    ("Anisotropic (salient pole)", tuple((f"hesm_{a}", lab) for a, lab, _ in _HESM_ARRANGEMENTS)),
))


# ---------------------------------------------------------------------- driving and derived dimensions
# Every air gap forms a chain of three dimensions: the stator radius at the gap (always driving), the gap length and
# the rotor radius at the gap. Exactly one of gap and rotor radius drives (``gap_drive`` / ``gap_drive_o`` = "air_gap"
# or "rotor"), the other follows: by default the air gap is fixed and the rotor surface follows the stator (and no
# other rotor input can change the gap).
GAP_DRIVES = (("air_gap", "Air gap (rotor radius follows)"), ("rotor", "Rotor radius (air gap follows)"))


def gap_chains(type_id: str, p: dict) -> list[dict]:
    """The air-gap chains of a machine type: ``{"gap", "drive", "stator", "rotor", "get", "set", "sign"}`` – the keys
    of the gap length, its driver switch, the stator radius and the rotor input that sets the rotor radius at the
    gap (found on ``p``), the rotor radius getter/setter and ``sign`` (rotor radius = stator radius − sign·gap)."""
    mt = MACHINE_TYPES[type_id]
    arr = mt.arrangement
    chains = []
    if arr != "outer":
        chains.append({"gap": "air_gap", "drive": "gap_drive", "stator": "R_in", "sign": 1.0,
                       "get": mt.outer_radius, "set": mt.set_outer_radius})
    if arr != "inner":
        chains.append({"gap": "air_gap" if arr == "outer" else "air_gap_o",
                       "drive": "gap_drive" if arr == "outer" else "gap_drive_o", "stator": "R_out", "sign": -1.0,
                       "get": lambda q: outer_gap_radius(type_id, q),
                       "set": lambda q, r: set_outer_gap_radius(type_id, q, r)})
    for c in chains:  # the rotor input the setter writes
        q = dict(p)
        c["set"](q, c["get"](p) + 0.5)
        c["rotor"] = next((k for k in q if k in p and q[k] != p[k]), None)
    return chains


# rotor dimensions tied to the pole pitch (by rotor design; a double rotor: the same keys with "o_" for its outer
# rotor): they follow a new number of poles, so that the magnets keep their share of the pole – the widths, and for the
# V shapes the depth of the apex below the rotor surface at the gap; the rotor radius at the
# air gap is then re-fitted by the air-gap chain
POLE_PITCH_KEYS: dict[str, tuple[str, ...]] = {"spmsm_bar": ("w_m",), "ipmsm_v": ("w_m",),
                                               "ipmsm_double_v": ("w_m1", "w_m2"), "ipmsm_delta": ("w_m_v", "w_m_i")}
POLE_PITCH_DEPTHS: dict[str, tuple[str, ...]] = {"ipmsm_v": ("r_apex",), "ipmsm_double_v": ("r_apex1", "r_apex2"),
                                                 "ipmsm_delta": ("r_apex",)}  # its bar stays below the bridge
# the non-salient field-winding rotor: its slots share the pole pitch (slot widths scale with the chord) and the pole
# head [° mech] keeps its share of the pole pitch
POLE_PITCH_KEYS["eesm_non_salient"] = ("B_r0", "B_r2")
POLE_PITCH_ANGLES: dict[str, tuple[str, ...]] = {"eesm_non_salient": ("alpha_pole_head",)}


def rotor_for_pole_pairs(type_id: str, rotor: dict, old_zp: int, new_zp: int) -> dict:
    """Rotor inputs that change with the pole pairs ``old_zp`` → ``new_zp``: widths tied to the pole pitch – and the
    depths below the rotor surface at the air gap (``POLE_PITCH_DEPTHS``) – scale with the chord of the pole pitch,
    sin(π/(2·Z_p))."""
    if old_zp == new_zp or old_zp <= 0 or new_zp <= 0:
        return {}
    k = math.sin(math.pi / (2 * new_zp)) / math.sin(math.pi / (2 * old_zp))
    arr, base = MACHINE_TYPES[type_id].arrangement, type_id.removeprefix("outer_").removeprefix("double_")
    base = HESM_BASE.get(base, base)  # a hybrid rotor: the field-winding rotor it is built on
    # the rotor surface at the gap of each rotor: (key prefix, its radius key, +1 inner rotor / −1 outer rotor)
    sides = {"inner": [("", "r_out", 1)], "outer": [("", "r_in", -1)], "double": [("", "r_out", 1), ("o_", "o_r_in", -1)]}
    out = {}
    for prefix, surface, sign in sides[arr]:
        for key in POLE_PITCH_KEYS.get(base, ()):
            if prefix + key in rotor:
                out[prefix + key] = round(rotor[prefix + key] * k, 3)
        grow = 0.0  # an outer rotor: how much deeper its V apexes now lie (towards its outside)
        for key in POLE_PITCH_DEPTHS.get(base, ()):
            if prefix + key in rotor and surface in rotor:
                depth = sign * (rotor[surface] - rotor[prefix + key])
                out[prefix + key] = round(rotor[surface] - sign * depth * k, 3)
                if sign < 0:
                    grow = max(grow, out[prefix + key] - rotor[prefix + key])
        if grow > 0 and prefix + "r_out" in rotor:  # the yoke behind the V keeps its thickness
            out[prefix + "r_out"] = round(rotor[prefix + "r_out"] + grow, 3)
        for key in POLE_PITCH_ANGLES.get(base, ()):  # mechanical angles: in proportion to the pole pitch
            if prefix + key in rotor:
                out[prefix + key] = round(rotor[prefix + key] * old_zp / new_zp, 3)
    return out


def apply_gap_drives(type_id: str, p: dict) -> dict:
    """The inputs that follow from the driving dimensions of every air-gap chain (see :func:`gap_chains`): the rotor
    input at the gap when the air gap drives, else the air gap."""
    out = {}
    fixed_rotor = p.get("rotor_import") is not None  # an imported rotor keeps its size: the gap follows
    for c in gap_chains(type_id, p):
        if p.get(c["drive"], "air_gap") == "air_gap" and not fixed_rotor:
            q = dict(p)
            c["set"](q, p[c["stator"]] - c["sign"] * p[c["gap"]])
            out.update({k: q[k] for k in q if k in p and q[k] != p[k] and not k.startswith(("R_", "air_gap"))})
        else:
            out[c["gap"]] = c["sign"] * (p[c["stator"]] - c["get"](p))
    return out


# Topology selection as a tree: (group title, children); children are (type id, label) or sub-groups.
def _family_tree(prefix: str) -> tuple:
    t = lambda i, lab: (prefix + i, lab)
    return (
        ("EESM – electrically excited", (t("eesm_non_salient", "Isotropic (non-salient)"),
                                          t("eesm", "Anisotropic (salient pole)"))),
        *(() if prefix else (_HESM_TREE,)),  # hybrid excitation: inner runners only
        ("PMSM – permanent magnet", (
            ("SPM – surface magnets", (t("spmsm", "Arc magnets"), t("spmsm_loaf", "Bread-loaf magnets"),
                                       t("spmsm_bar", "Bar magnets (flat)"),
                                       t("spmsm_inset", "Inset magnets"), t("spmsm_cp", "Consequent pole"),
                                       t("spmsm_halbach", "Halbach array"))),
            ("IPM – interior magnets", (t("ipmsm_i", "Single bar (I)"), t("ipmsm_v", "Single V"),
                                        t("ipmsm_double_v", "Double V"), t("ipmsm_delta", "V + bar (Δ)"),
                                        t("ipmsm_spoke", "Spoke"))))),
        ("SynRM – synchronous reluctance", (t("synrm", "Fluid-shaped barriers"), t("synrm_arc", "Circular-arc barriers"),
                                            t("synrm_u", "U-shaped barriers"), t("synrm_flat", "Straight barriers"),
                                            t("synrm_salient", "Salient pole (cut-outs)"))),
        ("PMa-SynRM – PM-assisted reluctance", (t("pmasynrm", "Fluid barriers + magnets"),
                                                t("pmasynrm_u", "U barriers + magnets"))),
    )


TOPOLOGY_TREE: tuple = (
    ("Inner runner", _family_tree("")),
    ("Outer runner", _family_tree("outer_")),
    ("Double rotor", _family_tree("double_")),
)
def topology_path(type_id: str) -> str:
    """Short path of a type in the topology tree, e.g. ``PMSM › IPMSM › Double V``."""

    def walk(nodes, trail):
        for key, rest in nodes:
            if isinstance(rest, tuple):
                found = walk(rest, (*trail, key.split(" –")[0]))
                if found:
                    return found
            elif key == type_id:
                return " › ".join((*trail, rest.split(" (")[0].split(" –")[0]))
        return None

    return walk(TOPOLOGY_TREE, ()) or MACHINE_TYPES[type_id].label

def default_params(type_id: str) -> dict:
    """Complete default parameter set (stator + rotor) for a machine type."""
    mt = MACHINE_TYPES[type_id]
    # every stator parameter has a value (type-specific stator defaults override the generic ones)
    params = {q.key: q.default for q in stator_params_for(type_id)} | dict(mt.stator_defaults)
    params.update({p.key: p.default for p in mt.rotor_params})
    params.update(air_gaps(type_id, params))
    return params
