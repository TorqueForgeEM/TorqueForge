"""Parameters of the transverse-flux machines (TFM): cores, arrangements, dimensions, winding, materials, operating point.

Definitions use :class:`torqueforge.geometry.catalog.Param` (like the AFM forms). All lengths in mm, angles in electrical
degrees unless stated otherwise.

A TFM phase is a ring: one hoop coil (current in the circumferential direction) inside a ring of ``p`` soft-magnetic
core elements, facing a rotor with 2p surface magnets per row. Three phases are three such rings side by side along the
axis, shifted by 120° el. (by 2τ/3 mechanically) and magnetically decoupled by an axial distance (``phase_gap``). One
phase and one pole pair (2τ) are modelled; the machine follows from the symmetry and the superposition of the phases
(:mod:`.study`).

Cores (``core``):

* ``ui`` – U-core with I-bridge: a U-core (legs at the two axial ends, the coil in its window) every 2τ, an I-core
  (the "magnetic shunt") between the U-cores, offset by τ, bridging the two magnet rows above the coil. Two magnet rows,
  of opposite polarity at the same angle. The rotor flux runs circumferentially in each row: the rotor back iron may be
  split in two rings (``rotor_split``).
* ``u`` – U-core without I-bridge: only every second pole pitch carries flux at a time; the flux returns axially
  through the rotor back iron, which therefore must be one piece.
* ``cp`` – claw pole: two stator halves (side walls with claws) around the hoop coil, a yoke between them; the claws
  of the two halves interleave along the air gap (trapezoids on the cylinder surface). One magnet row.
* ``td`` – toothed discs: two discs like gear wheels, p teeth each at the air gap, the hoop coil between them and a yoke
  below; the second disc turned by one pole pitch. The teeth do not reach over the coil – a claw pole whose claws are
  as long as the side walls are thick (:func:`claw_dims`), the slots between the teeth with a rectangular, trapezoidal
  or round bottom (:func:`cutout`). One magnet row.

Arrangement (``stator_side``): ``inner`` – inner stator, outer rotor (IS); ``outer`` – outer stator, inner rotor (OS).

The reference machines of Kaiser, Schmid, Parspour (IEMDC 2023, "Comparison of rotor arrangements of transverse flux
machines for a robotic direct drive") are in :data:`TEMPLATES` (see :func:`template`).
"""

from __future__ import annotations

import math

from torqueforge.geometry.catalog import Param

CORES = (("ui", "U-core with I-bridge (UI)"), ("u", "U-core (U)"), ("cp", "Claw pole (CP)"), ("z", "Z-core (Z)"),
         ("e", "E-core (E)"), ("td", "Toothed discs (TD)"))
CORE_LABEL = dict(CORES)
SIDES = (("inner", "Inner stator, outer rotor (IS)"), ("outer", "Outer stator, inner rotor (OS)"))
SIDE_LABEL = dict(SIDES)
ROTORS = (("sm", "Surface magnets (SM)"), ("fc", "Flux concentrating (FC)"))
ROTOR_LABEL = dict(ROTORS)

_UCORE = lambda p: p.get("core", "ui") in ("ui", "u", "e")  # U-type cores (UI, U, E): laminated, back chamfer
_UZ = lambda p: p.get("core", "ui") in ("ui", "u", "z", "e")  # cores with legs
_E = lambda p: p.get("core", "ui") == "e"
_SM = lambda p: p.get("rotor_type", "sm") != "fc"
_FC = lambda p: p.get("rotor_type", "sm") == "fc"
_UI = lambda p: p.get("core", "ui") == "ui"
_CP = lambda p: p.get("core", "ui") == "cp"
_TD = lambda p: p.get("core", "ui") == "td"
_SLOT_TOP = lambda p: _TD(p) and p.get("slot_shape", "arch") == "trapezoid"
CLAW_CORES = ("cp", "td")  # stators of two halves around the coil, glide-symmetric, one magnet row
_CHAMFER_BACK = lambda p: _UCORE(p) and float(p.get("c_back", 0.0) or 0.0) > 0
_CUT = lambda p: _CP(p) and p.get("cut_shape", "none") != "none"
_CUT_TOP = lambda p: _CP(p) and p.get("cut_shape", "none") == "trapezoid"
CUT_SHAPES = (("none", "None – the side wall a full ring"), ("rect", "Rectangle"), ("trapezoid", "Trapezoid"),
              ("arch", "Arch (semi-ellipse)"))
SLOT_SHAPES = (("rect", "Rectangle – straight slots"), ("trapezoid", "Trapezoid"),
               ("arch", "Round (semi-ellipse)"))
ARCH_SEGMENTS = 6  # straight segments of the arch (polygonal semi-ellipse, the radial mesh levels at its corners)
ARCH_TOP = 0.2  # the arch ends in a flat top of this fraction of its width (its edges must not meet: valid prisms)

TOPOLOGY_PARAMS = (
    Param("core", "Stator core", "ui", "choice", CORES,
          help="<b>UI</b>: U-cores with I-bridges between them (two magnet rows). <b>U</b>: U-cores only – the flux "
               "returns axially through the rotor back iron. <b>CP</b>: claw-pole stator (two halves with interleaved "
               "claws around the hoop coil, one magnet row). <b>Z</b>: Z-cores – the two legs one pole pitch apart, "
               "joined by a diagonal back (one magnet row; Kaiser and Parspour, IEEE Access 2022, Fig. 4f). <b>E</b>: E-cores – "
               "three legs, two hoop coils with opposite currents in series, three magnet rows (the middle one "
               "reversed; Fig. 4e). <b>TD</b>: toothed discs – two discs like gear wheels around the hoop coil, the "
               "second turned by one pole pitch; the teeth stay in the discs (one magnet row)."),
    Param("stator_side", "Arrangement", "inner", "choice", SIDES,
          help="<b>IS</b>: stator inside, rotor outside (outer rotor). <b>OS</b>: stator outside, rotor inside."),
    Param("rotor_type", "Rotor", "sm", "choice", ROTORS,
          help="<b>SM</b>: radially magnetised surface magnets on a back iron. <b>FC</b>: flux concentrating – "
               "tangentially magnetised magnets between soft-magnetic pole pieces (alternating directions, each "
               "pole piece fed from both sides), on a non-magnetic hub (Kaiser and Parspour, IEEE Access 2022, "
               "Fig. 3b)."),
)

MAIN_PARAMS = (
    Param("p", "Pole pairs p", 40, "int", minimum=2, maximum=400, step=1,
          help="Number of pole pairs = number of U-cores (UI, U) or claws per stator half (CP) or teeth per disc (TD) of "
               "a phase."),
    Param("D_g", "Air gap diameter D_δ (mid-gap) [mm]", 160.0, minimum=10.0, maximum=3000.0, step=1.0, decimals=2),
    Param("g", "Air gap g [mm]", 1.0, minimum=0.1, maximum=20.0, step=0.05, decimals=2),
    Param("L_ph", "Axial length of a phase L_ph [mm]", 30.0, minimum=2.0, maximum=1000.0, step=0.5, decimals=2,
          help="Axial length of the stator of one phase (U-core or claw-pole halves)."),
    Param("phase_gap", "Axial distance between the phases [mm]", 5.0, minimum=0.0, maximum=200.0, step=0.5,
          decimals=2, help="Magnetic separation of the phases (only for the length and mass of the machine; the "
                           "model is one phase, magnetically independent). Kaiser et al.: 5 g."),
)

STATOR_PARAMS = (
    # common: coil window and back
    Param("h_win", "Coil window height (radial) h_w [mm]", 9.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2),
    Param("h_back", "Back / yoke height (radial) h_b [mm]", 5.0, minimum=0.5, maximum=100.0, step=0.5, decimals=2,
          help="UI, U: the back of the U-core; CP: the yoke between the two halves."),
    Param("coil_clear", "Clearance coil – core [mm]", 0.5, minimum=0.0, maximum=10.0, step=0.1, decimals=2),
    # U-core
    Param("h_pole", "Pole height above the coil h_p [mm]", 5.0, minimum=0.2, maximum=100.0, step=0.5, decimals=2,
          visible=_UZ, help="Radial height of the U-core legs between the coil window and the air gap (= height of "
                               "the I-core)."),
    Param("b_leg", "Leg width (axial) b_leg [mm]", 9.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2,
          visible=_UZ),
    Param("b_tip", "Pole tip width at the gap (axial) [mm] (0: = leg)", 0.0, minimum=0.0, maximum=200.0,
          step=0.5, decimals=2, visible=_UZ,
          help="Axial width of the pole tips at the air gap: narrower than the leg – a tapered tip, wider – a pole "
               "shoe. It keeps this width over the tip height h_tip and changes linearly to the leg width at the coil "
               "window (exact straight flanks in the 3D mesh)."),
    Param("h_tip", "Pole tip height at full tip width (radial) h_tip [mm] (0: linear over h_p)", 0.0, minimum=0.0,
          maximum=100.0, step=0.25, decimals=2, visible=_UZ,
          help="Radial height below the air gap over which the pole tip keeps its width b_tip; below it the width "
               "changes linearly to b_leg at the coil window. h_tip ≥ h_p: the tip keeps its width down to the window "
               "(a pole shoe with a flat underside)."),
    Param("c_back", "U-core back chamfer, axial [mm] (0: none)", 0.0, minimum=0.0, maximum=200.0, step=0.5,
          decimals=2, visible=_UCORE,
          help="Chamfer of the two outer corners of the U-core back (where the flux turns from the legs into the "
               "back): axial size; it must stay below the leg width."),
    Param("c_back_r", "U-core back chamfer, radial [mm] (0: = axial, 45°)", 0.0, minimum=0.0, maximum=100.0, step=0.5,
          decimals=2, visible=_CHAMFER_BACK, help="Radial size of the back chamfer; at most the back height."),
    Param("core_shape", "U- and I-cores", "parallel", "choice",
          (("parallel", "Parallel sides – stacked laminations (constant width)"),
           ("wedge", "Wedge – constant angle (e.g. SMC)")), visible=_UCORE,
          help="<b>Parallel</b>: the cores are stacks of sheets in the r-z plane, of constant circumferential width "
               "α·τ (the width at the air gap) at every radius (the mesh follows the radius exactly). "
               "<b>Wedge</b>: constant angle, the width proportional to the radius."),
    Param("alpha_U", "Core width / pole pitch α_U", 0.8, minimum=0.05, maximum=1.0, step=0.05, decimals=3,
          visible=_UZ, help="Circumferential width of the U-core (Z-core) as a fraction of the pole pitch τ at the air "
                            "gap."),
    Param("alpha_I", "I-core width / pole pitch α_I", 0.8, minimum=0.05, maximum=1.0, step=0.05, decimals=3,
          visible=_UI),
    Param("b_mid", "E-core middle leg width (axial) b_mid [mm]", 12.0, minimum=0.5, maximum=400.0, step=0.5,
          decimals=2, visible=_E, help="The middle leg carries the flux of both windows (about twice the outer legs)."),
    Param("L_I", "I-core axial length at the gap [mm] (0: = L_ph)", 0.0, minimum=0.0, maximum=1000.0, step=0.5,
          decimals=2, visible=_UI),
    Param("L_I_top", "I-core axial length at the coil [mm] (0: = at the gap)", 0.0, minimum=0.0, maximum=1000.0,
          step=0.5, decimals=2, visible=_UI,
          help="A smaller value chamfers the I-core on the coil side (less leakage to the U-legs): straight flanks "
               "from L_I (below the full-length height h_I) to L_I,top at the coil."),
    Param("h_I", "I-core height at full length L_I (radial) h_I [mm] (0: chamfer over h_p)", 0.0, minimum=0.0,
          maximum=100.0, step=0.25, decimals=2, visible=_UI,
          help="Radial height below the air gap over which the I-core keeps its length L_I; the chamfer to L_I,top "
               "takes the rest of the pole height."),
    # claw pole
    Param("h_claw", "Claw thickness (radial) h_c [mm]", 3.0, minimum=0.2, maximum=50.0, step=0.25, decimals=2,
          visible=_CP),
    Param("t_wall", "Side wall thickness (axial) t_w [mm]", 6.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2,
          visible=_CP),
    Param("l_claw", "Claw length (axial, from the end face) l_c [mm]", 24.0, minimum=0.5, maximum=1000.0, step=0.5,
          decimals=2, visible=_CP),
    Param("alpha_root", "Claw width at the root / pole pitch", 0.9, minimum=0.05, maximum=1.0, step=0.05, decimals=3,
          visible=_CP),
    Param("alpha_tip", "Claw width at the tip / pole pitch", 0.4, minimum=0.0, maximum=1.0, step=0.05, decimals=3,
          visible=_CP),
    Param("cut_shape", "Side wall cut-out between the claws", "none", "choice", CUT_SHAPES, visible=_CP,
          help="A recess in each side wall between the claws of its half, through the whole wall thickness, right "
               "below the claws – above the claw tips of the other half (less leakage, less mass). Its shape in the "
               "θ–r plane: rectangle, trapezoid or arch (a semi-ellipse of the cut-out width and height, polygonal "
               f"with {ARCH_SEGMENTS} segments, ending in a flat top of {ARCH_TOP:.0%} of the width). Exact in the 3D "
               "mesh (the radial mesh levels move the cut-out edges, no steps)."),
    Param("h_cut", "Cut-out height (radial, below the claws) h_cut [mm]", 4.0, minimum=0.1, maximum=200.0, step=0.5,
          decimals=2, visible=_CUT, help="At most the coil window height (the cut-out ends above the yoke)."),
    Param("alpha_cut", "Cut-out width at the claws / pole pitch (0: between the claw roots)", 0.0, minimum=0.0,
          maximum=2.0, step=0.05, decimals=3, visible=_CUT,
          help="Width of the cut-out next to the claws in pole pitches τ; 0: the whole space between the claw roots "
               "of the half (2 − α_root), the wall then only as wide as the claw roots there."),
    Param("alpha_cut_top", "Cut-out width at the top / pole pitch", 0.3, minimum=0.02, maximum=2.0, step=0.05,
          decimals=3, visible=_CUT_TOP, help="Trapezoid: the width at the height h_cut in pole pitches τ."),
    # toothed discs
    Param("t_disc", "Disc thickness (axial) t_d [mm]", 7.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2,
          visible=_TD, help="Axial thickness of each toothed disc (teeth and disc alike); the coil lies between them."),
    Param("h_tooth", "Tooth height above the coil window (radial) h_t [mm]", 3.0, minimum=0.2, maximum=50.0,
          step=0.25, decimals=2, visible=_TD,
          help="Radial height of the straight part of the teeth, from the air gap to the top of the coil window; "
               "the slot bottom (below) reaches beside the coil."),
    Param("alpha_t", "Tooth width / pole pitch α_t", 0.8, minimum=0.05, maximum=1.9, step=0.05, decimals=3,
          visible=_TD, help="Circumferential width of a tooth at the air gap in pole pitches τ (the teeth of a disc are "
                            "2τ apart; constant angle: radial flanks)."),
    Param("slot_shape", "Slot bottom between the teeth", "arch", "choice", SLOT_SHAPES, visible=_TD,
          help="Shape of the slot between two teeth of a disc below the straight tooth part, in the θ–r plane: "
               "<b>rectangle</b> – the slot keeps its width, <b>trapezoid</b> – it narrows to the bottom width, "
               f"<b>round</b> – a semi-ellipse (polygonal with {ARCH_SEGMENTS} segments, a flat bottom of "
               f"{ARCH_TOP:.0%} of the width). Exact in the 3D mesh (no steps)."),
    Param("h_slot", "Slot bottom depth below the teeth (radial) h_s [mm] (0: automatic)", 0.0, minimum=0.0,
          maximum=200.0, step=0.25, decimals=2, visible=_TD,
          help="Radial depth of the slot bottom below the straight tooth part (beside the coil), at most the coil "
               "window height. 0: round and trapezoid – half the slot width (round: a semicircle) as far as the "
               "window allows; rectangle – none (the slots end at the top of the coil window)."),
    Param("alpha_slot", "Slot width at the bottom / pole pitch", 0.3, minimum=0.02, maximum=1.9, step=0.05,
          decimals=3, visible=_SLOT_TOP, help="Trapezoid: the slot width at its bottom in pole pitches τ."),
)

ROTOR_PARAMS = (
    Param("h_m", "Magnet thickness h_m [mm]", 2.5, minimum=0.2, maximum=50.0, step=0.1, decimals=2),
    Param("alpha_m", "Magnet arc / pole pitch α_m", 0.85, minimum=0.1, maximum=1.0, step=0.05, decimals=3,
          visible=_SM),
    Param("alpha_fc", "FC: magnet width (tangential) / pole pitch", 0.3, minimum=0.05, maximum=0.8, step=0.05,
          decimals=3, visible=_FC,
          help="Flux-concentrating rotor: the tangential thickness of the magnets between the pole pieces as a "
               "fraction of the pole pitch (the pole pieces take the rest); h_m is their radial height."),
    Param("l_m", "Magnet axial length (per row) l_m [mm]", 12.0, minimum=0.5, maximum=1000.0, step=0.5, decimals=2,
          help="UI, U: length of each of the two magnet rows; CP, TD, Z: the one row."),
    Param("z_m", "Magnet row centre from the mid-plane [mm] (0: flush with the stator ends)", 0.0, minimum=0.0,
          maximum=500.0, step=0.5, decimals=2, visible=_UCORE),
    Param("l_mid", "E-core: middle magnet row length [mm] (0: between the outer rows)", 0.0, minimum=0.0,
          maximum=1000.0, step=0.5, decimals=2, visible=_E,
          help="The middle row, centred on the mid-plane, of the opposite polarity; 0 fills the space between the outer "
               "rows."),
    Param("h_ry", "Rotor back iron h_ry [mm]", 2.5, minimum=0.2, maximum=50.0, step=0.1, decimals=2, visible=_SM,
          help="SM rotor: the back iron behind the magnets. (FC rotor: a non-magnetic hub – not part of the "
               "magnetic model.)"),
    Param("L_r", "Rotor axial length [mm] (0: = L_ph)", 0.0, minimum=0.0, maximum=1000.0, step=0.5, decimals=2),
    Param("rotor_split", "Rotor back iron split, axial gap [mm] (0: one piece)", 0.0, minimum=0.0, maximum=200.0,
          step=0.5, decimals=2, visible=_UI,
          help="UI-core: the rotor flux runs circumferentially in each magnet row, the back iron may be two rings."),
)

GEOMETRY_PARAMS = MAIN_PARAMS + STATOR_PARAMS + ROTOR_PARAMS

WINDING_PARAMS = (
    Param("turns", "Turns of the hoop coil N", 50, "int", minimum=1, maximum=100000, step=1),
    Param("fill_factor", "Copper fill factor", 0.6, minimum=0.05, maximum=0.95, step=0.05, decimals=2),
)


def _material_params() -> tuple[Param, ...]:
    from torqueforge.femm.settings import CALIBRATION_PARAMS, COIL_TEMP_PARAMS
    from torqueforge.femm.settings import MATERIAL_PARAMS as TF_MATERIAL_PARAMS

    return (*TF_MATERIAL_PARAMS, *CALIBRATION_PARAMS, *COIL_TEMP_PARAMS)


MATERIAL_PARAMS = _material_params()

OPERATING_PARAMS = (
    Param("current", "Phase current Î (peak) [A]", 15.0, minimum=0.0, maximum=1e5, step=1.0, decimals=2),
    Param("gamma", "Current angle γ from the q-axis [° el.]", 0.0, minimum=-180.0, maximum=180.0, step=5.0,
          decimals=1, help="i(θ) = −Î sin(θ + γ) for the d-axis at θ = 0 (maximum no-load flux linkage)."),
    Param("speed", "Speed [rpm]", 30.0, minimum=0.0, maximum=1e5, step=10.0, decimals=0),
    Param("theta_el", "Rotor position θ [° el.]", 0.0, minimum=-360.0, maximum=360.0, step=5.0, decimals=2),
)

MESH3D_PRESETS = {
    "coarse": {"mesh3d": 1.2, "mesh3d_gap_layers": 1, "mesh3d_dr": 2.0},
    "normal": {"mesh3d": 0.8, "mesh3d_gap_layers": 2, "mesh3d_dr": 1.0},
    "fine": {"mesh3d": 0.55, "mesh3d_gap_layers": 3, "mesh3d_dr": 0.7},
    "very_fine": {"mesh3d": 0.4, "mesh3d_gap_layers": 4, "mesh3d_dr": 0.5},
}
MESH3D_KEYS = ("mesh3d", "mesh3d_gap_layers", "mesh3d_dr")
MESH3D_CHOICES = (("coarse", "Coarse – quick look"), ("normal", "Normal"), ("fine", "Fine"),
                  ("very_fine", "Very fine – mesh convergence check"), ("custom", "Custom"))

ANALYSIS_PARAMS = (
    Param("mesh3d_quality", "3D: mesh", "normal", "choice", MESH3D_CHOICES),
    Param("mesh3d", "3D: element size on the cylinder surface [mm]", 0.8, minimum=0.1, maximum=20.0, step=0.1,
          decimals=2, help="Element size of the 2D mesh of one pole pair on the cylinder surface (θ, z) at the air "
                           "gap; it is extruded along the radius into prisms."),
    Param("mesh3d_gap_layers", "3D: prism layers across the air gap", 2, "int", minimum=1, maximum=12, step=1),
    Param("mesh3d_dr", "3D: largest radial prism height [mm]", 1.0, minimum=0.1, maximum=20.0, step=0.1,
          decimals=2),
    Param("end_space", "3D: axial air beyond the phase [mm]", 5.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2,
          help="Air between the end faces of the phase and the axial boundary (n × A = 0: no flux leaves there)."),
    Param("air_space", "3D: radial air inside and outside the machine [mm]", 4.0, minimum=0.5, maximum=200.0,
          step=0.5, decimals=2),
    Param("axial_symmetry", "3D: use the axial symmetry (half model)", True, "bool",
          help="UI and U cores are mirror-symmetric about their mid-plane (the magnet rows of opposite polarity, the "
               "coil current the same), claw poles glide-symmetric (the −z half is the +z half mirrored and turned by "
               "one pole pitch, the magnets reversed by the turn): only one half is meshed – exact, half the "
               "unknowns."),
    Param("nonlinear", "Nonlinear iron (B–H curves)", True, "bool"),
    Param("processes3d", "3D: rotor positions solved at once (0: automatic)", 0, "int", minimum=0, maximum=8, step=1,
          help="Parallel processes for the rotor positions (the threads split between them): the same results, a "
               "higher throughput. 0 chooses from the free memory and the processors; 1: one position at a time."),
    Param("positions", "Rotation: rotor positions over half an electrical period", 12, "int", minimum=3, maximum=180,
          step=3, help="The other half period follows from the symmetry; a multiple of 3, so that the three phases "
                       "(120° el. apart) fall on solved positions."),
)

ALL_PARAMS = TOPOLOGY_PARAMS + GEOMETRY_PARAMS + WINDING_PARAMS + MATERIAL_PARAMS + OPERATING_PARAMS + ANALYSIS_PARAMS


def default_params(core: str | None = None, stator_side: str | None = None) -> dict:
    p = {q.key: q.default for q in ALL_PARAMS}
    p["magnet"] = "n42sh"
    if core:
        p["core"] = core
    if stator_side:
        p["stator_side"] = stator_side
    if p["core"] in ("cp", "td", "z"):
        p["l_m"] = p["L_ph"]
    if p["core"] == "z":
        p["alpha_U"] = 0.6
    if p["core"] == "e":
        p.update({"L_ph": 40.0, "b_leg": 6.0, "b_mid": 12.0, "l_m": 10.0})
    return p


def coils_per_phase(p: dict) -> int:
    """Hoop coils of a phase (in series): two for the E-core (opposite currents), else one."""
    return 2 if p.get("core") == "e" else 1


def claw_like(p: dict) -> bool:
    """A stator of two halves around the coil with one magnet row (claw pole, toothed discs)."""
    return p.get("core") in CLAW_CORES


def claw_dims(p: dict) -> dict:
    """The claw-pole form of a CP or TD stator [mm, pole pitches]: claw thickness ``hc``, side wall ``tw``, claw length
    ``lc``, claw width at the root and the tip ``a_root``, ``a_tip``. Toothed discs: a claw as long as the disc is thick,
    of constant width – the tooth."""
    if p.get("core") == "td":
        t, a = float(p["t_disc"]), float(p["alpha_t"])
        return {"hc": float(p["h_tooth"]), "tw": t, "lc": t, "a_root": a, "a_tip": a}
    return {"hc": float(p["h_claw"]), "tw": float(p["t_wall"]), "lc": float(p["l_claw"]),
            "a_root": float(p["alpha_root"]), "a_tip": float(p["alpha_tip"])}


def mesh3d_values(p: dict) -> dict:
    q = p.get("mesh3d_quality", "normal")
    if q in MESH3D_PRESETS:
        return dict(MESH3D_PRESETS[q])
    return {k: p.get(k, MESH3D_PRESETS["normal"][k]) for k in MESH3D_KEYS}


# ------------------------------------------------------------------------------------------------ derived values
def pole_pitch(p: dict) -> float:
    """Pole pitch τ at the mid-gap radius [mm]."""
    return math.pi * float(p["D_g"]) / (2 * int(p["p"]))


def coil_box(p: dict) -> tuple[float, float]:
    """Radial height and axial width of the coil [mm] (window minus the clearance on every side)."""
    c = float(p["coil_clear"])
    h = float(p["h_win"]) - 2 * c
    if claw_like(p):
        w = float(p["L_ph"]) - 2 * claw_dims(p)["tw"] - 2 * c
    elif p.get("core") == "e":  # each of the two coils
        w = 0.5 * (float(p["L_ph"]) - 2 * float(p["b_leg"]) - float(p.get("b_mid", 12.0))) - 2 * c
    else:
        w = float(p["L_ph"]) - 2 * float(p["b_leg"]) - 2 * c
    return h, w


def coil_area(p: dict) -> float:
    """Cross-section of one hoop coil [mm²] (the E-core has two of them)."""
    h, w = coil_box(p)
    return h * w


def stator_height(p: dict) -> float:
    """Radial height of the stator from the air gap to its back [mm]."""
    top = claw_dims(p)["hc"] if claw_like(p) else float(p["h_pole"])
    return top + float(p["h_win"]) + float(p["h_back"])


def rotor_height(p: dict) -> float:
    """Radial height of the magnetic rotor [mm]: magnets and back iron (SM), magnets and pole pieces (FC)."""
    return float(p["h_m"]) + (float(p["h_ry"]) if p.get("rotor_type", "sm") != "fc" else 0.0)


def radii(p: dict) -> dict:
    """Radii of the machine [mm]: mid-gap ``r_g``, stator and rotor surfaces at the gap ``r_gs``, ``r_gr``, inner
    and outer radius of the active parts ``r_i``, ``r_o``."""
    r_g = 0.5 * float(p["D_g"])
    g = float(p["g"])
    inner = p["stator_side"] == "inner"
    r_gs = r_g - g / 2 if inner else r_g + g / 2
    r_gr = r_g + g / 2 if inner else r_g - g / 2
    hs, hr = stator_height(p), rotor_height(p)
    if inner:
        r_i, r_o = r_gs - hs, r_gr + hr
    else:
        r_i, r_o = r_gr - hr, r_gs + hs
    return {"r_g": r_g, "r_gs": r_gs, "r_gr": r_gr, "r_i": r_i, "r_o": r_o}


def current_for_density(p: dict, j_rms: float) -> float:
    """Peak phase current [A] for an rms current density ``j_rms`` [A/mm²] in the copper of the coil."""
    return math.sqrt(2.0) * j_rms * float(p["fill_factor"]) * coil_area(p) / int(p["turns"])


def current_density(p: dict, current: float | None = None) -> float:
    """rms current density [A/mm²] in the copper at the peak phase current ``current`` (default ``p["current"]``)."""
    i = float(p["current"] if current is None else current)
    return i / math.sqrt(2.0) * int(p["turns"]) / (float(p["fill_factor"]) * coil_area(p))


def active_length(p: dict, phases: int = 3) -> float:
    """Axial length of the machine of ``phases`` phases [mm] (phases and the distances between them)."""
    return phases * float(p["L_ph"]) + (phases - 1) * float(p["phase_gap"])


OWN_PARAMS = TOPOLOGY_PARAMS + GEOMETRY_PARAMS + WINDING_PARAMS + OPERATING_PARAMS + ANALYSIS_PARAMS


def check(p: dict) -> list[str]:
    """Errors of a parameter set (empty: the geometry can be built): first the values themselves (kind, range,
    choices – a script may set anything), then the geometry."""
    from torqueforge3d.afm.params import mesh3d_errors
    from torqueforge3d.paramcheck import grade_errors, param_errors

    err = param_errors(p, OWN_PARAMS) + grade_errors(p) + mesh3d_errors(p, MESH3D_PRESETS, MESH3D_KEYS)
    if err:
        return err
    r = radii(p)
    if r["r_i"] <= 1.0:
        err.append("The machine reaches the axis (D_δ too small for the radial heights).")
    h, w = coil_box(p)
    if h <= 0 or w <= 0:
        err.append("No room for the coil – check the window height, the clearance and the leg / wall widths.")
    L = float(p["L_ph"])
    if p.get("rotor_type", "sm") == "fc" and not 0.02 < float(p.get("alpha_fc", 0.3)) < 0.95:
        err.append("FC rotor: the magnet width must be between the pole pieces (0 < α_FC < 1).")
    if p["core"] == "z":
        if 2 * float(p["b_leg"]) >= L:
            err.append("The two Z-core legs are wider than the phase (2 b_leg ≥ L_ph).")
        if float(p["alpha_U"]) > 0.95:
            err.append("The Z-core legs must be narrower than a pole pitch (α_U < 1).")
        if float(p.get("b_tip", 0) or 0) > L / 2:
            err.append("The pole tips are wider than half the phase.")
    if p["core"] in ("ui", "u", "e"):  # U-type cores (and the outer legs of the E-core)
        if p["core"] != "e" and 2 * float(p["b_leg"]) >= L:
            err.append("The two U-core legs are wider than the phase (2 b_leg ≥ L_ph).")
        b_tip = float(p.get("b_tip", 0) or 0)
        if p["core"] == "e":
            if b_tip > 0 and L / 2 - b_tip <= 0.5 * float(p.get("b_mid", 12.0)) + 1e-9:
                err.append("The pole tips of the outer legs reach the middle leg (2 b_tip + b_mid ≥ L_ph).")
        elif b_tip > L / 2:
            err.append("The pole tips are wider than half the phase.")
        cb = float(p.get("c_back", 0) or 0)
        if cb > 0:
            cr = float(p.get("c_back_r", 0) or 0) or cb
            if cb >= float(p["b_leg"]) - 0.05:
                err.append("The back chamfer must be narrower (axially) than the legs.")
            if cr > float(p["h_back"]) + 1e-9:
                err.append("The back chamfer must not be higher (radially) than the back.")
    if p["core"] in ("ui", "u"):
        if p["core"] == "ui":
            li = float(p.get("L_I") or 0) or L
            lt = float(p.get("L_I_top") or 0) or li
            if li > L + 1e-9 or lt > L + 1e-9:
                err.append("The I-core must not be longer than the phase.")
            kr = 1.0
            if p.get("core_shape", "parallel") == "parallel" and p["stator_side"] == "inner":
                kr = r["r_g"] / (r["r_gs"] - float(p["h_pole"]))
            if (float(p["alpha_U"]) + float(p["alpha_I"])) / 2 * kr >= 1.0 - 1e-6:
                err.append("U-core and I-core touch (α_U + α_I too large for the pole pitch"
                           f"{' at the bottom of the I-core' if kr > 1 else ''}).")
    elif p["core"] == "td":
        cd = claw_dims(p)
        if 2 * cd["tw"] >= L:
            err.append("The two discs are thicker than the phase (2 t_d ≥ L_ph).")
        if not 0.0 < cd["a_root"] < 1.95:
            err.append("The teeth must be narrower than two pole pitches (α_t < 2: the slots between them).")
        cut = cutout(p)
        if cut is not None:
            if cut["h"] > float(p["h_win"]) + 1e-9:
                err.append("The slot bottom must not be deeper than the coil window (h_s ≤ h_w).")
            if cut["shape"] == "trapezoid" and not 0.005 < cut["w1"] < cut["w0"] + 1e-9:
                err.append("The slot bottom must be narrower than the slot between the teeth (α_slot ≤ 2 − α_t).")
    elif p["core"] == "cp":  # (the Z- and E-cores have no claws: their checks above / below)
        if float(p["l_claw"]) <= float(p["t_wall"]):
            err.append("The claws must be longer than the side walls are thick.")
        if float(p["l_claw"]) >= L:
            err.append("The claws must be shorter than the phase (else they touch the other side wall).")
        if float(p["alpha_tip"]) > float(p["alpha_root"]):
            err.append("The claw tip should not be wider than its root.")
        cut = cutout(p)
        if cut is not None:
            if cut["h"] > float(p["h_win"]) + 1e-9:
                err.append("The side wall cut-out must not be higher than the coil window (h_cut ≤ h_w).")
            if cut["w0"] > 1.0 - 0.5 * float(p["alpha_root"]) + 1e-9:
                err.append("The side wall cut-out is wider than the space between the claw roots (α_cut ≤ 2 − α_root).")
            if cut["w0"] <= 0.005 or (cut["shape"] == "trapezoid" and not 0.005 < cut["w1"] < 1.0):
                err.append("The cut-out widths must be positive and below two pole pitches.")
    if float(p["l_m"]) > L + 2 * float(p.get("end_space", 5.0)) - 0.5:
        err.append("The magnets reach the axial boundary of the model.")
    if p["core"] in ("ui", "u"):
        zm = magnet_row_centre(p)
        if zm - float(p["l_m"]) / 2 < -1e-9:
            err.append("The two magnet rows overlap (row centre less than half the magnet length).")
    if p["core"] == "e":
        zm = magnet_row_centre(p)
        if zm - float(p["l_m"]) / 2 < middle_row_length(p) / 2 - 1e-9:
            err.append("The magnet rows of the E-core overlap (outer rows and the middle row).")
        if 2 * float(p["b_leg"]) + float(p.get("b_mid", 12.0)) >= L:
            err.append("The E-core legs are wider than the phase.")
    if p["core"] == "u" and float(p.get("rotor_split", 0) or 0) > 0:
        err.append("A U-core machine needs a rotor back iron in one piece (the flux returns axially in it).")
    lr = float(p.get("L_r", 0) or 0) or L
    if p["core"] in ("ui", "u", "e"):  # the magnet rows on the rotor and inside the model
        top = magnet_row_centre(p) + 0.5 * float(p["l_m"])
        if top > 0.5 * lr + 1e-6:
            err.append(f"The magnet rows reach beyond the rotor: z_m + l_m/2 = {top:.4g} mm > L_r/2 = {0.5 * lr:.4g} "
                       "mm (move the rows inwards, shorten the magnets or lengthen the rotor).")
    if p["core"] == "ui" and float(p.get("rotor_split", 0) or 0) >= lr:
        err.append(f"The rotor back iron split ({float(p['rotor_split']):g} mm) must be shorter than the rotor "
                   f"(L_r = {lr:g} mm).")
    return err


def cutout(p: dict) -> dict | None:
    """The side-wall cut-out of a claw-pole stator, the slot bottom of toothed discs (None: none): ``shape``, ``h`` [mm] and the half widths ``w0`` (at
    the claws), ``w1`` (trapezoid: at the top) as fractions of the pole pitch."""
    if p.get("core") == "td":  # the slot bottom below the teeth: the cut-out of the whole space between them
        shape = p.get("slot_shape", "arch") or "arch"
        w0 = 1.0 - 0.5 * float(p["alpha_t"])
        h = float(p.get("h_slot", 0.0) or 0.0)
        if h <= 0:
            if shape == "rect":
                return None
            h = min(w0 * pole_pitch(p), float(p["h_win"]))  # round: a semicircle as far as the window allows
        return {"shape": shape, "h": h, "w0": w0, "w1": 0.5 * float(p.get("alpha_slot", 0.3) or 0.3)}
    if p.get("core") != "cp":
        return None
    shape = p.get("cut_shape", "none") or "none"
    if shape == "none":
        return None
    full = 2.0 - float(p["alpha_root"])
    a0 = float(p.get("alpha_cut", 0.0) or 0.0) or full
    a1 = float(p.get("alpha_cut_top", 0.3) or 0.3)
    return {"shape": shape, "h": float(p.get("h_cut", 4.0)), "w0": 0.5 * a0, "w1": 0.5 * a1}


def middle_row_length(p: dict) -> float:
    """E-core: axial length of the middle magnet row [mm] (0 → the space between the outer rows)."""
    lm = float(p.get("l_mid", 0.0) or 0.0)
    return lm if lm > 0 else 2 * (magnet_row_centre(p) - 0.5 * float(p["l_m"]))


def magnet_row_centre(p: dict) -> float:
    zm = float(p.get("z_m", 0.0) or 0.0)
    return zm if zm > 0 else 0.5 * float(p["L_ph"]) - 0.5 * float(p["l_m"])


# ------------------------------------------------------------------------------------------------ reference machines
# Kaiser, Schmid, Parspour, IEMDC 2023 (doi 10.1109/IEMDC55163.2023.10238865), Table II and Fig. 1. Published: pole
# pairs, d_δ, d_o = 180 mm, d_i/d_o, l_act, J_rms = 10 A/mm² (fill 0.6, i_q only), 30 rpm, M250-35A (UI) / SMC (CP),
# N42SH at 80 °C, solid rotor back iron 9S20K, phase distance 5·l_δ. Not published: the inner dimensions – estimated
# from Fig. 1, the copper loss (→ coil area), the magnet mass (→ magnet volume) and the active mass; the air gap and the
# phase length follow from the specific tangential force σ of Table II (σ = T/(2π r_δ² · 3 L_ph), l_act = 3 L_ph + 2·5g).
PAPER = "Kaiser, Schmid, Parspour, IEMDC 2023 (Table II)"
PAPER_TABLE = {  # published results of the selected machines: T [Nm], ripple [%], τ [Nm/kg], T/m_PM [Nm/kg], P_Cu [W],
    # η [%], cos φ, p, l_act [mm], d_δ [mm], m_act [kg]
    "is_ui": {"T": 83.3, "ripple": 8.3, "tau": 14.38, "T_mpm": 126.4, "P_cu": 155.6, "eta": 62.86, "pf": 0.71, "p": 44,
              "l_act": 114.78, "d_g": 169.66, "m_act": 5.79, "sigma": 18.1},
    "os_ui": {"T": 47.6, "ripple": 5.4, "tau": 11.65, "T_mpm": 95.8, "P_cu": 114.1, "eta": 56.53, "pf": 0.79, "p": 45,
              "l_act": 118.34, "d_g": 146.94, "m_act": 4.08, "sigma": 13.4},
    "is_cp": {"T": 66.2, "ripple": 6.6, "tau": 12.46, "T_mpm": 116.0, "P_cu": 174.3, "eta": 54.29, "pf": 0.70, "p": 35,
              "l_act": 81.41, "d_g": 169.56, "m_act": 5.32, "sigma": 20.8},
    "os_cp": {"T": 59.2, "ripple": 9.3, "tau": 9.57, "T_mpm": 78.7, "P_cu": 159.9, "eta": 54.91, "pf": 0.80, "p": 29,
              "l_act": 106.82, "d_g": 148.36, "m_act": 6.19, "sigma": 17.9},
}


def _paper_lengths(key: str) -> tuple[float, float]:
    """Air gap g and phase length L_ph [mm] from σ, T, d_δ and l_act of Table II."""
    t = PAPER_TABLE[key]
    r = t["d_g"] / 2 * 1e-3
    l_eff = t["T"] / (2 * math.pi * r * r * t["sigma"] * 1e3) * 1e3  # 3 L_ph [mm]
    g = (t["l_act"] - l_eff) / 10.0
    return round(g, 2), round(l_eff / 3.0, 2)


def _paper_common(p: dict) -> dict:
    p.update({"magnet": "n42sh", "magnet_temp": 80.0, "cu_temp": 20.0, "speed": 30.0, "fill_factor": 0.6,
              "rotor_steel": "custom", "rotor_bh": "1117 Steel (hot rolled)", "rotor_stacking": 1.0,
              "turns": 50, "gamma": 0.0})
    return p


TEMPLATES = (
    ("is_ui", "Kaiser 2023 – IS-UI-TFM (inner stator, UI-core)"),
    ("os_ui", "Kaiser 2023 – OS-UI-TFM (outer stator, UI-core)"),
    ("is_cp", "Kaiser 2023 – IS-CP-TFM (inner stator, claw pole)"),
    ("os_cp", "Kaiser 2023 – OS-CP-TFM (outer stator, claw pole)"),
)


def template(key: str) -> dict:
    """Parameters of a reference machine of :data:`TEMPLATES` (published values exact, inner dimensions estimated;
    current for 10 A/mm² rms)."""
    g, L = _paper_lengths(key)
    t = PAPER_TABLE[key]
    side = "inner" if key.startswith("is") else "outer"
    core = key.split("_")[1]
    p = _paper_common(default_params(core, side))
    p.update({"p": t["p"], "D_g": t["d_g"], "g": g, "L_ph": L, "phase_gap": round(5 * g, 2)})
    if key == "is_ui":  # r 63.9 … 90: stator 20.3 mm, rotor 4.5 mm
        p.update({"h_pole": 5.0, "h_win": 9.0, "b_leg": 10.0, "alpha_U": 0.7, "alpha_I": 0.6, "L_I_top": 12.0,
                  "h_m": 2.5, "alpha_m": 0.85, "l_m": 13.0, "stator_steel": "m250-35a"})
    elif key == "os_ui":  # r 69.3 … 90: rotor 3.5 mm, stator 15.9 mm
        p.update({"h_pole": 4.0, "h_win": 7.5, "b_leg": 11.45, "alpha_U": 0.7, "alpha_I": 0.6, "L_I_top": 12.0,
                  "h_m": 2.0, "alpha_m": 0.85, "l_m": 14.4, "stator_steel": "m250-35a"})
    elif key == "is_cp":  # r 65.7 … 90: stator 18.5 mm, rotor 4.7 mm
        p.update({"h_claw": 3.0, "h_win": 10.0, "t_wall": 4.7, "alpha_root": 0.9, "alpha_tip": 0.35,
                  "h_m": 2.3, "alpha_m": 0.86})
        p["l_claw"] = round(0.85 * L, 2)
    elif key == "os_cp":  # r 68.4 … 90: rotor 5.2 mm, stator 15.3 mm
        p.update({"h_claw": 3.0, "h_win": 7.5, "t_wall": 7.7, "alpha_root": 0.9, "alpha_tip": 0.35,
                  "h_m": 2.7, "alpha_m": 0.86})
        p["l_claw"] = round(0.85 * L, 2)
    if core == "cp":
        p.update({"stator_steel": "custom", "stator_bh": "SMC (soft magnetic composite)", "stator_stacking": 1.0,
                  "l_m": L})
    # the radial heights fill d_i … d_o = 180 mm (d_i/d_o of Table II)
    di = {"is_ui": 0.71, "os_ui": 0.77, "is_cp": 0.73, "os_cp": 0.76}[key] * 180.0
    r_g = t["d_g"] / 2
    if side == "inner":
        h_rotor = 90.0 - (r_g + g / 2)
        h_stator = (r_g - g / 2) - di / 2
    else:
        h_rotor = (r_g - g / 2) - di / 2
        h_stator = 90.0 - (r_g + g / 2)
    p["h_ry"] = round(h_rotor - p["h_m"], 3)
    top = p["h_claw"] if core == "cp" else p["h_pole"]
    p["h_back"] = round(h_stator - top - p["h_win"], 3)
    p["current"] = current_for_density(p, 10.0)
    p["template"] = key
    return p
