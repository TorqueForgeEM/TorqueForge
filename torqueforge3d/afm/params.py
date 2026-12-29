"""Parameters of the axial-flux machines (AFM): topologies, dimensions, winding, materials, operating point.

Definitions use :class:`torqueforge.geometry.catalog.Param`, so the GUI builds its forms from them like the radial-flux
forms. All lengths in mm, angles in degrees.

Topologies (stack along the axis, bottom to top):

* ``sssr`` – single stator, single rotor: rotor (back iron + magnets) | gap | slotted stator with yoke;
* ``double_rotor`` – rotor | gap | stator slotted on both faces | gap | rotor; the stator with a yoke between its two
  slotted faces (flux of each face closes in the yoke, "NN") or yokeless – segmented teeth, one coil per tooth, the
  flux passes axially from rotor to rotor ("NS");
* ``double_stator`` – stator | gap | rotor with magnets on both faces | gap | stator; rotor with an iron core (NN) or
  coreless (one magnet magnetised through, NS);
* ``multistack`` – ``stack_ends = "rotors"``: ``n_stators`` stator discs between ``n_stators`` + 1 rotors (end rotors
  with back iron, inner rotors with magnets on both faces); ``stack_ends = "stators"``: ``n_stators`` stator discs with
  ``n_stators`` − 1 rotors between them (end stators slotted on their inner face with a yoke, the inner stators slotted
  on both faces; two stator discs: the double stator); inner stators yokeless or with a yoke.

First step: surface magnets (SPMSM) and tooth-coil windings (concentrated, coil span one slot, double layer: two coil
sides per slot). Slots with parallel walls (constant width ``b_s``, the tooth widens with the radius) and optional
tooth shoes (slot opening ``b_s0``, height ``h_s0``).
"""

from __future__ import annotations

import math

from torqueforge.femm.model import DEFAULT_SOLVER
from torqueforge.geometry.catalog import Param
from torqueforge.winding import is_balanced

TOPOLOGIES = (
    ("sssr", "Single stator, single rotor"),
    ("double_rotor", "Double rotor, single stator"),
    ("double_stator", "Double stator, single rotor"),
    ("multistack", "Multi-stack (several stator discs)"),
)
TOPOLOGY_LABEL = dict(TOPOLOGIES)

_YOKE_VISIBLE = lambda p: p.get("topology") in ("double_rotor", "multistack")
_CORE_VISIBLE = lambda p: p.get("topology") in ("double_stator", "multistack")
_STATOR_ENDS = lambda p: p.get("topology") == "multistack" and p.get("stack_ends", "rotors") == "stators"
_SHOES = lambda p: float(p.get("h_s0", 0.0)) > 0.0
_TOOTH_SKEW = lambda p: float(p.get("tooth_skew", 0.0) or 0.0) != 0.0
_MAGNET_SKEW = lambda p: float(p.get("magnet_skew", 0.0) or 0.0) != 0.0

TOPOLOGY_PARAMS = (
    Param("topology", "Topology", "sssr", "choice", TOPOLOGIES,
          help="Arrangement of the stator and rotor discs along the axis."),
    Param("stator_yoke", "Stator", "yokeless", "choice",
          (("yokeless", "Yokeless – segmented teeth"), ("yoked", "With yoke – slotted on both faces")),
          visible=_YOKE_VISIBLE,
          help="<b>Yokeless</b>: one coil per tooth, the flux passes axially through the teeth from rotor to "
               "rotor. <b>With yoke</b>: slots and coils on both faces, the flux of each face closes in the yoke."),
    Param("rotor_core", "Inner rotor", "coreless", "choice",
          (("coreless", "Coreless – magnets magnetised through"), ("iron", "Iron core – magnets on both faces")),
          visible=_CORE_VISIBLE,
          help="Rotor between two stators: <b>coreless</b> – one magnet layer magnetised axially through (the flux "
               "passes); <b>iron core</b> – magnets on both faces of an iron disc (the flux closes in the core)."),
    Param("n_stators", "Number of stator discs", 2, "int", minimum=2, maximum=6, step=1,
          visible=lambda p: p.get("topology") == "multistack"),
    Param("stack_ends", "Discs at both ends", "rotors", "choice",
          (("rotors", "Rotors – end rotors with back iron"), ("stators", "Stators – end stators with a yoke")),
          visible=lambda p: p.get("topology") == "multistack",
          help="<b>Rotors</b>: the stack starts and ends with a rotor (back iron + magnets) – n stator discs between "
               "n + 1 rotors. <b>Stators</b>: the stack starts and ends with a stator slotted on its inner face with "
               "a yoke (the housing carries no rotating iron) – n stator discs with n − 1 rotors between them; with "
               "two stator discs this is the double stator."),
)

STATOR_PARAMS = (
    Param("N_slot", "Number of slots Q (teeth per stator face)", 24, "int", minimum=3, maximum=300, step=1,
          help="Slots (and teeth) of one stator face; tooth-coil winding: one coil around every tooth. Q and 2p must "
               "give a balanced three-phase winding – see Pole/Slot Matrix."),
    Param("R_o", "Outer radius of the active part R_o [mm]", 100.0, minimum=10.0, maximum=2000.0, step=1.0, decimals=2,
          help="Outer radius of magnets, teeth and back irons (the coil end turns lie outside)."),
    Param("R_i", "Inner radius of the active part R_i [mm]", 60.0, minimum=5.0, maximum=1990.0, step=1.0, decimals=2,
          help="Inner radius of magnets, teeth and back irons (the coil end turns lie inside)."),
    Param("g", "Air gap g [mm]", 1.0, minimum=0.1, maximum=20.0, step=0.1, decimals=2,
          help="Axial air gap between magnets and teeth (the same at every gap of the stack)."),
    Param("b_s", "Slot width b_s [mm]", 9.0, minimum=0.5, maximum=200.0, step=0.5, decimals=2,
          help="Slots with parallel walls: constant width, the tooth widens with the radius."),
    Param("h_s", "Slot depth / coil height h_s [mm]", 20.0, minimum=1.0, maximum=300.0, step=1.0, decimals=2,
          help="Axial depth of the slots = height of the tooth coils (one stator face)."),
    Param("h_s0", "Tooth shoe height h_s0 [mm] (0: open slots)", 2.0, minimum=0.0, maximum=50.0, step=0.5,
          decimals=2, help="Axial height of the tooth shoes at the air gap; 0 gives open slots."),
    Param("b_s0", "Slot opening b_s0 [mm]", 3.0, minimum=0.2, maximum=200.0, step=0.2, decimals=2, visible=_SHOES,
          help="Opening between the tooth shoes (parallel walls like the slot)."),
    Param("h_sy", "Stator yoke h_sy [mm]", 8.0, minimum=0.5, maximum=100.0, step=0.5, decimals=2,
          visible=lambda p: (p.get("topology") in ("sssr", "double_stator") or p.get("stator_yoke") == "yoked"
                             or _STATOR_ENDS(p)),
          help="Axial thickness of the stator yoke (not with a yokeless stator)."),
    Param("coil_clearance", "Clearance between the coils in a slot [mm]", 0.5, minimum=0.0, maximum=20.0, step=0.1,
          decimals=2, help="Double layer: the two coil sides of a slot each have the width (b_s − clearance) / 2."),
    Param("tooth_skew", "Tooth skew Δθ (R_i → R_o) [° mech.]", 0.0, minimum=-90.0, maximum=90.0, step=0.5,
          decimals=2,
          help="The teeth turned by Δθ from R_i to R_o (symmetric about the mean radius): the stator skew. One "
               "cogging period 360° / lcm(Q, 2p) (3° for 24 slots / 20 poles) cancels the cogging torque to first "
               "order; the torque falls by the skew factor sin(p·Δθ/2) / (p·Δθ/2) – a whole slot pitch is far too "
               "much for a tooth-coil winding. The slots keep their width. 2.5D: the slices must resolve the skew "
               "(well below one cogging period from slice to slice) – else use the 3D model."),
    Param("tooth_skew_shape", "Tooth skew shape", "curved", "choice",
          (("curved", "Curved – θ grows linearly with r"), ("straight", "Straight – the teeth tilted"))
          , visible=_TOOTH_SKEW,
          help="<b>Curved</b>: every radius shifted in proportion (the classic skew). <b>Straight</b>: the slot "
               "centre line is the straight line from R_i∠−Δθ/2 to R_o∠+Δθ/2 – straight tooth flanks; strongly "
               "tilted teeth carry currents that are no longer radial, which only the 3D model includes."),
    Param("tooth_fillet", "Tooth corner radius r_f [mm]", 0.0, minimum=0.0, maximum=50.0, step=0.5, decimals=2,
          help="The four corners of every tooth and shoe rounded with r_f (in the plane of the disc); the coils "
               "follow the rounded teeth. 0: sharp corners."),
)

ROTOR_PARAMS = (
    Param("Zp", "Pole Pairs Z_p", 10, "int", minimum=1, maximum=100, step=1,
          help="Pole pairs of the rotor discs (2·Z_p magnets per magnet layer). The tooth-coil winding is laid out "
               "for this pole count – see Pole/Slot Matrix."),
    Param("h_m", "Magnet thickness h_m [mm]", 4.0, minimum=0.5, maximum=50.0, step=0.5, decimals=2,
          help="Axial thickness of the surface magnets (end rotors, iron-core rotors)."),
    Param("alpha_m", "Magnet arc / pole pitch α_m", 0.8, minimum=0.3, maximum=1.0, step=0.02, decimals=3,
          help="Pole arc ratio: magnet arc / pole pitch (the same at every radius – sector-shaped magnets)."),
    Param("h_ry", "Rotor back iron h_ry [mm]", 8.0, minimum=0.5, maximum=100.0, step=0.5, decimals=2,
          visible=lambda p: not _STATOR_ENDS(p),
          help="Axial thickness of the back iron of the end rotors."),
    Param("h_rc", "Inner rotor iron core h_rc [mm]", 6.0, minimum=0.5, maximum=100.0, step=0.5, decimals=2,
          visible=lambda p: _CORE_VISIBLE(p) and p.get("rotor_core") == "iron",
          help="Axial thickness of the iron core of a rotor between two stators (it carries the flux of both "
               "faces – thin cores saturate)."),
    Param("h_mt", "Through-magnet thickness h_mt [mm]", 8.0, minimum=0.5, maximum=100.0, step=0.5, decimals=2,
          visible=lambda p: _CORE_VISIBLE(p) and p.get("rotor_core", "coreless") == "coreless",
          help="Axial thickness of the magnets of a coreless inner rotor (magnetised through)."),
    Param("magnet_focus", "Focal point of the magnet sides [mm]", 0.0, minimum=-5000.0, maximum=1990.0, step=10.0,
          decimals=1,
          help="The straight sides of every magnet run through the point at this radius on the magnet's centre "
               "line. 0: the axis (sector magnets, the same arc ratio at every radius); negative: beyond the axis – "
               "the sides become more parallel (−10·R_o: almost rectangular magnets); positive (< R_i): more "
               "tapered. α_m holds at the mean radius."),
    Param("magnet_skew", "Magnet skew Δθ (R_i → R_o) [° mech.]", 0.0, minimum=-90.0, maximum=90.0, step=0.5,
          decimals=2,
          help="The magnets turned by Δθ from R_i to R_o (symmetric about the mean radius): the rotor skew, instead "
               "of or with the tooth skew – one cogging period 360° / lcm(Q, 2p) cancels the cogging torque to first "
               "order. 2.5D: the slices must resolve the skew."),
    Param("magnet_skew_shape", "Magnet skew shape", "curved", "choice",
          (("curved", "Curved – θ grows linearly with r"), ("straight", "Straight – along a tilted line")),
          visible=_MAGNET_SKEW),
    Param("mag_overhang_i", "Magnet overhang inside R_i [mm]", 0.0, minimum=-50.0, maximum=100.0, step=0.5,
          decimals=2,
          help="Magnets and rotor back iron reach this far inside R_i (negative: they end outside R_i)."),
    Param("mag_overhang_o", "Magnet overhang outside R_o [mm]", 0.0, minimum=-50.0, maximum=100.0, step=0.5,
          decimals=2,
          help="Magnets and rotor back iron reach this far beyond R_o (negative: they end inside R_o). The overhang "
               "brings flux into the teeth from beyond their ends – a 3D effect: the 2.5D slices cover R_i … R_o only, "
               "the 3D and the hybrid model include it."),
)

GEOMETRY_PARAMS = STATOR_PARAMS + ROTOR_PARAMS

WINDING_PARAMS = (
    Param("turns", "Turns per coil N_c", 20, "int", minimum=1, maximum=10000, step=1),
    Param("parallel_paths", "Parallel paths a", 1, "int", minimum=1, maximum=100, step=1),
    Param("fill_factor", "Copper fill factor", 0.5, minimum=0.05, maximum=0.9, step=0.05, decimals=2),
)



def _material_params() -> tuple[Param, ...]:
    """The material inputs of TorqueForge (Materials tab: laminations, magnets, conductors from the material database),
    the calibration factors and the magnet / winding temperatures (Operating Point tab)."""
    from torqueforge.femm.settings import CALIBRATION_PARAMS, COIL_TEMP_PARAMS
    from torqueforge.femm.settings import MATERIAL_PARAMS as TF_MATERIAL_PARAMS

    return (*TF_MATERIAL_PARAMS, *CALIBRATION_PARAMS, *COIL_TEMP_PARAMS)


MATERIAL_PARAMS = _material_params()
OPERATING_PARAMS = (
    Param("current", "Phase current Î (peak) [A]", 20.0, minimum=0.0, maximum=1e5, step=1.0, decimals=2),
    Param("gamma", "Current angle γ from the q-axis [° el.]", 0.0, minimum=-180.0, maximum=180.0, step=5.0,
          decimals=1, help="i_d = −Î sin γ, i_q = Î cos γ (γ > 0: field weakening)."),
    Param("speed", "Speed [rpm]", 1000.0, minimum=0.0, maximum=1e6, step=100.0, decimals=0),
    Param("rotor_angle", "Rotor position [° mech.]", 0.0, minimum=-360.0, maximum=360.0, step=1.0, decimals=3),
)

# 3D mesh presets: (element size in the cross-section [mm], prism layers across each air gap, largest prism height
# [mm]); "normal" is the validated default (the defaults of the three parameters)
MESH3D_PRESETS = {
    "coarse": {"mesh3d": 5.0, "mesh3d_gap_layers": 1, "mesh3d_dz": 6.0},
    "normal": {"mesh3d": 3.0, "mesh3d_gap_layers": 2, "mesh3d_dz": 4.0},
    "fine": {"mesh3d": 2.0, "mesh3d_gap_layers": 3, "mesh3d_dz": 3.0},
    "very_fine": {"mesh3d": 1.5, "mesh3d_gap_layers": 4, "mesh3d_dz": 2.0},
}
MESH3D_KEYS = ("mesh3d", "mesh3d_gap_layers", "mesh3d_dz")
MESH3D_CHOICES = (("coarse", "Coarse – quick look"), ("normal", "Normal (validated)"), ("fine", "Fine"),
                  ("very_fine", "Very fine – mesh convergence check"), ("custom", "Custom"))


def mesh3d_preset(p: dict) -> str:
    """The preset whose values ``p`` has (``mesh3d``, ``mesh3d_gap_layers``, ``mesh3d_dz``; missing ones: the
    defaults), else ``"custom"``."""
    v = _mesh3d_own(p)
    for name, pre in MESH3D_PRESETS.items():
        if all(abs(float(v[k]) - float(pre[k])) < 1e-9 for k in MESH3D_KEYS):
            return name
    return "custom"


def _mesh3d_own(p: dict) -> dict:
    return {k: p.get(k, MESH3D_PRESETS["normal"][k]) for k in MESH3D_KEYS}


def mesh3d_values(p: dict) -> dict:
    """The 3D mesh settings of ``p``: those of the preset ``mesh3d_quality`` (as the GUI and the TFM), with
    ``"custom"`` the three values (the defaults – the "normal" preset – where missing). An unknown preset name is an
    error of :func:`check`."""
    q = p.get("mesh3d_quality", "normal")
    if q in MESH3D_PRESETS:
        return dict(MESH3D_PRESETS[q])
    return _mesh3d_own(p)


def mesh3d_errors(p: dict, presets: dict, keys: tuple) -> list[str]:
    """The preset name must exist; values of one's own must not be overridden silently by a preset (a script that
    sets ``mesh3d`` without ``mesh3d_quality = "custom"``). Values of a preset (e.g. the defaults, those of "normal")
    with another preset chosen are fine: the chosen preset applies."""
    q = p.get("mesh3d_quality", "normal")
    if q != "custom" and q not in presets:
        return [f"mesh3d_quality: '{q}' is not one of {', '.join(repr(k) for k in (*presets, 'custom'))}."]
    if q in presets:
        same = lambda pre: all(abs(float(p[k]) - float(pre[k])) <= 1e-9 for k in keys if k in p)
        diff = [] if any(same(pre) for pre in presets.values()) else             [k for k in keys if k in p and abs(float(p[k]) - float(presets[q][k])) > 1e-9]
        if diff:
            return [(f"{', '.join(diff)} differ{'s' if len(diff) == 1 else ''} from the mesh preset '{q}' – set "
                    "mesh3d_quality = 'custom' to use your own values.")]
    return []


_SLICES = lambda p: p.get("solver", "slices") in ("slices", "both", "hybrid")
_FEM3D = lambda p: p.get("solver", "slices") in ("fem3d", "both", "hybrid")
SOLVER_PARAMS = (  # the model of the analyses (GUI: Analyses › Model card)
    Param("solver", "Model", "slices", "choice",
          (("slices", "2.5D – several slices at different radii"), ("fem3d", "3D – NGSolve (magnetostatic)"),
           ("hybrid", "Hybrid – 2.5D corrected with 3D at one or two positions"),
           ("both", "Both (2.5D and 3D, compared)")),
          help="<b>2.5D</b>: planar 2D models of circumferential sections at several radii, unrolled (seconds per "
               "rotor position, solver processes in parallel – Solver tab). <b>3D</b>: NGSolve magnetostatics of the "
               "modelled sector with end turns and radial edges (about 5 … 60 s per rotor position, in a separate "
               "process). <b>Hybrid</b>: the 2.5D model at every position, its torque scaled and ψ_d, ψ_q shifted to "
               "the 3D model at one or two positions. <b>Both</b>: 2.5D, then 3D, compared in the Results view."),
    Param("winding_symmetry", "Rotation: use the winding symmetry", True, "bool",
          help="Rotations solve only the rotor positions that the symmetry of the three-phase winding does not give – "
               "a third of them for the usual windings. Exact: the machine at θ + 60° el. is the machine at θ turned "
               "by a multiple of the slot pitch, with the phases interchanged; torque and flux linkages follow "
               "without a field solution (field pictures: the solved field, turned)."),
    Param("n_slices", "2.5D: number of slices", 5, "int", minimum=1, maximum=40, step=1, visible=_SLICES,
          help="Slices at the mid radii of equal radial sections between R_i and R_o; torque and flux linkage are "
               "the sums over the slices. 5 slices are within 0.1 % of 25 – without skew. With a skew the slices are "
               "a stepped skew: from slice to slice the teeth (magnets) move by skew / n, which should stay well "
               "below a cogging period 360° / lcm(Q, 2p) (else the cogging torque is aliased)."),
    Param("mesh3d_quality", "3D: mesh", "normal", "choice", MESH3D_CHOICES, visible=_FEM3D,
          help="Fineness of the 3D prism mesh: element size in the cross-section, prism layers across each air gap and "
               "the largest prism height in the discs. <b>Normal</b> (the default): torque within 0.4 % of the very "
               "fine mesh. <b>Coarse</b>: 15 … 35 % less time, the torque within about ±2 % "
               "(it scatters from rotor position to rotor position: every position is meshed anew) – for quick looks. "
               "<b>Fine</b> (about 1.8 times the time) and <b>very fine</b> (about 4 times the time, "
               "3 times the memory): to check the mesh convergence. <b>Custom</b>: the three values below."),
    Param("mesh3d", "3D: element size in the cross-section [mm]", 3.0, minimum=0.3, maximum=50.0, step=0.5,
          decimals=2, visible=_FEM3D,
          help="Element size of the 2D mesh that is extruded into prisms (thin faces – air gap, slot openings, coil "
               "clearances – are meshed finer anyway)."),
    Param("mesh3d_gap_layers", "3D: prism layers across each air gap", 2, "int", minimum=1, maximum=12, step=1,
          visible=_FEM3D,
          help="Number of prism layers through the thickness of every air gap – the torque is evaluated from the field "
               "in the gap. Default machine at 3 mm: one layer gives about 0.5 % more torque than two, four about "
               "0.1 % less."),
    Param("mesh3d_dz", "3D: largest prism height in the discs [mm]", 4.0, minimum=0.2, maximum=50.0, step=0.5,
          decimals=2, visible=_FEM3D,
          help="Largest axial height of the prisms in the back irons, teeth, coils, magnets and shoes (magnets and "
               "shoes get at least two layers; the end air is graded)."),
    Param("processes3d", "3D: rotor positions in parallel (processes, 0 = automatic)", 0, "int", minimum=0,
          maximum=8, step=1, visible=_FEM3D,
          help="Several 3D rotor positions are solved at once in separate processes, the threads split between them "
               "(about 1.5× the throughput with three). Automatic: the fastest number for the positions to solve "
               "that fits into the free memory (at most 3); 1: one position after the other."),
    Param("end_space", "3D: air beyond the discs (axial and radial) [mm]", 12.0, minimum=1.0, maximum=500.0, step=1.0,
          decimals=1, visible=_FEM3D),
)

ANALYSIS_PARAMS = (
    *SOLVER_PARAMS,
    Param("slice_mesh", "2.5D: mesh", "normal", "choice", (("coarse", "Coarse"), ("normal", "Normal"), ("fine", "Fine")),
          help="GUI: Solver tab › mesh quality."),
    Param("study", "Analysis", "static", "choice",
          (("static", "Static – one rotor position"), ("rotation", "Rotation – torque ripple, back EMF"),
           ("no_load", "No load – flux linkage, back EMF, cogging"))),
    Param("positions", "Rotation: rotor positions over half an electrical period", 36, "int", minimum=2,
          maximum=180, step=1, visible=lambda p: p.get("study") in ("rotation", "no_load"),
          help="The other half period follows from the anti-periodicity, two thirds of the positions from the winding "
               "symmetry (if the positions per 60° el. are an integer). 3D: every solved position is a separate 3D "
               "solution (seconds each)."),
    Param("field_solver", "2.5D: field solver", DEFAULT_SOLVER, "choice", (("own", "TorqueForge (built in)"), ("femm", "FEMM 5"))),
    Param("instances", "Solver processes in parallel (0: automatic)", 4, "int", minimum=0, maximum=32, step=1),
)

ALL_PARAMS = TOPOLOGY_PARAMS + GEOMETRY_PARAMS + WINDING_PARAMS + MATERIAL_PARAMS + OPERATING_PARAMS + ANALYSIS_PARAMS


def default_params(topology: str | None = None) -> dict:
    p = {q.key: q.default for q in ALL_PARAMS}
    if topology:
        p["topology"] = topology
    return p


# approximate B–H curve of a soft magnetic composite (:mod:`.materials`), a value of the B–H curve inputs
SMC = "SMC (soft magnetic composite)"


def with_mesh_preset(p: dict) -> dict:
    """A copy of ``p`` whose ``mesh3d_quality`` names the preset of its 3D mesh values ("custom" without one); unchanged
    without any of them."""
    out = dict(p)
    if any(k in out for k in (*MESH3D_KEYS, "mesh3d_quality")):
        q = out.get("mesh3d_quality")
        if q != "custom" and (q not in MESH3D_PRESETS or mesh3d_preset(out) != q):
            out["mesh3d_quality"] = mesh3d_preset(out)
    return out


def coil_width(p: dict) -> float:
    """Width of one coil side [mm]: two coil sides per slot (double layer)."""
    b, c = float(p["b_s"]), float(p["coil_clearance"])
    return (b - c) / 2.0


def parallel_paths(p: dict) -> list[int]:
    """Possible numbers of parallel paths of the tooth-coil winding (one stator face)."""
    from torqueforge.winding import generate_winding, parallel_path_options

    q, zp = int(p["N_slot"]), int(p["Zp"])
    return parallel_path_options(generate_winding(q, 2 * zp, 1))


OWN_PARAMS = TOPOLOGY_PARAMS + GEOMETRY_PARAMS + WINDING_PARAMS + OPERATING_PARAMS + ANALYSIS_PARAMS


def check(p: dict) -> list[str]:
    """Errors of a parameter set (empty: the geometry can be built): first the values themselves (kind, range,
    choices – a script may set anything), then the geometry."""
    from torqueforge3d.paramcheck import grade_errors, param_errors

    err = param_errors(p, OWN_PARAMS) + grade_errors(p) + mesh3d_errors(p, MESH3D_PRESETS, MESH3D_KEYS)
    if err:
        return err
    r_o, r_i = float(p["R_o"]), float(p["R_i"])
    q, zp = int(p["N_slot"]), int(p["Zp"])
    if r_i >= r_o:
        err.append("R_i must be smaller than R_o.")
    if not is_balanced(q, 2 * zp):
        err.append(f"No balanced three-phase winding with Q = {q} slots and 2p = {2 * zp} poles (Q/gcd(Q,p) must be "
                   "a multiple of 3).")
    w = coil_width(p)
    if w <= 0:
        err.append("The coil clearance must be smaller than the slot width.")
    slot_pitch_i = 2 * r_i * math.sin(math.pi / max(q, 1))
    if float(p["b_s"]) >= 0.9 * slot_pitch_i:
        err.append(f"Slot width b_s = {p['b_s']:g} mm leaves no tooth at R_i (slot pitch there {slot_pitch_i:.2f} mm).")
    if float(p.get("h_s0", 0)) > 0 and float(p["b_s0"]) > float(p["b_s"]):
        err.append("The slot opening b_s0 must not be wider than the slot b_s.")
    if r_i - w <= float(p["coil_clearance"]) / 2 + 1.0:
        err.append("The coil end turns at the inner radius reach the axis (R_i too small).")
    if not err:
        err += _shape_errors(p, w)
    if not err and is_balanced(q, 2 * zp):
        a = int(p.get("parallel_paths", 1))
        options = parallel_paths(p)
        if a not in options:
            err.append(f"{a} parallel paths are not possible with this winding (one stator face: {options}).")
    if p["topology"] == "multistack" and int(p["n_stators"]) < 2:
        err.append("A multi-stack machine needs at least two stator discs.")
    return err


def _shape_errors(p: dict, w: float) -> list[str]:
    """Errors of the shape options (skew, fillet, unequal teeth, magnet focal point, skew and overhang): the shapes
    of one tooth pair and two neighbouring magnets are built and checked."""
    from shapely.geometry import Polygon

    from . import shapes

    err = []
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    if shapes.stator_generic(p):
        q = int(p["N_slot"])
        try:
            sl = shapes.slot_angles(p, 3)
            o = shapes.tooth_options(p)
            built = [shapes.tooth_shape(p, sl[j], sl[j + 1], float(p["b_s"]), o["fillet"], r_i, r_o,
                                        coil=w) for j in range(2)]
            teeth = [t for t, _o in built]
            rings = [outer for _t, outer in built if outer is not None]
            if any(t.area < 0.02 * (r_o * r_o - r_i * r_i) * math.pi / q for t in teeth):
                err.append("A tooth is almost gone – check the slot width and the skew.")
            if len(rings) == 2 and rings[0].intersection(rings[1]).area > 1e-6:
                err.append("The coils of neighbouring teeth overlap – increase the coil clearance or reduce the "
                           "skew / fillet.")
            if float(p.get("h_s0", 0.0)) > 0:
                shapes.tooth_outline(p, sl[0], sl[1], float(p["b_s0"]), o["fillet"], r_i, r_o)
        except (ValueError, ArithmeticError) as e:
            err.append(str(e))
    rr_i, rr_o = shapes.rotor_radii(p)
    if rr_i <= 1.0 or rr_o <= rr_i + 1.0:
        err.append("The magnet overhang leaves no magnet (rotor radii R_i − o_i … R_o + o_o).")
        return err
    for r_rot, r_coil, where in ((rr_i, r_i - w, "inner"), (rr_o, r_o + w, "outer")):
        if abs(r_rot - r_coil) < 0.01:
            err.append(f"The {where} rotor radius coincides with the coil end turns – change the overhang slightly.")
    if shapes.rotor_generic(p) or rr_i != r_i or rr_o != r_o:
        try:
            tau = 180.0 / int(p["Zp"])
            a, b = shapes.magnet_outline(p, 0.0), shapes.magnet_outline(p, tau)
            if not isinstance(a, Polygon) or not a.is_valid or a.area <= 0:
                err.append("The magnet shape is not valid – check the focal point and the skew.")
            elif a.intersection(b).area > 1e-6:
                err.append("Neighbouring magnets overlap – reduce α_m or move the focal point.")
        except (ValueError, ArithmeticError) as e:
            err.append(str(e))
    return err


def winding_warning(p: dict) -> str:
    """Warning for a slot/pole combination that does not suit tooth coils ("" if it does): q = Q/(3·2p) > ½ – a
    tooth coil spans less than half a pole pitch and links little of the magnet flux (24 slots / 2 poles: k_w1 =
    0.125). Such combinations need a distributed winding, which the AFM model does not offer."""
    q, zp = int(p["N_slot"]), int(p["Zp"])
    qq = q / (3 * 2 * zp)
    if qq <= 0.5 + 1e-9 or not is_balanced(q, 2 * zp):
        return ""
    from .shapes import winding_factor_coils

    try:
        kw = winding_factor_coils(p)
    except Exception:  # noqa: BLE001 – the geometry check reports it
        return ""
    return (f"q = Q/(3·2p) = {qq:.3g} > ½: tooth coils link little of the magnet flux here (k_w1 = {kw:.3f}); "
            "tooth-coil windings need q ≤ ½ – choose another slot/pole combination (Pole/Slot Matrix).")


def skew_warning(p: dict) -> str:
    """Warning for a 2.5D model (slices, hybrid, both) of a skewed machine ("" without skew or without 2.5D): the
    slices are a stepped skew – from slice to slice the teeth / magnets move by Δθ / n, which must stay well below a
    cogging period 360° / lcm(Q, 2p), else the cogging torque is aliased; tilted straight teeth carry currents that
    are not radial (3D only)."""
    if p.get("solver", "slices") not in ("slices", "both", "hybrid"):
        return ""
    skews = {"teeth": float(p.get("tooth_skew", 0.0) or 0.0), "magnets": float(p.get("magnet_skew", 0.0) or 0.0)}
    skews = {k: v for k, v in skews.items() if v}
    if not skews:
        return ""
    n = max(int(p.get("n_slices", 5)), 1)
    period = 360.0 / math.lcm(int(p["N_slot"]), 2 * int(p["Zp"]))
    step = max(abs(v) for v in skews.values()) / n
    text = (f"2.5D with a skewed machine ({' and '.join(skews)}): the {n} slices are a stepped skew, "
            f"{step:.2f}° from slice to slice against a cogging period of {period:.2f}°.")
    if step > 0.25 * period:
        need = math.ceil(4 * max(abs(v) for v in skews.values()) / period)
        text += (f" The cogging torque and the torque ripple are not resolved – use about {need} slices or the 3D "
                 "model.")
    else:
        text += " Cogging and ripple are resolved; the end effects of the skew are 3D only."
    if "teeth" in skews and p.get("tooth_skew_shape", "curved") == "straight":
        text += " Tilted straight teeth carry currents that are not radial – the 3D model includes them."
    return text
