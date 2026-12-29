"""Parameter definitions for the Operating Point and Solver tabs (rendered by the generic ParamForm)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..geometry.catalog import HESM_TYPES, MACHINE_TYPES, Param
from ..slot_fill import DEFAULT_ENAMEL_MM, DEFAULT_LINER_MM
from ..waveform import KINDS as WAVEFORM_KINDS
from ..winding import CONNECTIONS
from .magnet_losses import NC_MAX
from .model import DEFAULT_SOLVER, FIELD_WOUND_TYPES, field_min_fraction

# The field current range of the maps is [I_f,min, I_f,max] (Drive Limits). Default I_f,min = 0. Every
# field-wound machine may have I_f,min < 0 down to −I_f,max (needs a 4-quadrant field converter): in a HESM a negative
# field current weakens aiding magnets, in an EESM it reverses the rotor field (e.g. inverse-flux simulation models).
HESM_FIELD_TYPES = HESM_TYPES
_hesm = lambda p: p.get("type_id") in HESM_FIELD_TYPES  # the forms get the type as "type_id"


def field_range(values: dict) -> tuple[float, float]:
    """The field current range of the maps as fractions of I_f,max: ``(I_f,min / I_f,max, 1)`` from
    ``values["field_current_min"]``, ``values["field_current_max"]`` and the machine type (limited to what it allows)."""
    return field_min_fraction(values.get("type_id", ""), values), 1.0

# automatic number of parallel FEMM processes on this computer (as runner.femm_instances with 0)
_AUTO_INSTANCES = max(1, min(20, (os.cpu_count() or 2) - 1))

def _magnet_param() -> Param:
    from .materials import DEFAULT_MAGNET, magnet_choices, magnet_groups

    return Param("magnet", "Grade", DEFAULT_MAGNET, "choice", magnet_choices(), groups=magnet_groups(),
                 help="Magnet grades of the material database. <b>NdFeB</b> (sintered) grouped by temperature class "
                      "(the suffix of the grade: N, M, H, SH, UH, EH, AH; X / Z: lower α(B<sub>r</sub>)); "
                      "<b>ferrite</b> (sintered hard ferrite, standard Y grades) grouped into standard and raised "
                      "coercivity (H / BH) – ferrite is an insulator (no magnet losses), and its H<sub>cJ</sub> "
                      "<i>rises</i> with the temperature: it is most at risk when cold. A grade brings B<sub>r</sub>, "
                      "μr, H<sub>cJ</sub>, the temperature coefficients, its electrical conductivity and density. "
                      "<b>Data sheet</b> opens the grade's data sheet.")


_catalogue = lambda p: p.get("magnet", "") != "custom"
MESH_QUALITY = (
    ("coarse", "Coarse (fast)"),
    ("normal", "Normal"),
    ("fine", "Fine"),
    ("very_fine", "Very fine (slow)"),
    ("femm_auto", "Automatic"),
)

_field_wound = lambda p: p.get("type_id") in FIELD_WOUND_TYPES  # the forms get the type as "type_id"
# field-wound rotors with slot wedges or pole separators (the salient outer rotor has none)
WEDGE_TYPES = tuple(t for t in FIELD_WOUND_TYPES if t != "outer_eesm")

# Windings tab: how the winding is built (turns, parallel paths, fill factors)
WINDING_PARAMS: tuple[Param, ...] = (
    Param("turns_per_coil", "Turns per coil N_c", 10, "int", minimum=1, maximum=100000,
          help="Number of turns of one coil. The number of conductors in a slot follows from the coil span: "
               "<b>single layer</b> (one coil side per slot): N<sub>slot</sub> = N<sub>c</sub>; <b>double layer</b> "
               "(two coil sides per slot): N<sub>slot</sub> = 2·N<sub>c</sub>.<br>Series turns per phase: "
               "N<sub>s</sub> = coils per phase · N<sub>c</sub> / a = Q·N<sub>slot</sub> / (6·a).<br>A coil span that "
               "changes single to double layer therefore doubles N<sub>slot</sub> and N<sub>s</sub> at the same "
               "N<sub>c</sub>, and halves the conductor cross-section. The connection of the coils is shown in the "
               "Winding view (Connection)."),
    Param("conductor_shape", "Conductors", "round", "choice", (("round", "Round wire"), ("hairpin", "Hairpins")),
          help="The conductors in the slot: drawn in the Slot Fill view (true to scale, with the fit check) and "
               "resolved by the AC winding losses. The 2D model, k<sub>Cu</sub> and the phase resistance stay the "
               "same (homogenised coil sides).<br><b>Round wire</b>: N<sub>slot</sub> × strands in hand wires packed "
               "from the slot bottom.<br><b>Hairpins</b>: one rectangular conductor per turn – needs a slot of "
               "constant width (Slot Shape: Parallel Slot) and a double-layer winding; otherwise round wire is drawn "
               "and computed until the slot and the coil span allow them."),
    Param("strands", "Strands in hand (round wire)", 1, "int", minimum=1, maximum=200,
          visible=lambda p: p.get("conductor_shape", "round") != "hairpin",
          help="Parallel wires that form one turn (wound together, ideally transposed: equal currents). The copper "
               "of a turn (k<sub>Cu</sub>·A<sub>slot</sub>/N<sub>slot</sub>) is split onto them, so the wire diameter "
               "shrinks by √(strands); resistance and the 2D model stay the same. Drawn in the Slot Fill view. "
               "Hairpins: one conductor per turn."),
    Param("parallel_paths", "Parallel paths a", 1, "int", minimum=1, maximum=64,
          help="Number of parallel branches per phase. Each branch is a chain of consecutive coils in series; "
               "only values where all branches induce the same voltage are offered (single layer: a | p, double "
               "layer: a | 2p for integer-slot windings) – see the Connection view."),
    Param("connection", "Connection", "star", "choice", CONNECTIONS,
          help="How the three phase windings are connected to the inverter. All phase quantities (current Î, "
               "induced voltage, resistance) refer to one phase <b>winding</b>.<br><b>Star</b>: line current = "
               "phase current, line voltage = √3·phase voltage; voltage limit of a phase winding "
               "U<sub>dc</sub>/√3.<br><b>Delta</b>: line voltage = phase voltage, line current = √3·phase "
               "current; voltage limit U<sub>dc</sub> (same turns: √3 times the speed range at √3 times the line "
               "current). Triplen harmonics of the induced voltage drive a current around the closed delta.<br>"
               "Only the evaluation changes (limits, line quantities) – no new field run."),
    Param("cu_fill", "Copper fill factor k_Cu (stator)", 0.45, minimum=0.05, maximum=0.9, step=0.01,
          help="Bare copper area / slot area. Sets the conductor cross-section per turn (phase resistance, current "
               "density in the conductor); the 2D model homogenises the current over the whole coil side. "
               "Whether that copper fits is checked with the slot liner and the wire enamel below (Winding view › "
               "Slot Fill shows the highest k<sub>Cu</sub> that fits)."),
    Param("slot_liner", "Slot liner thickness [mm]", DEFAULT_LINER_MM, minimum=0.0, maximum=5.0, step=0.05,
          help="Insulation lining the slot (e.g. aramid paper or an aramid–polyester laminate, typically "
               "0.2–0.4 mm). Only the slot-fill check uses it: the conductors must fit inside the slot shrunk by this "
               "thickness along its whole perimeter (no phase separator between the layers). k<sub>Cu</sub>, the "
               "phase resistance and the 2D model stay copper-based."),
    Param("wire_enamel", "Conductor enamel per side [mm]", DEFAULT_ENAMEL_MM, minimum=0.0, maximum=1.0, step=0.005,
          help="Insulation thickness on each side of a conductor (round wire: the overall diameter is the copper "
               "diameter + 2× this; hairpin: width and height grow by 2× this). Typical for round wire of about "
               "1 mm (IEC 60317-0-1, maximum overall diameter): ≈ 0.03 mm grade 1, ≈ 0.045 mm grade 2 (default), "
               "≈ 0.06 mm grade 3; rectangular hairpin conductors often 0.1–0.2 mm. Only the slot-fill check uses "
               "it: k<sub>Cu</sub>, the phase resistance and the 2D model stay copper-based."),
    # Rotor field winding (EESM only)
    Param("field_turns", "Field turns per pole N_f", 100, "int", minimum=1, maximum=100000, visible=_field_wound,
          help="Turns of the field coil around one pole; all poles are connected in series."),
    Param("cu_fill_field", "Copper fill factor k_Cu,f (field)", 0.6, minimum=0.05, maximum=0.95, step=0.01,
          visible=_field_wound,
          help="Copper area / field coil area: conductor cross-section of the field winding (field resistance, "
               "current density in the conductor)."),
)

# Operating Point tab: currents. Phase current and current density in the conductor are coupled through the conductor
# cross-section (Windings tab): one of them is driving (``current_drive``), the other follows – also when the turns,
# parallel paths or fill factor change. Both are PEAK values of the sinusoid.
_CURRENT_DRIVE = lambda key: Param(key, "Driving input", "current", "choice",
                                   (("current", "Current"), ("density", "Current density")), visible=lambda p: False)
def default_current_angle(type_id: str) -> float:
    """Default current angle γ of a machine type: 45° for the reluctance machines (SynRM, PMa-SynRM) – at γ = 0 (pure
    q-axis current) they give no reluctance torque –, else the parameter default 0°."""
    base = type_id.removeprefix("outer_").removeprefix("double_")
    return 45.0 if base.startswith(("synrm", "pmasynrm")) else 0.0


STATOR_EXCITATION_PARAMS: tuple[Param, ...] = (
    _CURRENT_DRIVE("current_drive"),
    Param("current_peak", "Phase current Î (peak) [A]", 50.0, minimum=0.0, maximum=1e6,
          help="<b>Peak</b> value of the sinusoidal phase current of the single operating point (rotation, single "
               "position, its copper losses), I<sub>rms</sub> = Î/√2; the maps use Î<sub>max</sub> (Drive Limits). "
               "Driving (default): the current density in the conductor follows from it."),
    Param("J_cu", "Current density Ĵ_Cu (peak) [A/mm²]", 0.0, minimum=0.0, maximum=1e4,
          decimals=3,
          help="<b>Peak</b> current density in the copper of one turn: Ĵ<sub>Cu</sub> = Î / (a·A<sub>Cu</sub>) with "
               "A<sub>Cu</sub> = k<sub>Cu</sub>·A<sub>slot</sub>/N<sub>slot</sub>, N<sub>slot</sub> the conductors "
               "per slot (N<sub>c</sub>, double layer 2·N<sub>c</sub>; rms = Ĵ<sub>Cu</sub>/√2). "
               "Click it to make it driving: it then stays fixed (also when the turns change) and the phase "
               "current follows."),
    # the current angle is always γ from the q-axis in the GUI; φ relative to phase A only for scripts (hidden)
    Param("angle_ref", "Current angle given as", "dq", "choice",
          (("dq", "γ in the rotor frame (from q-axis)"), ("phase_a", "φ relative to phase A")),
          visible=lambda p: False),
    Param("current_angle", "Current angle γ [° el.]", 0.0, minimum=-180.0, maximum=180.0,
          help="Angle of the stator current vector in the rotor frame, measured from the <b>q-axis</b> (always): "
               "i<sub>d</sub> = −Î·sin γ, i<sub>q</sub> = Î·cos γ. γ = 0: the whole current on the q-axis "
               "(i<sub>d</sub> = 0); γ &gt; 0: negative i<sub>d</sub> (field weakening, reluctance torque of "
               "L<sub>q</sub> &gt; L<sub>d</sub>); γ &lt; 0: positive i<sub>d</sub> (field strengthening). The "
               "d-axis is the centre of the first rotor pole (north pole of a PM rotor). Positive torque for "
               "−90° &lt; γ &lt; 90°."),
    Param("phase_angle", "Current phase angle φ [° el.]", 0.0, minimum=-360.0, maximum=360.0,
          visible=lambda p: False),
    # the shape of the phase currents of the single operating point (torqueforge.waveform); the maps stay sinusoidal
    # (not for the 3D axial- / transverse-flux machines of TorqueForge 3D: their solver feeds sinusoids – "flux3d")
    Param("current_waveform", "Current waveform", "sine", "choice", WAVEFORM_KINDS,
          visible=lambda p: not p.get("flux3d"),
          help="Shape of the phase currents of the <b>single operating point</b> (single position, rotation, their "
               "copper and AC losses): i<sub>A</sub> = Î·w(φ), phases B and C 120° and 240° later. "
               "<b>Block</b>: ±Î over the conduction width β (120°: brushless DC; 180°: square wave). "
               "<b>Trapezoidal</b>: ±Î over the flat top, linear ramps to 0 at ±β/2. <b>Sinusoidal + harmonics</b>: "
               "the fundamental Î plus harmonics a<sub>n</sub>·Î·cos(nφ + φ<sub>n</sub>). <b>Custom table</b>: "
               "points (θ, i<sub>A</sub>) in per unit of Î – or (θ, i<sub>A</sub>, i<sub>B</sub>, i<sub>C</sub>) – "
               "linear in between, one electrical period. θ = 0 is where a sinusoid would peak, so γ shifts every "
               "waveform like the sinusoid. The flux maps, loss maps, current angle sweep, demagnetisation check and "
               "simulation model stay sinusoidal. Waveforms without half-wave symmetry are solved over a full "
               "period."),
    Param("waveform_conduction", "Conduction width β [° el.]", 120.0, minimum=1.0, maximum=180.0, decimals=2,
          visible=lambda p: p.get("current_waveform") in ("block", "trapezoid") and not p.get("flux3d"),
          help="Width of each current half wave (positive around φ = 0, negative around 180°), the ramps included: "
               "120° – block commutation of a brushless DC drive, 180° – no current-free gap."),
    Param("waveform_flat_top", "Flat top β_flat [° el.]", 60.0, minimum=0.0, maximum=180.0, decimals=2,
          visible=lambda p: p.get("current_waveform") == "trapezoid" and not p.get("flux3d"),
          help="Width of the flat top of each half wave at ±Î; the ramps take (β − β<sub>flat</sub>)/2 each. "
               "0° with β = 180°: a triangle."),
    # drive limit (Operating Point › Drive Limits): the current range of maps, torque–speed and demagnetisation
    Param("current_max", "Maximum phase current Î_max (peak) [A]", 200.0, minimum=1e-6, maximum=1e6,
          help="Current limit of the drive (inverter, peak value): the current range of the flux maps (up to "
               "k·Î<sub>max</sub>), the current angle sweep and the loss maps of the efficiency map, the current "
               "limit of the torque–speed envelope, the efficiency map and the drive-cycle losses, the electrical "
               "limit 3/2·Û·Î<sub>max</sub> and the overcurrent of the demagnetisation check. The single operating "
               "point (rotation, single position) has its own current (default 4× its current). Driving (default): the "
               "current density "
               "limit follows from it."),
    _CURRENT_DRIVE("current_max_drive"),
    Param("J_cu_max", "Maximum current density Ĵ_Cu,max (peak) [A/mm²]", 0.0, minimum=0.0, maximum=1e4, decimals=3,
          help="<b>Peak</b> current density in the copper of one turn at the current limit: Ĵ<sub>Cu,max</sub> = "
               "Î<sub>max</sub> / (a·A<sub>Cu</sub>), as for the single operating point (rms = Ĵ<sub>Cu,max</sub>/√2). "
               "Click it to make it driving: it then stays fixed (also when the turns change) and Î<sub>max</sub> "
               "follows."),
)

# Rotor field winding (EESM only): DC current, coupled with the current density in the field conductor
FIELD_EXCITATION_PARAMS: tuple[Param, ...] = (
    _CURRENT_DRIVE("field_current_drive"),
    Param("field_current", "Field current I_f [A]", 10.0, minimum=-10000.0, maximum=10000.0,
          visible=_field_wound,
          help="DC current of the field winding at the single operating point (rotation, single position, open "
               "circuit); the maps take the field levels I<sub>f,min</sub> … I<sub>f,max</sub> (Drive Limits). "
               "Changing it updates the current density in the field conductor. <b>HESM</b>: a negative field "
               "current weakens aiding magnets; the maps include it only with a negative I<sub>f,min</sub>."),
    Param("J_f_cu", "Current density J_f,Cu [A/mm²]", 0.0, minimum=-1e4,
          maximum=1e4, decimals=3, visible=_field_wound,
          help="J<sub>f,Cu</sub> = I<sub>f</sub> / A<sub>f,Cu</sub> with A<sub>f,Cu</sub> = k<sub>Cu,f</sub>·A<sub>f</sub>"
               "/N<sub>f</sub> (A<sub>f</sub>: coil area of one pole side). Set it instead of the field current: "
               "the field current follows."),
    # drive limit (Operating Point › Drive Limits)
    Param("field_current_max", "Maximum field current I_f,max [A]", 10.0, minimum=1e-6, maximum=10000.0,
          visible=_field_wound,
          help="Field current limit of the exciter: the field levels of the flux maps and the loss maps of the "
               "efficiency map, the field current of the current angle sweep and of the demagnetisation check. "
               "The single operating point has its own field current. The maps span i<sub>f</sub> = "
               "I<sub>f,min</sub> … I<sub>f,max</sub>. Driving (default): the current density limit follows."),
    _CURRENT_DRIVE("field_current_max_drive"),
    Param("J_f_cu_max", "Maximum current density J_f,Cu,max [A/mm²]", 0.0, minimum=0.0, maximum=1e4, decimals=3,
          visible=_field_wound,
          help="Current density in the field conductor at the field current limit: J<sub>f,Cu,max</sub> = "
               "I<sub>f,max</sub> / A<sub>f,Cu</sub>, as for the single operating point. Click it to make it driving: "
               "it then stays fixed (also when the field turns change) and I<sub>f,max</sub> follows."),
    Param("field_current_min", "Minimum field current I_f,min [A]", 0.0, minimum=-10000.0, maximum=10000.0,
          visible=_field_wound,
          help="Lower end of the field current range i<sub>f</sub> = I<sub>f,min</sub> … I<sub>f,max</sub> of the flux "
               "maps, the loss maps (efficiency map, load profile), the operating strategies, the torque–speed "
               "estimate and the demagnetisation check (at the more demagnetising end of the range). Default 0."
               "<br><b>Positive</b> (EESM and HESM): a minimum excitation the drive keeps up – the maps and strategies "
               "start there.<br><b>Negative</b> (down to −I<sub>f,max</sub>): needs a 4-quadrant (H-bridge) "
               "field converter that reverses the field current. EESM: the rotor field reverses (e.g. a simulation "
               "model over both signs of i<sub>f</sub>). HESM: a negative field current weakens aiding magnets "
               "(field weakening by the rotor: more torque and power at high speed), but the magnets are also exposed "
               "to the field current that demagnetises them – the critical currents can be much lower. The field "
               "levels keep their step over the range (−I<sub>f,max</sub>: about twice the levels).<br>"
               "−I<sub>f,max</sub> ≤ I<sub>f,min</sub> &lt; I<sub>f,max</sub>."),
)

EXCITATION_PARAMS: tuple[Param, ...] = STATOR_EXCITATION_PARAMS + FIELD_EXCITATION_PARAMS
# the drive limits among the excitation inputs (Operating Point › Drive Limits)
LIMIT_KEYS = ("current_max", "current_max_drive", "J_cu_max", "field_current_max", "field_current_max_drive",
              "J_f_cu_max", "field_current_min")

PM_TYPES = tuple(k for k, m in MACHINE_TYPES.items() if m.magnets)  # rotors with permanent magnets
SLEEVE_TYPES = tuple(k for k, m in MACHINE_TYPES.items() if m.arrangement == "inner")  # rotors that can have a sleeve
# The forms receive the machine type as "type_id" in addition to their own values.


FEMM_PARAMS: tuple[Param, ...] = (
    Param("extent", "Model extent", "sector", "choice",
          (("sector", "Smallest symmetric sector"), ("full", "Full machine (360°)"))),
    Param("rotor_angle", "Rotor (start) position [° mech.]", 0.0, minimum=-360.0, maximum=360.0),

    Param("mesh", "Mesh quality", "normal", "choice", MESH_QUALITY,
          help="Element sizes of the magnetic model, derived from the geometry and divided by a quality factor s "
               "(Coarse 1.0, Normal 1.6, Fine 2.5, Very fine 4.0): air gap δ/(2s), magnets h<sub>m</sub>/(2s), "
               "iron (tooth width)/(1.5s), coils min(B<sub>s1</sub>, H<sub>s2</sub>)/(2s), shaft 3× the iron "
               "size; the air-gap arcs are divided accordingly. <b>Automatic</b>: the mesher chooses the sizes itself. "
               "Finer meshes are more accurate (torque ripple, losses) and slower. The rotor mechanics use "
               "their own mesh (Analyses › Mechanics)."),
    Param("field_solver", "Field solver", DEFAULT_SOLVER, "choice",
          (("own", "TorqueForge (built in)"), ("femm", "FEMM 5")),
          help="What solves the 2D field problems. <b>TorqueForge (built in)</b>: TorqueForge's own solver – the same "
               "mesh, the same elements, material curves and air-gap element as FEMM, so the results agree with "
               "FEMM's within its solver precision; much faster and without a FEMM installation (needs a processor "
               "with AVX2). The model is still written as a .fem file that FEMM opens. <b>FEMM 5</b>: the installed "
               "FEMM, in separate processes."),
    Param("precision", "Solver precision", "1e-8", "choice",
          (("1e-7", "1e-7 (faster)"), ("1e-8", "1e-8 (default)"), ("1e-9", "1e-9 (accurate)")),
          help="Convergence criterion of the solver: "
               "smaller values solve the equations more accurately and take longer. It does not change the mesh.",
          visible=lambda p: p.get("field_solver") != "own"),
    Param("min_angle", "Mesh min. angle [°]", 30.0, minimum=10.0, maximum=33.0),
    Param("run_mode", "Solver window", "headless", "choice",
          (("headless", "Hidden (background)"), ("gui", "Show solver window")),
          visible=lambda p: p.get("field_solver") != "own"),
    Param("instances_mode", "Parallel solutions", "auto", "choice",
          (("auto", f"Automatic ({_AUTO_INSTANCES} on this computer)"), ("manual", "Manual")),
          help="Multistatic runs (rotation, flux maps, angle sweep, loss maps) are spread over several solver processes "
               "(the built-in solver: threads) that take solutions from one shared queue; every process starts working "
               "as soon as "
               "it is ready (≈ 0.3 s). <b>Automatic</b>: one per CPU core minus one, at most 20. "
               "<b>Manual</b>: the number you set (more processes need more memory; beyond the number of cores "
               "they no longer speed up). Never more processes than solutions; results are identical to a "
               "single process (same mesh). With 'Show solver window' only the first one is visible."),
    Param("instances", "Number of parallel solutions", 4, "int", minimum=1, maximum=64,
          visible=lambda p: p.get("instances_mode") == "manual"),
)


_rotation = lambda p: bool(p.get("run_rotation"))
_tspeed = lambda p: bool(p.get("run_torque_speed"))
_maps_ticked = lambda p: bool(p.get("run_fluxmap"))
# torque–speed estimate: with flux maps ticked it always uses them (their settings); otherwise fast = current angle
# sweep, medium / accurate = flux maps of its own (coarse polar grid at the fixed rotor position / averaged over 1/6
# rotation)
_ts_method = lambda p: p.get("torque_speed_method", "fast")
_ts_fast = lambda p: _tspeed(p) and not _maps_ticked(p) and _ts_method(p) == "fast"
_ts_own_maps = lambda p: _tspeed(p) and not _maps_ticked(p) and _ts_method(p) != "fast"
_fluxmap = lambda p: _maps_ticked(p) or _ts_own_maps(p)
_map_grid = lambda p: p.get("map_grid", "polar") if _maps_ticked(p) else "polar"
_custom = lambda p: _maps_ticked(p) and p.get("map_resolution") == "custom"
_field = lambda p: p.get("type_id") in FIELD_WOUND_TYPES  # the form gets the machine type as "type_id"
# Flux-map resolution presets (the current angle always spans γ = −90 … 90°, i_d = −k·Î … k·Î): Cartesian
# (points along i_d, i_q), polar (current levels incl. 0, angles) and, for the EESM, the number of field current
# levels i_f = 0 … I_f (third map coordinate; HESM: the same step over −I_f,max … I_f,max, 2n − 1 levels).
# "fast" = coarse, "accurate" = fine.
DQ_RESOLUTION = {"fast": (9, 5), "accurate": (17, 9)}
POLAR_RESOLUTION = {"fast": (5, 13), "accurate": (9, 19)}
FIELD_RESOLUTION = {"fast": 5, "accurate": 5}
# fast torque–speed method: one current angle sweep per field level in steps of ½·I_f,max over the range (HESM, or a
# range not starting at 0): 0 … I_f,max: 0, ½, 1·I_f,max; −I_f,max … I_f,max: −1, −½, 0, ½, 1·I_f,max
TS_FAST_FIELD_LEVELS = 3  # (the levels over 0 … I_f,max, i.e. the step ½)


# simulation model (Simulink): its own maps on the i_d × i_q grid; the spatial-harmonics models need the values at every
# rotor position of a period, the fundamental ones the mean over it (or one position)
SIM_MODELS = (("sim_fund_dl", "fundamental", "dl"), ("sim_fund_if", "fundamental", "if"),
              ("sim_harm_dl", "harmonics", "dl"), ("sim_harm_if", "harmonics", "if"))
_sim_ticked = lambda p: bool(p.get("run_simmodel"))
_sim_harmonics = lambda p: bool(p.get("sim_harm_dl")) or bool(p.get("sim_harm_if"))
_sim_inverse = lambda p: bool(p.get("sim_fund_if")) or bool(p.get("sim_harm_if"))
_sim_dl = lambda p: bool(p.get("sim_fund_dl")) or bool(p.get("sim_harm_dl"))
_sim_period = lambda p: _sim_harmonics(p) or p.get("sim_rotor", "period") == "period"


def sim_models(values: dict) -> tuple[tuple[str, str], ...]:
    """The ticked simulation models as ``(kind, method)``: kind "fundamental" / "harmonics", method "dl"
    (differential inductances) / "if" (inverse flux)."""
    return tuple((kind, method) for key, kind, method in SIM_MODELS if values.get(key, key == "sim_fund_dl"))


def with_low_level(levels: np.ndarray, part) -> np.ndarray:
    """``levels`` (sorted, 0 among them) plus one level at ``part`` of the first step on each side of 0 that has a
    level (``part`` a tuple: one level per part, e.g. (½, ¼): at ½ and ¼ of the first step): the light-load operating
    points lie at a small current, between 0 and the first even step – where the interpolation over the coarse levels
    is worst (i = 0 is a qualitatively different machine: no field current, a reluctance machine). A rule of the load,
    not of the saturation, so independent of the machine."""
    lv = np.asarray(levels, dtype=float)
    above, below = lv[lv > 1e-12], lv[lv < -1e-12]
    extra = []
    for k in np.atleast_1d(part):
        extra += ([k * above.min()] if above.size else []) + ([k * below.max()] if below.size else [])
    return np.unique(np.concatenate([lv, extra]))


# Efficiency-map presets: the extra light-load levels at these parts of the first even step – of the stator current
# (every machine) and of the field current (EESM, HESM). Medium two of them (½ and ¼ of the step): its levels reach
# down to 1/12·Î_max and 1/16·I_f,max, where the light-load operating points lie (a field winding saturates early).
# Grid study (Gitterstudie_Kennfeld.md, Studie 3): the light-load levels decide the accuracy at small torque.
EFFMAP_LOW_PARTS = {"ultra": (0.5,), "fast": (0.5,), "standard": (0.5, 0.25), "accurate": (0.5,)}
EFFMAP_LOW_CURRENT = 0.5  # (True instead of a preset key: one light-load level at half the first step)
EFFMAP_LOW_FIELD = 0.5
# adaptive levels (flux maps): extra (stator current, field current) levels of the presets on top of their even
# levels, placed where the probed characteristics need them (femm.adaptive); custom: the inputs
ADAPTIVE_EXTRA = {"fast": (1, 2), "standard": (1, 2), "accurate": (1, 2)}
# ... of the loss maps: +1/+1 (the light-load levels already cover the low field range; the extra stator level
# fixes the torque limit where the even stator levels miss it – grid study, Studie 4)
EFFMAP_ADAPTIVE_EXTRA = {"ultra": (1, 1), "fast": (1, 1), "standard": (1, 1), "accurate": (1, 1)}


def _low_parts(preset, default: float):
    return EFFMAP_LOW_PARTS.get(preset, (default,)) if isinstance(preset, str) else (default,)


def effmap_current_fractions(n: int, preset: bool | str = True) -> np.ndarray:
    """Stator current levels Î / Î_max of the loss maps: ``n`` even levels 0 … 1, the presets plus the light-load
    levels :data:`EFFMAP_LOW_PARTS` of the first step (``preset`` its key; True: one level at ½)."""
    f = np.linspace(0.0, 1.0, int(n))
    return with_low_level(f, _low_parts(preset, EFFMAP_LOW_CURRENT)) if preset and len(f) > 1 else f


def effmap_field_fractions(n: int, lo: float = 0.0, preset: bool | str = True) -> np.ndarray | None:
    """Field levels of the loss maps: :func:`field_fractions`, the presets plus the light-load levels
    :data:`EFFMAP_LOW_PARTS` of the first step next to i_f = 0 (when 0 is a level; ``preset`` its key, True: ½)."""
    f = field_fractions(n, lo, bool(preset))
    if f is None or not preset or not np.any(np.abs(f) < 1e-12):
        return f
    return with_low_level(f, _low_parts(preset, EFFMAP_LOW_FIELD))


def field_level_count(n: int, lo: float = 0.0, preset: bool = True) -> int:
    """Number of field levels of :func:`field_fractions` (1: a single level)."""
    f = field_fractions(n, lo, preset)
    return 1 if f is None else len(f)


def field_fractions(n: int, lo: float = 0.0, preset: bool = True) -> np.ndarray | None:
    """Field levels i_f / I_f,max over the range ``lo`` … 1 (``lo`` = I_f,min / I_f,max): None for a single level
    (I_f,max). Both ends are levels, and i_f = 0
    when it lies inside. ``preset``: ``n`` levels over 0 … 1 give the step 1/(n − 1), kept over the range (0 … 1: the n
    levels of before); else ``n`` levels span the range (with i_f = 0 inside: the same step on both sides, so one more
    level where needed)."""
    n = max(1, int(n))
    if n <= 1:
        return None
    if lo >= 0 and (lo == 0 or not preset):
        return np.linspace(lo, 1.0, n)
    step = 1.0 / (n - 1) if preset else (1.0 - lo) / (n - 1)
    k = lambda length: max(1, math.ceil(length / step - 1e-9))
    if lo >= 0:
        return np.linspace(lo, 1.0, k(1.0 - lo) + 1)
    return np.concatenate([np.linspace(lo, 0.0, k(-lo) + 1)[:-1], np.linspace(0.0, 1.0, k(1.0) + 1)])


# rotor position of the flux maps: fixed, or every point averaged over 1/6 or a full electrical period
MAP_ROTOR_SPAN = {"fixed": 0.0, "sixth": 60.0, "full": 360.0}
# torque–speed method -> flux-map preset of its own maps
TS_MAP_RESOLUTION = {"medium": "fast", "accurate": "fast"}
TS_MAP_ROTOR = {"medium": "fixed", "accurate": "sixth"}  # its rotor position (6 positions per 60° el.)
TS_MAP_STEPS_PER_60 = 6
_effmap = lambda p: bool(p.get("run_effmap"))
_demag = lambda p: bool(p.get("run_demag")) and p.get("type_id", "") in PM_TYPES  # the check (and its maps)
# the critical current: an option of the check's card – with the card unticked it does not run (its tick is kept,
# hidden, for the next time the card is ticked)
_demag_crit = lambda p: _demag(p) and bool(p.get("run_demag_crit"))
# the load cases, the tolerance and the rotor positions: shared by the check and the critical current
_demag_any = lambda p: _demag(p) or _demag_crit(p)
# short circuits only without a field winding: in a hybrid-excited machine (HESM) the field current oscillates with the
# short circuit, which the check does not model – no short-circuit case and no short-circuit map there
_no_field = lambda p: p.get("type_id", "") not in FIELD_WOUND_TYPES
_sc_possible = lambda p: _demag(p) and _no_field(p)  # (the short-circuit map: a map of the check)
_demag_sc = lambda p: _demag_any(p) and _no_field(p) and bool(p.get("demag_sc", True))
_demag_own = lambda p: _demag_any(p) and bool(p.get("demag_own"))
_em_custom = lambda p: _effmap(p) and p.get("em_resolution") == "custom"
_em_flux_only = lambda p: p.get("em_resolution", DEFAULT_EFFMAP_RESOLUTION) in EFFMAP_FLUX_ONLY
_em_losses = lambda p: _effmap(p) and not _em_flux_only(p)  # the strategies that need the losses
# Efficiency-map presets: (even current levels incl. 0, current angles over 0 … 90° (step 90°/(n − 1): 15°), even
# field levels (EESM), positions/period at least), plus the light-load levels EFFMAP_LOW_PARTS. "standard" is shown
# as Medium (the key kept for saved sessions). Grid study (Studie 3): the angle step 15° for every preset (30° is too
# coarse for a reluctance machine); the even and the light-load levels decide the accuracy. Fast: the field current
# with the rule of the stator current (thirds plus ⅙) – Studie 4: 4 field levels have an error floor of 0.5–0.7
# points, 0, ⅙, ⅓, ⅔, 1 halve it (0.73 → 0.30) for 25 % more points.
# Ultra fast: the grid of Fast at one rotor position, flux linkages and torque only (no loss integrals): the MTPA
# map from the flux maps, for a first look at a design within minutes (EFFMAP_FLUX_ONLY).
EFFMAP_RESOLUTION = {"ultra": (4, 7, 4, 1), "fast": (4, 7, 4, 24), "standard": (4, 7, 5, 24),
                     "accurate": (7, 7, 9, 36)}
EFFMAP_FLUX_ONLY = frozenset({"ultra"})  # presets without losses: MTPA only, η from the copper losses
# their rotor positions (em_flux_positions) spread over 1/6 period, over which the dq values repeat (machines with the
# 1/6-period symmetry; else over the period): 4 positions there give exactly the period mean of Fast's 24 positions
# (EESM 48/8: torque and flux linkages within 0.004 % in the median), 1 position is an estimate (torque ±5 %)
EFFMAP_FLUX_SPAN = 60.0
# ... and at least this many rotor positions per slot pitch: the slot harmonics (orders Q/p·k in the rotor frame) carry
# most of the magnet and rotor-iron losses; with fewer positions they fold onto lower orders (aliasing, losses ∝ order²
# – far too small). 4 per slot pitch resolve the first slot harmonic, 8 also the second. "fast" keeps its 24 positions
# whatever the slots: a first estimate of the dominant losses, the rotor losses underestimated (said in help and notes).
EFFMAP_PER_SLOT_PITCH = {"ultra": 0, "fast": 0, "standard": 4, "accurate": 8}
DEFAULT_EFFMAP_RESOLUTION = "standard"
MIN_PER_SLOT_PITCH = 4  # the rule for every full-period rotation (the default of the rotation is raised to it)
ROTATION_STEPS_DEFAULT = 12  # positions per 60° el. of the rotation (default)


def positions_for_slots(slots, pole_pairs, per_pitch: int = MIN_PER_SLOT_PITCH) -> int:
    """Rotor positions per electrical period with ``per_pitch`` positions per slot pitch: per_pitch·Q/p rounded up to an
    even number (half-wave symmetric machines solve half of them); 0 if Q or p is unknown."""
    q, p = int(slots or 0), int(pole_pairs or 0)
    if q <= 0 or p <= 0:
        return 0
    n = -(-per_pitch * q // p)  # ceil
    return n + n % 2


def resolution_for_slots(values: dict) -> tuple[int | None, int | None, list[str]]:
    """``(loss-map positions per period, rotation positions per 60° el., notes)`` raised to the slot-harmonic rule for
    the slots Q (``values["slots"]``) and pole pairs p (``values["pole_pairs"]``): the presets of the efficiency map to
    max(their positions, EFFMAP_PER_SLOT_PITCH·Q/p), the default of the rotation to 4·Q/p per period. None: unchanged
    (custom values, or Q and p unknown)."""
    q, p = values.get("slots"), values.get("pole_pairs")
    notes, e_pos, steps = [], None, None
    res = values.get("em_resolution", DEFAULT_EFFMAP_RESOLUTION)
    if res in EFFMAP_RESOLUTION and res not in EFFMAP_FLUX_ONLY:  # (flux only: one position, no losses)
        base = EFFMAP_RESOLUTION[res][3]
        need = positions_for_slots(q, p, EFFMAP_PER_SLOT_PITCH[res])
        if need > base:
            e_pos = need
            notes.append(f"Efficiency map: {need} rotor positions per period instead of {base} (preset '{res}': at "
                         f"least {EFFMAP_PER_SLOT_PITCH[res]} per slot pitch, Q/p = {int(q) / int(p):g}) – the slot "
                         "harmonics carry most of the magnet and rotor-iron losses.")
        elif EFFMAP_PER_SLOT_PITCH[res] == 0 and positions_for_slots(q, p) > base:  # Fast (estimate)
            notes.append(f"Warning: Efficiency map 'Fast (estimate)': {base} rotor positions per period = "
                         f"{base * int(p) / int(q):.2g} per slot pitch (Q/p = {int(q) / int(p):g}) – the slot "
                         "harmonics are not resolved: the magnet and rotor-iron losses come out far too small and η too "
                         "high. A first estimate of the dominant losses; use Medium or Accurate for the rotor "
                         "losses and the drive cycle.")
    steps_now = int(values.get("steps_per_60", ROTATION_STEPS_DEFAULT))
    need = positions_for_slots(q, p)
    if steps_now == ROTATION_STEPS_DEFAULT and need > 6 * steps_now:
        steps = -(-need // 6)
        notes.append(f"Rotation: {steps} positions per 60° el. instead of {steps_now} (at least 4 per slot pitch, "
                     f"Q/p = {int(q) / int(p):g}).")
    return e_pos, steps, notes

# Operating Point tab: the speed of the operating point (induced voltages, iron losses, field winding voltage)
OPERATING_PARAMS: tuple[Param, ...] = (
    Param("speed_rpm", "Speed n [rpm]", 3000.0, minimum=0.0, maximum=1e6,
          help="Speed of the single operating point: rotation, single position and open circuit (Results › Single "
               "OP) run at its speed and currents; the maps use the drive limits. The induced voltages (stator and "
               "field winding) and the iron losses of a rotation are evaluated at it – no new field run needed. "
               "The torque–speed curve and the efficiency map cover the speed range up to n_max."),
    Param("u_dc", "DC-link voltage U_dc [V]", 400.0, minimum=1.0, maximum=1e5,
          help="DC-link voltage of the inverter: the voltage limit of the torque–speed curve and the efficiency map. "
               "A phase winding gets at most U<sub>dc</sub>/√3 in star and U<sub>dc</sub> in delta (space vector "
               "modulation, Windings › Connection). Evaluated live – no new field run."),
    Param("n_max", "Maximum speed n_max [rpm]", 10000.0, minimum=100.0, maximum=1e6,
          help="Highest speed of the machine: the upper end of the speed axis of the torque–speed curve and the "
               "efficiency map, and the speed of the centrifugal stresses (Analyses › Mechanics: at "
               "k·n<sub>max</sub>). Evaluated live – no new field run."),
)

# AC losses of the stator winding (resolved conductors, package torqueforge_transient): one setting in the Windings tab
# (section "winding") for every analysis – the rotation (Single OP), the open circuit and the efficiency map (with the
# torque–speed losses and the drive cycle) each get their own part ("ac_rotation", "ac_open_circuit", "ac_map")
_ac_method = lambda p: p.get("ac_method", "off") or "off"
_ac_any = lambda p: _ac_method(p) != "off"
_ac_own = lambda p: (p.get("ac_source", "femm") == "own" and _ac_any(p)) or _ac_method(p) in ("iterated", "transient")
AC_METHOD_CHOICES = (("off", "Off – DC copper losses only"),
                     ("hybrid", "A – Resistance-limited (fastest, upper bound)"),
                     ("submodel", "B – Slot eddy-current model (recommended)"),
                     ("iterated", "B+ – Coupled slot model (own field runs, slower)"),
                     ("transient", "C – Transient reference (slowest)"))
_AC_METHOD_HELP = ("The slots are split into their conductors (the slot fill of the Winding panel). The AC excess "
                   "P<sub>AC</sub> − P<sub>DC</sub> of the active part (skin and proximity effect, circulating "
                   "currents) is added to the DC loss of the resistance estimate (end windings included; in 2D the "
                   "end windings carry DC)."
                   "<br><b>A – Resistance-limited</b>: the slot field without the conductors' own eddy currents; the "
                   "currents it induces are limited by the resistance only. + fastest, exact for conductors much "
                   "thinner than the skin depth, follows any speed exactly (∝ n²). – too high for thick conductors "
                   "and thick strand bundles at high frequency (an upper bound); no circulating currents between "
                   "parallel paths."
                   "<br><b>B – Slot eddy-current model</b>: every slot solved alone in the frequency domain on that "
                   "field, with the reaction of its eddy and circulating currents and the circuit of the paths. "
                   "+ almost as fast as A, correct for thick conductors and bundles – the recommended choice. "
                   "– the field outside the slot stays that of the analysis (the slot currents do not act back on the "
                   "machine; B+ checks this, usually 1–4 %)."
                   "<br><b>B+ – Coupled slot model</b>: B repeated with the slot currents fed back into the field of "
                   "the machine until the losses change &lt; 0.1 %. + the coupled solution. – own transient field "
                   "runs, about 4× the time of B, only at the speed of the Operating Point."
                   "<br><b>C – Transient reference</b>: time stepping with eddy currents in every conductor. + no "
                   "assumption beyond 2D. – slowest (about 8× B), only at the speed of the Operating Point; for "
                   "checks."
                   "<br>A and B take the field of this analysis' field solutions (Field of A and B below) and follow a "
                   "speed change without a new run; B+ and C solve their own runs."
                   "<br><b>One setting for every analysis</b>: the rotation (Single OP), the open circuit and the "
                   "efficiency map (and with it the torque–speed losses and the drive cycle) all use this method. "
                   "The loss maps solve A or B at every map point; with B+ or C they take B there (B+ / C need own "
                   "runs at one speed) – the calibration below corrects them with B+ or C if wanted.")
AC_PARAMS: tuple[Param, ...] = (
    Param("ac_method", "AC winding losses", "off", "choice", AC_METHOD_CHOICES, help=_AC_METHOD_HELP),
    Param("ac_map_freqs", "Loss maps: frequencies of B (up to n_max)", 16, "int", minimum=2, maximum=200,
          visible=lambda p: _ac_method(p) in ("submodel", "iterated", "transient"),
          help="The efficiency map (loss maps) solves B at every map point on a grid of electrical frequencies up to "
               "that of n<sub>max</sub> (one factorisation per slot and harmonic for all points), linear in the "
               "frequency in between – more frequencies for a finer speed resolution. A needs none (P<sub>AC</sub>/"
               "n² per point, exact at every speed). The AC excess is splined over the current grid like the iron "
               "losses."),
    Param("ac_calibration", "Loss maps: calibration", "off", "choice",
          (("off", "Off"), ("iterated", "With B+ (no load and the Operating Point current, 3 speeds)"),
           ("transient", "With C (no load and the Operating Point current, 3 speeds; slow)")),
          visible=_ac_any,
          help="The ratio of the AC excess of B+ (or C) to that of the map method at ⅓, ⅔ and 1 × n<sub>max</sub>, at "
               "no load and at the current of the Operating Point (own field runs); between the speeds linear in the "
               "frequency (1 at f → 0, where all methods agree), between the currents linear in the current "
               "amplitude. A labelled correction of the map, not part of A or B."),
    # the details (shown while the AC losses are on)
    Param("ac_source", "Field of A and B", "femm", "choice",
          (("femm", "From this analysis' field solutions (no extra run)"),
           ("own", "Own field run with the conductors drawn (Netgen)")),
          visible=_ac_any,
          help="<b>Analysis</b>: A<sub>z</sub> on the outline of every slot at each rotor position the analysis solves "
               "(rotation, open circuit, loss-map point); inside the slots the field is solved again with the "
               "conductors drawn – no further field solutions. Needs a full electrical period and at least 4 rotor "
               "positions per slot pitch (the defaults).<br><b>Own</b>: an own 2D FE solution of the whole machine with the "
               "conductors drawn at its own rotor positions (one per point of the efficiency map) – independent of the "
               "mesh and the positions of the analysis."),
    Param("ac_paths", "Parallel path currents", "equivalent", "choice",
          (("equivalent", "Equal path currents (ideal)"),
           ("layers", "Paths by radial position – circulating currents")),
          visible=_ac_any,
          help="Only with parallel paths (a &gt; 1).<br><b>Equal path currents</b>: every path carries I/a – a "
               "winding whose paths take every slot position alike. + the lower limit, no assumption about the "
               "connection. – misses circulating currents if the real paths are not balanced."
               "<br><b>By radial position</b>: path p of a phase takes the turns p·N/a … of every coil side (from "
               "the slot opening); the path currents follow from the circuit with the end-winding resistance of "
               "the R<sub>s</sub> estimate. + shows the circulating currents of an unbalanced connection. – a worst "
               "case of one particular connection; method A ignores it (needs B, B+ or C)."),
    Param("ac_strands", "Strand currents (strands in hand)", "transposed", "choice",
          (("transposed", "Transposed – equal strand currents (lower limit)"),
           ("bundled", "Bundled, untransposed – circulating currents (upper limit)")),
          visible=_ac_any,
          help="Round wire with several strands per turn. A real random winding lies between the two limits: its "
               "strands partly change their places along the coil."
               "<br><b>Transposed</b>: every strand carries the same current (ideal transposition, as in litz wire). "
               "+ the eddy losses in the strands only. – too low if the strands of a turn stay side by side along the "
               "whole coil."
               "<br><b>Bundled</b>: the strands of a turn lie together as a compact bundle, connected in parallel "
               "at the coil ends without transposition – the different voltages at their positions drive "
               "circulating currents inside the bundle (the bundle effect). + the "
               "worst case of a winding without transposition. – often several times the transposed value at high "
               "speed and very sensitive to where the strands really lie; method A overestimates it (no reaction "
               "of the circulating currents) – use B."),
    Param("ac_samples", "Rotor positions per period (own runs)", 96, "int", minimum=12, maximum=960, step=12,
          visible=_ac_own,
          help="Of the own field runs (and of B+ / C; a half-wave symmetric machine solves half of them): the "
               "harmonics up to half this number. 96 resolve the 47th (48 are usually enough). From the analysis the "
               "positions of the analysis count."),
    Param("ac_per_delta", "Mesh: elements per skin depth", 2.0, minimum=0.5, maximum=20.0, decimals=2,
          visible=_ac_any),
    Param("ac_mesh_order", "Mesh: skin depth at harmonic order", 13.0, minimum=1.0, maximum=200.0, decimals=1,
          visible=_ac_any,
          help="The conductor mesh resolves the skin depth at this multiple of the electrical frequency of the "
               "highest speed computed (and has at least 3 elements across a conductor)."),
)

ANALYSIS_PARAMS: tuple[Param, ...] = (
    # single position: no card in the Analyses tab any more (a rotation gives the same and more); kept for scripts
    Param("run_static", "Single position (static solution)", False, "bool"),
    Param("run_rotation", "Rotor rotation (multistatic)", True, "bool"),
    Param("rotation_span", "Rotation range", "full", "choice",
          (("sixth", "1/6 electrical period (60°)"), ("full", "Full electrical period (360°) – with losses")),
          visible=_rotation),
    Param("steps_per_60", "Positions per 60° el.", 12, "int", minimum=2, maximum=240, visible=_rotation),
    Param("run_open_circuit", "Open circuit (no-load rotation)", False, "bool"),
    Param("oc_span", "Open-circuit range", "full", "choice",
          (("sixth", "1/6 electrical period (60°)"), ("full", "Full electrical period (360°)")),
          visible=lambda p: bool(p.get("run_open_circuit"))),
    Param("oc_steps_per_60", "Open-circuit positions per 60° el.", 24, "int", minimum=2, maximum=240,
          visible=lambda p: bool(p.get("run_open_circuit"))),
    Param("run_fluxmap", "Flux map generation", False, "bool"),
    Param("run_torque_speed", "Torque–speed envelope", False, "bool"),
    Param("torque_speed_method", "Torque–speed method", "fast", "choice",
          (("fast", "Fast – current angle sweep at Î_max = const"), ("medium", "Medium – flux maps at fixed rotor position"),
           ("accurate", "Accurate – flux maps with rotor rotation")),
          visible=lambda p: _tspeed(p) and not _maps_ticked(p),
          help="<b>Fast</b>: sweeps only the current angle γ at Î<sub>max</sub> (Operating Point › Drive Limits; plus "
               "no load). Exact up to base speed and "
               "in field weakening at full current; partial-load saturation (MTPV region) is interpolated "
               "linearly towards no load – for strongly saturated machines use Medium or Accurate.<br><b>Medium</b> / "
               "<b>Accurate</b>: "
               "flux maps of its own on the coarse polar grid (0 … Î<sub>max</sub> × γ = −90 … 90°): <b>Medium</b> at the "
               "fixed rotor "
               "position (53 solutions), <b>Accurate</b> with every point averaged over 1/6 rotation (6 positions, "
               "318 solutions) – free of the slotting ripple of a single position. Correct saturation at partial "
               "load.<br>With <b>Flux map generation</b> ticked the estimate always "
               "uses those flux maps with their settings (this choice is then hidden).<br><b>EESM</b>: fast keeps "
               "the field current at I<sub>f,max</sub> (Drive Limits); the flux-map methods also optimise "
               "i<sub>f</sub> = 0 … I<sub>f,max</sub> at every speed (field maps over i<sub>f</sub>; × 5 levels)."
               "<br><b>HESM</b> (and an EESM with I<sub>f,min</sub> &gt; 0): all methods optimise the field current "
               "within I<sub>f,min</sub> … I<sub>f,max</sub> at every speed. Fast sweeps γ at field levels "
               "½·I<sub>f,max</sub> apart over the range, both ends included (the fluxes interpolated along "
               "i<sub>f</sub> by splines): 0, ½, 1·I<sub>f,max</sub> (× 3 the solutions) for I<sub>f,min</sub> = 0; "
               "−I<sub>f,max</sub> … I<sub>f,max</sub> in 5 levels (× 5), where a negative field current can weaken "
               "the magnet flux – the flux-map methods then use 9 levels (× 9)."),
    Param("ts_strategy", "Operating strategy", "mtpa", "choice",
          (("mtpa", "MTPA + field weakening (MTPV)"), ("cf", "Constant flux (CF) – i_d = 0")),
          visible=_tspeed,
          help="<b>MTPA + field weakening</b>: at every speed the highest torque within the current and voltage "
               "limits – MTPA below base speed, field weakening (i_d &lt; 0) and MTPV above it.<br><b>Constant flux "
               "(CF)</b>: i_d = 0 is kept (γ = 0): the torque comes from i_q alone; above base speed the current "
               "drops to stay within the voltage limit, without field weakening. EESM: the field current is still "
               "optimised. Evaluated live from the field data – no new run."),
    Param("ts_gamma_min", "Current angle γ_min [° el.]", 0.0, minimum=-180.0, maximum=180.0, visible=_ts_fast),
    Param("ts_gamma_max", "Current angle γ_max [° el.]", 90.0, minimum=-180.0, maximum=180.0, visible=_ts_fast),
    Param("ts_gamma_steps", "Number of current angles", 10, "int", minimum=4, maximum=361,
          visible=_ts_fast),
    Param("map_rotor", "Rotor position", "fixed", "choice",
          (("fixed", "Fixed rotor position"), ("sixth", "1/6 rotation (60° el.), averaged"),
           ("full", "Full rotation (360° el.), averaged")),
          visible=_maps_ticked,
          help="<b>Fixed</b>: every grid point is one solution at the rotor position of the Solver tab.<br>"
               "<b>1/6 rotation</b> / <b>Full rotation</b>: every grid point is rotated over 60° / 360° el. with the "
               "current vector fixed in the rotor frame; ψ<sub>d</sub>, ψ<sub>q</sub> and the torque are the mean "
               "over the positions – free of the slotting ripple of a single position. The number of solutions "
               "multiplies by the positions (a full period of a half-wave symmetric machine: half of them)."),
    Param("map_steps_per_60", "Positions per 60° el.", 6, "int", minimum=1, maximum=60,
          visible=lambda p: _maps_ticked(p) and p.get("map_rotor", "fixed") != "fixed"),
    Param("map_grid", "Flux map grid", "polar", "choice",
          (("polar", "Polar – current 0 … k·Î_max × angle γ"), ("dq", "Cartesian – i_d × i_q")),
          visible=_maps_ticked,
          help="<b>Polar</b>: current amplitude 0 … k·Î<sub>max</sub> in steps × γ = −90 … 90°; follows the current "
               "circle (no points outside it), the no-load point is solved once.<br><b>Cartesian</b>: i_d = "
               "−k·Î<sub>max</sub> … k·Î<sub>max</sub> × i_q = 0 … k·Î<sub>max</sub>; the corner points lie outside "
               "the current circle (overload).<br>Both cover field weakening (i_d &lt; 0) and field strengthening "
               "(i_d &gt; 0). Î<sub>max</sub>: Operating Point › Drive Limits, not the current of the operating point."),
    Param("map_resolution", "Map grid", "fast", "choice",
          (("fast", "Coarse – 9 × 5 / polar 5 × 13"), ("accurate", "Fine – 17 × 9 / polar 9 × 19"),
           ("custom", "Custom")),
          visible=_maps_ticked,
          help="Every grid point is one field solution, values in between are interpolated bicubically."
               "<br><b>Coarse</b> (Cartesian 45, polar 53 solutions): good for torque–speed and MTPA (typically "
               "a few % deviation where saturation changes fast).<br><b>Fine</b> (Cartesian 153, polar 153 "
               "solutions): smooth maps, reliable L<sub>d</sub>/L<sub>q</sub> and MTPV region.<br><b>EESM</b>: "
               "the field current is the third coordinate, i<sub>f</sub> = 0 … I<sub>f,max</sub> (Operating Point › Drive "
               "Limits) in 5 levels (coarse and fine) – the number of solutions multiplies accordingly. With "
               "I<sub>f,min</sub> ≠ 0 the levels span I<sub>f,min</sub> … I<sub>f,max</sub> with the same step (both "
               "ends and i<sub>f</sub> = 0 included): HESM with I<sub>f,min</sub> = −I<sub>f,max</sub> 9 levels."),
    Param("map_spacing", "Level placement", "even", "choice",
          (("even", "Even – evenly spaced levels"), ("adaptive", "Adaptive – plus extra levels where the probes show saturation")),
          visible=_maps_ticked,
          help="<b>Even</b>: the levels evenly spaced over the range. <b>Adaptive</b>: the same even levels plus a few "
               "extra "
               "levels where this machine needs them – where its iron saturates depends on the geometry (a field "
               "winding may saturate within the first tenth of its range). First a few cheap probes (one solution each "
               "at the fixed rotor position, about 35–70 in all): ψ<sub>d</sub>, ψ<sub>q</sub> along the stator current "
               "(at γ = 0° and 45°; Cartesian: along i<sub>d</sub> and i<sub>q</sub>) and, with a field winding, along "
               "the field current (at no load and at ½·Î<sub>max</sub>). Then each extra level goes into the interval "
               "whose interpolation is worst – where the probed characteristic departs most from the straight line "
               "between its levels (plus a term for the interval width) – at its point of largest departure: a "
               "saturating characteristic gets it at its knee, a straight one into the widest interval. Presets: "
               "+1 stator current level (Cartesian: +1 along i<sub>d</sub> and i<sub>q</sub>) and +2 field current "
               "levels; custom: the inputs below. Every map point is solved exactly as on the even grid, only the "
               "levels are placed by the machine; the levels used are named in the progress line."),
    Param("map_add_i", "Adaptive: extra stator current levels", 1, "int", minimum=0, maximum=10,
          visible=lambda p: _custom(p) and p.get("map_spacing") == "adaptive",
          help="Extra levels of the stator current (polar: current amplitude; Cartesian: each of i<sub>d</sub> and "
               "i<sub>q</sub>) on top of the even ones, placed along the probed characteristics."),
    Param("map_add_f", "Adaptive: extra field current levels", 2, "int", minimum=0, maximum=10,
          visible=lambda p: _custom(p) and _field(p) and p.get("map_spacing") == "adaptive",
          help="Extra field current levels on top of the even ones, placed along the probed field characteristic."),
    Param("map_nd", "Points along i_d = −k·Î_max … k·Î_max", 9, "int", minimum=2, maximum=81,
          visible=lambda p: _custom(p) and _map_grid(p) == "dq"),
    Param("map_nq", "Points along i_q", 7, "int", minimum=2, maximum=41,
          visible=lambda p: _custom(p) and _map_grid(p) == "dq"),
    Param("map_ni", "Current levels (incl. 0)", 6, "int", minimum=2, maximum=41,
          visible=lambda p: _custom(p) and _map_grid(p) == "polar"),
    Param("map_ng", "Current angles γ = −90 … 90° el.", 13, "int", minimum=2, maximum=181,
          visible=lambda p: _custom(p) and _map_grid(p) == "polar"),
    Param("map_nf", "Field current levels i_f = I_f,min … I_f,max", 5, "int", minimum=1, maximum=21,
          visible=lambda p: _custom(p) and _field(p),
          help="One map per field current level over i<sub>f</sub> = I<sub>f,min</sub> … I<sub>f,max</sub> (Operating "
               "Point › Drive Limits; default 0 … I<sub>f,max</sub>); 1 = a single map at I<sub>f,max</sub> (not the "
               "field current of the operating point). With I<sub>f,min</sub> &lt; 0 i<sub>f</sub> = 0 is a level "
               "too (the same step on both sides, one level more where needed)."),
    Param("map_range", "Map range k (current up to k·Î_max)", 1.0, minimum=0.1, maximum=5.0, step=0.1,
          visible=_maps_ticked,
          help="The maps reach k·Î<sub>max</sub> (Operating Point › Drive Limits). The torque–speed estimate always "
               "uses Î<sub>max</sub> as current limit; k &gt; 1 adds overload data to the maps."),
    Param("run_effmap", "Efficiency map (loss maps over current points)", False, "bool"),
    Param("em_resolution", "Loss map resolution", DEFAULT_EFFMAP_RESOLUTION, "choice",
          (("ultra", "Ultra fast (flux only, MTPA) – 37 points, no losses"),
           ("fast", "Fast (estimate) – 37 points × 24 positions"),
           ("standard", "Medium – 46 points × ≥ 24 positions (≥ 4 per slot pitch)"),
           ("accurate", "Accurate – 64 points × ≥ 36 positions (≥ 8 per slot pitch)"),
           ("custom", "Custom")),
          visible=_effmap,
          help="Every current point of the polar grid Î = 0 … Î<sub>max</sub> × γ = γ<sub>min</sub> … 90° "
               "(Î<sub>max</sub>: Operating Point › Drive Limits) is rotated over one full electrical period "
               "(current vector fixed in the rotor frame): mean torque, ψ<sub>d</sub>, ψ<sub>q</sub>, the iron losses "
               "split into hysteresis, eddy current and excess and the eddy-current losses in the magnets. The "
               "losses are computed once and scaled with the speed (∝ n, n², n<sup>1.5</sup>; magnets ∝ n²).<br>"
               "Every preset: 9 angles in 15° steps from γ<sub>min</sub> = −30° (the step stays when γ<sub>min</sub> "
               "changes); the current levels are even steps plus light-load levels at a part of the first step – the "
               "partial-load operating points lie there.<br>"
               "<b>Ultra fast (flux only)</b>: the 37 points of Fast at a few rotor positions (below) – only "
               "torque and flux linkages ψ<sub>d</sub>, ψ<sub>q</sub>, no iron, magnet, sleeve or wedge losses. The "
               "map shows the MTPA operation (the only strategy) with its torque and voltage limits; η counts the "
               "copper losses only (stator and field winding), so it comes out too high. With 1 position 1/12 of "
               "the solutions of Fast (half-wave symmetric; e.g. EESM: 185) – a first look at a design.<br>"
               "<b>Fast (estimate)</b>: 37 points (current levels ⅙, ⅓, ⅔, 1·Î<sub>max</sub> × 9 angles, plus no load) "
               "× 24 positions per period, whatever the slots – a first estimate of the dominant losses (copper and "
               "stator iron, a few % low). <b>Rotor losses underestimated</b>: with more than 6 slots per pole pair "
               "(24 &lt; 4·Q/p) the slot harmonics are not resolved and fold onto lower orders – the magnet and "
               "rotor-iron losses come out far too small (54 slots / 6 poles: magnet losses −80 … −90 %, rotor iron "
               "−55 … −80 %), η up to about 0.7 points too high, also in the drive cycle; the map says so in its notes. "
               "<b>Medium</b>: 46 points (levels 1/12, ⅙, ⅓, ⅔, 1·Î<sub>max</sub>: two light-load levels) × at least "
               "24 positions and at least 4 per slot pitch (4·Q/p) – the first slot harmonic resolved (magnet losses "
               "within about −10 %, rotor iron about −20 %). <b>Accurate</b>: 64 points (levels 1/12, ⅙, ⅓, ½ … "
               "1·Î<sub>max</sub> in steps of ⅙) × at least 36 positions and at least 8 per slot pitch (8·Q/p) – "
               "converged.<br>Example, the default 54-slot / 6-pole machine (Q/p = 18), half-wave symmetric: 37 × 12 "
               "= 444 (fast, 24 positions) / 46 × 36 = 1656 (medium, 72 positions) / 64 × 72 = 4608 (accurate, 144 "
               "positions) solutions.<br><b>Motor and generator</b> (Operation) adds the angles 90° … 180° − "
               "γ<sub>min</sub>: about twice the points (69 / 86 / 120; 828 / 3096 / 8640 solutions for the default "
               "machine).<br>"
               "<b>EESM, HESM</b>: × 5 / 7 / 10 field current levels i<sub>f</sub> = 0, ⅙, ⅓, ⅔, 1 (fast) / 0, 1/16, ⅛, "
               "¼, ½, ¾, 1 (medium) / 0, 1/16, ⅛ … 1·I<sub>f,max</sub> in steps of ⅛ (accurate) – even steps plus "
               "light-load levels: a field winding saturates early, within the first tenth of its range; "
               "with I<sub>f,min</sub> ≠ 0 the same step over I<sub>f,min</sub> … I<sub>f,max</sub>, the light-load "
               "levels next to i<sub>f</sub> = 0 on each side where 0 is a level "
               "(HESM with I<sub>f,min</sub> = −I<sub>f,max</sub>: × 9 / 13 / 19)."
               "<br>Machines that repeat with opposite sign every pole pitch (alternating poles, whole number of "
               "slots per pole) solve only the first half of the period – half the solutions; the second half "
               "follows exactly by symmetry."),
    Param("em_flux_positions", "Rotor positions (Ultra fast)", 1, "int", minimum=1, maximum=24,
          visible=lambda p: _effmap(p) and _em_flux_only(p),
          help="Rotor positions per current point of Ultra fast, spread over 1/6 of the electrical period (60° el.: "
               "the d-q values of the machine repeat there; machines without this symmetry: over the period). "
               "<b>1</b>: the start position only – the fastest; torque and flux linkages are those of that "
               "position, not the mean over the period (slot harmonics): torque about ±5 %, the torque limit up to "
               "±9 % (EESM 48 slots / 8 poles). <b>4</b>: exactly the period mean of Fast, Medium and Accurate "
               "(the same 0°, 15°, 30°, 45° of every 60°; EESM 48/8: within 0.004 %) at 4 times the solutions of 1 – "
               "still a third of Fast."),
    Param("em_spacing", "Level placement", "even", "choice",
          (("even", "Even – evenly spaced levels"), ("adaptive", "Adaptive – plus extra levels where the probes show saturation")),
          visible=_effmap,
          help="<b>Even</b>: the levels evenly spaced over the range. <b>Adaptive</b>: the same even levels plus a few "
               "extra "
               "levels where this machine needs them – where its iron saturates depends on the geometry (a field "
               "winding may saturate within the first tenth of its range). First a few cheap probes (one solution each "
               "at the fixed rotor position, about 35–70 in all): ψ<sub>d</sub>, ψ<sub>q</sub> along the stator current "
               "(at γ = 0° and 45°; Cartesian: along i<sub>d</sub> and i<sub>q</sub>) and, with a field winding, along "
               "the field current (at no load and at ½·Î<sub>max</sub>). Then each extra level goes into the interval "
               "whose interpolation is worst – where the probed characteristic departs most from the straight line "
               "between its levels (plus a term for the interval width) – at its point of largest departure: a "
               "saturating characteristic gets it at its knee, a straight one into the widest interval. Presets: "
               "+1 stator current level and +1 field current level; custom: the inputs below. Every map point is solved "
               "exactly as on the even grid, only the "
               "levels are placed by the machine; the levels used are named in the progress line."),
    Param("em_ni", "Current levels (incl. 0)", 5, "int", minimum=2, maximum=21, visible=_em_custom),
    Param("em_ng", "Current angles γ = γ_min … 90° el.", 8, "int", minimum=2, maximum=91, visible=_em_custom),
    Param("em_nf", "Field current levels i_f = I_f,min … I_f,max", 3, "int", minimum=1, maximum=21,
          visible=lambda p: _em_custom(p) and _field(p),
          help="Field current levels of the loss maps over i<sub>f</sub> = I<sub>f,min</sub> … I<sub>f,max</sub> "
               "(Operating Point › Drive Limits; default 0 … I<sub>f,max</sub>), 1 = only I<sub>f,max</sub>. With "
               "I<sub>f,min</sub> &lt; 0 i<sub>f</sub> = 0 is a level too."),
    Param("em_add_i", "Adaptive: extra stator current levels", 1, "int", minimum=0, maximum=10,
          visible=lambda p: _em_custom(p) and p.get("em_spacing") == "adaptive",
          help="Extra stator current levels on top of the even ones, placed along the probed characteristics."),
    Param("em_add_f", "Adaptive: extra field current levels", 2, "int", minimum=0, maximum=10,
          visible=lambda p: _em_custom(p) and _field(p) and p.get("em_spacing") == "adaptive",
          help="Extra field current levels on top of the even ones, placed along the probed field characteristic."),
    Param("em_positions", "Rotor positions per electrical period", 24, "int", minimum=6, maximum=360,
          visible=_em_custom,
          help="Slot harmonics need several positions per slot pitch: at least 4 (4·Q/p per period, e.g. 72 for 54 "
               "slots and 6 poles), 8 for converged magnet and rotor-iron losses – with fewer, the slot harmonics fold "
               "onto lower orders and these losses come out far too small (the efficiency map warns). Per period: "
               "÷ 6 gives the positions per 60° el. (as the rotation counts them), ÷ Q/p those per slot pitch."),
    Param("em_gamma_min", "Lowest current angle γ_min [° el.]", -30.0, minimum=-90.0, maximum=0.0, step=5.0,
          visible=_effmap,
          help="γ &lt; 0 means positive i<sub>d</sub> (field strengthening). Needed where the loss optimum lies "
               "there, e.g. EESM with low field current and L<sub>q</sub> &lt; L<sub>d</sub>."),
    Param("em_mtpa", "Strategy: MTPA – minimum copper losses", True, "bool", visible=_effmap,
          help="Minimises the copper losses: stator (PMSM: = minimum current) plus field winding (EESM). Each "
               "strategy gets its own map; the efficiency always includes all losses."),
    Param("em_weighted", "Strategy: weighted losses (loss shifting)", False, "bool",
          visible=lambda p: _em_losses(p) and _field(p),
          help="Minimises P<sub>stator</sub> + k<sub>R</sub>·P<sub>rotor</sub> (stator: copper + stator iron; "
               "rotor: field copper + rotor iron + magnets). k<sub>R</sub> &gt; 1 shifts losses from the rotor into the "
               "stator, k<sub>R</sub> &lt; 1 the other way."),
    Param("em_k_rotor", "Rotor loss weight k_R", 2.0, minimum=0.0, maximum=100.0, step=0.1,
          visible=lambda p: _em_losses(p) and _field(p) and bool(p.get("em_weighted"))),
    Param("em_me", "Strategy: maximum efficiency (all losses)", True, "bool", visible=_em_losses),
    Param("em_cf", "Strategy: constant flux (CF) – i_d = 0", False, "bool", visible=_em_losses,
          help="Operation with i_d = 0 at every point (γ = 0, torque from i_q alone): no field weakening, so the map "
               "has its own, smaller envelope above base speed. EESM: the field current minimises the copper losses."),
    Param("em_operation", "Operation", "motor", "choice",
          (("motor", "Motor only (braking mirrored)"), ("both", "Motor and generator (both solved)")),
          visible=_effmap,
          help="<b>Motor and generator</b> also solves the generator half of the current plane (γ = 90° … 180° − "
               "γ<sub>min</sub>, i<sub>q</sub> &lt; 0): the efficiency map gets its generator part below the torque "
               "axis (braking torque, η = P<sub>el</sub>/P<sub>mech</sub>; in generating the resistance lowers the "
               "terminal voltage, so the envelope differs). About twice the loss-map solutions.<br><b>Motor</b>: the "
               "braking points of a load profile are taken from the motor operation mirrored at the d-axis (exact "
               "for rotors symmetric to the d-axis)."),
    Param("run_cycle_losses", "Drive-cycle losses (load profile)", False, "bool",
          help="The losses along the load profile of the Operating Point tab (drive cycle, duty type or imported "
               "profile): energies, cycle efficiency, losses over time – evaluated from the efficiency map, which is "
               "therefore ticked with it (greyed). No field run of its own."),
    Param("cl_strategy", "Evaluated with", "me", "choice",
          (("me", "Maximum efficiency"), ("mtpa", "MTPA"),
           ("weighted", "Weighted losses"), ("cf", "Constant flux")),
          visible=lambda p: bool(p.get("run_cycle_losses")),
          help="The efficiency map (operating strategy) every point of the load profile is looked up in; a strategy "
               "that is not ticked under Efficiency map falls back to maximum efficiency."),
    Param("run_demag", "Demagnetisation check (single current points)", False, "bool",
          visible=lambda p: p.get("type_id") in PM_TYPES,
          help="Checks the magnets at the load cases below – each a single current vector, fixed in the rotor frame and "
               "solved over the rotor positions: the demagnetised share of the magnet volume, safe or DEMAGNETISED, "
               "and the field in the magnets. Fast: only the cases are solved (no search for the critical current – "
               "that is the analysis <b>Critical current</b> below, which takes these solutions when both are "
               "ticked). The coercivity, the knee factor and the tolerance are evaluated live."),
    Param("demag_tol", "Tolerated demagnetised volume [%]", 1.0, minimum=0.0, maximum=50.0, step=0.1,
          visible=_demag_any,
          help="Share of the magnet volume that may pass the knee before a case counts as demagnetised; the critical "
               "current is where it is exceeded. Single elements at sharp magnet corners carry a local field peak of "
               "the FE model – 0 % judges by the single worst element. The shares of the check are evaluated live; "
               "the critical current is re-solved at the tolerance of the run (a new tolerance makes it "
               "stale). HESM: the field current end of the check is chosen at this tolerance (a new one makes the "
               "check stale too)."),
    Param("demag_oc", "Case: overcurrent −i_d = k_OC·Î_max", True, "bool", visible=_demag_any,
          help="Pure field-weakening current i<sub>d</sub> = −k<sub>OC</sub>·Î<sub>max</sub> (γ = 90°; Î<sub>max</sub>: "
               "Operating Point › Drive Limits): the classic design case, e.g. the overcurrent limit of the inverter."
               "<br><b>HESM</b>: every case runs at the more demagnetising end of the field current range "
               "I<sub>f,min</sub> … I<sub>f,max</sub> (Drive Limits): no load and this case are solved at both ends "
               "first (2 × the positions more). Which end is worse depends on the flux path: magnets in series "
               "with the field flux are demagnetised by the field current that weakens them, magnets in a parallel "
               "path can also be by the one that strengthens the air-gap flux – so both are solved."),
    Param("demag_k_oc", "Overcurrent factor k_OC", 2.0, minimum=0.1, maximum=20.0, step=0.1,
          visible=lambda p: _demag_any(p) and bool(p.get("demag_oc", True))),
    Param("demag_sc", "Case: three-phase short circuit (peak)", True, "bool",
          visible=lambda p: _demag_any(p) and _no_field(p),
          help="Active short circuit of the inverter at constant speed: the most demagnetising instant of the "
               "transient current is solved (peak of −i<sub>d</sub>, typically up to about twice the steady "
               "short-circuit current ψ<sub>PM</sub>/L<sub>d</sub>)."),
    Param("demag_sc_method", "Short-circuit current", "auto", "choice",
          (("auto", "Automatic – saturation (flux maps, or re-solved at the peak)"),
           ("maps", "Flux maps – transient with saturation"), ("linear", "Linear – ψ_PM, L_d, L_q (not conservative)"),
           ("manual", "Manual – factor k_SC·Î_max")),
          visible=_demag_sc,
          help="<b>Automatic</b>: the flux maps if they cover the whole transient (exact within them), else "
               "saturated characteristics from field solutions on the path of the short circuit – ψ<sub>d</sub>"
               "(i<sub>d</sub>) through no load, −k<sub>OC</sub>·Î<sub>max</sub>, the operating point before the fault "
               "and the "
               "peak "
               "itself (re-solved until the peak changes < 0.5 %), ψ<sub>q</sub>(i<sub>q</sub>) through q-axis "
               "solutions; within about ±2 % of a full flux-map simulation and independent of the other analyses. "
               "<b>Flux maps</b>: the transient dψ/dt = −R·i ± ω·ψ is integrated with ψ<sub>d</sub>(i<sub>d</sub>, "
               "i<sub>q</sub>), ψ<sub>q</sub> of the flux maps (saturation, cross coupling); beyond the maps the "
               "fluxes are continued linearly (not conservative – extend the map range k). <b>Linear</b>: constant "
               "L<sub>d</sub> (at −Î<sub>max</sub>), L<sub>q</sub>, ψ<sub>PM</sub> – ignores the saturation of the "
               "d-axis on the "
               "way to the peak and underestimates it for buried magnets (−25 … −36 % for an IPM): not "
               "conservative. <b>Manual</b>: i<sub>d</sub> = −k<sub>SC</sub>·Î<sub>max</sub>. Rotor eddy currents "
               "(damping) are "
               "neglected: conservative. The resistance is that of the winding temperature – a cold winding damps "
               "less (see the note in the results)."),
    Param("demag_k_sc", "Short-circuit factor k_SC", 2.0, minimum=0.1, maximum=20.0, step=0.1,
          visible=lambda p: _demag_sc(p) and p.get("demag_sc_method") == "manual"),
    Param("demag_prefault", "Operating point before the fault", "mtpa", "choice",
          (("mtpa", "Î_max at MTPA (load)"), ("noload", "No load"), ("custom", "Custom current and angle")),
          visible=lambda p: _demag_sc(p) and p.get("demag_sc_method") != "manual",
          help="The short circuit from load reaches a higher peak than from no load (the current before the fault "
               "adds to the transient). <b>Load</b>: the MTPA point at Î<sub>max</sub> (Operating Point › Drive "
               "Limits), not the operating point of the rotation."),
    Param("demag_pre_current", "Current before the fault Î_0 [A]", 50.0, minimum=0.0, maximum=1e6,
          visible=lambda p: _demag_sc(p) and p.get("demag_prefault") == "custom"
          and p.get("demag_sc_method") != "manual"),
    Param("demag_pre_gamma", "Angle before the fault γ_0 [° el.]", 30.0, minimum=-180.0, maximum=180.0,
          visible=lambda p: _demag_sc(p) and p.get("demag_prefault") == "custom"
          and p.get("demag_sc_method") != "manual"),
    Param("demag_sc_speed_mode", "Speed of the short circuit", "base", "choice",
          (("base", "Base speed (capped at n_max)"), ("manual", "Manual")),
          visible=lambda p: _demag_sc(p) and p.get("demag_sc_method") != "manual",
          help="<b>Base speed</b>: the speed at which the MTPA point at Î<sub>max</sub> reaches the voltage limit "
               "(U<sub>dc</sub>, "
               "star / delta, R<sub>s</sub>; fluxes from the flux maps, the current angle sweep of this run or – "
               "without them – a current angle sweep of the check itself) – "
               "the highest speed with full torque; n<sub>max</sub> if the base speed is higher (Î<sub>max</sub>, "
               "U<sub>dc</sub>, n<sub>max</sub>: Operating Point › Drive Limits). <b>Manual</b>: a "
               "speed of your own. The resistance damps the transient less at higher speed."),
    Param("demag_sc_speed", "Speed of the short circuit [rpm]", 3000.0, minimum=1.0, maximum=1e6,
          visible=lambda p: _demag_sc(p) and p.get("demag_sc_method") != "manual"
          and p.get("demag_sc_speed_mode", "base") == "manual"),
    Param("demag_own", "Case: custom operating point Î, γ", False, "bool", visible=_demag_any,
          help="A current vector of your own, i<sub>d</sub> = −Î·sin γ, i<sub>q</sub> = Î·cos γ (γ from the q-axis, "
               "positive = field weakening; peak phase current, fixed in the rotor frame), solved over the rotor "
               "positions like the other cases – e.g. a peak overload point or a fault current you know. The critical "
               "current is then also searched along its direction."),
    Param("demag_own_current", "Custom operating point Î [A]", 100.0, minimum=0.0, maximum=1e6, visible=_demag_own,
          help="Peak phase current of the custom operating point (with the current-density excitation of scripts: A/mm²)."),
    Param("demag_own_gamma", "Custom operating point γ [° el.]", 90.0, minimum=-180.0, maximum=180.0, step=5.0,
          visible=_demag_own,
          help="Current angle from the q-axis: 90° = pure −i<sub>d</sub> (field weakening), 0° = pure i<sub>q</sub>."),
    Param("demag_map", "Map: demagnetisation over the d-q plane", False, "bool", visible=_demag,
          help="Field solutions on a polar grid of current vectors (0 … k·Î<sub>max</sub> × γ = −90 … 90°, fixed in the "
               "rotor "
               "frame, over the rotor positions of the check): the demagnetised share of the magnet volume over the "
               "d-q plane and, per current angle, the current at which it exceeds the tolerance. Evaluated live."),
    Param("demag_map_k", "Map range k (current up to k·Î_max)", 3.0, minimum=0.2, maximum=20.0, step=0.1,
          visible=lambda p: _demag(p) and bool(p.get("demag_map"))),
    Param("demag_map_ni", "Map current levels (incl. 0)", 7, "int", minimum=2, maximum=41,
          visible=lambda p: _demag(p) and bool(p.get("demag_map"))),
    Param("demag_map_ng", "Map current angles γ = −90 … 90°", 13, "int", minimum=2, maximum=73,
          visible=lambda p: _demag(p) and bool(p.get("demag_map"))),
    Param("demag_scmap", "Map: short circuit over the efficiency map", False, "bool", visible=_sc_possible,
          help="For operating points of the efficiency map (its current vector at its speed): the three-phase short "
               "circuit from there and the field solution of its most demagnetising instant – the demagnetised share "
               "over speed and torque. Needs the loss maps (the efficiency map is run with it); the short-circuit "
               "model follows 'Short-circuit current' (flux maps, else the fluxes of the loss maps)."),
    Param("demag_scmap_strategy", "Operating strategy of the points", "me", "choice",
          (("me", "Maximum efficiency"), ("mtpa", "MTPA – minimum copper losses"), ("cf", "Constant flux – i_d = 0")),
          visible=lambda p: _sc_possible(p) and bool(p.get("demag_scmap"))),
    Param("demag_scmap_ns", "Speeds of the short-circuit map", 12, "int", minimum=2, maximum=60,
          visible=lambda p: _sc_possible(p) and bool(p.get("demag_scmap"))),
    Param("demag_scmap_nt", "Torques per speed (0 … envelope)", 8, "int", minimum=2, maximum=40,
          visible=lambda p: _sc_possible(p) and bool(p.get("demag_scmap"))),
    Param("demag_positions", "Rotor positions over one slot pitch", 6, "int", minimum=1, maximum=60,
          visible=_demag_any,
          help="Every case is solved at this many rotor positions over one slot pitch (current vector fixed in the "
               "rotor frame): the local field peaks at the magnet corners depend on the slot openings. 1 = only the "
               "rotor position of the Solver tab (fast). Per electrical period that is n·Q/p (6 over a slot pitch "
               "of the 54-slot / 6-pole machine ≙ 108 per period)."),
    Param("run_demag_crit", "Critical current of the magnets (re-solved, over the temperature)", False, "bool",
          visible=_demag_any,  # (an option of the Demagnetisation card: along its cases)
          help="The current along each load case of the <b>Demagnetisation check</b> card (overcurrent, short "
               "circuit, custom operating point; its tolerance and rotor positions) at which more than the tolerated share "
               "of the magnet volume is demagnetised: the case is re-solved at the estimate until a "
               "solution lies within 1 % of the critical current (a linear extrapolation from no load is off by up to "
               "80 % for a saturating rotor), then over the magnet temperature until solutions bracket the curve "
               "within ×1.5. Warns when the drive current limit Î<sub>max</sub> lies above the critical current of "
               "the overcurrent case. It takes the solutions of the check (an option of its card: it runs only with "
               "the check ticked). Needs the coercivity data of the Materials tab (a new grade, H<sub>cJ</sub>, "
               "knee factor or tolerance makes it stale). HESM: at the field current end the check chooses."),
    Param("run_mech", "Mechanics: centrifugal stresses in the rotor", False, "bool",
          help="Stresses and deformation of the rotor lamination (and magnets, field winding, wedges, sleeve, shaft) "
               "under the centrifugal load: 2D plane stress, linear elastic, one pole pitch with cyclic symmetry. The "
               "rotor is meshed like the field model. The shaft–hub joint is a free "
               "bore unless set otherwise (Materials › Shaft). Solved once – stresses scale with n² (plus the "
               "pre-stress of interference fits), so speed, overspeed and the strengths of lamination, sleeve and "
               "wedges update live. Every part with a safety factor below 1 is flagged in the results."),
    Param("mech_mesh", "Mechanical mesh (element size in the lamination)", "normal", "choice",
          (("coarse", "Coarse – 0.25 mm"), ("normal", "Normal – 0.125 mm"), ("fine", "Fine – 0.0625 mm")),
          visible=lambda p: bool(p.get("run_mech")),
          help="Thin bridges and the corner radii of the cut-outs (Rotor › r_c) need several elements across them "
               "for accurate peak stresses: about 4 elements across a bridge or a radius – 'Normal' suits bridges "
               "down to 0.5 mm and radii down to about 0.25 mm, 'Fine' smaller ones (more elements: slower)."),
    Param("mech_rotor", "Rotor (double-rotor machines)", "inner", "choice",
          (("inner", "Inner rotor"), ("outer", "Outer rotor")),
          visible=lambda p: bool(p.get("run_mech")) and str(p.get("type_id", "")).startswith("double_"),
          help="The mechanical model covers one rotor; run it again with the other one selected."),
    Param("mech_overspeed", "Overspeed factor (stresses at k·n_max)", 1.2, minimum=1.0, maximum=3.0, step=0.05,
          visible=lambda p: bool(p.get("run_mech"))),
    # simulation model (Simulink): flux maps of its own on the i_d × i_q grid, the models ticked are built from them
    Param("run_simmodel", "Simulation model (Simulink)", False, "bool",
          help="Flux maps of its own on an i<sub>d</sub> × i<sub>q</sub> grid (independent of the flux maps above), "
               "written as lookup tables with a MATLAB script that builds the ticked Simulink models – into the "
               "folder chosen below, after the run (with MATLAB found: the .slx is built in the background)."),
    Param("sim_fund_dl", "Fundamental – differential inductances", True, "bool", visible=_sim_ticked,
          help="dq model with the currents as states: ψ(i<sub>d</sub>, i<sub>q</sub>) and the differential "
               "inductances L<sub>dd</sub>, L<sub>dq</sub>, L<sub>qd</sub>, L<sub>qq</sub> (∂ψ/∂i from the splines of "
               "the maps); torque 3/2·p·(ψ<sub>d</sub>i<sub>q</sub> − ψ<sub>q</sub>i<sub>d</sub>)."),
    Param("sim_fund_if", "Fundamental – inverse flux", False, "bool", visible=_sim_ticked,
          help="dq model with the fluxes as states and the inverse maps i(ψ<sub>d</sub>, ψ<sub>q</sub>) on a regular "
               "flux grid: every grid point inverted exactly (Newton on the splines of the maps), the points "
               "outside the current range on the maps continued with their edge inductance; torque "
               "3/2·p·(ψ<sub>d</sub>i<sub>q</sub> − ψ<sub>q</sub>i<sub>d</sub>). EESM: with the field "
               "voltage equation (state ψ<sub>f</sub>, input u<sub>f</sub>)."),
    Param("sim_harm_dl", "Spatial harmonics – differential inductances", False, "bool", visible=_sim_ticked,
          help="As the fundamental model, with every table over the electrical rotor angle too (ψ, L, ∂ψ/∂θ and the "
               "FE torque with cogging and ripple): the maps are solved at every rotor position of one period."),
    Param("sim_harm_if", "Spatial harmonics – inverse flux", False, "bool", visible=_sim_ticked,
          help="As the fundamental inverse-flux model, inverted at every rotor position: i(ψ, θ) and the FE torque over "
               "(ψ, θ)."),
    Param("sim_rotor", "Fundamental maps", "period", "choice",
          (("period", "Averaged over one period"), ("fixed", "One rotor position (θ_el = 0)")),
          visible=lambda p: _sim_ticked(p) and not _sim_harmonics(p),
          help="<b>Averaged</b>: every grid point is rotated over one period (60° el. where the winding and the rotor "
               "give the 1/6-period symmetry, else 360° el.), the fundamental tables are the mean – free of the "
               "slotting of a single position. <b>One rotor position</b>: one solution per point with the d-axis on "
               "the phase-A axis. With a spatial-harmonics model ticked the maps are always solved over a period."),
    Param("sim_steps_per_60", "Positions per 60° el.", 6, "int", minimum=1, maximum=60,
          visible=lambda p: _sim_ticked(p) and _sim_period(p),
          help="Rotor positions of the period (also the θ steps of the spatial-harmonics tables)."),
    Param("sim_nd", "Points along i_d = −k·Î_max … k·Î_max", 15, "int", minimum=3, maximum=81, visible=_sim_ticked),
    Param("sim_nq", "Points along i_q = 0 … k·Î_max", 8, "int", minimum=2, maximum=41, visible=_sim_ticked),
    Param("sim_range", "Map range k (current up to k·Î_max)", 1.5, minimum=0.1, maximum=5.0, step=0.1,
          visible=_sim_ticked,
          help="The tables reach k·Î<sub>max</sub> (Operating Point › Drive Limits) – larger than the drive's limit "
               "for overload and fault cases (active short circuit)."),
    Param("sim_mirror", "Mirror to i_q < 0 (rotor and stator symmetric about the d-axis)", True, "bool",
          visible=_sim_ticked,
          help="The tables are extended to i<sub>q</sub> = −k·Î<sub>max</sub> by symmetry instead of being solved: "
               "ψ<sub>d</sub>(i<sub>d</sub>, −i<sub>q</sub>, θ) = ψ<sub>d</sub>(i<sub>d</sub>, i<sub>q</sub>, −θ), "
               "ψ<sub>q</sub>(i<sub>d</sub>, −i<sub>q</sub>, θ) = −ψ<sub>q</sub>(i<sub>d</sub>, i<sub>q</sub>, −θ), "
               "T likewise −T. Exact where the machine is symmetric about the d-axis (θ measured from the phase-A "
               "axis), else an approximation."),
    Param("sim_nf", "Field current levels i_f = k_f·I_f,min … k_f·I_f,max", 5, "int", minimum=2, maximum=30,
          visible=lambda p: _sim_ticked(p) and _field(p)),
    Param("sim_range_f", "Field range k_f (field current up to k_f·I_f,max)", 1.0, minimum=0.1, maximum=5.0,
          step=0.1, visible=lambda p: _sim_ticked(p) and _field(p),
          help="The field levels of the tables span k<sub>f</sub>·I<sub>f,min</sub> … k<sub>f</sub>·I<sub>f,max</sub> "
               "(Operating Point › Drive Limits), set apart from the stator range k – e.g. k<sub>f</sub> = 1 for "
               "the converter's field current limit with a stator range beyond Î<sub>max</sub>."),
    Param("sim_refine", "Table refinement: subdivisions per current interval", 4, "int", minimum=1, maximum=10,
          visible=lambda p: _sim_ticked(p) and _sim_dl(p),
          help="The differential-inductance models look ψ and L up linearly between the table points – and a linearly "
               "interpolated L is not the derivative of the linearly interpolated ψ. With n &gt; 1 every interval of "
               "i<sub>d</sub>, i<sub>q</sub> (and the field levels) is split into n parts and the tables are filled "
               "from the interpolation of the maps (bicubic spline, PCHIP along i<sub>f</sub>) with its exact "
               "derivatives: ψ and L from one smooth surface, the lookup error falls with 1/n². No new field solutions; "
               "the tables grow by about n² (n³ with a field winding; the export notes give their size). "
               "The inverse maps are unaffected. 4 reaches the accuracy of the spline itself; with a field winding "
               "and the spatial-harmonics model 2 keeps the tables small."),
    Param("sim_refine_th", "Table refinement: subdivisions per rotor-position interval", 4, "int", minimum=1,
          maximum=10, visible=lambda p: _sim_ticked(p) and bool(p.get("sim_harm_dl")),
          help="As above along the rotor position of the spatial-harmonics diff-L model: the periodic cubic spline "
               "through the solved positions (∂ψ/∂θ its derivative) on n times as many positions."),
    Param("sim_npsi", "Inverse maps: points per flux axis", 40, "int", minimum=5, maximum=201,
          visible=lambda p: _sim_ticked(p) and _sim_inverse(p),
          help="The regular flux grid of the inverse maps i(ψ): this many points from the smallest to the largest "
               "flux of the maps along every axis (ψ<sub>d</sub>, ψ<sub>q</sub> and, with the field voltage "
               "equation, ψ<sub>f</sub>)."),
    Param("sim_inv_pca", "Inverse maps: flux grid in the principal axes (PCA)", False, "bool",
          visible=lambda p: _sim_ticked(p) and _sim_inverse(p) and _field(p),
          help="The rectangular (ψ<sub>d</sub>, ψ<sub>q</sub>, ψ<sub>f</sub>) grid lies mostly outside the maps "
               "(ψ<sub>d</sub> and ψ<sub>f</sub> are coupled through the mutual inductance). Ticked, the grid is laid "
               "in the principal axes of the (ψ<sub>d</sub>, ψ<sub>f</sub>) values of the maps (PCA, ψ<sub>q</sub> "
               "unchanged): z = Vᵀ·(ψ − c), an exact change of coordinates – the model transforms its flux state the "
               "same way before the lookup (tf_lut.inv_V, tf_lut.inv_c)."),
    Param("sim_matlab", "Build the .slx with MATLAB (background)", True, "bool", visible=_sim_ticked,
          help="After the run, the build script runs with <tt>matlab -batch</tt> in the background (if MATLAB is "
               "found); otherwise run it in MATLAB yourself."),
)

_ANALYSIS_HELP = {
    "run_static": "One magnetostatic solution at the rotor position and current of the Solver / Operating Point tabs: "
                  "torque, flux linkages, air-gap field and the |B| field plot.",
    "run_rotation": "The rotor turns over 1/6 or a full electrical period while the stator currents advance "
                    "with it (multistatic, one solution per position): torque ripple, flux linkages, induced "
                    "voltage and the animated field. Over a full electrical period also the losses (copper, iron, "
                    "magnets, sleeve, wedges) – losses are only calculated for a full rotation.",
    "rotation_span": "1/6 period is enough for torque and flux linkages of symmetric windings (the rest follows "
                     "from symmetry). A full period also gives the losses – stator and rotor copper, iron (stator "
                     "teeth, stator yoke, rotor; Bertotti, loss data of the Materials tab) and the eddy currents in "
                     "magnets, sleeve and wedges – and is needed for asymmetric machines. Losses are evaluated "
                     "without a new run when the speed, the loss data or the segmentation change.",
    "steps_per_60": "Rotor positions per 60° electrical; more positions resolve the torque ripple and slot "
                    "harmonics better (each position is one field solution). At least 4 per slot pitch (4·Q/p per "
                    "period) are needed for the torque ripple and the magnet and rotor-iron losses: the default 12 is "
                    "raised to it for machines with more than 18 slots per pole pair. Per electrical period: × 6 "
                    "(12 → 72; a full period of a half-wave symmetric machine solves half of them).",
    "run_open_circuit": "The rotor turns without stator current (EESM: only the field winding carries its current, "
                        "the set I_f): cogging torque, no-load flux linkages, the no-load induced voltage (back-EMF, "
                        "line-to-line by the star / delta connection, harmonics) and the animated no-load field.",
    "oc_span": "A full period gives the complete back-EMF waveform and its harmonics; 1/6 period is enough for the "
               "cogging torque of symmetric machines (the flux linkages are reconstructed by symmetry).",
    "oc_steps_per_60": "Rotor positions per 60° electrical; the cogging torque needs a fine resolution of the slot "
                       "pitch (each position is one field solution). Per electrical period: × 6 (24 → 144).",
    "run_fluxmap": "ψ_d, ψ_q and torque over a grid of currents (γ = −90 … 90°) at a fixed rotor position or "
                   "averaged over 1/6 or a full rotation: inductances, MTPA – and the torque–speed estimate uses "
                   "them whenever they are ticked.",
    "run_torque_speed": "Maximum torque and power over speed, from 0 to n_max, within the current limit Î_max and the "
                        "voltage limit (U_dc/√3 in star, U_dc in delta), with MTPA below base speed and field "
                        "weakening (MTPV) above it; EESM and HESM with the field current I_f,min … I_f,max (a HESM may "
                        "have I_f,min < 0). Î_max, I_f,max, U_dc "
                        "and n_max: Operating Point › Drive Limits (not the current of the operating point).",
    "ts_gamma_min": "Smallest current angle of the fast sweep (γ from the q-axis, positive = field weakening, "
                    "i_d < 0). 0° = pure i_q. Negative angles (i_d > 0) only for special cases.",
    "ts_gamma_max": "Largest current angle of the fast sweep; 90° = pure −i_d (deepest field weakening). A smaller "
                    "value saves solutions but limits the field-weakening range the estimate can use.",
    "ts_gamma_steps": "Current angles of the fast sweep between γ_min and γ_max at Î_max (Drive Limits), end points "
                      "included (plus one no-load solution).",
    "map_nd": "Grid points along i_d from −k·Î_max to k·Î_max (Cartesian grid; i_d = 0 is always added).",
    "map_steps_per_60": "Rotor positions per 60° electrical of the averaging rotation (each one field solution per "
                        "grid point). A full rotation: × 6 per electrical period.",
    "map_nq": "Grid points along i_q (Cartesian grid).",
    "map_ni": "Current magnitudes of the polar grid, from 0 to k·Î_max (Drive Limits).",
    "map_ng": "Current angles of the polar grid between −90° and 90° el.",
    "run_effmap": "Loss maps over current magnitude and angle (each point rotated over one electrical period), "
                  "then the efficiency map over speed and torque for the ticked operating strategies.",
    "em_ni": "Current magnitudes of the loss map, from 0 to Î_max (Drive Limits).",
    "em_ng": "Current angles of the loss map from γ_min to 90° el.",
    "em_nf": "Field current levels of the loss map over I_f,min … I_f,max (Drive Limits; 1 = only I_f,max).",
    "em_k_rotor": "Weight of the rotor losses in the weighted strategy (> 1 shifts losses into the stator).",
    "em_me": "Operating point with the smallest total loss (copper, iron, magnets, field) for every speed and torque.",
    "mech_overspeed": "The stresses are shown at k·n_max (overspeed test, n_max: Operating Point › Drive Limits); the "
                      "safety factor refers to this speed.",
}
ANALYSIS_PARAMS = tuple(replace(q, help=q.help or _ANALYSIS_HELP.get(q.key, "")) for q in ANALYSIS_PARAMS)
from ..thermal.params import THERMAL_ANALYSIS_KEYS, THERMAL_ANALYSIS_PARAMS  # noqa: E402 (the Thermal card)

ANALYSIS_PARAMS = (*ANALYSIS_PARAMS, *THERMAL_ANALYSIS_PARAMS)

# The Analyses tab as cards: (analysis, run tick or None, its settings)
ANALYSIS_GROUPS: tuple[tuple[str, str | None, tuple[str, ...]], ...] = (
    # ("static", "run_static", ()),  # single position: taken out of the GUI (scripts: run_static / run("static"))
    ("rotation", "run_rotation", ("rotation_span", "steps_per_60")),
    ("open_circuit", "run_open_circuit", ("oc_span", "oc_steps_per_60")),
    ("fluxmap", "run_fluxmap", ("map_rotor", "map_steps_per_60", "map_grid", "map_resolution", "map_spacing", "map_add_i", "map_add_f", "map_nd", "map_nq", "map_ni", "map_ng", "map_nf",
                                "map_range")),
    ("torque_speed", "run_torque_speed", ("torque_speed_method", "ts_strategy", "ts_gamma_min", "ts_gamma_max", "ts_gamma_steps")),
    ("effmap", "run_effmap", ("em_resolution", "em_flux_positions", "em_spacing", "em_ni", "em_ng", "em_nf", "em_add_i", "em_add_f", "em_positions", "em_gamma_min",
                              "em_mtpa", "em_weighted", "em_k_rotor", "em_me", "em_cf", "em_operation")),
    ("load_profile", "run_cycle_losses", ("cl_strategy",)),  # evaluated from the efficiency map (no FEMM run)
    # the tolerance and the rotor positions first: they apply to every case and map (the tolerance is evaluated
    # live); the load cases, the tolerance and the positions are shared with the critical current (its tick in this
    # card, after the cases it follows); the maps are checks at many single current points: part of the check
    ("demag", "run_demag", ("demag_tol", "demag_positions", "demag_oc", "demag_k_oc", "demag_sc", "demag_sc_method",
                            "demag_k_sc", "demag_prefault", "demag_pre_current", "demag_pre_gamma",
                            "demag_sc_speed_mode", "demag_sc_speed", "demag_own", "demag_own_current",
                            "demag_own_gamma", "run_demag_crit", "demag_map", "demag_map_k", "demag_map_ni",
                            "demag_map_ng", "demag_scmap", "demag_scmap_strategy", "demag_scmap_ns", "demag_scmap_nt")),
    ("mechanics", "run_mech", ("mech_mesh", "mech_rotor", "mech_overspeed")),
    # the temperatures: the cross-section mesh is a FEMM part of its own (hybrid); the rest is evaluated live
    ("thermal", "run_thermal", tuple(k for k in THERMAL_ANALYSIS_KEYS if k != "run_thermal")),
    ("simmodel", "run_simmodel", ("sim_fund_dl", "sim_fund_if", "sim_harm_dl", "sim_harm_if", "sim_rotor",
                                  "sim_steps_per_60", "sim_nd", "sim_nq", "sim_range", "sim_mirror", "sim_nf", "sim_range_f",
                                  "sim_refine", "sim_refine_th", "sim_npsi", "sim_inv_pca", "sim_matlab")),
)


def ac_settings_of(values: dict) -> dict:
    """The settings of the AC losses of the stator winding (Windings tab, one method for every analysis) in plain
    form, per analysis: the rotation and the open circuit take the method itself, the loss maps A or B (B for B+ and C,
    which need own runs at one speed)."""
    method = _ac_method(values)
    return {"method": method, "rotation": method, "open_circuit": method,
            "source": values.get("ac_source", "femm"),
            "map_method": method if method in ("off", "hybrid", "submodel") else "submodel",
            "map_freqs": int(values.get("ac_map_freqs", 16)), "calibration": values.get("ac_calibration", "off"),
            "paths": values.get("ac_paths", "equivalent"),
            "strands": values.get("ac_strands", "transposed"),
            "samples": int(values.get("ac_samples", 96)), "per_delta": float(values.get("ac_per_delta", 2.0)),
            "mesh_order": float(values.get("ac_mesh_order", 13.0))}


def efficiency_strategies(values: dict) -> tuple[str, ...]:
    """Operating strategies ticked in the Analyses tab (keys of ``efficiency.STRATEGIES``). Loss shifting between
    stator and rotor (weighted) only for machines with a field winding (EESM, HESM) – ``values["type_id"]``."""
    if _em_flux_only(values):  # Ultra fast: no losses – MTPA (minimum copper losses) only, whatever is ticked
        return ("mtpa",)
    defaults = {"mtpa": True, "weighted": False, "me": True, "cf": False}
    shifting = "type_id" not in values or _field(values)
    return tuple(s for s, key in (("mtpa", "em_mtpa"), ("weighted", "em_weighted"), ("me", "em_me"), ("cf", "em_cf"))
                 if values.get(key, defaults[s]) and (s != "weighted" or shifting))


def torque_speed_source(values: dict) -> str:
    """Basis of the torque–speed estimate: "angle_sweep" (fast, without flux maps) or "fluxmap"."""
    return "fluxmap" if _maps_ticked(values) or _ts_method(values) != "fast" else "angle_sweep"


def rotation_span_el(values: dict) -> float:
    """Electrical span of the rotation [°]: 60 (1/6 period, needs the symmetries – of the machine and of the current
    waveform of the operating point, ``op_wave_sixth``) or 360. The thermal operating point (Thermal card) needs the
    losses of the rotation: with it ticked the rotation runs over the full period."""
    mt = MACHINE_TYPES.get(values.get("type_id", ""))
    half_wave = ((mt is None or mt.antiperiodic) and bool(values.get("sixth_period", True))
                 and bool(values.get("op_wave_sixth", True)))
    return 360.0 if values.get("rotation_span") == "full" or not half_wave or thermal_needs_losses(values) else 60.0


def thermal_needs_losses(values: dict) -> bool:
    """The thermal operating point is ticked (it takes the losses of the rotation over the full period)."""
    return bool(values.get("run_thermal")) and bool(values.get("th_op", True))


def losses_ticked(values: dict) -> bool:
    """Whether the losses are evaluated: a rotation over a full electrical period (losses need the whole period)."""
    return bool(values.get("run_rotation")) and rotation_span_el(values) > 359


def analysis_plan(values: dict) -> dict:
    """What a run does, resolved from the Analyses tab (dependencies included)."""
    fluxmap = _fluxmap(values)
    angle_sweep = _ts_fast(values)
    n_gamma = int(values.get("ts_gamma_steps", 10))
    rotation = bool(values.get("run_rotation"))
    # the 1/6-period reconstruction needs alternating poles (not consequent pole) and a winding that maps onto
    # itself with the phases permuted (``model.sixth_period``, passed by the caller as "sixth_period")
    mt = MACHINE_TYPES.get(values.get("type_id", ""))
    half_wave = (mt is None or mt.antiperiodic) and bool(values.get("sixth_period", True))
    span = rotation_span_el(values)
    own = _ts_own_maps(values)  # the torque–speed estimate's own maps: its preset and rotor position, k = 1
    res = TS_MAP_RESOLUTION[_ts_method(values)] if own else values.get("map_resolution", "fast")
    grid = _map_grid(values)
    nd, nq = DQ_RESOLUTION.get(res, (int(values.get("map_nd", 9)), int(values.get("map_nq", 7))))
    ni, ng = POLAR_RESOLUTION.get(res, (int(values.get("map_ni", 6)), int(values.get("map_ng", 13))))
    lo = field_range(values)[0] if _field(values) else 0.0  # the field current range lo … 1 of I_f,max
    nf = int(FIELD_RESOLUTION.get(res, int(values.get("map_nf", 5)))) if _field(values) else 1
    field_levels = field_fractions(nf, lo, res in FIELD_RESOLUTION)
    nf = 1 if field_levels is None else len(field_levels)
    k = 1.0 if own else float(values.get("map_range", 1.0))
    id_fractions = np.unique(np.append(np.linspace(-k, k, nd), 0.0))  # i_d = 0 (no-load flux) always on the grid
    # half-wave symmetric field (``model.half_wave``, passed by the caller as "half_wave"): a full period is
    # solved over its first half, the second half follows by symmetry (even number of positions only)
    half = bool(values.get("half_wave"))
    solved = lambda n: n // 2 if half and n % 2 == 0 else n
    map_rotor = TS_MAP_ROTOR[_ts_method(values)] if own else values.get("map_rotor", "fixed")
    map_span = MAP_ROTOR_SPAN.get(map_rotor, 0.0)
    map_steps = TS_MAP_STEPS_PER_60 if own else int(values.get("map_steps_per_60", 6))
    n_pos = 1 if map_span == 0 else max(1, round(map_steps * map_span / 60))
    n_pos = solved(n_pos) if map_span > 359 else n_pos
    n_map = (len(id_fractions) * nq if grid == "dq" else (ni - 1) * ng + 1) * nf * n_pos if fluxmap else 0
    em_raised, rot_steps, res_notes = resolution_for_slots(values)  # the slot-harmonic rule (Q/p of the machine)
    steps_60 = rot_steps or int(values.get("steps_per_60", ROTATION_STEPS_DEFAULT))
    n_rot = round(steps_60 * span / 60) if rotation else 0
    # (the second half by symmetry also needs a half-wave symmetric current waveform of the operating point)
    n_rot = (solved(n_rot) if values.get("op_wave_half", True) else n_rot) if span > 359 else n_rot
    oc = bool(values.get("run_open_circuit"))
    oc_span = 360.0 if values.get("oc_span", "full") == "full" or not half_wave else 60.0
    oc_steps = int(values.get("oc_steps_per_60", 24))
    n_oc = round(oc_steps * oc_span / 60) if oc else 0
    n_oc = solved(n_oc) if oc_span > 359 else n_oc
    demag = _demag(values)
    demag_sc = _demag_sc(values)  # no short circuit with a field winding (HESM)
    demag_scmap = _sc_possible(values) and bool(values.get("demag_scmap"))
    em = _effmap(values) or demag_scmap  # the short-circuit map takes the operating points of the efficiency map
    em_res = values.get("em_resolution", DEFAULT_EFFMAP_RESOLUTION)
    e_ni, e_ng, e_nf, e_pos = EFFMAP_RESOLUTION.get(em_res, (int(values.get("em_ni", 5)), int(values.get("em_ng", 8)),
                                                               int(values.get("em_nf", 3)),
                                                               int(values.get("em_positions", 24))))
    e_pos = em_raised or e_pos
    if em_res in EFFMAP_FLUX_ONLY:
        e_pos = max(1, int(values.get("em_flux_positions", 1)))
    preset = em_res if em_res in EFFMAP_RESOLUTION else False
    em_levels = effmap_field_fractions(e_nf, lo, preset) if _field(values) else None
    em_currents = effmap_current_fractions(e_ni, preset)
    e_ni = len(em_currents)
    e_nf = 1 if em_levels is None else len(em_levels)
    # adaptive: the even levels plus extra levels placed by the probes of the run (femm.adaptive)
    em_adaptive = None
    if em and values.get("em_spacing", "even") == "adaptive":
        a_i, a_f = EFFMAP_ADAPTIVE_EXTRA.get(em_res, (int(values.get("em_add_i", 1)),
                                                      int(values.get("em_add_f", 2))))
        a_f = a_f if e_nf > 1 else 0
        em_adaptive = {"grid": "polar", "k": 1.0, "add_i": a_i, "add_f": a_f, "field_range": (lo, 1.0)}
        e_ni, e_nf = e_ni + a_i, e_nf + a_f
    g_min = float(values.get("em_gamma_min", -30.0))
    if em_res in EFFMAP_RESOLUTION:  # the presets keep their angle step (90°/(n − 1)) over the range γ_min … 90°
        e_ng = round((90.0 - g_min) / (90.0 / (e_ng - 1))) + 1
    em_gammas = np.linspace(g_min, 90.0, e_ng)
    if _effmap(values) and values.get("em_operation") == "both":  # the generator half: γ = 90 … 180° − γ_min
        em_gammas = np.concatenate([em_gammas, 180.0 - em_gammas[-2::-1]])
    e_ng = len(em_gammas)
    n_em = ((e_ni - 1) * e_ng + 1) * e_nf * (e_pos if em_res in EFFMAP_FLUX_ONLY else solved(e_pos)) if em else 0
    map_adaptive = None
    if fluxmap and _maps_ticked(values) and values.get("map_spacing", "even") == "adaptive":
        a_i, a_f = ADAPTIVE_EXTRA.get(res, (int(values.get("map_add_i", 1)), int(values.get("map_add_f", 2))))
        a_f = a_f if nf > 1 else 0
        map_adaptive = {"grid": grid, "k": k, "add_i": a_i, "add_f": a_f, "field_range": (lo, 1.0)}
        n_map = ((len(id_fractions) + a_i) * (nq + a_i) if grid == "dq" else (ni + a_i - 1) * ng + 1) * (
            nf + a_f) * n_pos
    n_demag_pos = int(values.get("demag_positions", 6))
    # the load cases (check and critical current): no load + overcurrent over the positions, one q-axis solution, the
    # short circuit and the own current point over the positions; estimated: the saturated short circuit (two more
    # q-axis solutions, the operating point before the fault and about two solutions at the peak over the positions).
    # The critical current: about two re-solved solutions at the magnet temperature and seven for the curve over the
    # temperature per checked case, plus the cases themselves when the check does not run with it
    demag_crit = _demag_crit(values)
    demag_own = _demag_own(values)
    sc_sat = demag_sc and values.get("demag_sc_method", "auto") in ("auto", "maps")
    n_checks = int(bool(values.get("demag_oc", True))) + int(demag_sc) + int(demag_own)
    # HESM: the field current of the check is the more demagnetising end of the range I_f,min … I_f,max – no load and
    # the overcurrent (without it: no load) are solved at both ends first
    demag_ends = (lo, 1.0) if _hesm(values) else None
    n_screen = (n_demag_pos * (1 + int(bool(values.get("demag_oc", True))))) if demag_ends else 0
    n_cases = (2 * n_demag_pos + 1 + (n_demag_pos if demag_sc else 0) + ((2 + 2 * n_demag_pos) if sc_sat else 0)
               + (n_demag_pos if demag_own else 0) + n_screen)
    n_demag = n_cases if demag else 0
    n_crit = (9 * n_demag_pos * n_checks + (0 if demag else n_cases)) if demag_crit else 0
    demag_map = demag and bool(values.get("demag_map"))
    d_ni, d_ng = int(values.get("demag_map_ni", 7)), int(values.get("demag_map_ng", 13))
    n_dmap = ((d_ni - 1) * d_ng + 1) * n_demag_pos if demag_map else 0
    d_ns, d_nt = int(values.get("demag_scmap_ns", 12)), int(values.get("demag_scmap_nt", 8))
    n_scmap = d_ns * d_nt * n_demag_pos if demag_scmap else 0  # at most (cells without operating point drop out)
    # simulation model: its own i_d × i_q maps (i_q ≥ 0; i_q < 0 by symmetry in the export), solved at θ_el = 0 or
    # over one period from θ_el = 0 – 60° el. with the 1/6-period symmetry (the dq values repeat), else 360° el.
    # (a half-wave symmetric field: its first half solved)
    sim = bool(values.get("run_simmodel"))
    sim_k = float(values.get("sim_range", 1.5))
    sim_nd, sim_nq = int(values.get("sim_nd", 15)), int(values.get("sim_nq", 8))
    sim_id = np.unique(np.append(np.linspace(-sim_k, sim_k, sim_nd), 0.0))
    sim_iq = np.linspace(0.0, sim_k, sim_nq)
    sim_span = (60.0 if half_wave else 360.0) if _sim_period(values) else 0.0  # (half_wave: the 1/6 symmetry)
    sim_steps = int(values.get("sim_steps_per_60", 6))
    sim_pos = 1 if sim_span == 0 else max(1, round(sim_steps * sim_span / 60))
    sim_pos = solved(sim_pos) if sim_span > 359 else sim_pos
    sim_levels = field_fractions(int(values.get("sim_nf", 5)), lo, False) if _field(values) else None
    if sim_levels is not None:  # the field range of the simulation model: k_f·I_f,min … k_f·I_f,max
        sim_levels = sim_levels * float(values.get("sim_range_f", 1.0) or 1.0)
    n_sim = len(sim_id) * sim_nq * (1 if sim_levels is None else len(sim_levels)) * sim_pos if sim else 0
    ks = max(1, int(values.get("skew_slices", 1) or 1))  # a skewed rotor: every solution once per slice
    n_rot, n_oc, n_map, n_em, n_demag, n_crit, n_dmap, n_scmap, n_sim = (
        ks * x for x in (n_rot, n_oc, n_map, n_em, n_demag, n_crit, n_dmap, n_scmap, n_sim))
    from .adaptive import probe_count  # the probes of adaptive levels (unskewed: the placement only)

    n_map += probe_count({"fluxmap_adaptive": map_adaptive}, "fluxmap")
    n_em_base = n_em
    n_em += probe_count({"effmap_adaptive": em_adaptive}, "effmap")
    # coupling both ways (Thermal card): the loss maps once more at T_mag − ΔT and T_mag + ΔT (PM machines)
    em_temps = bool(em and _thermal_full(values))
    n_em_temps = 2 * n_em_base if em_temps else 0
    # AC losses of the stator winding: an option of the rotation, the open circuit and the efficiency map. From the
    # FEMM solutions of the analysis (no solutions of their own: one evaluation per part), or own field solutions
    # (per part, once per skew slice); B+ and C always solve their own
    ac_settings = ac_settings_of(values)
    ac_rot = rotation and ac_settings["rotation"] != "off"
    ac_oc = oc and ac_settings["open_circuit"] != "off"
    # (Ultra fast: no losses, no AC map either)
    ac_map = _effmap(values) and ac_settings["map_method"] != "off" and em_res not in EFFMAP_FLUX_ONLY
    ac_n = solved(int(ac_settings["samples"]))
    femm = ac_settings["source"] == "femm"

    def ac_count(method: str, full: bool) -> int:
        if method in ("hybrid", "submodel") and femm and full:
            return 1
        return ks * ac_n * {"hybrid": 1, "submodel": 1, "iterated": 4, "transient": 8}.get(method, 1)

    ac_cal = 0 if ac_settings["calibration"] == "off" else 6 * ac_n * (4 if ac_settings["calibration"] == "iterated"
                                                                         else 8) + 6 * ac_n
    n_ac_rot = ac_count(ac_settings["rotation"], span > 359) if ac_rot else 0
    n_ac_oc = ac_count(ac_settings["open_circuit"], oc_span > 359) if ac_oc else 0
    n_ac_map = ((1 if femm else ks * ((e_ni - 1) * e_ng + 1) * e_nf * ac_n) + ac_cal) if ac_map else 0
    # HESM, or a range not starting at 0: one sweep per field level (EESM with 0 … I_f,max: at I_f,max as before)
    ts_fields = field_fractions(TS_FAST_FIELD_LEVELS, lo) if _hesm(values) or (_field(values) and lo) else None
    n_sweep = ks * (n_gamma + 1) * (len(ts_fields) if ts_fields is not None else 1) if angle_sweep else 0
    return {
        "static": bool(values.get("run_static")),
        "rotation": rotation,
        "span_el": span,
        # the full period only because the thermal operating point takes its losses (1/6 period chosen)
        "span_thermal": bool(rotation and span > 359 and values.get("rotation_span") != "full"
                             and thermal_needs_losses(values) and half_wave),
        "steps_per_60": steps_60,
        "speed_rpm": float(values.get("speed_rpm", 3000.0)),
        "open_circuit": oc,
        "oc_span_el": oc_span,
        "oc_steps_per_60": oc_steps,
        "fluxmap": fluxmap,
        "id_fractions": id_fractions,
        "iq_fractions": np.linspace(0.0, k, nq),
        "map_grid": grid,
        "current_fractions": np.linspace(0.0, k, ni),
        "map_gammas": np.linspace(-90.0, 90.0, ng),
        "map_span_el": map_span,  # 0: fixed rotor position, else averaged over this rotation [° el.]
        "map_steps_per_60": map_steps,
        "map_positions": n_pos,  # solved positions per grid point
        "field_fractions": field_levels,  # i_f / I_f,max over I_f,min … I_f,max
        "angle_sweep": angle_sweep,
        "ts_field_fractions": ts_fields,  # HESM: field levels of the fast sweep (None: I_f,max only)
        "field_range": (lo, 1.0),  # i_f / I_f,max of the maps: I_f,min … I_f,max
        "gammas": np.linspace(*sorted((float(values.get("ts_gamma_min", 0.0)),
                                        float(values.get("ts_gamma_max", 90.0)))), n_gamma),
        "losses": rotation and span > 359,  # losses: only from a full-period rotation
        "torque_speed": bool(values.get("run_torque_speed")),
        "torque_speed_source": "angle_sweep" if angle_sweep else "fluxmap",
        "effmap": em,
        "effmap_temps": em_temps,  # the loss maps at the magnet temperatures T_mag ± ΔT (coupling both ways)
        "effmap_temps_dt": float(values.get("th_full_dt", 40.0)),
        "em_current_fractions": em_currents,
        "em_gammas": em_gammas,
        "em_field_fractions": em_levels,
        "effmap_adaptive": em_adaptive,  # adaptive levels: placed by the probes of the run (femm.adaptive)
        "fluxmap_adaptive": map_adaptive,
        "em_positions": e_pos,
        "em_flux_only": em_res in EFFMAP_FLUX_ONLY,  # Ultra fast: torque and flux linkages only (no losses)
        "em_flux_span": EFFMAP_FLUX_SPAN if half_wave else 360.0,  # ... their positions over this span [° el.]
        "resolution_notes": res_notes,  # positions raised to the slot-harmonic rule (shown with the plan)
        "half_period": half,
        "em_points": ((e_ni - 1) * e_ng + 1) * e_nf,
        "mechanics": bool(values.get("run_mech")),
        # the thermal cross-section (FEMM heat-flow mesh, own session); "network only" needs no FEMM run
        "thermal": _thermal_fe(values),
        "demag": demag,  # the check (the load cases)
        "demag_crit": demag_crit,  # the critical current (re-solved along the cases)
        # the settings of both (the fingerprints take their parts of it, core.part_signature); "refine": the critical
        # current is re-solved (always: a linear extrapolation is not conservative)
        "demag_settings": {
            "overcurrent": bool(values.get("demag_oc", True)), "k_oc": float(values.get("demag_k_oc", 2.0)),
            "short_circuit": demag_sc, "method": values.get("demag_sc_method", "auto"),
            "k_sc": float(values.get("demag_k_sc", 2.0)), "prefault": values.get("demag_prefault", "mtpa"),
            "current": float(values.get("demag_pre_current", 50.0)), "gamma": float(values.get("demag_pre_gamma", 30.0)),
            "speed_mode": values.get("demag_sc_speed_mode", "base"), "speed": float(values.get("demag_sc_speed", 3000.0)),
            "positions": n_demag_pos, "refine": True, "tol": float(values.get("demag_tol", 1.0)) / 100.0}
        | ({"own": True, "own_current": float(values.get("demag_own_current", 100.0)),
            "own_gamma": float(values.get("demag_own_gamma", 90.0))} if demag_own else {})
        | ({"field_ends": demag_ends} if demag_ends else {}),  # HESM: the ends i_f / I_f,max screened
        "demag_map": demag_map,
        "demag_map_fractions": np.linspace(0.0, float(values.get("demag_map_k", 3.0)), d_ni),
        "demag_map_gammas": np.linspace(-90.0, 90.0, d_ng),
        "demag_scmap": demag_scmap,
        "demag_scmap_ns": d_ns,
        "demag_scmap_nt": d_nt,
        "demag_scmap_strategy": values.get("demag_scmap_strategy", "me"),
        "n_max": float(values.get("n_max", 10000.0)),
        "simmodel": sim,
        "sim_id_fractions": sim_id,
        "sim_iq_fractions": sim_iq,
        "sim_field_fractions": sim_levels,
        "sim_span_el": sim_span,  # 0: one rotor position (θ_el = 0), else one period from θ_el = 0 [° el.]
        "sim_steps_per_60": sim_steps,
        "sim_positions": sim_pos,  # solved positions per grid point
        "sim_models": sim_models(values),
        "sim_mirror": bool(values.get("sim_mirror", True)),
        "ac_rotation": ac_rot,  # AC losses at the Operating Point (with the rotation)
        "ac_open_circuit": ac_oc,  # AC losses at no load (with the open circuit)
        "ac_map": ac_map,  # AC losses of the loss-map points (with the efficiency map)
        "ac_settings": ac_settings,
        # FEMM solutions of every part (used to skip parts that are already solved; the AC parts: field solutions of
        # the own 2D FE)
        "counts": {"static": ks * int(bool(values.get("run_static"))), "rotation": n_rot, "open_circuit": n_oc,
                   "fluxmap": n_map,
                   "angle_sweep": n_sweep, "effmap": n_em, "effmap_temps": n_em_temps,
                   "mechanics": int(bool(values.get("run_mech"))), "thermal": int(_thermal_fe(values)),
                   "demag": n_demag, "demag_crit": n_crit,
                   "demag_map": n_dmap, "demag_scmap": n_scmap, "simmodel": n_sim,
                   "ac_rotation": n_ac_rot, "ac_open_circuit": n_ac_oc, "ac_map": n_ac_map},
        "solutions": ks * int(bool(values.get("run_static"))) + n_rot + n_oc + n_map
        + n_sweep + n_em + n_em_temps + int(bool(values.get("run_mech"))) + int(_thermal_fe(values)) + n_demag + n_crit
        + n_dmap + n_scmap + n_sim + n_ac_rot + n_ac_oc + n_ac_map,
        "skew_slices": ks,
    }


def _thermal_full(values: dict) -> bool:
    """Coupling both ways of the thermal model: loss maps at three magnet temperatures (machines with magnets)."""
    mt = MACHINE_TYPES.get(values.get("type_id", ""))
    return (bool(values.get("run_thermal")) and values.get("th_coupling") == "full"
            and (mt is None or bool(mt.magnets)))


def _thermal_fe(values: dict) -> bool:
    return bool(values.get("run_thermal")) and values.get("th_model", "hybrid") in ("hybrid", "conductors")


def _shaft_choices() -> tuple[tuple[str, str], ...]:
    from .materials import shaft_choices

    return shaft_choices()


def _lamination_params(part: str) -> tuple[Param, ...]:
    """Lamination steel of the stator or rotor: one grade gives the B–H curve and the iron-loss data."""
    from .materials import (
        DEFAULT_LAMINATION,
        DEFAULT_LOSS_MODEL,
        LOSS_MODELS,
        bh_choices,
        bh_groups,
        grade_key,
        lamination_choices,
        lamination_groups,
    )

    grade = lambda p: grade_key(p.get(f"{part}_steel", DEFAULT_LAMINATION))
    own = lambda p: grade(p) in ("linear", "custom")  # loss data entered by hand
    k = lambda key: f"{part}_{key}"
    return (
        Param(k("steel"), "Lamination steel", DEFAULT_LAMINATION, "choice", lamination_choices(),
              groups=lamination_groups(),
              help="One grade = one material of the material database: its typical B–H curve (2D model) "
                   "<b>and</b> its iron-loss coefficients, fitted to the typical losses P(B, f) "
                   "(50 Hz … 2 kHz). <b>Data sheet</b> opens the grade's data sheet with the source of the data. "
                   "Press <b>Show B–H</b> to see the curves; hovering over the list previews them."),
        Param(k("loss_model"), "Loss model", DEFAULT_LOSS_MODEL, "choice", LOSS_MODELS,
              visible=lambda p: not own(p),
              help="Bertotti per field harmonic: k<sub>h</sub>·f·B<sup>α</sup> + k<sub>c</sub>·(f·B)² + "
                   "k<sub>e</sub>·(f·B)<sup>1.5</sup>, B the peak flux density of the harmonic in the steel. "
                   "<b>Coefficients over B</b>: k<sub>h</sub>, k<sub>c</sub>, k<sub>e</sub> vary with B (table), "
                   "fitted to all data points up to the highest B (1.8 T at 50 Hz, 1.6 T at "
                   "0.4–1 kHz; CoFe 2.0 T) – the most accurate. <b>Constant coefficients</b>: fitted only up to "
                   "1.5 T (CoFe 2.0 T); above, up to about 20 % off. <b>k<sub>c</sub> classical</b>: constant, "
                   "k<sub>c</sub> = π²σd²/(6ρ) from thickness and conductivity, the rest fitted. "
                   "<b>Extrapolation</b>: above the highest B of the data of a frequency the coefficients continue their "
                   "trend, beyond the table they stay constant – the grade info names the range of the data and each "
                   "model's fit error. The model is fixed by a loss-map run."),
        Param(k("mu_r"), "Linear μr", 4000.0, minimum=1.0, visible=lambda p: grade(p) == "linear"),
        Param(k("bh"), "B–H curve (material database)", DEFAULT_LAMINATION, "choice", bh_choices(), groups=bh_groups(),
              visible=lambda p: grade(p) == "custom"),
        Param(k("thickness"), "Sheet thickness [mm]", 0.5, minimum=0.01, visible=own),
        Param(k("conductivity"), "Conductivity [MS/m]", 2.27, minimum=0.01, visible=own),
        Param(k("density"), "Density [kg/m³]", 7650.0, minimum=1000.0, maximum=20000.0, visible=own),
        Param(k("p_ref"), "Specific loss P_ref [W/kg]", 3.3, minimum=0.01, visible=own),
        Param(k("b_ref"), "  at B_ref [T]", 1.5, minimum=0.1, visible=own),
        Param(k("f_ref"), "  and f_ref [Hz]", 50.0, minimum=1.0, visible=own),
        Param(k("stacking"), "Stacking factor", 0.97, minimum=0.5, maximum=1.0, step=0.01,
              help="Iron share of the stack k<sub>s</sub> (lamination fill). One value for everything: the field (B = "
                   "k<sub>s</sub>·B<sub>Fe</sub>(H) + (1 − k<sub>s</sub>)·μ<sub>0</sub>H), the iron mass "
                   "(k<sub>s</sub>·ρ·V) and the iron losses, which use the flux density in the steel B/k<sub>s</sub>. "
                   "Selecting a grade sets a typical value for its thickness. Changing it needs a new run."),
        Param(k("alpha"), "Hysteresis exponent α", 2.0, minimum=1.0, maximum=3.0, visible=own,
              help="Bertotti model per field harmonic: k<sub>h</sub>·f·B<sup>α</sup> + k<sub>c</sub>·(f·B)² + "
                   "k<sub>e</sub>·(f·B)<sup>1.5</sup>; k<sub>h</sub> is fitted to P<sub>ref</sub>, k<sub>c</sub> "
                   "follows from thickness and conductivity. α is fixed by a loss-map run."),
        Param(k("k_e"), "Excess loss coefficient k_e", 0.0, minimum=0.0, maximum=1.0, step=1e-4, decimals=6,
              visible=own),
    )


# Phase resistance (Windings tab): copper losses of efficiency map and torque–speed voltage drop
RESISTANCE_PARAMS: tuple[Param, ...] = (
    Param("rs_mode", "Phase resistance R_s", "estimate", "choice",
          (("estimate", "Estimate from the winding"), ("manual", "Manual value"))),
    Param("r_phase", "R_s per phase [Ω]", 0.05, minimum=0.0, maximum=1e3, decimals=4,
          visible=lambda p: p.get("rs_mode") == "manual"),

    Param("cu_end_factor", "End-winding length factor k_ew", 1.6, minimum=0.5, maximum=4.0, step=0.1,
          visible=lambda p: p.get("rs_mode") != "manual",
          help="Length of one end winding = k<sub>ew</sub> × coil pitch (on the arc through the slot middle); "
               "π/2 ≈ 1.6 for semicircular end windings."),
    Param("cu_end_factor_field", "Field end-winding factor k_ew,f", 1.0, minimum=0.2, maximum=5.0, step=0.05,
          visible=_field_wound,
          help="Multiplier on the end-winding part of the mean field turn (what lies beyond 2·L): salient pole "
               "l<sub>f</sub> = 2L + k<sub>ew,f</sub>·2(w<sub>p</sub> + 2w<sub>c</sub>) – 1 = a rectangular turn "
               "around the pole body at mid coil width; non-salient l<sub>f</sub> = 2L + k<sub>ew,f</sub>·2"
               "k<sub>ew</sub>·r<sub>mid</sub>(τ<sub>p</sub> + α<sub>ph</sub>)/2. Sets the field resistance "
               "R<sub>f</sub> and the field copper mass (e.g. to match a measured R<sub>f</sub> or the end-winding "
               "overhang of a real coil)."),
)
# Coil temperatures (Operating Point tab): resistivity of the stator and the field winding
COIL_TEMP_PARAMS: tuple[Param, ...] = (
    Param("cu_temp", "Stator winding temperature [°C]", 100.0, minimum=-50.0, maximum=250.0,
          help="Temperature of the stator winding: sets the resistivity of its copper (or aluminium) for the "
               "phase resistance and the stator copper losses."),
    Param("magnet_temp", "Magnet temperature [°C]", 20.0, minimum=-50.0, maximum=250.0,
          visible=lambda p: p.get("type_id") in PM_TYPES,
          help="Temperature of the permanent magnets: B<sub>r</sub>(T) = B<sub>r,20</sub>·(1 + α<sub>Br</sub>·(T − "
               "20 °C)) with the temperature coefficient of the Materials tab; the linear demagnetisation line "
               "keeps its recoil permeability, so H<sub>c</sub> follows B<sub>r</sub>. Enters the 2D model "
               "(re-run needed). 20 °C = the data-sheet values."),
    Param("cu_temp_field", "Field winding temperature [°C]", 100.0, minimum=-50.0, maximum=250.0,
          visible=_field_wound,
          help="Temperature of the rotor field winding: sets the resistivity for the field resistance R<sub>f</sub>, "
               "the field voltage and the field copper losses."),
)
LOSS_PARAMS: tuple[Param, ...] = RESISTANCE_PARAMS + COIL_TEMP_PARAMS


CONDUCTORS = (("copper", "Copper"), ("aluminium", "Aluminium"))

# Calibration tab: factors on the material data, to match the model to measurements, grouped by machine part.
# The saturation (B–H) and remanence factors enter the FEMM model (a change discards the results); the
# iron-loss and resistance factors are evaluated live.
_k = {"minimum": 0.05, "maximum": 1e9, "decimals": 3, "step": 0.01}  # no upper limit (1e9: the spin box needs one)
_RERUN, _LIVE = " <i>Enters the 2D model: a change needs a new run.</i>", " <i>Evaluated live – no new run.</i>"


def _lamination_cal(part: str) -> tuple[Param, ...]:
    return (
        Param(f"cal_bh_{part}", "Saturation: B–H factor k_H", 1.0, **_k,
              help=f"Multiplies the field strength the {part} steel needs for its polarisation: "
                   "B = J(H/k<sub>H</sub>) + μ<sub>0</sub>·H (the vacuum part μ<sub>0</sub>·H is not scaled, so the "
                   "slope in deep saturation stays μ<sub>0</sub>; linear lamination: μr is divided by it). "
                   "k<sub>H</sub> &gt; 1: more magnetising field for the same flux density, the "
                   "steel saturates earlier – e.g. the degradation by punching, cutting and pressing, or a softer "
                   "steel than the data sheet. The B–H view shows the calibrated curve." + _RERUN),
        Param(f"cal_fe_{part}", "Iron losses: factor k_Fe", 1.0, **_k,
              help=f"Build factor on all {part} iron losses (hysteresis, eddy current, excess): punching, burrs, "
                   "harmonics not in the model. Typical 1.2 … 2." + _LIVE),
    )


def _sleeve_params() -> tuple[Param, ...]:
    from .sleeve import DEFAULT_SLEEVE, SLEEVE_MATERIALS

    custom = lambda p: p.get("sleeve_material", DEFAULT_SLEEVE) == "custom"
    return (
        Param("sleeve_material", "Material", DEFAULT_SLEEVE, "choice",
              (*((k, m.label) for k, m in SLEEVE_MATERIALS.items()), ("custom", "Custom")),
              help="<br>".join(f"<b>{m.label}</b>: σ = {m.conductivity_ms_m:g} MS/m, ρ = {m.density:g} kg/m³, "
                               f"E = {m.E_gpa:g} GPa, {'hoop strength' if m.composite else 'R<sub>p0.2</sub>'} "
                               f"{m.strength_mpa:g} MPa" for m in SLEEVE_MATERIALS.values())
              + "<br>Composites: the conductivity along the stack (across the fibres) and the hoop modulus (taken "
                "as isotropic in the mechanics)."),
        Param("sleeve_sigma", "Electrical conductivity σ [MS/m]", 0.5, minimum=0.0, maximum=100.0, decimals=4,
              step=0.01, visible=custom),
        Param("sleeve_rho", "Density [kg/m³]", 4500.0, minimum=100.0, maximum=25000.0, visible=custom),
        Param("sleeve_E", "Young's modulus E [GPa]", 110.0, minimum=0.1, maximum=1000.0, visible=custom),
        Param("sleeve_nu", "Poisson's ratio ν", 0.3, minimum=0.0, maximum=0.49, step=0.01, visible=custom),
        Param("sleeve_strength", "Strength [MPa]", 800.0, minimum=1.0, maximum=10000.0, visible=custom,
              help="Yield strength R<sub>p0.2</sub> (metal: checked against the von Mises stress) or hoop tensile "
                   "strength (composite: checked against the hoop stress)."),
        Param("sleeve_kind", "Strength check", "metal", "choice",
              (("metal", "Metal – von Mises stress"), ("composite", "Composite – hoop stress")), visible=custom),
        Param("sleeve_interference", "Interference fit δ (radial) [mm] (mechanics)", 0.0, minimum=0.0,
              maximum=2.0, decimals=4, step=0.01,
              help="Radial interference of the sleeve on the rotor (shrink or press fit): the sleeve's inner radius "
                   "is smaller than the rotor outer radius by δ, at the operating temperature (thermal expansion is "
                   "not modelled). Gives the pre-stress at standstill; the mechanics report the contact pressure and "
                   "the speeds at which the sleeve lifts off (mean and first local). The sleeve's safety factor is "
                   "the lower one of the bonded model (with this pre-stress) and the sleeve holding the surface "
                   "magnets alone (once they lift off the lamination the interference no longer helps). Changing it "
                   "needs a new mechanics run."),
    )


def _shaft_mech_params() -> tuple[Param, ...]:
    from .mechanics import DEFAULT_SHAFT_JOINT, SHAFT_JOINTS

    return (
        Param("mech_shaft", "Shaft–hub joint (mechanics)", DEFAULT_SHAFT_JOINT, "choice", tuple(SHAFT_JOINTS.items()),
              help="How the lamination sits on the shaft in the centrifugal-stress analysis. <b>Free bore</b> (default, "
                   "conservative): the shaft holds nothing – exact for a clearance or slip fit, a keyed joint or a "
                   "press fit that has opened; the bore of the lamination carries its full hoop stress. A "
                   "non-magnetic shaft ('Air') then is left out of the model, a steel shaft is checked as a free disc "
                   "(a hollow shaft as a free ring: bore r_bore in Geometry › Rotor). "
                   "<b>Press fit</b>: the interference δ pre-stresses the joint (shaft and bore bonded while pressed, "
                   "steel shaft E = 210 GPa, ρ = 7850 kg/m³); the bore stress is higher than with a free bore. The "
                   "results report the speed at which the joint first opens – above it they are not valid. "
                   "<b>Bonded</b>: shaft and lamination as one piece; the joint carries tension – only for one-piece "
                   "rotors or a joint that holds tension (otherwise not conservative: up to 3 × lower bore "
                   "stress). Changing it needs a new mechanics run."),
        Param("mech_shaft_interference", "Press fit: interference δ (radial) [mm] (mechanics)", 0.01, minimum=0.0,
              maximum=1.0, decimals=4, step=0.005, visible=lambda p: p.get("mech_shaft") == "press",
              help="Radial interference of the shaft in the bore of the lamination (shaft radius minus bore radius) "
                   "at the operating temperature. Changing it needs a new mechanics run."),
        Param("mech_shaft_yield", "Shaft yield strength R_p0.2 [MPa] (mechanics)", 300.0, minimum=10.0,
              maximum=3000.0,
              help="Yield strength of the shaft for its safety factor (peak von Mises stress): e.g. AISI 1010 about "
                   "180–300 MPa, C45 about 340–490 MPa, 42CrMo4 quenched and tempered 650–900 MPa, stainless "
                   "1.4301 at least 190 MPa (bars, EN 10088-3)."),
    )


def _wedge_params() -> tuple[Param, ...]:
    from .wedge import DEFAULT_WEDGE, wedge_choices, wedge_groups

    custom = lambda p: p.get("wedge_material", DEFAULT_WEDGE) == "custom"
    return (
        Param("wedge_material", "Material", DEFAULT_WEDGE, "choice", wedge_choices(), groups=wedge_groups(),
              help="Material of all rotor slot wedges and pole separators (material database, typical values). It "
                   "sets the relative permeability in the 2D model (magnetic wedges), the conductivity of the "
                   "wedge eddy-current losses (metallic wedges; insulators have none) and density, stiffness and "
                   "strength for the centrifugal stresses. <b>Data sheet</b> opens the material's data sheet. "
                   "μr, density and stiffness enter the field runs (a change needs a new run); conductivity and "
                   "strength are evaluated live."),
        Param("wedge_mu_r", "Relative permeability μr", 1.0, minimum=1.0, maximum=100.0, decimals=2, step=0.1,
              visible=custom),
        Param("wedge_sigma", "Electrical conductivity σ [MS/m]", 0.0, minimum=0.0, maximum=100.0, decimals=3,
              step=0.1, visible=custom,
              help="0: insulator (no wedge losses). Every wedge is an insulated bar: its eddy currents close over "
                   "its ends."),
        Param("wedge_rho", "Density [kg/m³]", 1900.0, minimum=100.0, maximum=25000.0, visible=custom),
        Param("wedge_E", "Young's modulus E [GPa]", 20.0, minimum=0.1, maximum=1000.0, visible=custom),
        Param("wedge_nu", "Poisson's ratio ν", 0.3, minimum=0.0, maximum=0.49, step=0.01, visible=custom),
        Param("wedge_strength", "Strength [MPa]", 200.0, minimum=1.0, maximum=10000.0, visible=custom,
              help="Checked against the peak von Mises stress of the wedges: R<sub>p0.2</sub> of a metal, the "
                   "tensile strength of a plastic or laminate."),
    )


_IRON_METHOD_HELP = (
    "How the iron losses are evaluated from the flux density B(t) of every iron element over one electrical period "
    "(Bertotti: hysteresis + classical eddy current + excess). All three give the same loss for a sinusoidal field, "
    "so the lamination data apply unchanged.<br><b>Harmonic superposition</b>: B is Fourier-decomposed and each "
    "harmonic counts as a sinusoidal field of its own (k_h·f_k·B_k^α + k_c·(f_k·B_k)² + k_e·(f_k·B_k)^1.5). Exact "
    "for the eddy current; overestimates the hysteresis of small slot-harmonic ripple, which it counts as loops of "
    "their own.<br><b>Time domain – rainflow</b>: eddy current ⟨(dB/dt)²⟩, excess ⟨|dB/dt|^1.5⟩/C_e; the hysteresis "
    "from the loops of B(t) (rainflow counting along the principal axes of the B locus), k_h·Σ(ΔB_i/2)^α per "
    "period.<br><b>Time domain – Lavers</b>: as rainflow, the hysteresis from the major loop with the minor-loop "
    "correction of Lavers, k_h·f·B̂^α·(1 + k_L/B̂·ΣΔB_i).<br>Evaluated live for the single operating point; the "
    "efficiency map stores its loss integrals with the method – a change needs a new map run.")

_FW_EST = lambda p: p.get("fw_model") == "estimate"
FRICTION_PARAMS: tuple[Param, ...] = (
    Param("fw_model", "Mechanical losses (friction, windage)", "off", "choice",
          (("off", "Off (no mechanical losses)"), ("estimate", "Estimate (bearings + windage)"),
           ("table", "Loss curve (table)")),
          help="Bearing friction and windage, a loss P(n) over the speed. They do not depend on the current: added "
               "to the total losses of the single operating point and of every efficiency-map cell (live, no new "
               "run), they lower the efficiency – most at high speed and light load.<br><b>Off</b> (default): not "
               "included.<br><b>Estimate</b>: bearings after Palmgren, M_0 = 10⁻⁷·f_0·(ν·n)^(2/3)·d_m³ per bearing, "
               "with the bearing size from the shaft (deep-groove ball bearings, 62 series); windage of the air gap "
               "(Taylor–Couette, Bilgen & Boulos) and of the two rotor end faces (rotating disc). Seals, fans and oil "
               "drag are not included.<br><b>Loss curve</b>: a table of speed [rpm] and loss [W], e.g. from a "
               "run-down test; it starts with the estimate."),
    Param("fw_bearings", "Number of bearings", 2, "int", minimum=0, maximum=8, visible=_FW_EST,
          help="Bearings on the rotor shaft (usually 2)."),
    Param("fw_bearing_d", "Bearing bore d [mm] (0: from the shaft)", 0.0, minimum=0.0, maximum=1000.0, decimals=1,
          step=5.0, visible=_FW_EST,
          help="Bore of the bearings. 0: 80 % of the shaft diameter at the lamination, down to a multiple of 5 mm (the "
               "stepped bearing seat; outer runners: of the stator bore, the stationary axle). The mean diameter "
               "d_m = (d + D)/2 ≈ 1.3·d + 7.5 mm is that of a deep-groove ball bearing of the 62 series."),
    Param("fw_f0", "Bearing factor f_0 (Palmgren)", 1.0, minimum=0.0, maximum=10.0, decimals=2, step=0.1,
          visible=_FW_EST,
          help="Factor of the speed-dependent friction torque M_0: deep-groove ball bearings about 0.7 … 2 (grease "
               "1 … 2, oil mist 1, oil bath 2); angular-contact and cylindrical roller bearings 2 … 4."),
    Param("fw_nu", "Lubricant viscosity ν [mm²/s]", 20.0, minimum=1.0, maximum=1000.0, decimals=1, step=5.0,
          visible=_FW_EST,
          help="Kinematic viscosity of the oil (of a grease: its base oil) at operating temperature, e.g. ISO VG 68 "
               "at 70 °C about 20 mm²/s."),
    Param("fw_windage_k", "Windage roughness factor k_r (0: none)", 1.0, minimum=0.0, maximum=5.0, decimals=2,
          step=0.1, visible=_FW_EST,
          help="Factor on the windage of the air gap and the end faces: 1 smooth cylinder; slotted or salient rotors "
               "about 1.5 … 2.5. 0 leaves the windage out (bearings only)."),
)
IRON_MODEL_PARAMS: tuple[Param, ...] = (
    Param("iron_loss_method", "Iron-loss evaluation", "harmonic", "choice",
          (("harmonic", "Harmonic superposition (Bertotti per harmonic)"),
           ("rainflow", "Time domain – minor loops by rainflow"),
           ("lavers", "Time domain – Lavers minor-loop correction")), help=_IRON_METHOD_HELP),
    Param("lavers_k", "Lavers factor k_L", 0.65, minimum=0.0, maximum=2.0, decimals=3, step=0.05,
          visible=lambda p: p.get("iron_loss_method") == "lavers",
          help="Factor of the minor-loop correction 1 + k_L/B̂·ΣΔB_i (Lavers et al., 1978: 0.6 … 0.7)."),
)
# the Loss Models tab (section "losses" of the inputs; the loss curve of the mechanical losses: ``fw_table``)
LOSS_MODEL_PARAMS: tuple[Param, ...] = (*IRON_MODEL_PARAMS, *FRICTION_PARAMS)


# (title, parameters, shown for the machine type?)
CALIBRATION_GROUPS: tuple[tuple[str, tuple[Param, ...], object], ...] = (
    ("Stator lamination", _lamination_cal("stator"), None),
    ("Rotor lamination", _lamination_cal("rotor"), None),
    ("Magnets", (
        Param("cal_br", "Remanence factor k_Br", 1.0, minimum=0.1, maximum=1e9, decimals=3, step=0.01,
              help="Multiplies the remanence B<sub>r</sub> of the magnets (after the temperature correction); "
                   "H<sub>c</sub> follows. E.g. for the real magnet batch or a lower degree of magnetisation."
                   + _RERUN),
        Param("cal_pm", "Magnet losses: factor k_PM", 1.0, **_k,
              help="Multiplies the eddy-current losses in the magnets: e.g. PWM current ripple and the field reaction "
                   "not in the model, or a measured calibration." + _LIVE)), lambda type_id: type_id in PM_TYPES),
    ("Rotor sleeve", (
        Param("cal_sl", "Sleeve losses: factor k_SL", 1.0, **_k,
              help="Multiplies the eddy-current losses in the rotor sleeve (Rotor › Rotor sleeve): e.g. PWM current "
                   "ripple and the field reaction not in the model." + _LIVE),), lambda type_id: type_id in SLEEVE_TYPES),
    ("Rotor wedges", (
        Param("cal_wd", "Wedge losses: factor k_WD", 1.0, **_k,
              help="Multiplies the eddy-current losses in the rotor slot wedges and pole separators (metallic "
                   "wedges): e.g. PWM current ripple and the field reaction not in the model." + _LIVE),),
     lambda type_id: type_id in WEDGE_TYPES),
    ("Windings", (
        Param("cal_rs", "Phase resistance factor k_R", 1.0, **_k,
              help="Multiplies the estimated phase resistance R<sub>s</sub> (Windings tab; a manual value is used "
                   "as entered): e.g. for longer end windings, connections and leads." + _LIVE),
        Param("cal_ac", "AC losses: factor k_AC,cal", 1.0, **_k,
              help="Multiplies the AC excess P<sub>AC</sub> − P<sub>DC</sub> of the stator winding (Windings › AC "
                   "winding losses: skin and proximity effect, circulating currents) at the Operating Point, in "
                   "the efficiency maps and the drive-cycle losses; the DC part stays with k<sub>R</sub>. E.g. to "
                   "match a measurement, or for the real transposition of the strands. No effect without AC "
                   "winding losses. (Not the ratio k<sub>AC</sub> = P<sub>AC</sub>/P<sub>DC</sub> the results "
                   "show.)" + _LIVE),
        Param("cal_rf", "Field resistance factor k_Rf", 1.0, **_k,
              visible=lambda p: p.get("type_id") in FIELD_WOUND_TYPES,
              help="Multiplies the estimated field resistance R<sub>f</sub> (EESM): field voltage and field copper "
                   "losses." + _LIVE)), None),
)
CALIBRATION_PARAMS: tuple[Param, ...] = tuple(p for _, ps, _ in CALIBRATION_GROUPS for p in ps)


@dataclass(frozen=True)
class MaterialGroup:
    """One machine component in the Materials tab: its material parameters and the cross-section
    regions (``("stator" | "rotor" | "airgap", polygon key)``) highlighted while it is edited."""

    id: str
    title: str
    part: str  # "Stator", "Rotor" or "Air gap"
    regions: tuple[tuple[str, str], ...]
    params: tuple[Param, ...] = ()
    info: str = ""
    types: tuple[str, ...] | None = None  # machine types that have this component (None = all)
    shown: Callable[[dict], bool] | None = None  # shown only if this returns True for the (rotor + material) values


MATERIAL_GROUPS: tuple[MaterialGroup, ...] = (
    MaterialGroup(
        "stator_lamination", "Stator lamination", "Stator", (("stator", "iron"),), _lamination_params("stator"),
        "B–H curve and iron-loss data of the stator steel."),
    MaterialGroup(
        "stator_winding", "Stator winding", "Stator", (("stator", "coil_left"), ("stator", "coil_right")),
        (Param("winding_conductor", "Conductor", "copper", "choice", CONDUCTORS),),
        "Homogenised coil sides (μr = 1) carrying the phase current density; the conductor sets the "
        "resistivity of the phase resistance estimate (Windings tab › Phase Resistance)."),
    MaterialGroup(
        "slot_opening", "Slot opening & wedge", "Stator", (("stator", "slot_air"), ("stator", "wedge")),
        info="Air / non-magnetic wedge (μr = 1)."),
    MaterialGroup(
        "air_gap", "Air gap", "Air gap", (("airgap", ""),),
        info="Air. The air-gap element couples rotor and stator and turns the rotor without remeshing."),
    MaterialGroup(
        "rotor_lamination", "Rotor lamination", "Rotor", (("rotor", "iron"),),
        (*_lamination_params("rotor"),
         Param("mech_yield", "Yield strength R_p0.2 [MPa] (mechanics)", 350.0, minimum=10.0, maximum=3000.0,
               help="Yield strength of the rotor lamination for the safety factor and the speed at which the "
                    "centrifugal stress reaches it (typical non-oriented steels 300–450 MPa, high-strength grades "
                    "up to 700 MPa)."),
         Param("mech_E_iron", "Young's modulus E [GPa] (mechanics)", 200.0, minimum=10.0, maximum=400.0,
               help="Changes the deformation; needs a new run. The density is that of the rotor steel.")),
        "B–H curve and iron-loss data of the rotor steel; mechanical data for the centrifugal stress analysis."),
    MaterialGroup(
        "magnets", "Permanent magnets", "Rotor", (("rotor", "magnets_north"), ("rotor", "magnets_south")),
        (_magnet_param(),
         Param("magnet_br", "Remanence Br [T]", 1.25, minimum=0.0, maximum=1.6,
               visible=lambda p: p.get("magnet") == "custom",
               help="Remanence at 20 °C. Sintered NdFeB about 1.1 … 1.5 T, SmCo 0.9 … 1.2 T, ferrite 0.2 … 0.45 T, "
                    "bonded NdFeB 0.6 … 0.8 T (at most 1.6 T)."),
         Param("magnet_mu_r", "Recoil permeability μr", 1.05, minimum=1.0, maximum=1.5,
               visible=lambda p: p.get("magnet") == "custom",
               help="Slope of the linear demagnetisation line: sintered NdFeB and SmCo about 1.02 … 1.1, ferrite "
                    "1.05 … 1.2, bonded magnets up to about 1.25 (at most 1.5: the linear model needs a straight "
                    "line down to the knee)."),
         Param("magnet_alpha_br", "Temperature coefficient α_Br [%/K]", -0.12, minimum=-0.5, maximum=0.0,
               decimals=3, step=0.01, visible=lambda p: not _catalogue(p),
               help="Reversible temperature coefficient of the remanence (Operating Point › magnet temperature): "
                    "NdFeB about −0.09 … −0.12 %/K, SmCo −0.03 … −0.04 %/K, ferrite about −0.2 %/K. The custom "
                    "B<sub>r</sub> is taken as the 20 °C value."),
         Param("magnet_hcj", "Intrinsic coercivity H_cJ at 20 °C [kA/m]", 955.0, minimum=50.0, maximum=5000.0,
               visible=lambda p: not _catalogue(p),
               help="Minimum intrinsic coercivity of the grade at 20 °C (demagnetisation check): N ≈ 955, M ≈ 1114, "
                    "H ≈ 1353, SH ≈ 1592, UH ≈ 1990, EH ≈ 2388, AH ≈ 2706 kA/m. The database grades bring their "
                    "catalogue value. Evaluated live – no new run."),
         Param("magnet_alpha_hcj", "Temperature coefficient α_HcJ [%/K]", -0.6, minimum=-2.0, maximum=0.5,
               decimals=3, step=0.01, visible=lambda p: not _catalogue(p),
               help="Reversible temperature coefficient of H<sub>cJ</sub>: NdFeB about −0.45 … −0.62 %/K (lower for "
                    "the high-coercivity grades), SmCo about −0.2 … −0.3 %/K."),
         Param("magnet_knee", "Knee field H_k / H_cJ", 0.9, minimum=0.5, maximum=1.0, decimals=3, step=0.01,
               help="The magnet is irreversibly demagnetised where the field against its magnetisation exceeds "
                    "H<sub>k</sub> = k·H<sub>cJ</sub>(T) – the knee of the intrinsic J(H) curve. Square-loop sintered "
                    "NdFeB about 0.9 … 0.97 (k = 0.9 is conservative)."),
         Param("magnet_sigma", "Electrical conductivity σ [MS/m]", 0.67, minimum=0.0, maximum=100.0, decimals=3,
               step=0.01, visible=lambda p: not _catalogue(p),
               help="Electrical conductivity of the custom magnet for the eddy-current losses (full-period "
                    "rotation and efficiency map; the database grades bring their own, perpendicular to the magnetisation): "
                    "sintered NdFeB about 0.6 … 0.8 MS/m (resistivity 1.2 … 1.6 µΩm), SmCo "
                    "1.1 … 1.4 MS/m, bonded magnets about 0.01 MS/m, ferrite ≈ 0. 0 switches the magnet losses off. "
                    "Evaluated live – no new run."),
         Param("magnet_seg_width", "Segments across the magnet width", 1, "int", minimum=1, maximum=NC_MAX,
               help="Every magnet piece of the drawing is split into this many equal, mutually insulated segments "
                    "across its width (the long side of a straight magnet, the arc of a magnet on a circle). Applied "
                    "to the field in post-processing – evaluated live, no new run."),
         Param("magnet_seg_axial", "Segments along the stack (axial)", 1, "int", minimum=1, maximum=1000,
               help="Equal, insulated segments along the stack length: the eddy currents close over the segment "
                    "ends, which the 2D model corrects with the analytical end factor k<sub>ax</sub>(b/l) of a "
                    "rectangular segment (b: segment width, l = stack length / count). Evaluated live."),
         # Interior magnets are always magnetised perpendicular to their long side
         Param("magnetization", "Magnetization", "parallel", "choice",
               (("parallel", "Parallel (pole axis)"), ("radial", "Radial")),
               visible=lambda p: p.get("type_id", "spmsm") == "spmsm"),
         Param("mech_magnet", "Mechanical model (mechanics)", "load", "choice",
               (("load", "Mass only – compliant bond (conservative)"), ("bonded", "Bonded, load-bearing")),
               help="<b>Mass only</b>: the magnets load the lamination with their centrifugal force but carry "
                    "almost nothing themselves (E = 1 GPa) – conservative for the bridges. <b>Bonded</b>: glued "
                    "and load-bearing (E = 160 GPa); lower lamination stresses. Surface magnets under a rotor sleeve "
                    "always get their real stiffness (they are pressed between sleeve and lamination), and the "
                    "sleeve's strength check includes the sleeve holding them alone – an adhesive is never credited "
                    "with tension there.")),
        "Linear demagnetisation curve (grade of the material database or custom Br, μr).", PM_TYPES),
    MaterialGroup(
        "field_winding", "Field winding", "Rotor",
        (("rotor", "coil_left"), ("rotor", "coil_right"), ("rotor", "coil")),
        (Param("field_conductor", "Conductor", "copper", "choice", CONDUCTORS),),
        "Homogenised field coils (μr = 1) carrying the field current density; the conductor sets the "
        "resistivity of the field resistance estimate.", FIELD_WOUND_TYPES),
    MaterialGroup(
        "rotor_sleeve", "Rotor sleeve", "Rotor", (("rotor", "sleeve"),), _sleeve_params(),
        "Non-magnetic ring on the rotor surface (Rotor › Rotor sleeve): conductivity for its eddy-current losses, "
        "density, stiffness and strength for the centrifugal stresses.", SLEEVE_TYPES,
        shown=lambda p: bool(p.get("sleeve"))),
    MaterialGroup(
        "shaft", "Shaft", "Rotor", (("rotor", "shaft"),),
        (Param("shaft", "Material", "Air", "choice", _shaft_choices()), *_shaft_mech_params()),
        "Non-magnetic (air) or a magnetic steel: B–H curve in the 2D model; the joint to the lamination and the "
        "strength for the centrifugal stresses. A hollow shaft (its bore r_bore, air) is set in Geometry › Rotor."),
    MaterialGroup(
        "barriers", "Flux barriers", "Rotor", (("rotor", "barriers"),),
        info="Air (μr = 1).", types=("synrm", "synrm_arc", "synrm_u", "synrm_flat", "pmasynrm", "pmasynrm_u",
                                     "ipmsm_i", "ipmsm_v", "ipmsm_double_v", "ipmsm_delta", "ipmsm_spoke")),
    MaterialGroup(
        "magnet_gaps", "Gaps between the magnets", "Rotor", (("rotor", "inter_magnet_air"),),
        info="Air (μr = 1).", types=("spmsm", "spmsm_cp")),
    MaterialGroup(
        "cut_outs", "Interpolar cut-outs", "Rotor", (("rotor", "air"),),
        info="Air (μr = 1): the cut-outs between the poles make the rotor salient.", types=("synrm_salient",)),
    MaterialGroup(
        "rotor_wedges", "Rotor wedges & pole separators", "Rotor",
        (("rotor", "wedge"), ("rotor", "separator_left"), ("rotor", "separator_right")), _wedge_params(),
        "Slot wedges (non-salient rotor) and pole separators (salient poles) that hold the field coils: permeability "
        "(2D model), eddy-current losses and centrifugal stresses.", WEDGE_TYPES),
)
MATERIAL_PARAMS: tuple[Param, ...] = tuple(p for g in MATERIAL_GROUPS for p in g.params)
# parameter key -> its material group (for highlighting the component while it is edited)
MATERIAL_GROUP_OF: dict[str, MaterialGroup] = {p.key: g for g in MATERIAL_GROUPS for p in g.params}

def core_loss(values: dict):
    """Iron-loss data of the stator and the rotor lamination (Materials tab)."""
    from .losses import CoreLoss
    from .materials import lamination

    return CoreLoss(lamination(values, "stator")[2], lamination(values, "rotor")[2], iron_loss_model(values))


def iron_loss_model(values: dict):
    """The iron-loss method of the Loss Models tab (``iron_loss_method``, ``lavers_k``)."""
    from .losses import LAVERS_K, IronLossModel

    return IronLossModel(values.get("iron_loss_method") or "harmonic", float(values.get("lavers_k", LAVERS_K)))


def magnet_demag_data(values: dict):
    """Coercivity data of the demagnetisation check (Materials tab; database grades: their stored values)."""
    from .demag import DemagData
    from .materials import magnet_grade_data, magnet_name, magnet_properties

    cat = magnet_grade_data(values)
    mag = magnet_properties(values)
    name = values.get("magnet")
    return DemagData(
        hcj20=cat["hcj"] if cat else float(values.get("magnet_hcj", 955.0)) * 1e3,
        alpha_hcj=cat["alpha_hcj"] if cat else float(values.get("magnet_alpha_hcj", -0.6)),
        alpha_br=cat["alpha_br"] if cat else float(values.get("magnet_alpha_br", -0.12)),
        knee=float(values.get("magnet_knee", 0.9)), temp=float(values.get("magnet_temp", 20.0)),
        tw_max=cat["tw_max"] if cat else float("nan"), mu_r=float(mag.get("mu_r", 1.05)),
        label=magnet_name(name))


def demag_coercivity(values: dict) -> dict:
    """Coercivity data of the Materials values for the run of a demagnetisation check (``demag_settings
    ["coercivity"]``): the critical current is re-solved with them (part of the check's settings)."""
    d = magnet_demag_data(values)
    return {"hcj20": d.hcj20, "alpha_hcj": d.alpha_hcj, "alpha_br": d.alpha_br, "knee": d.knee, "tw_max": d.tw_max,
            "label": d.label}


def magnet_loss_data(values: dict):
    """Magnet data of the magnet-loss model (Materials and Calibration tabs)."""
    from .magnet_losses import MagnetLossData
    from .materials import magnet_conductivity, magnet_properties

    mu_r = magnet_properties(values)["mu_r"]
    sigma = magnet_conductivity(values.get("magnet"))  # database grades: the material's own conductivity
    return MagnetLossData(conductivity_ms_m=float(values.get("magnet_sigma", 0.67) if sigma is None else sigma),
                          segments_width=int(values.get("magnet_seg_width", 1)),
                          segments_axial=int(values.get("magnet_seg_axial", 1)), mu_r=float(mu_r),
                          factor=float(values.get("cal_pm", 1.0)))


def sleeve_loss_data(values: dict):
    """Sleeve data of the sleeve-loss model (Materials and Calibration tabs)."""
    from .sleeve import SleeveLossData, sleeve_material

    mat = sleeve_material(values)
    return SleeveLossData(conductivity_ms_m=mat.conductivity_ms_m, factor=float(values.get("cal_sl", 1.0)),
                          label=mat.label)


def wedge_loss_data(values: dict):
    """Wedge data of the wedge-loss model (Materials and Calibration tabs)."""
    from .wedge import wedge_loss_data as data

    return data(values)


def default_values(params: tuple[Param, ...]) -> dict:
    return {p.key: p.default for p in params}
