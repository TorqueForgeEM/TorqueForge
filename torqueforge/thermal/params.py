"""Inputs of the thermal model.

* ``COOLING_GROUPS`` – the Cooling tab (project section ``"cooling"``): cooling, housing, coolants, insulation,
  contacts, end space, mechanical losses, temperature limits. Every literature value of the model is an input here
  (its default is the literature value of :mod:`.props` / :mod:`.correlations`).
* ``FRAME_GROUPS`` – the Thermal sub-tab of the Geometry tab, stored in the same section ``"cooling"``: housing and
  end-cap dimensions, the radial rings of the end caps, the bearings.
* ``THERMAL_ANALYSIS_PARAMS`` – the Thermal card of the Analyses tab (section ``"analyses"``): what is evaluated and
  how the temperatures act back on the electromagnetic results.
"""

from __future__ import annotations

from ..geometry.catalog import Param
from .correlations import END_SPACE_MODELS
from .props import FLUID_LABELS, HOUSING_LABELS, IMPREGNATIONS


def _on(key):
    return lambda p: bool(p.get(key))


def _is(key, *values):
    return lambda p: p.get(key) in values


_jacket = _on("th_jacket")
_shaft = _on("th_shaft_cool")
_oil = _on("th_oil")


def _nde_own(p) -> bool:
    return not bool(p.get("th_b_same", True))


def _bearing(side: str, visible=None) -> tuple[Param, ...]:
    s = side.lower()
    return (
        Param(f"th_b_d_{s}", f"{side} bearing bore d [mm] (0 = shaft diameter)", 0.0, minimum=0.0, maximum=2000.0,
              visible=visible,
              help="Inner diameter of the bearing = diameter of the shaft seat. Smaller than the shaft under the "
                   "rotor: the shaft is stepped down to the seat beyond the end space."),
        Param(f"th_b_od_{s}", f"{side} bearing outer diameter D [mm] (0 = 1.8·d)", 0.0, minimum=0.0,
              maximum=3000.0, visible=visible,
              help="Outer diameter = the seat in the end cap (the end cap starts here). 0: 1.8·d, about a deep-"
                   "groove ball bearing of series 62."),
        Param(f"th_b_w_{s}", f"{side} bearing width B [mm] (0 = 0.3·d, at least 10 mm)", 0.0, minimum=0.0,
              maximum=500.0, visible=visible),
    )


FRAME_GROUPS: tuple[tuple[str, tuple[Param, ...]], ...] = (
    ("Housing and end caps", (
        Param("th_h_thick", "Housing thickness (radial, outside the lamination) [mm]", 15.0, minimum=1.0,
              maximum=300.0,
              help="With a water jacket: wall + channel + outer wall."),
        Param("th_h_overhang", "Housing beyond the stack per side [mm] (0 = end winding + 15 mm)", 0.0,
              minimum=0.0, maximum=1000.0),
        Param("th_endcap", "End-cap thickness [mm]", 12.0, minimum=1.0, maximum=200.0),
        Param("th_ec_rings", "Radial rings of an end cap (thermal nodes)", 4, "int", minimum=1, maximum=20,
              help="Each end cap is divided into this many concentric rings of equal radial width between the "
                   "bearing seat and the housing inner radius (the outermost with the rim under the housing "
                   "wall): one temperature node each, radial conduction between them, every ring with its share of the "
                   "inner face (end-space air) and of the outer "
                   "face (ambient). 1: one node for the whole end cap."),
    )),
    ("Bearings", (
        *_bearing("DE"),
        Param("th_b_same", "NDE bearing like the DE bearing", True, "bool"),
        *_bearing("NDE", _nde_own),
    )),
)

COOLING_GROUPS: tuple[tuple[str, tuple[Param, ...]], ...] = (
    ("Cooling", (
        Param("th_ambient", "Ambient temperature [°C]", 40.0, minimum=-60.0, maximum=200.0,
              help="Air around the housing (free / forced convection and radiation of the housing)."),
        Param("th_air", "Housing surface to the ambient", "natural", "choice",
              (("natural", "Free convection + radiation"), ("forced", "Forced air (fan) + radiation"),
               ("none", "Insulated (no heat to the ambient)")),
              help="Heat from the outer surface of the housing (end caps included) to the ambient air."),
        Param("th_jacket", "Water jacket in the housing", True, "bool",
              help="Coolant channels in the housing around the stator (axial channels or a spiral)."),
        Param("th_oil", "Oil spray on the end windings", False, "bool",
              help="Oil sprayed / dripped onto the end windings from the housing; it leaves at the bottom."),
        Param("th_shaft_cool", "Hollow-shaft cooling", False, "bool",
              help="Coolant flowing through the bore of a hollow shaft (under the active part)."),
    )),
    ("Water jacket", (
        Param("th_j_fluid", "Coolant", "wg50", "choice", FLUID_LABELS, visible=_jacket),
        Param("th_j_flow", "Volume flow [l/min]", 8.0, minimum=0.01, maximum=1000.0, step=0.5, visible=_jacket),
        Param("th_j_inlet", "Inlet temperature [°C]", 65.0, minimum=-40.0, maximum=150.0, visible=_jacket),
        Param("th_j_layout", "Channel layout", "spiral", "choice",
              (("spiral", "Spiral (one channel, n turns)"), ("axial", "Axial (n parallel channels)")),
              visible=_jacket,
              help="<b>Spiral</b>: one channel wound n times around the stator (all coolant through one cross-"
                   "section). <b>Axial</b>: n channels in parallel along the stack (the flow divided among them)."),
        Param("th_j_channels", "Turns / channels n", 8, "int", minimum=1, maximum=200, visible=_jacket),
        Param("th_j_width", "Channel width (axial / circumferential) [mm]", 10.0, minimum=0.5, maximum=200.0,
              visible=_jacket),
        Param("th_j_height", "Channel height (radial) [mm]", 6.0, minimum=0.5, maximum=100.0, visible=_jacket),
        Param("th_j_wall", "Wall between lamination and channel [mm]", 3.0, minimum=0.3, maximum=50.0,
              visible=_jacket),
    )),
    ("Housing", (
        Param("th_h_material", "Housing material", "aluminium", "choice", HOUSING_LABELS),
        Param("th_k_housing", "Housing conductivity [W/(m·K)] (0 = of the material)", 0.0, minimum=0.0,
              maximum=500.0, step=5.0),
        Param("th_fin_count", "Cooling fins (axial, around the housing)", 0, "int", minimum=0, maximum=500),
        Param("th_fin_height", "Fin height [mm]", 15.0, minimum=0.0, maximum=300.0,
              visible=lambda p: int(p.get("th_fin_count") or 0) > 0),
        Param("th_fin_thick", "Fin thickness [mm]", 3.0, minimum=0.3, maximum=50.0,
              visible=lambda p: int(p.get("th_fin_count") or 0) > 0),
        Param("th_air_speed", "Air speed along the housing [m/s]", 8.0, minimum=0.1, maximum=100.0,
              visible=_is("th_air", "forced")),
        Param("th_emissivity", "Emissivity of the housing surface", 0.9, minimum=0.0, maximum=1.0, step=0.05,
              visible=lambda p: p.get("th_air", "natural") != "none",
              help="Painted / anodised 0.85 … 0.95, bare cast aluminium 0.2 … 0.4."),
    )),
    ("Oil spray", (
        Param("th_oil_fluid", "Oil", "oil", "choice", FLUID_LABELS, visible=_oil),
        Param("th_oil_flow", "Volume flow [l/min]", 2.0, minimum=0.01, maximum=200.0, step=0.1, visible=_oil),
        Param("th_oil_inlet", "Inlet temperature [°C]", 70.0, minimum=-40.0, maximum=150.0, visible=_oil),
        Param("th_oil_h", "Heat-transfer coefficient on the end windings [W/(m²·K)]", 1000.0, minimum=1.0,
              maximum=1e5, step=50.0, visible=_oil,
              help="Spray / drip cooling of end windings: 500 … 3000 W/(m²·K) (depends strongly on nozzles and "
                   "flow; calibrate with measurements when available)."),
        Param("th_oil_wet", "Wetted share of the end-winding surface", 0.5, minimum=0.01, maximum=1.0, step=0.05,
              visible=_oil),
    )),
    ("Shaft cooling", (
        Param("th_s_fluid", "Coolant", "wg50", "choice", FLUID_LABELS, visible=_shaft),
        Param("th_s_flow", "Volume flow [l/min]", 4.0, minimum=0.01, maximum=200.0, step=0.5, visible=_shaft),
        Param("th_s_inlet", "Inlet temperature [°C]", 65.0, minimum=-40.0, maximum=150.0, visible=_shaft),
        Param("th_s_bore", "Bore diameter [mm] (0 = the hollow shaft's, else 40 % of the shaft)", 0.0,
              minimum=0.0, maximum=500.0, visible=_shaft),
    )),
    ("Winding and insulation", (
        Param("th_impreg", "Impregnation", "vpi", "choice", tuple((k, v[0]) for k, v in IMPREGNATIONS.items())),
        Param("th_k_impreg", "Impregnation conductivity [W/(m·K)] (0 = of the type)", 0.0, minimum=0.0,
              maximum=10.0, step=0.01, decimals=3),
        Param("th_goodness", "Impregnation goodness (0 = of the type)", 0.0, minimum=0.0, maximum=1.0, step=0.05,
              help="Share of the space between the conductors filled with resin (the rest is air)."),
        Param("th_k_liner", "Slot liner conductivity [W/(m·K)]", 0.15, minimum=0.01, maximum=5.0, step=0.01,
              decimals=3,
              help="Its thickness is the slot liner of the Excitation tab (aramid paper 0.10 … 0.17)."),
        Param("th_gap_liner", "Air gap liner – lamination [mm]", 0.02, minimum=0.0, maximum=1.0, step=0.005,
              decimals=3),
        Param("th_ew_overhang", "End-winding overhang per side [mm] (0 = from the end-winding factor)", 0.0,
              minimum=0.0, maximum=1000.0),
        Param("th_ew_surface", "End-winding surface factor", 1.0, minimum=0.1, maximum=10.0, step=0.1,
              help="Scales the cooled surface of the end winding (inner, outer and end face of a ring)."),
    )),
    ("Laminations and contacts", (
        Param("th_k_lam", "Lamination conductivity in the sheet plane [W/(m·K)]", 28.0, minimum=1.0, maximum=100.0),
        Param("th_k_interlam", "Interlaminar layer conductivity [W/(m·K)]", 0.07, minimum=0.001, maximum=10.0,
              step=0.01, decimals=3,
              help="Coating + air between the sheets: with the stacking factor it gives the conductivity through "
                   "the stack (series layers)."),
        Param("th_gap_housing", "Equivalent air gap lamination – housing [mm]", 0.03, minimum=0.0, maximum=2.0,
              step=0.005, decimals=3,
              help="Contact of the stack in the housing (shrink fit 0.01 … 0.04 mm, loose 0.05 … 0.1 mm)."),
        Param("th_gap_shaft", "Equivalent air gap rotor – shaft [mm]", 0.01, minimum=0.0, maximum=2.0, step=0.005,
              decimals=3),
        Param("th_gap_magnet", "Magnet bond thickness [mm]", 0.05, minimum=0.0, maximum=2.0, step=0.01, decimals=3,
              help="Adhesive / air between magnet and rotor lamination."),
        Param("th_k_bond", "Bond conductivity [W/(m·K)]", 0.25, minimum=0.01, maximum=10.0, step=0.01, decimals=3),
        Param("th_k_magnet", "Magnet conductivity [W/(m·K)] (0 = of the grade)", 0.0, minimum=0.0, maximum=50.0),
        Param("th_gap_bearing", "Equivalent air gap of a bearing [mm]", 0.2, minimum=0.0, maximum=5.0, step=0.01,
              decimals=3,
              help="Thermal resistance of a bearing (rings, rolling elements, grease) as an air gap over the bearing "
                   "width."),
    )),
    ("Air gap and end space", (
        Param("th_gap_factor", "Air-gap heat-transfer factor", 1.0, minimum=0.1, maximum=10.0, step=0.05,
              help="Multiplies the effective conductivity of the air gap (Becker–Kaye, smooth cylinders); slotted "
                   "or salient surfaces transfer more."),
        Param("th_es_model", "End-space convection", "schubert", "choice",
              tuple((k, v[0]) for k, v in END_SPACE_MODELS.items()) + (("custom", "Own coefficients"),),
              help="h = k1·(1 + k2·v^k3) with the air velocity v = factor × peripheral speed of the rotor."),
        Param("th_es_k1", "k1 [W/(m²·K)]", 15.0, minimum=0.0, maximum=1000.0, visible=_is("th_es_model", "custom")),
        Param("th_es_k2", "k2", 0.45, minimum=0.0, maximum=100.0, step=0.01, visible=_is("th_es_model", "custom")),
        Param("th_es_k3", "k3", 0.65, minimum=0.0, maximum=3.0, step=0.05, visible=_is("th_es_model", "custom")),
        Param("th_es_vfactor", "Velocity factor (air / rotor periphery)", 1.0, minimum=0.0, maximum=3.0, step=0.05),
        Param("th_es_f_ew", "Factor on h: stator end windings", 1.0, minimum=0.0, maximum=10.0, step=0.05,
              help="Multiplies the end-space heat transfer of the stator end windings (0 = no convection)."),
        Param("th_es_f_field", "Factor on h: field end windings", 1.0, minimum=0.0, maximum=10.0, step=0.05,
              help="Multiplies the end-space heat transfer of the rotating field end windings (or of the field "
                   "coil faces). 0 = no convection: all field losses then leave "
                   "through the rotor iron, the air gap and the shaft."),
        Param("th_es_f_rotor", "Factor on h: rotor faces and shaft", 1.0, minimum=0.0, maximum=10.0, step=0.05,
              help="Multiplies the end-space heat transfer of the rotor end faces (iron, magnets, sleeve, "
                   "separators) and of the shaft in the end space (0 = no convection)."),
        Param("th_es_f_frame", "Factor on h: housing, end caps, stator faces", 1.0, minimum=0.0, maximum=10.0,
              step=0.05,
              help="Multiplies the end-space heat transfer of the stationary walls: housing inside, end caps and "
                   "the end faces of the stator laminations and wedges (0 = no convection)."),
    )),
    ("Mechanical losses", (
        Param("th_p_bearing", "Bearing friction at the reference speed [W] (both bearings)", 0.0, minimum=0.0,
              maximum=1e6, help="∝ n; half in each bearing."),
        Param("th_p_windage", "Windage at the reference speed [W]", 0.0, minimum=0.0, maximum=1e6,
              help="∝ n³; heats the air gap and the end spaces (half each)."),
        Param("th_n_ref", "Reference speed [rpm]", 10000.0, minimum=1.0, maximum=1e6),
    )),
    ("Temperature limits", (
        Param("th_lim_winding", "Stator winding (hot spot) [°C]", 180.0, minimum=20.0, maximum=400.0,
              help="Insulation class H: 180 °C, F: 155 °C, N: 200 °C, R: 220 °C."),
        Param("th_lim_field", "Field winding (hot spot) [°C]", 180.0, minimum=20.0, maximum=400.0),
        Param("th_lim_magnet", "Magnets [°C] (0 = maximum working temperature of the grade)", 0.0, minimum=0.0,
              maximum=400.0),
    )),
)
COOLING_PARAMS: tuple[Param, ...] = tuple(p for _, ps in (*COOLING_GROUPS, *FRAME_GROUPS) for p in ps)
COOLING_KEYS = frozenset(p.key for p in COOLING_PARAMS)

COUPLINGS = (("standard", "Copper R(T) both ways, magnets one way"),
             ("full", "Both ways (maps at three magnet temperatures)"),
             ("one_way", "One way (temperatures from the losses only)"))

_th = _on("run_thermal")
FE_MODELS = ("hybrid", "conductors")  # the cross-sections solved by FE (th_model)
THERMAL_ANALYSIS_PARAMS: tuple[Param, ...] = (
    Param("run_thermal", "Thermal model (temperatures, continuous torque)", False, "bool",
          help="Temperatures of the machine from its losses with the cooling of the Cooling tab: a 2D heat-flow mesh of "
               "the cross-section (seconds) and a thermal network with the axial parts. The results are "
               "evaluated live from the electromagnetic results."),
    Param("th_model", "Cross-section", "hybrid", "choice",
          (("hybrid", "FE (2D mesh) + network (hybrid)"),
           ("conductors", "FE with every conductor meshed + network"), ("network", "Network only (analytic)")),
          visible=_th,
          help="<b>Hybrid</b>: the cross-section is solved by FE on the 2D mesh and reduced exactly to the mean "
               "temperatures of its regions; the winding is a homogeneous region of the slot (conductivity of the "
               "copper in its impregnation). <b>Conductors meshed</b>: as hybrid, but every conductor of the slot "
               "fill (Winding view › Slot Fill: round wires with their strands, or hairpins) is drawn and meshed – "
               "copper, and the impregnation between them; the winding node is the copper itself (its losses, its "
               "mean temperature, its hot spot in the hottest conductor). Slower to mesh with many wires. "
               "<b>Network only</b>: analytic resistances of the cross-section (fast, no field run; an "
               "approximation)."),
    Param("th_slices", "Axial slices", 4, "int", minimum=1, maximum=20, visible=_th,
          help="The active part in n slices along the stack: the coolant heats up along it and the hot spot moves "
               "towards the outlet."),
    Param("th_coupling", "Coupling with the electromagnetics", "standard", "choice", COUPLINGS, visible=_th,
          help="<b>Standard</b>: the copper losses follow the winding temperature (R(T), exact at the current of "
               "the operating point); the magnets' flux and losses stay at the magnet temperature of the "
               "Excitation tab (the computed magnet temperature is compared with it). <b>Both ways</b> (machines with "
               "magnets): the loss maps also at T_mag ± ΔT (two extra loss-map runs); losses and current are "
               "interpolated at the mean magnet temperature of the network and iterated with it (steady states and "
               "the transients). <b>One way</b>: the losses as computed (copper at its set temperature)."),
    Param("th_full_dt", "ΔT of the extra magnet temperatures [K]", 40.0, minimum=5.0, maximum=150.0, visible=lambda p:
          bool(p.get("run_thermal")) and p.get("th_coupling") == "full"),
    Param("th_op", "Operating point (single OP)", True, "bool", visible=_th,
          help="Steady temperatures at the single operating point (Operating Point tab): needs its losses."),
    Param("th_s1", "Continuous torque S1 (efficiency map)", True, "bool", visible=_th,
          help="The torque the machine can deliver continuously at every speed within the temperature limits – "
               "from the efficiency map."),
    Param("th_peak", "Peak-torque duration", True, "bool", visible=_th,
          help="How long torques above S1 can be held from the start temperature, at the speed below."),
    Param("th_peak_speed", "Speed of the peak duration [rpm] (0 = speed of the operating point)", 0.0, minimum=0.0,
          maximum=1e6, visible=lambda p: bool(p.get("run_thermal")) and bool(p.get("th_peak"))),
    Param("th_cycle", "Load profile (transient)", True, "bool", visible=_th,
          help="Temperatures along the load profile of the Operating Point tab (drive cycle / duty type), with the "
               "magnets' demagnetisation margin when the critical current was computed."),
    Param("th_t0", "Start temperature [°C]", 40.0, minimum=-60.0, maximum=250.0, visible=_th,
          help="Uniform temperature of the machine at the start of the peak duration and the load profile."),
)
THERMAL_ANALYSIS_KEYS = frozenset(p.key for p in THERMAL_ANALYSIS_PARAMS)
