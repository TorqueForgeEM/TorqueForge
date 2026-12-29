# Thermal model

Radial-flux machines with one air gap: inner and outer rotor, PMSM/IPMSM/SPMSM, EESM, IM
cross-sections. Not covered: double-rotor machines and yokeless stators (the setup refuses them with a message).

## Structure

| Module | Content |
|---|---|
| `thermal/params.py` | Cooling-tab inputs (`COOLING_PARAMS`) and Thermal-card inputs (`THERMAL_ANALYSIS_PARAMS`) |
| `thermal/props.py` | Materials and fluids (air, water-glycol, oils, laminations, magnets, sleeves, impregnations) |
| `thermal/correlations.py` | Heat-transfer correlations (air gap, ducts, natural/forced convection, end space, radiation, fins) |
| `thermal/network.py` | Lumped network: nodes, links (negative ones for Mellor T elements), blocks, advection, temperature-dependent copper sources; exact steady state and exact transient (matrix exponential) |
| `thermal/setup.py` | `ThermalSetup`: geometry, materials and inputs of a session in the units of the model |
| `thermal/section_fe.py` | FE cross-section on FEMM's heat-flow mesh, reduced exactly to region means and ports |
| `thermal/section_analytic.py` | Analytic cross-section (fallback without FEMM results) |
| `thermal/builder.py` | The machine network: cross-section per axial slice, axial conduction, end windings, end spaces, housing, water jacket, shaft, bearings, ambient |
| `thermal/analysis.py` | Operating point, S1 curve, peak-torque duration, load-profile transient, demagnetisation reserve |
| `thermal/evaluate.py` | Glue to the session: losses from the analyses, which cross-section, notes |
| `thermal/section_flows.py` | Heat flows inside the cross-section (detail view): analytic blocks; FE interface flows as a stored linear operator |
| `thermal/plots.py` | Graphs of the Thermal tab |
| `torqueforge3d/thermal3d.py` | Temperature field of the thermal operating point on the 3D model (Results › Fields › 3D) |

## Model

**Hybrid cross-section.** FEMM meshes the 2D cross-section as a heat-flow problem (`section_fe.py`). The FE
conductance matrix is built from FEMM's mesh with linear elements. Interface elements carry the contact
resistances: slot liner plus the gap behind it, magnet bond, lamination to housing. The periodic boundaries are
coupled. The matrix is then reduced exactly (static condensation) to the mean temperature of every region and
four ports (stator back, stator bore, rotor surface, rotor back). The air of the air gap, up to the envelope of
the pole shoes / magnets and tooth tips, belongs to the ports. The gap itself is the network's air-gap link, so
it is counted once (`gap_air_to_skin`). Unit fields of every region heat give the hot
spots in the section. The hot spots use the heat every region gives into the cross-section at the solved
temperatures (G·T of the network's cross-section block): its own losses plus what reaches it axially, e.g. from a
hotter end winding. The field then has exactly the region means of the network. If no FE section exists yet (or the Thermal card says "network"), exact 1D radial and slab
elements are used instead. The field coils are modelled as cuboids (Mellor elements in both directions).
Wedges, pole separators and magnets take their faces from the drawn pieces (`setup.section_contacts`): length,
depth of the heat flow behind each face (inward normals through the piece, halved where they end on another
cooled face) and the air between the face and the air gap. Each face counts as a slab with uniform heat
(3·k·s/d), in series with the liner / magnet bond and the coil behind it, as in the FE section. Against the FE
section the separators of the EESM are within 2 K (they were 12–25 K too hot with their earlier link to the
iron), the magnets within about 1 K. The sleeve is an exact slab between the magnets and the air gap.

**Views of the network.** *Thermal: network and heat flows* shows the parts in columns, with the cross-section as
one bar (the net heat of every region into it, of every surface out of it). A click on the bar, or the graph
*Thermal: heat flows inside the cross-section*, opens the detail view: the regions, the internal nodes and the
four surfaces in radial order with the heat between them, summed over the stack. Analytic section: the flows of
its 1D elements. FE section: the heat across the region interfaces of the FE solution, from the nodal residuals of
every region's elements (exact and conservative; at a node shared by n owners the heat from A to B is
(φ_A − φ_B)/n). It is stored with the section as a linear operator on the network's variables. Sections solved
before this view lack it, and the view asks for a new Run Analysis.

**Meshed conductors** (Thermal › Cross-section: "FE with every conductor meshed"). The stator slots hold the
slot fill of the winding (Windings tab › Conductors, drawn in the Slot Fill view): round wires (turns × strands
in hand) or hairpins, placed with the slot
liner and the enamel from the winding inputs (`setup.slot_conductor_layout`). They are drawn as bare copper into the
FEMM heat-flow model of every slot of the section; the reference slot is turned by the slot's centre angle
(`section_fe.meshed_slots`). The divider between the coil sides of a double layer is left out. Between the conductors
lies the impregnation (`slot_fill`: k of resin/air by the impregnation goodness, the enamel counted with it). The
slot liner sits between the slot fill and the iron/wedge. The winding region of the network is then the
copper alone: its losses are spread over the copper, the winding node is its mean temperature, and the hot spot is
the hottest conductor. Heat capacity and axial conduction stay those of the whole slot fill, on the slot area
(`builder.slot_area`, `area_factor` = slot area / copper area). The field winding stays homogeneous.
  - Fallbacks (with a note): hairpins need parallel slots and a double layer, otherwise round wires are meshed.
    More than 1500 conductors per slot keep the homogeneous winding. A slot cut by the sector side, or conductors
    closer than 2 µm to each other or the wall, keep that slot homogeneous (`winding_slot`: the homogeneous slot
    conductivity).
  - Changing the conductor shape, strands, liner, enamel or k_Cu re-solves the cross-section (part fingerprint).
  - The Fields view (Thermal – Cross-Section Temperature) draws the outline of every meshed conductor; the hot spot
    is labelled "Stator conductors".
  - **AC winding losses per conductor** (`ac_share.py`). With the AC winding losses of the Operating Point
    (Windings tab › AC winding losses), each meshed conductor gets the AC excess P_AC − P_DC that the AC result
    gives at its coil side and radial position in the slot. That is the mean over all slots, interpolated along
    the coil side where the two placements differ. The DC part stays uniform over the copper.
  - The conductors of the reference slot form classes per coil side and radial position, at most 24 per side.
    For every class, `section_fe.reduce` gives an exact redistribution pattern. It moves a unit heat from the
    uniform winding heat to the class and so carries no net heat:
    - the equivalent network sources at the regions and ports (`e`);
    - the extra field (`V`), which has zero mean in every region and is zero at the ports.
  - Check: the patterns match a direct FE solution to 2·10⁻¹⁶ K (`check["pattern_dev_K"]`). The field keeps exactly
    the region means of the network.
  - The network gets these sources with R(T) of the winding node (`Network.controlled_source`); the field and its
    hot spot get the pattern fields.
  - The amount follows the AC excess of every load (`p_cu_ac`: Operating Point, efficiency map with AC losses); the
    shape is that of the Operating Point. The AC excess heats the active part only; the end windings get their
    length share of the DC part.
  - Default IPMSM at 3000 rpm, AC method A: hairpins (k_AC = 1.19)
    have 54 % of the excess in the conductor next to the opening; the hot spot moves there, from 105.8 to 106.6 °C.
    Round wire (k_AC = 1.06): from 106.1 to 106.3 °C.
  - Default IPMSM at its thermal operating point (FEMM): 10 round wires per
    slot give a copper mean of 101.9 °C against 97.2 °C homogeneous, hot spot 105.2 against 102.5 °C. Hairpins
    (parallel slots, double layer, 10 per slot) give 99.2 against 94.2 °C, hot spot 102.7 against 99.7 °C. The copper
    keeps apart from the slot wall by the impregnation the homogeneous model spreads over the slot. Section solve
    0.9 s (39k elements) and 2.0 s (89k) against 0.5 s; our assembly matches FEMM's own solution to 0.07 %.

**Axial direction.** The section is used in `th_slices` slices. Between them run the axial conductances of
every region (Mellor T: the −R/6 centre branch makes the mean temperature exact for uniform heat for any number of
slices). Each end winding is a T element (−R/3) on the slot exit. Its hot spot is the apex of the parabolic profile
between the two slot exits, 1.5 × (mean − exit) above them; it counts for the limits. Field end windings are handled the same way.

**Heat-transfer paths.**
- Air gap: Becker–Kaye / Taylor–Couette (laminar, Taylor vortices, turbulent), factor `th_gap_factor`.
- End space: h = k1(1 + k2·v^k3) at the rotor tip speed × `th_es_vfactor` (Schubert, Mellor, Staton, custom). It applies to the end windings, field end windings, lamination faces, housing overhang, end cap and shaft, each group with its own factor on h (`th_es_f_ew` stator end windings, `th_es_f_field` field end windings, `th_es_f_rotor` rotor faces and shaft, `th_es_f_frame` housing, end caps and stator faces; 0 = no convection). The end-space air is one mixed node per side.
- Water jacket: Gnielinski / laminar Shah–London in spiral or axial channels, with upwind advection along the flow. The coolant heats up from the inlet to the outlet.
- Housing to the ambient: natural convection (Churchill–Chu), forced convection along the housing, radiation, fins.
- Oil spray on the end windings, hollow-shaft cooling, bearings (equivalent gaps), bearing friction and windage as heat sources.
- Bearings and end caps (inputs: Geometry › Thermal, stored in the section `cooling`): each bearing has its own bore d, outer
  diameter D and width B (`th_b_d_de`, `th_b_od_de`, `th_b_w_de`; NDE the same unless `th_b_same` is unticked; 0 =
  automatic: d = shaft diameter, D = 1.8·d, B = 0.3·d, at least 10 mm). Bearing node `bearing.side` between the shaft end
  (contact π·d·B) and the end cap (π·D·B), each contact half the equivalent gap `th_gap_bearing`. The shaft end has the
  full shaft over the overhang and the seat diameter d through the end cap. Each end cap is `th_ec_rings` concentric
  rings of equal radial width from the bearing seat D/2 to the housing inner radius (nodes `end_cap.side.k`, inside out;
  the outermost holds the rim under the housing wall). A ring node sits at √(r_k·r_k+1), so the radial resistances add
  up to ln(r_hous_in/(D/2))/(2π·k·t) for any number of rings; every ring has its share of the inner face (end-space air)
  and of the outer face (ambient); the outermost connects radially to the inner wall and axially through the wall into
  the housing overhang. Bearing dimensions that do not fit (a bore larger than the shaft, D beyond 95 % of the housing
  inner radius) are limited, with a note. While Geometry › Thermal is in front, the drawing shows the axial section
  of these parts (`thermal/frame_section.py`): stack, rotor, winding with end windings, housing with the jacket
  channels, end caps with their ring boundaries, bearings and the stepped shaft, dimensioned with the values of the
  tab; the hovered or edited field is drawn red.
- Copper losses grow with temperature: P = P_ref(1 + α(T − T_ref)), solved exactly in the matrix. If the cooling cannot keep up, the model reports a thermal runaway.

**Coupling with the electromagnetics** (`th_coupling`):
- `standard` (default): copper two-way (the losses follow the copper temperature), magnets one-way (the magnet temperature is checked against its limit).
- `one_way`: losses as computed.
- `full` (machines with magnets): additionally the magnets two-way. Run Analysis solves the loss maps twice more, at T_mag − ΔT and T_mag + ΔT (`th_full_dt`, default 40 K). Only the magnets' H_c changes in these models (B_r(T) of the grade, k_Br), so the runs take the same points and time as the loss maps; they are a part of their own (`effmap_temps`, result `StudyResult.lossmap_temps`).
  - Every loss component and the phase current of the three efficiency maps are interpolated piecewise linearly in the magnet temperature, beyond the range linearly from the end segment (with a note).
  - The magnet temperature is the mean of the magnet nodes. Steady states (operating point, S1, hot start of the peak duration) iterate it to 0.1 K. The transients (peak duration, load profile) take the losses of every step at the magnet temperature at its start.
  - The losses of the maps themselves (S1, peak duration) are then exact at the three temperatures. Other losses (the single operating point's rotation, the drive-cycle losses) get the change of the map at their speed and torque added. Braking samples use the motor map at |T|.
  - The S1 search and the peak duration stay below the lowest torque envelope of the three maps.
  - The demagnetisation reserve along the load profile uses the current at the magnet temperature.
  - Without magnets, efficiency map or the extra maps, `full` is evaluated as `standard`, with a note.

**Results.**
- Operating point: temperatures of all parts, hot spots. It takes the losses of the rotation
  over the full period: with it ticked the rotation runs the full period even if 1/6 is chosen (the Analyses text
  says so). The temperature field of the cross-section is a field view, **Fields › Thermal – Cross-Section
  Temperature** (the FE heat-flow mesh, hottest slice, the hot spot of every region marked, sector or whole machine,
  region read-out); **Show 2D Fields ›** of the operating-point and network graphs leads there, **Show 3D Fields ›**
  to the same view on the 3D model. It needs the FE
  cross-section solved by Run Analysis; until then the thermal notes say why it is missing.
- S1 curve: highest continuous torque per speed from the efficiency map, by bisection on the most limiting part.
- Peak-torque duration from cold and from hot (S1).
- Load-profile transient: exact matrix exponential per step. It gives the demagnetisation reserve when the demagnetisation check has run.
- 3D temperature view (window with the 3D additions, `TorqueForge.bat`): **Results › Fields › 3D** with the view
  **Thermal – Cross-Section Temperature** (or **Show 3D Fields ›** above a thermal graph; the 3D Model view itself is
  not coloured).
  It colours the 3D model by the temperature of the thermal operating point (`torqueforge3d/thermal3d.py`):
  - in the cross-section the FE field of every axial slice, interpolated linearly in its element (exact for the
    linear elements); a point of another sector copy is turned into the solved sector, a skewed rotor segment back by
    its skew angle;
  - along the axis linear between the slice centres; from the outer slice centres to the stack ends every region
    changes by its end node (`r.DE` / `r.NDE`) minus its slice mean;
  - the shaft (not meshed) from the shaft nodes of each slice;
  - end windings: the T-element of the network – uniform heat along the conductor, conduction to both slot exits –
    gives a parabola over the conductor length, T = T_exit + 6·(T_mean − T_exit)·s·(1 − s) (mean = node
    `end_winding.side`, apex 1.5 × the mean excess); its exit value follows the FE field at both slot ends of each
    conductor, so the end winding continues the slot without a step (EESM: `field_end.side`);
  - housing: axial profile `frame.DE` – `housing.s` – `frame.NDE`; coolant from `jacket inlet` along the slices;
    end caps: linear over the radius between their ring nodes; bearings: their nodes; shaft ends: `shaft.DE` /
    `shaft.NDE`;
  - on the cut faces the same field inside the bodies;
  - grey: outside the thermal model. It needs an FE cross-section (Thermal › Cross-section: hybrid or meshed
    conductors).

## Inputs and defaults

Every value the model uses can be set in the Cooling tab (API: `set_cooling(...)`, public names in
`naming.py`). Temperature limits default to 180 °C for both windings. The magnet limit comes from the grade's
maximum working temperature, or 150 °C if the grade has none (with a note). Conductivities and correlations come
from the literature: VDI-Wärmeatlas, Incropera, Staton/Boglietti/Cavagnino (impregnation goodness, interface
gaps), Becker–Kaye, Gnielinski, Churchill–Chu, Schubert/Mellor (end space).
