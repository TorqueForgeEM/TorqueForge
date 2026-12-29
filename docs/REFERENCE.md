# TorqueForge in detail

Every feature of the program with its inputs, limits and conventions. The overview is in the [README](../README.md), the
methods and models are in the handbook (**Help** in the program), scripting is in [docs/scripting](scripting/README.md).

2D fields are solved by the built-in field solver; [FEMM 5](https://www.femm.info/doku/doku.php?id=download5) can be chosen
instead (*FEMM › Field solver*).

## Project files (.tqf)

**Open / Save / Save as…** at the top left (Ctrl+O, Ctrl+S, Ctrl+Shift+S) store the whole session in one
TorqueForge project file `*.tqf`: topology, geometry, winding, excitation, materials, FEMM and analysis settings,
display options and – if they belong to the current inputs – all results (so a reopened project shows them at
once and nothing is solved again). The file is binary (compressed, with a checksum against damage): a JSON
manifest with all inputs and the results as pure data (a JSON description of the result objects and a
NumPy archive of their arrays). It carries a **file format
version** and the TorqueForge version that wrote it: older formats are upgraded when they are opened, files of a
newer format are refused with a clear message, and inputs that a later version no longer knows are skipped (new
inputs keep their defaults). If results cannot be restored (e.g. after larger changes of the tool), the project
opens with all inputs and the analyses are run again. Results are rebuilt only from a fixed list of TorqueForge result classes
by setting their attributes – no function named in the file is called, so a foreign file cannot run code (files
of format 1, which stored a Python pickle, are read with an unpickler limited to exactly these classes).
A damaged file (checksum) still opens with its inputs if their block is intact – without the results, with a
warning.

Unsaved changes (inputs or new results) are marked with "*" in the window title; Close, Open and New ask to save
them first (Save / Discard / Cancel), and only then. After a change of the topology, Save asks before the new
machine overwrites the project file of the old one (Save As… is the default), and Save asks as well when the file
was changed on disk by another window since it was opened or saved. Keyboard: Tab reaches the step bar, ←/→ there
(or Ctrl+PgDown / Ctrl+PgUp anywhere) go to the next / previous step or setting.

## Scripting API (Python, MATLAB)

Everything the GUI does is scriptable with `torqueforge.api`: build the complete model, run every analysis and read
every result. Scripts run **invisible** by default (no window, FEMM hidden); `Model(..., visible=True)` shows the
TorqueForge window following the script, `model.show()` hands the model to the window and continues with what was
changed or solved in it.

```python
from torqueforge.api import Model

model = Model("ipmsm_v")                                     # torqueforge.api.types(): all 68 machine types
model.set_stator(stator_outer_radius=120.0, stack_length=80.0)
model.set("magnet_grade", "N45")                             # any input by its name; model.describe(name)
results = model.run("static", "rotation", progress=print)
print(results.summary_text())
torque = results.get("rotation.torque")                      # every result by its path, as numpy arrays
model.save("my_machine.tqf")                                 # project with results – opens in the GUI
```

Input names follow one convention (English `snake_case`, component first, no units in names: `pole_pairs`,
`slot_opening_width`, `stator_steel_grade`, `run_flux_map`); the short keys of the project files are accepted too.
**Save as… → .py / .m** writes a model built in the GUI as a Python or MATLAB script of this API; **Open** loads a
`.py` model script back into the GUI (not in the demo edition, which offers neither). Run scripts with `python my_machine.py`, `uv run torqueforge my_machine.py` or
`TorqueForge3DScript.exe my_machine.py`.

Documentation: [guide](scripting/README.md) (concepts, workflow, every method, MATLAB, examples) ·
[input reference](scripting/reference.md) (every input, generated) · [results reference](scripting/results.md).

## Machine Geometry Drawer

Interactive, parametric cross-section editor for **68 machine types** in three arrangements: **inner runner**
(rotor inside the stator), **outer runner** (rotor outside the stator) and **double rotor** (one stator with
slots on both sides between an inner and an outer rotor). Each of the 20 EESM, PMSM, SynRM and PMa-SynRM rotor
topologies of the table exists in all three arrangements (60 types; the salient-pole EESM outer rotor offers
eccentric and concentric pole shoes); the 8 HESM rotors (isotropic or anisotropic EESM rotor × 4 magnet
arrangements) exist as inner runners only:

| Family | Topology | Rotor |
|---|---|---|
| EESM | Isotropic (non-salient) | Cylindrical rotor with distributed field-winding slots |
| EESM | Anisotropic (salient pole) | Field coil on pole body; eccentric, sinusoidal or concentric pole shoe; corner radii under the shoe and at the pole root |
| HESM (inner runner) | Isotropic or anisotropic EESM rotor × spoke / interior bar / interior V / surface magnets | Hybrid excitation: field winding plus magnets in the lamination (spoke on the q-axis, magnetised towards the north pole; bar, V and inset surface magnets in the pole), aiding the field winding at positive field current (a negative field current – I_f,min < 0 – weakens them) |
| PMSM › SPM | Arc magnets | Surface magnets (radial or parallel magnetisation) |
| PMSM › SPM | Bread-loaf magnets | Outer magnet arc of smaller radius: thinner edges, more sinusoidal field |
| PMSM › SPM | Bar magnets (flat) | Rectangular magnets glued onto flat seats in the back iron; the air gap entered is the smallest one (inner rotor: at the magnet corners, outer rotor: at the pole centre) |
| PMSM › SPM | Inset magnets | Magnets sunk into the rotor, iron teeth between them (saliency) |
| PMSM › SPM | Consequent pole | Magnets (all north) on every other pole, iron poles between; modelled with a periodic pole-pair sector |
| PMSM › SPM | Halbach array | 2–8 segments per pole with rotating magnetisation, field focused into the air gap |
| PMSM › IPM | Single bar (I) | One flat magnet per pole (optionally split by a centre web), end pockets to the bridge |
| PMSM › IPM | Single V / Double V | V-shaped magnets with flux barriers (barrier tips reach the outer bridges) |
| PMSM › IPM | V + bar (Δ) | V layer plus a flat magnet above it |
| PMSM › IPM | Spoke | Tangentially magnetised radial magnets |
| SynRM | Fluid-shaped / circular-arc / U-shaped / straight barriers | 1–4 barrier layers per pole |
| SynRM | Salient pole (cut-outs) | Iron poles with deep cut-outs centred on the pole axes |
| PMa-SynRM | Fluid barriers + magnets / U barriers + magnets | Magnets in the middle of the barriers (width per layer) |

Every rotor is drawn, dimensioned and modelled in FEMM. Halbach arrays are either **segmented** (every segment magnetised uniformly, turning by 180°/m relative to the local radial direction from segment to segment – m = 2: 90°, m = 4: 45°) or **ideal** (continuous rotation inside the magnets, a reference; FEMM evaluates the direction per element). The cross-section shows the **magnetisation direction** of every magnet piece as an arrow (each Halbach and arc segment separately; *Display › Show Magnetisation Direction*), with the same directions as the FEMM model. Magnets whose magnetisation does not follow from their shape (arc segments, Halbach, magnets inside curved barriers) carry their direction explicitly. Each arrow sits in the middle of its magnet (its centroid, or for thin arcs the middle along the radius through it). U barriers (inner rotors) have legs parallel to the pole boundaries, spaced like the bottoms so the iron paths between the layers keep their width; `u_ratio` sets the bottom width of the layer nearest to the gap. Air pockets of V and V + bar rotors end at the pole boundary with an iron web of two bridge widths to the neighbouring pole; a magnet reaching over the pole boundary makes the geometry invalid. For all reluctance rotors, the pole axis is the low-permeance direction (d-axis), so that γ = 0…90° gives motoring torque.

**Imported geometry (DXF):** instead of a parametric design, the rotor, the stator or both can come from a DXF drawing (*Topology › Import DXF…*; scripts: `Model.import_dxf`). Every region gets its role by a point clicked into it (rotor: iron, magnet, field coil, shaft, wedge; stator: iron, coil, wedge – the rest is air); the other poles and slots are found by symmetry. Pole and slot count, the pole axis (d-axis) and the slot axis are detected and turned into the frame of the parametric machines, so winding, rotor position and current angle mean the same; the part that stays parametric is scaled to keep the air gap. Imported machines run every analysis of the parametric ones (validated: the imported drawing of a parametric machine gives its torque within 0.5 %). DXF reading: ezdxf (MIT).

The topology is chosen in the first step, **Topology**: the **stator/rotor arrangement** (inner runner, outer
runner, double rotor) and the **rotor family** (EESM, PMSM, SynRM, PMa-SynRM) as buttons with schematic
cross-sections, then the exact **rotor design** of that family from a drop-down list (PMSM grouped into SPM and
IPM). Switching the arrangement keeps the rotor design; switching the family recalls the design used last in it.

With **Scale the whole machine with the stator outer radius R_out** (Stator tab) a change of R_out scales every
length of stator and rotor by the same factor (radii, slots, magnets, barriers, air gap); angles, ratios and counts
stay.

**Outer runners:** the stator has its slots at the outside R_out (R_in is the inner hub), the rotor is a ring
around it: `r_in` is its radius at the air gap, `r_out` its outside. Straight constructions (surface and inset
magnets, bars, V layers, spokes, salient poles with coils, rotor slots) are built natively, mirrored at the air
gap (V layers open towards the gap, salient poles protrude inwards). The fluid, circular-arc and straight flux
barriers of the reluctance rotors are the inversion z → r_gap²/z̄ of the inner-rotor barriers at the gap circle:
the inversion is conformal, so the flow lines of the inner rotor become flow lines of the outer one. U barriers are
built natively: nested U layers opening towards the gap with legs parallel to the pole axis (the pole narrows
towards the gap of an outer rotor). Like every template, the outer runners start with 54 slots / 6 poles (q = 3), with a thinner rotor ring than the inner runners.

**Double rotor:** (the stator construction is chosen in the Topology step) one stator with the same winding in the slots at its bore (inner air gap) and at its outside
(outer air gap, slot dimensions `so_*`), both in series; inner and outer rotor have the same topology (outer
rotor parameters `o_*`; defaults: the inner rotor scaled to the stator bore, the outer rotor taken from the outer runner of the same topology, moved to the outer air gap and only slightly thickened). *Stator Construction* selects the stator: slots on both sides with a common yoke (two windings in series), or **yokeless, segmented**: separate parallel-sided tooth segments reach from the inner to the outer air gap (tooth tips on both sides: `B_s0`/`H_s0`/`H_s1` inside, `so_B_s0`/`so_H_s0`/`so_H_s1` outside), the slots run through and hold one winding, and the flux passes radially from rotor to rotor through the teeth – no yoke iron (less mass and iron loss); tooth-coil windings (coil span 1, e.g. 12 slots / 8 or 10 poles) suit it best. In FEMM every tooth segment is a separate iron region. Both rotors drive their flux radially *outwards* at the
first pole, so the flux passes straight through the stator (thin yoke) and both windings add up. The FEMM model
has one air-gap element per gap; the torque is the sum of both.

![Outer runners and double-rotor machines](outer_double_overview.png)

The topology selector is organised as this tree. If you switch the topology while results exist, the app asks for confirmation first, because the results of the old machine are discarded.

All types share a parametric stator (parallel tooth or parallel slot). The view can be a sector (any number of poles/slots) or the full machine. Plots can be exported as PNG/SVG/PDF, and the geometry (*Export Geometry…* in the Geometry step) as JSON, including the FEMM block-label seed points, or as a DXF drawing (one closed outline per region, a layer per part and region; a DXF export imports back into the same machine).

The inputs on the left are a **step bar**: you work through the design from left to right – **1 Topology** → **2 Geometry** (Stator incl. the stack length and the rotor step skew, Rotor, Pole Slot Combination Matrix) → **3 Windings** (incl. the strands in hand of a round-wire turn and the phase resistance) → **4 Materials** → **5 Operating Point** (*Drive Limits*: Î_max, I_f,max, DC-link voltage U_dc and the maximum speed n_max – the speed axis of torque–speed curve and efficiency map and the speed of the stresses; *Single Operating Point*: speed and currents of rotation, single position and open circuit; *Drive Temperatures* of the stator winding, the field winding and the magnets; *Load Profile*: drive cycle with a vehicle model, duty type S1/S2/S3/S6 or an imported profile, its losses: Analyses › Drive-cycle losses; the cross-section highlights the coils of the winding whose current you edit; the field coil sides are marked F+ / F− – current out of / into the plane, by the rule of the FEMM model: the counter-clockwise side of a north pole carries +J) → **6 Analyses** (the runs are set up and started here: every analysis is a card with its own symbol and colour – ↻ rotation (ticked by default) (losses only for a full rotation – there is no losses card of its own; their graphs and table section carry their own symbol P), ψ flux maps, T torque–speed, η efficiency map, L drive-cycle losses (along the load profile of the Operating Point tab – ticks the efficiency map, shown greyed, as they come from it), D demagnetisation check, Ic critical current, σ mechanics, the colours running from dark blue at the top to the logo orange at the bottom – its settings indented below the tick, every option with a ? help; the run button sits at the end of this step; the same symbol and colour mark its graphs, field views, table sections and the efficiency tab in the results). Steps already passed are filled blue, the current one is orange; *Back / Next* under the page moves one step. **Calibration**, **FEMM** (model settings) and **Display** (theme, view, colours) are settings, set apart on the right of the bar.

**Magnet temperature** (Operating Point, PM machines): the remanence follows B_r(T) = B_r,20·(1 + α_Br·(T − 20 °C))
with the temperature coefficient α_Br of the magnet (Materials tab; default −0.12 %/K for NdFeB, SmCo about
−0.035 %/K, ferrite about −0.2 %/K). The linear demagnetisation line keeps its recoil permeability, so H_c follows
B_r; the B–H view of the magnets shows the line at the magnet temperature. 20 °C gives the data-sheet values. The
magnet temperature enters the FEMM model (a change discards the results).

**Calibration** (settings tab; the B–H view opens next to it with the calibrated curves): factors on the material data to match the model to measurements (1 = the
Materials data as they are):

| Group | Factor | Acts on | Re-run |
|---|---|---|---|
| Stator lamination | saturation k_H | the field the polarisation of the stator steel needs: B = J(H/k_H) + μ0·H, the vacuum part μ0·H unscaled (linear lamination: μr / k_H); the B–H view shows the calibrated curve | yes |
| Stator lamination | iron losses k_Fe | all stator iron losses (hysteresis, eddy current, excess) | no, live |
| Rotor lamination | saturation k_H | the same for the rotor B–H curve | yes |
| Rotor lamination | iron losses k_Fe | all rotor iron losses | no, live |
| Magnets (PM machines) | k_Br | remanence of the magnets (after the temperature correction), H_c follows | yes |
| Magnets (PM machines) | magnet losses k_PM | the eddy-current losses in the magnets (e.g. PWM ripple and field reaction, not in the model) | no, live |
| Rotor sleeve | sleeve losses k_SL | the eddy-current losses in the sleeve | no, live |
| Rotor wedges | wedge losses k_WD | the eddy-current losses in metallic slot wedges and pole separators | no, live |
| Windings | k_R, k_Rf | the estimated phase and field resistances (copper losses, voltage drop, field voltage) | no, live |


In the **Windings** tab the winding is set by the **turns per coil** N_c and the **parallel paths** a. Conductors per slot: N_slot = 2·N_c for double layer, N_slot = N_c for single layer. Series turns per phase: N_s = Q·N_slot/(6a). Older projects and scripts given in turns per slot are converted to the same machine. Only values of a where all branches induce the same voltage are accepted (single layer a | p, double layer a | 2p, fractional-slot windings a | t or 2t); after a new slot/pole combination or coil span a value that cannot share the coils of a phase is set to the largest possible one below it, and said. A coil span chosen in the Windings tab stays when the slot/pole combination changes and the new one has it (else the best span is taken, and said). The copper fill factors of the stator and field windings give the conductor cross-section, the wire diameter and the copper current density. Whether the stator copper fits into the slot is checked with its insulation: the **slot liner** (default 0.25 mm) lines the whole slot perimeter (no phase separator between the layers), the **conductor enamel** per side (default 0.045 mm, about IEC 60317-0-1 grade 2 of 1 mm wire) enlarges a round wire to d_Cu + 2t and a hairpin rectangle by 2t in width and height; the Slot Fill view gives the highest k_Cu that fits, and it and the Windings tab warn when the copper does not fit. k_Cu, R_s and the FEMM ampere-turns stay bare-copper values – liner and enamel change no result. The **Connection** view of the Winding tab draws all three phases as series chains of coils (slots, turns, polarity) from the phase terminals A, B, C, with the parallel branches stacked, and their ends joined in the star point N or, in delta, each one connected to the terminal of the next phase (A→B, B→C, C→A).

**Star / delta connection** (Windings tab). All phase quantities of the program – current Î, flux linkage, induced voltage, phase resistance – belong to one phase **winding**; the connection only changes how they appear at the terminals and is evaluated without a new FEMM run:

| | Star (Y) | Delta (Δ) |
|---|---|---|
| Voltage limit of a phase winding (SVPWM) | U_dc/√3 | U_dc |
| Line-to-line voltage | √3 · phase voltage (u_AB = e_A − e_B) | phase voltage (u_AB = e_A − e_0) |
| Line current | phase current | √3 · phase current |

With the same winding, delta reaches about √3 times the base speed at √3 times the line current. The torque–speed estimate, the efficiency maps (voltage limit, line voltage and line current), the phase- and line-voltage plots and the report follow the connection. In delta the triplen harmonics of the induced voltage (zero sequence v_0 = (v_A + v_B + v_C)/3) drive a current around the closed delta; the plot shows 3·v_0 and the report its 3rd-harmonic amplitude. The **Winding Diagram** view is the classical developed winding diagram: numbered slots, every coil with its end windings (double layer: top layer solid, bottom layer dashed side by side in the slot) and the series connection of the coils into the parallel branches of the Windings tab: coil-to-coil jumpers below the end windings, every branch from its phase terminal (A, B, C) to the star point N, or in delta to the terminal bus of the next phase (always fits the view); the **Stator View** draws a simplified stator with the coil sides (dot: current out of the plane, cross: into it) and every coil's end winding as an arc, the slots numbered as in the cross-section (slot 1 next to the +x axis, counter-clockwise). Both can show all phases or one.

The **Materials** tab lists every component of stator and rotor: laminations, stator winding and field winding (conductor), slot openings and wedges, air gap, magnets, shaft, flux barriers and separators.

**Laminations:** stator and rotor each select their own **lamination steel**, and a grade is one material: its **B–H curve** (FEMM model) and its **iron-loss data** (sheet thickness, conductivity, density, loss coefficients, stacking factor) belong together. The **material database** has 30 generic grades – 22 non-oriented silicon steels (EN 10106 M…-A, high-permeability NO…-HP, thin high-strength EN 10303 grades) and 8 cobalt-iron grades – each with a B–H curve and loss coefficients fitted to calculated typical losses P(B, f) (50 Hz … 2 kHz); *Data sheet* opens the grade's data sheet with its source. The loss model is chosen per lamination (see *Iron losses* below; preset: Bertotti with all coefficients over B). *Linear μr* and *Custom* (the B–H curve of a database material) take the loss data as entered (P_ref at B_ref / f_ref). Projects of earlier versions with FEMM-library grades get the closest database grade (with a warning; their results are not used). The **stacking factor** k_s of a lamination (iron share of the stack; selecting a grade sets a typical value for its thickness) is one value for everything: it is the lamination fill of the FEMM steel (B = k_s·B_Fe(H) + (1 − k_s)·μ0·H), it scales the iron mass (k_s·ρ·V), and the iron losses use the flux density in the steel, B/k_s, instead of the stack average FEMM returns. Changing it needs a new FEMM run. Each lamination also has its own hysteresis exponent α and excess coefficient k_e; stator teeth and yoke are evaluated with the stator steel, the rotor with the rotor steel. **Show B–H** switches the right panel to the **B–H Curves** view with the B–H curves of both laminations (or the demagnetisation lines of the magnets; a selector switches between them; linear H axis, optionally logarithmic); hovering over an entry of a material list previews its curve, the curves in use are then drawn slightly greyed. Switching between grades with the same B–H curve and stacking factor keeps the FEMM results (the losses are re-evaluated live).

Only the components present in the selected machine type are shown. When you hover over a component or change its material, the cross-section highlights it: everything else is faded and the component is outlined and labelled.

The **Sector view / Full machine** button at the top right of the cross-section switches between the sector and the full machine (same setting as *Display › View Mode*).

When you hover over a geometry parameter or edit it, the cross-section shows the dimension it controls: a dimension line, radius, angle or highlighted region with its current value. Stator dimensions are drawn at slot 1, rotor dimensions at the first pole. The value is the one drawn and computed: where the geometry had to shorten an input (a magnet or barrier ending at the outer bridge) or an input is only a minimum (outer bridges), the input follows in brackets, e.g. `l_barrier = 6.00 mm (input 7.00)`. The overlay can be switched off under *Display*.

A geometry is shown as valid only if it passes the checks that a FEMM model needs: rotor parts stay inside the rotor ring (an inner rotor inside r_out, an outer rotor between its air-gap radius and its outside), neighbouring poles and neighbouring slots do not overlap and the slots stay inside the stator ring. An impossible input is reported with the input and its limit (e.g. *Slot opening B_s0 = 12.5 mm is wider than the slot pitch at the bore (8.49 mm …)*).

![IPMSM](ipmsm_v.png)

```
uv run torqueforge
```

(or double-click `TorqueForge.bat`: the same window with the 3D additions, see TorqueForge 3D below)

### Winding

The **Winding** view contains:

- the coil-span selection, kw1 and σ_d
- the slot layout string and a linear slot layout
- the harmonic spectrum (fractional-slot windings with many sub- and inter-harmonics: the first 40 orders plus the slot harmonics ν = kQ/p ± 1 beyond them, as the title says) and the phasor diagram (slot star)
- the Q × 2p winding-factor matrix, in the Geometry tab next to Stator and Rotor. Select a cell and confirm with *Apply to Machine* to use that slot/pole combination.

The resulting winding colours every stator coil side by phase and current direction (A+/A−, B+/B−, C+/C−). Double-layer windings are drawn side by side: the top layer (the go sides of the coils) goes in the counter-clockwise half of the slot, the bottom layer (the return sides) in the other half – the same names in every view; only a hairpin column in the Slot Fill view stacks them (top layer at the slot opening). Hairpins are offered for a parallel slot and a double-layer winding; the Windings tab then gives the conductor width × height and warns of conductors thinner than 0.5 mm or with an aspect ratio above 10. The JSON export lists phase, sign and a seed point for every coil side. These become the FEMM circuits later.

Geometry can also be generated without the UI:

```python
from torqueforge.geometry import default_params, generate_machine

m = generate_machine("ipmsm_v", default_params("ipmsm_v"), full_machine=True)
m.rotor["magnets_north"]   # shapely geometry
m.rotor_para["region_points"]
```

### FEMM 5 coupling (all rotor types)

The **Operating Point** tab has four groups. **Drive Limits** – what the drive can deliver: the **maximum phase current Î_max** (peak), for an EESM or HESM the **maximum field current I_f,max** and the **minimum field current I_f,min** (default 0), the **DC-link voltage U_dc** and the **maximum speed n_max**; the flux and loss maps (current range up to k·Î_max, field levels I_f,min … I_f,max), the current angle sweep, the torque–speed envelope, the efficiency map, the drive-cycle losses, the electrical limit 3/2·Û·Î_max and the overcurrent of the demagnetisation check use them (a line below shows Ĵ_Cu,max, the phase voltage limit Û and S = 3/2·Û·Î_max). **Single Operating Point** – the speed n, the stator current and the field current of the operating point that the rotation, the single position and the open circuit (Results › Single OP) run at, its copper losses and induced voltages; the current angle **γ is always measured from the q-axis** in the rotor frame (i_d = −Î sin γ, i_q = Î cos γ; projects that gave φ relative to phase A are converted). **Drive Temperatures** – stator winding, field winding and magnets (resistivity of R_s and R_f, B_r and H_c of the magnets). **Load Profile** – see the analyses. Projects of earlier versions get Î_max and I_f,max equal to the currents of their operating point, so their results stay the same. For the stator you set either the **phase current Î** or the **current density in the conductor Ĵ_Cu** – both are **peak values** (rms = peak/√2); the other follows from the conductor cross-section A_Cu = k_Cu·A_slot/N_slot of the Windings tab: Ĵ_Cu = Î/(a·A_Cu). Further the current angle γ (from the q-axis) and, for the EESM, the DC field current I_f (or the current density in the field conductor; a warning appears outside I_f,min … I_f,max, and the field-voltage warning checks the largest |R_f·I_f| against U_dc). In the FEMM model the coil sides are homogenised: each half slot carries a uniform source current density.

The **FEMM** settings tab contains the model settings (the stack length is in the Stator tab, the materials in the Materials step):

- model extent (smallest symmetric sector or the full machine)
- rotor (start) position
- mesh quality, minimum mesh angle and solver precision
- whether the FEMM window is shown
- the number of parallel FEMM processes

**▶ Run analyses** (Analyses step) builds and solves the model in the background. The solutions of a run are spread over several FEMM processes (Solver tab › *Parallel solutions*): **Automatic** uses one per CPU core minus one (at most 20), **Manual** the number you set. The **Results** view shows the torque, the phase flux linkages, the induced voltages and the field plot. The air-gap flux density (B_r and B_t along the air gap) is drawn for the first position of a rotation (graph *Rotation: air-gap flux density (first position)*) and for a single-position result (`run("static")` in scripts, or projects of earlier versions); in scripts it is available as `results.rotation.base.gap_br`, `.gap_bt`, `.gap_angle_deg`.

How the model is built:

- **SPMSM:** drawn from the parameters with true arcs.
- **Outer runners / double rotors:** the rotor outside the stator is a ring from its air-gap element arc to its
  outside (A0 boundary); the rotor position is the *outer* angle of that air-gap element and its torque is the
  reaction of the gap integral. Double rotors have two air-gap elements (torque = sum), the coil sides of the
  outer slots have their own materials ("Coil A+ o", …), current density (same ampere-turns, own area) and groups;
  the flux linkage adds both sides. A double rotor with two field-wound rotors has both field windings in series
  ("Field +/-", "Field o+/o-"). Every rotor's first pole drives flux radially outwards, so the d-axis and the
  current angle γ mean the same for all arrangements.
- **All other rotors:** taken from the preview geometry. Iron, shaft, magnets and field coils become labelled regions, and everything else inside the rotor becomes air (barriers, slot openings, liners, inter-pole space). The shaft and rotor-surface circles are drawn as true arcs. A **hollow shaft** (rotor input *Shaft Bore Radius r_bore*, scripts `shaft_bore_radius`; 0 = solid, the default) is a ring r_bore … r_in: its bore is an air region with its own label (magnetic or non-magnetic shaft), drawn as air in the cross-section, the DXF export and the 3D model. Before every solve, a topology check makes sure that each closed region carries exactly one label.
- **Interior magnets** are magnetised perpendicular to their long side, pointing into their pole.
- **EESM field windings**: turns per pole (Windings tab) and field current (Operating Point tab).
- **Smallest symmetric sector:** t = gcd(Q, p). The sector spans 180°/t with anti-periodic boundaries if Q/t is even, otherwise 360°/t with periodic ones.
- **Air-gap element:** rotor and stator are coupled by an air-gap element. Torque comes from the gap field, and the rotor position is applied without remeshing.
- **Automatic mesh:** element sizes follow the geometry, e.g. a third of the air gap for "Normal".
- **Tested:** a 45° sector and the full 360° model give identical flux linkage and torque. Over one ripple period, the mean torque matches 1.5·p·ψ_d·i_q to within 0.5 %.

### Rotor step skew

Geometry › Active Length: **number of steps N_sk** and the **skew angle θ_sk** (every rotor type). The rotor is N_sk axial segments of equal length, segment k turned by θ_k = θ_sk·((k + ½)/N_sk − ½) – the step approximation of a continuous skew by θ_sk (one slot pitch cancels the slot harmonics, one cogging period 360°/lcm(Q, 2p) the cogging torque). Every analysis solves one 2D slice per segment (**multi-slice**: the same stator currents, the rotor turned by θ_k; N_sk × the FEMM solutions, one batch): torque, flux linkages, induced voltages, flux maps and the current angle sweep are the means of the slices, the losses the mean of the slices' losses, the loss maps average their loss integrals (the ripple from the mean torque curve), the demagnetisation check takes the positions of all slices. The magnets are cut into the segments (their axial segmentation follows the steps, or a multiple of them), and the 3D Model view of TorqueForge 3D (see below) shows the turned segments. The field pictures show the middle slice. Example (IPMSM, 54 slots, 3 steps over one slot pitch): cogging torque 0.91 → 0.06 Nm, torque ripple 4.1 → 1.9 Nm, mean torque −0.5 %.

### Rotor rotation (multistatic)

In the Analyses step, *Rotor rotation* runs over **1/6 electrical period (60°)** or a **full period (360°)** (positions per 60° el.). The former *Single position* analysis has no card any more – a rotation gives torque, flux linkages and field plot at more positions, and the air-gap flux density at its first position. Scripts can still run the single position (`run_static=True`, `run("static")`).

Rotor and stator currents advance synchronously. Every position is a magnetostatic solution in the same FEMM session: only the air-gap element angle and the coil current densities change, so there is no redraw and no remesh, which takes about 0.3 s per position.

The results show:

- mean torque and ripple
- ψ_abc, ψ_d/ψ_q, i_d/i_q
- induced voltage (phase and line-to-line) at a chosen speed
- EESM: field winding voltage (all poles in series): R_f·I_f with the estimated field resistance plus the voltage dψ_f/dt induced by the stator field as the rotor turns (field flux linkage from the field-coil groups); the Operating Point tab shows R_f, U_f = R_f·I_f and P_f
- the rotor in the animated field plots of a sector model either stays in the sector (periodic continuation) or turns out of it with its actual angle (*Display › Rotation animation*; display only)
- an interactive field plot (at one or all rotor positions: **|B|** flux density, **|H|** field strength, **A_z** vector potential or **J_z** current density – chosen next to the view; plus iron-loss density, centrifugal stresses and deformation): **click** into it to read the value of the element there (with its region, the position and, for |B| and |H|, the radial and tangential components). H and J of the first rotor position come from FEMM at every element centroid (point queries sent in blocks over the session socket, ≈ 0.3 s); (element values like B, FEMM's smoothing off); at the further positions of a rotation J_z is the coils' source current density and H follows from B (steel: the stack-averaged B–H curve, other regions: μ_r and coercive field of the first position) – FEMM's point queries would take about as long as the solution itself; |H| includes the coercive field inside the magnets, J_z is non-zero only in the stator and field coils. A_z and J_z use a blue–red scale symmetric about zero and change sign in the periodically continued copy of an anti-periodic sector; the **colour bar** below shows the minimum on the left and the maximum on the right – drag its handles or type the limits, *Auto* restores them (remembered per quantity); values above the upper limit are drawn in a bright reddish white. The rotation uses one colour scale for all rotor positions (99.8th percentile of |B| over every step, at most 2.4 T). **Flux lines** (tick, number of lines adjustable) are contours of the vector potential A_z: FEMM returns A_z per element, the node values are recovered exactly from these element means (first-order elements; normal equations factorised once per mesh). The rotor-position animation updates the plot in place (no rebuild per position); in a sector model the turned rotor is shown periodically continued inside the modelled sector

All results can be exported as CSV. With 1/6 period, the full period of the flux linkage is reconstructed from the three-phase symmetry, A(θ+60°) = −B(θ). This was checked against computed full periods for 48/8 and 12/10.

The current angle is given in the rotor frame, as angle γ from the q-axis (i_d = −Î sin γ, i_q = Î cos γ). The φ input (phase angle relative to phase A) is hidden in the GUI; scripts can still set it (`current_angle_reference="phase_a"`, `current_phase_angle`), and projects that store φ are converted to γ when they are opened.

### Analyses and results

The **Analyses** tab selects what to simulate. You can tick any combination; all of it runs in one FEMM session, and the model is drawn only once.

- rotor rotation (1/6 or full period): torque from the Maxwell stress in the air gap (air-gap element) and, as a check, the
  mean torque from the **virtual work** – the electrical energy converted per period, p/(2π)·Σ∮ i·dψ (independent of the
  air-gap field; a 1/6 period is completed by symmetry). Over a full period also the **shaft torque**: the air-gap torque
  minus the drag of the losses the magnetostatic torque does not contain, (P_Fe + P_magnets + P_sleeve + P_wedges)/Ω.
  Copper losses are supplied electrically and are not part of it; friction and windage are not modelled
- **open circuit (no load)**: the same rotation without stator current – for the EESM only the field winding
  carries its current (the set I_f). Range 1/6 or full period (default: full, so the back-EMF harmonics are exact)
  and its own number of positions (default 24 per 60° el., to resolve the cogging torque). Results: cogging torque
  (pk-pk, min/max), no-load flux linkage ψ_0, the no-load induced voltage at the operating-point speed (phase and
  line-to-line by the star / delta connection, the back-EMF constant k_e in V/krpm, THD and the largest harmonics,
  a harmonic spectrum graph), for the EESM the field winding voltage, and an animated no-load field view
  (*Field – open circuit*, all four field quantities). It is its own part of the run: solved once, kept while the
  inputs stay the same, and listed with its own symbol ○ in the analyses, graphs, table and field views
- losses – only for a **full rotation** (rotation range *Full electrical period*): stator and rotor (field winding) copper, iron, magnet, sleeve and wedge losses, listed in the *Losses (full rotation)* table section with their total. Graphs: the *total breakdown* (every loss source in W and %, with a donut of copper / iron / magnets / sleeve / wedges and the total) and the iron-loss *breakdown* by region and component. Projects and scripts with the former separate *Losses* option (`run_iron_losses`) open as a full-period rotation
- **flux map generation**:
  - rotor position (dropdown): *Fixed rotor position* (one solution per grid point), *1/6 rotation* or *Full rotation* – every grid point is rotated over 60° / 360° el. with the current vector fixed in the rotor frame, and ψ_d, ψ_q and the torque are averaged over the positions (positions per 60° el. are an input; a full period of a half-wave symmetric machine solves half of them)
  - grid type (dropdown), both over field weakening and field strengthening:
    - *Polar* (default): current Î = 0 … k·Î_max × angle γ = −90 … 90°. It follows the current circle, and the no-load point is solved only once
    - *Cartesian*: i_d ∈ [−k·Î_max, k·Î_max] × i_q ∈ [0, k·Î_max]; i_d = 0 is always on the grid (no-load point)
    - the range is set by the drive limit **Î_max** (Operating Point › Drive Limits), not by the current Î of the single operating point: raise Î_max (or k) to extend the maps
  - grid: *Coarse* (Cartesian 9 × 5 = 45, polar 5 × 13 = 53 solutions), *Fine* (Cartesian 17 × 9 = 153, polar 9 × 19 = 153 solutions), or a custom grid; range factor k > 1 covers overload
  - **level placement** (`flux_map_spacing`, also `efficiency_map_spacing` for the loss maps): *Even* (the levels evenly spaced), or *Adaptive* – the even levels plus a few extra levels where this machine needs them (where the iron saturates depends on the geometry; a field winding may saturate within the first tenth of its range). First cheap probes (one solution each at the fixed rotor position, about 35–70 in all: ψ_d, ψ_q along the stator current at γ = 0° / 45° or along i_d and i_q, with a field winding also along the field current at no load and at ½·Î_max); then each extra level goes into the interval whose interpolation is worst – the largest departure of the probed characteristics from the chord between its levels, plus the interval width² – at its point of largest departure. Presets: +1 stator current level (Cartesian: +1 along i_d and i_q), +2 field levels (loss maps: +1 / +1 – the light-load levels already cover the low field range); custom: `*_adaptive_current_levels`, `*_adaptive_field_levels`. Every point is solved exactly as on the even grid. Example EESM whose field saturates at about 10 % of I_f,max: former Fast (field 0, ¼, ½, 1; +1/+2) |Δη| 0.73 → 0.26 points (small torque 1.07 → 0.50, no spurious γ < 0 at light load), Medium 0.13 → 0.14 (small torque 0.12 → 0.09: its light-load levels already cover most of the knee)
  - gives ψ_d(i_d, i_q), ψ_q(i_d, i_q), torque (FEMM and from the fluxes), apparent L_d/L_q, MTPA trajectory, torque constant, power factor, characteristic current ψ_d0/L_d
  - 3D surface plots of every map (spline-interpolated, FEMM points marked) and an operating-plane plot with torque contours, current circle and MTPA curve
- **torque–speed estimate**, three methods (dropdown); the graph *Torque–speed: torque and power* can also show the **electrical limit** as dashed lines (check box above the graph): the torque at Î_max up to the corner speed, then the apparent power 3/2·Û·Î_max of the phase windings as mechanical power (cos φ = 1, no losses):
  - *Fast* (default): current angle γ swept at Î_max = const plus a no-load point (≈ 11 solutions); range γ_min … γ_max (default 0 … 90°) and number of angles are inputs – a narrower range saves solutions, but the estimate only uses angles inside it (an MTPA angle below γ_min is not found, field weakening ends at γ_max; the notes say so). ψ_d, ψ_q are interpolated cubically over γ and linearly in current towards no load. Exact up to base speed and in field weakening at full current; partial-load saturation (MTPV region) is approximated (linear between no load and Î_max; for strongly saturated machines use *Medium* or *Accurate*)
  - *Medium – flux maps at fixed rotor position* / *Accurate – flux maps with rotor rotation*: flux maps of its own on the coarse polar grid (γ = −90 … 90°, k = 1), at the fixed rotor position (53 solutions) or with every point averaged over 1/6 rotation at 6 positions (318 solutions); ψ_d and ψ_q are interpolated with bicubic splines over (Î, γ)
  - with *Flux map generation* ticked the estimate always uses those flux maps with their settings (grid, rotor position, range) – the method dropdown is then hidden
  - search (both methods): a grid search (121 currents × 0.05°) finds the region of the optimum; then the current is continuous – at every speed and angle the highest current within Î_max and the voltage limit (regula falsi on the splines; with strong excitation at high speed starting from the voltage minimum) – and γ is found by golden section. A pure grid would keep the current on its levels while γ rises to hold the voltage, then jump to the next level: a saw tooth in γ and steps in I
- **EESM (field-wound rotors):** the field current is the third flux-map coordinate
  - one 2D map per field level i_f = 0 … I_f,max (Operating Point › Drive Limits): 5 levels (*Coarse* and *Fine*), or custom. The number of FEMM solutions multiplies accordingly
  - **field current range I_f,min … I_f,max** (Operating Point › Drive Limits, `min_field_current`, `max_field_current`; default I_f,min = 0 – the levels of before). The field levels keep the step of the preset over the range, both ends and i_f = 0 (when inside) included: I_f,min = 0 → 5 levels, −I_f,max → 9, −½·I_f,max → 7, 0.3·I_f,max → 4 (*Coarse* / *Fine*); custom counts span the range. **EESM** (and every field-wound machine without magnets): 0 ≤ I_f,min < I_f,max – a positive minimum is an excitation the drive keeps up, the maps and strategies start there (a negative field current only mirrors a machine without magnets). **HESM**: −I_f,max ≤ I_f,min < I_f,max – a negative I_f,min needs a 4-quadrant field converter that reverses the field current; a negative field current weakens aiding magnets (field weakening by the rotor), but the magnets are also exposed to the demagnetising end (see the demagnetisation check). Values outside these limits are named errors. The magnets of a HESM always aid the field winding at positive field current (the former "opposing" polarity is the same machine at a negative field current – such projects load as the aiding machine with the field current negated and I_f,min = −I_f,max, with a warning); the d-axis is the axis of the field winding and the magnets for every field current. Detailed 2D results (MTPA, inductances) are taken at the strongest excitation, I_f,max. Changing I_f,min makes the flux maps, loss maps, angle sweep and demagnetisation results stale (not the rotation); the notice names the range they were solved for
  - Results: the ψ_d0 and MTPA torque over i_f, and a selector that chooses which i_f level the 2D/3D map graphs show; `field_levels.csv` and an i_f column in `flux_map.csv`
  - torque–speed *Fast*: EESM with I_f,min = 0 – field current fixed at its maximum I_f,max; a HESM (and an EESM with I_f,min > 0) – the current angle sweep at field levels ½·I_f,max apart over I_f,min … I_f,max, both ends included (0 … I_f,max: 3 × 11 = 33 solutions; −I_f,max … I_f,max: 5 × 11 = 55; 0.3 … 1·I_f,max: 3 × 11), the field current optimised over them like the flux-map methods (splines along i_f)
  - torque–speed from the flux maps: i_f is optimised together with Î and γ at every speed (spline interpolation between the levels): first on 41 levels, then continuously where the voltage limits: golden section over i_f within two levels of that optimum, every candidate with its own continuous current and γ (exact spline evaluation), so i_f, I and γ neither jump between levels nor jitter between neighbouring speeds; at full field it is only searched if a step to less field gains torque. i_f along the curve is shown and exported. Field copper losses are not considered. Over another range I_f,min … I_f,max with the same step (−I_f,max … I_f,max: 81 levels), so a HESM with I_f,min < 0 continues into field weakening with a negative field current instead of ending at i_f = 0
  - the speed search is exact on the grid: with T > 0 the voltage v² = ω²|ψ|² + 2ωR·T/(1.5p) + R²Î² rises with ω, so each grid point has a highest feasible speed, and the best point at each speed is a running maximum over the points sorted by that speed
  - at each speed, the operating point with the highest torque is chosen within the current limit Î_max and the voltage limit U_dc/√3 (star) or U_dc (delta) (optional R_s)
  - this covers MTPA, field weakening and approximately MTPV
  - operating strategy (dropdown): *MTPA + field weakening (MTPV)* (default, as above) or *Constant flux (CF) – i_d = 0*: only γ = 0, the torque comes from i_q alone; above base speed the current drops so the voltage stays at its limit (no field weakening), and the curve ends where the no-load voltage ω·ψ_d0 reaches the limit. Switching is live – no new FEMM run
  - results: base speed, maximum power, speed range, and the operating point (V, Î, γ, cos φ) along the curve
- **efficiency map**:
  - **loss maps:** each current point of a polar grid (Î = 0 … Î_max × γ = γ_min … 90°, default γ_min = −30° – negative values add field strengthening, i_d > 0, EESM and HESM also × i_f: 4 / 5 / 9 even levels 0 … I_f,max for *Fast* / *Medium* / *Accurate*, the same step over I_f,min … I_f,max – −I_f,max: 7 / 9 / 17, −½·I_f,max: 6 / 7 / 13, 0.3·I_f,max: 4 / 4 / 7 – plus the light-load levels) is rotated over one full electrical period, with the current vector fixed in the rotor frame (multistatic)
    - **generator operation** (drop-down *Operation*: *Motor and generator (both solved)*): the grid also covers γ = 90° … 180° − γ_min (i_q < 0); the map gets its generator part below the torque axis (braking torque, η = P_el / P_mech). In the generator the resistive drop lowers the terminal voltage (in the motor form of the loss map the voltage is that of the motor with −R), so its envelope differs from the motor one. With *Motor only (braking mirrored)* the braking points of a load profile are taken from the motor operation mirrored at the d-axis (exact for rotors symmetric to the d-axis)
    - each point gives the mean torque, torque ripple, mean ψ_d/ψ_q, and the iron-loss integrals per region (stator teeth, stator yoke, rotor) and per component (hysteresis, eddy current, excess)
    - the B fields of a point are reduced as soon as its last position is solved, so memory stays small
    - *Fast*: 37 points × 24 positions; *Medium* (the default): 46 points with the slot-harmonic rule below (≥ 24 positions, ≥ 4 per slot pitch); *Accurate*: 64 points × ≥ 36 positions (≥ 8 per slot pitch). γ from −30° in steps of 15° for every preset; current levels 0, ⅙, ⅓, ⅔, 1 / 0, 1/12, ⅙, ⅓, ⅔, 1 / 0, 1/12, ⅙ … 1·Î_max in sixths – even steps plus light-load levels at ½ (Medium: ½ and ¼) of the first step, where the partial-load operating points lie; EESM × 5 / 7 / 10 field levels (0, ⅙, ⅓, ⅔, 1 – the stator rule / 0, 1/16, ⅛, ¼, ½, ¾, 1 / 0, 1/16, ⅛ … 1·I_f,max in eighths, the same light-load rule; only both light-load levels together fix the small-torque operating points, e.g. no spurious γ < 0); or custom; the generator half about doubles them. A grid study (EESM, IPMSM, SynRM against a fine reference) chose them: for PM and reluctance machines the positions decide (grid error < 0.04 points), for the EESM the field levels; Even Fast / Adaptive Fast / Even Medium / Adaptive Medium / Even Accurate give |Δη| 0.30 / 0.28 / 0.13 / 0.14 / 0.05 points for an EESM whose field saturates at 10 % of I_f,max (2220 / 3379 / 11 592 / 15 907 / 46 080 solutions on the default 54/6 EESM; the extra stator level of Adaptive mainly fixes the torque limit, 7 → 3 % on a second EESM). Lower limit: fewer than 5 stator levels or angles coarser than 15° shift the torque limit by 1.5–4 %; 4 field levels leave 0.5–0.7 points on the EESM (the former Fast with 0, ¼, ½, 1: 0.73)
    - **slot harmonics:** *Medium* / *Accurate* raise the positions per period to at least 4 / 8 per slot pitch, 4·Q/p / 8·Q/p (e.g. 72 / 144 for 54 slots and 6 poles), with a note. *Fast (estimate)* keeps its 24 positions for a first estimate of the dominant losses (copper, stator iron): with Q/p > 6 the magnet and rotor-iron losses are underestimated, which its help and a ⚠ note in the results say. With fewer positions the slot harmonics (orders Q/p·k in the rotor frame) fold onto lower orders and the magnet and rotor-iron losses come out far too small (SPMSM 54/6 at 24 positions: −88 % magnet losses). The same rule raises the default 12 positions per 60° el. of the rotation (machines with Q/p > 18); custom values are kept and the efficiency map warns below 4 per slot pitch
    - **half-wave symmetry:** if the machine repeats with opposite sign every pole pitch (alternating poles, a whole number of slots per pole), the field half a period on is the negative in every stator element and the same in every rotor element. Then only the first half of the period is solved (at 24 / 36 positions: Fast 444, Accurate 1152 solutions; the default 54-slot / 6-pole machines with 72 / 144 positions: Medium 1656 / Accurate 4608), the second half follows exactly; the same holds for the full-period rotation of the iron losses
  - **speed scaling:** the losses are computed once, normalised to 1 Hz. Hysteresis scales ∝ n, eddy current ∝ n², excess ∝ n^1.5. This is exact, because the magnetostatic field does not depend on the speed. Loss data (k_h, conductivity, thickness, k_e, density) can be changed live; the hysteresis exponent α is fixed by the run
  - **copper losses:** the phase resistance R_s is estimated from the winding (fill factor, end-winding factor k_ew, stator winding temperature) or entered manually (Windings tab; the coil temperatures in the Operating Point tab). For the EESM, the field resistance R_f comes from the field turns, the coil area, the mean turn length and the field winding temperature
  - **map:** first the torque envelope (maximum torque within Î_max and the voltage limit U_dc/√3 in star, U_dc in delta) is determined. A grid from 0 to T_max is laid over it; for every (speed, torque) cell the operating point is chosen on the iso-torque line (interpolated exactly to the grid torque) that minimises the chosen objective within the current and voltage limits (between equal objectives, e.g. with R_s = 0, the smaller current). The iso-torque line is sampled twice: parametrised by γ (0.2° steps), so its tangent point with the current circle (MTPA at full current) is resolved finely, and on a Cartesian i_d × i_q grid (steps of Î/160 in i_d) – at light load in field weakening the line runs along i_d near γ = 90°, where a γ step would be a large current step (I = i_q/cos γ) and the operating point would fall well inside the voltage limit. Torque 0 also takes the pure −i_d points (no-load field weakening). Where the voltage limit cuts an iso-torque line, the crossing is interpolated exactly, so the operating points of field weakening lie on the limit. For the EESM, i_f is a third variable: the best point on each of 81 field levels (splines along i_f over I_f,min … I_f,max with the same step – −I_f,max … I_f,max: 161 levels; the field copper loss R_f·i_f² is symmetric), then a parabola through the best level and its neighbours, with the operating point blended between them. Finally every operating point is **refined continuously** on the smooth spline model of the loss map: the torque is held exactly (the current solved by Newton), the current angle and the field current are optimised by a constrained Newton method – inside the voltage limit on the objective, at the limit on its optimality conditions (∇J + λ∇U = 0, U = U_max). The discrete choice alone jumps between neighbouring candidates where the optimum lies between them (in field weakening at the voltage limit between two field levels): the current angle, load angle and power factor would come out noisy although the losses barely differ. The refined point is taken where it stays within the limits and is not worse. The data come from bicubic spline interpolation of the loss maps (161 currents × 0.2°; with a field winding 1°, the voltage-limit crossings being interpolated)
  - **operating strategies** (checkboxes, several at once):
    - *MTPA – minimum copper losses*: stator copper + field copper (EESM)
    - *Weighted losses (loss shifting)*, field-wound machines (EESM, HESM) only: (stator copper + stator iron) + k_R · (field copper + rotor iron + magnets + sleeve + wedges); k_R > 1 shifts losses away from the rotor
    - *Maximum efficiency*: all losses
    - *Constant flux (CF) – i_d = 0*: every operating point on the i_q axis (EESM: field current for minimum copper losses); without field weakening this map has its own, smaller envelope
    - the efficiency is always evaluated with all losses of the map (stator and field copper, iron, and the eddy-current losses of magnets, sleeve and wedges)
  - **recomputed only on *Run Analysis*:** changing a strategy, U_dc, n_max, k_R, the connection, a conductor or any other setting the maps depend on does not recompute them on the spot – the maps shown stay, with a note, until *Run Analysis* computes them from the stored loss maps (no new FEMM run)
  - the contours reach the torque envelope: at every speed the operating point on the envelope itself is evaluated as well and fills the band above the highest grid torque
  - **Efficiency tab:** one sub-tab per strategy, a *Comparison* tab (difference A − B of any quantity) and the *Loss map* tab
  - **contour plots** (choose the quantity): efficiency, total / copper / field / iron losses (each component), mechanical and electrical power, Î (peak and rms), i_d, i_q, γ, load angle δ (terminal voltage against the q-axis, = atan(ψ_q/ψ_d) for R = 0), i_f, phase and line-to-line voltage, power factor (none where the stator current is zero), |ψ|. The efficiency contours lie on whole 0.5 % steps; *η range* fixes the colour scale (min/max) for all map tabs, so variants can be compared. A further plot shows the iron losses over the current plane
  - mechanical losses are not included; the torque is the air-gap torque
  - export: `loss_map.csv` (with `loss_map_coefficients.csv`: P = c·f₁ⁿ·S at any speed), `efficiency_map_<strategy>.csv` (`mtpa`, `weighted`, `me`, `cf`: full speed × torque grid), `…_limit.csv`, `…_generator.csv`

- **load profile – drive-cycle losses** (the profile in the Operating Point tab; the analysis *Drive-cycle losses* in the Analyses tab – a tick and the efficiency map it is evaluated with, default maximum efficiency – ticks the efficiency map, greyed; no extra FEMM run):
  - **sources:** a drive cycle with the longitudinal vehicle model F = m·(1+λ)·a + m·g·c_r + ½·ρ·c_w·A·v² (+ gradient) – λ contains the machine rotor reflected to the wheels, n·J·i²/(m·r²), plus a factor of its own for wheels and drivetrain; gear ratio i, gear efficiency, wheel radius, number of driving machines; typical passenger-car values as defaults –, a duty type of IEC 60034-1 (S1 continuous, S2 short-time, S3 intermittent periodic, S6 continuous operation periodic duty) at a speed and torque, or an imported load profile (CSV: time, speed, torque)
  - **drive cycles:** NEDC (ECE-15 × 4 + EUDC), WLTC Class 3b / 3a / 2 / 1 (WLTP, UN GTR No. 15), Artemis CADC Urban, Rural Road, Motorway 130 / 150, and the US EPA dynamometer drive schedules UDDS, FTP-75, HWFET, US06, SC03, LA92, NYCC (`torqueforge/loadprofile/cycles/`, sources and licences in `packaging/THIRD_PARTY_NOTICES.txt`) or an imported cycle (CSV: time [s], speed [km/h]; mph or m/s by the header); *Import / Export Cycle…*, *Import Profile…* and *Export Load Profile…*; the view **Load Profile** (right side, between B–H Curves and Results, shown as soon as the load profile is ticked, with or without the analysis Drive-cycle losses; *Show Load Profile* opens it): the drive cycle (vehicle speed and acceleration over time – hovering over the cycle list previews another cycle, the one in use grey behind it; a duty type or an imported profile: speed and torque over time) and the operating points as a speed–torque map with the time spent per cell, n_max, the torque limit of the last results and the **electrical limit** of the machine (as in the torque–speed graph: torque at Î_max from the last torque–speed result, then S = 3/2·Û·Î_max over ω, Û from U_dc and the connection); it follows every input live (gear ratio, vehicle, current, U_dc …), motoring and braking, with the points beyond it marked; warnings when the profile runs faster than the maximum speed n_max or beyond the electrical limit; default time step 1 s (1 Hz)
  - **losses along the profile:** every sample interpolated in the efficiency map (maximum efficiency, else the first strategy): motoring in the motor map, braking in the generator map (solved generator points, else the mirrored motor operation); braking torque beyond the generator limit goes to the mechanical brake, motor torque beyond the envelope is reported (and evaluated at the limit); samples where the machine has no operating point – above n_max, or beyond the speed the efficiency map reaches within Î_max and U_dc – are never counted as 0 W: they are not evaluated, the first note gives their time share and the energy demanded there, and the energies and the cycle efficiency cover the other samples; below the first map speed the operating point of the first column with its iron losses scaled with the speed (none at standstill); duty types exact at their segment boundaries, imported profiles at their own samples (the time step applies to drive cycles), rows of an import that cannot be read are reported with their line; with several driving machines the energies are per machine (the vehicle's Wh/km in a note)
  - **table:** cycle efficiency, motoring / generating efficiency and energies, loss energy by component (stator copper, field copper, iron, magnets, sleeve, wedges), no-load losses, net electrical energy (per km for a drive cycle), mechanical brake, time above the limits; **graphs:** quantities over time – stacked plots, each with any number of quantities (*Signals ▾* above every plot at its right end: a menu to tick them, *✕* / *Remove this plot*; *+ Plot* in the toolbar of the figure adds an empty plot; a second unit on the right axis): vehicle and machine speed, torque demanded and delivered, shaft power, mechanical brake and, with the drive-cycle losses, every quantity of the efficiency map along the profile (losses by component, efficiency, currents i_d / i_q, voltage, power factor, …; braking from the generator map); losses over time (stacked, with the loss energy), loss energy over time (accumulated, stacked by component), loss energy by component (bars with the split motoring / generating / no load and a donut of the shares, as the total loss breakdown), loss energy over speed and torque (where the machine should be efficient); check boxes draw the profile into the torque–speed graph and the efficiency maps; export `load_profile.csv`

- **mechanics – centrifugal stresses in the rotor**:
  - **model:** one pole pitch (consequent pole: one pole pair) with cyclic symmetry, 2D plane stress, linear elastic. FEMM only meshes the rotor (separate, finely meshed model, element size 0.25 / 0.125 / 0.0625 mm (coarse / normal / fine) in the lamination, periodic edges so both sector cuts carry the same nodes); the elasticity problem is solved by TorqueForge with linear triangles (numpy/scipy)
  - **load:** centrifugal body force ρ·ω²·r with consistent nodal loads; the node at the centre is fixed and one tangential degree of freedom per body removes its rigid rotation; interference fits (sleeve, shaft press fit) as a speed-independent pre-stress
  - **parts:** lamination (E, yield strength R_p0.2 in the Materials tab, density from the iron-loss data), magnets (*mass only* with a compliant bond – conservative – or *bonded* and load-bearing; surface magnets under a sleeve always with their real stiffness), field winding (copper in resin, density from the fill factor), wedges and pole separators, slot insulation that holds a field coil, sleeve; bonded where they touch, barriers and pockets are void. Parts that are not connected to the lamination are left out and reported
  - **shaft–hub joint** (Materials › Shaft): **free bore** by default – the shaft holds nothing (exact for a clearance or slip fit or an opened press fit; the conservative choice: a bonded shaft lowers the bore stress up to about 3 ×); a non-magnetic shaft ('Air') is then left out, a steel shaft is checked as a free disc against its yield strength. A hollow shaft (bore r_bore) is a ring with a free inner surface in every joint: free body, press-fit pressure and lift-off speed (Lamé for the ring) and its strength check follow the ring. **Press fit** with interference δ (bonded while pressed; the speed at which the joint first opens is reported, the results above it are not valid) or **bonded** (one piece, the joint carries tension)
  - **sleeve:** checked against its strength (composites: hoop stress, metals: von Mises) with the larger of two models: the bonded model with the pre-stress of the interference, and the sleeve holding the surface magnets alone (an adhesive is not credited with tension; exact rotating ring under the magnet pressure) – once the magnets lift off the lamination the interference no longer helps. Contact pressure on the rotor (positive: pressed) and the lift-off speeds of its mean and of the first spot
  - no temperature: thermal expansion is not modelled – enter interference fits at the operating temperature
  - **speed scaling:** solved once at 1 rad/s (plus the pre-stress); stresses and displacements scale with n², so the evaluation speed (overspeed factor × n_max) and the strengths of lamination, sleeve and wedges update live. The yield and failure speeds are searched up to 10⁷ rpm
  - **results:** maximum von Mises stress per part and its radius, safety factors and failure speeds of the lamination, sleeve, wedges and shaft – every safety factor below 1 is listed as a warning at the top of the section –, radial growth of the rotor surface (also in % of the mechanical air gap), rotor mass of the mechanical model (lamination without stacking factor, with shaft and sleeve); field views of the von Mises stress (pole and whole rotor) and of the exaggerated deformation; stress over speed with the strength lines of every part
  - checked against the analytical solutions of a rotating disk, a free ring, a press fit and a shrunk sleeve (Lamé; displacement within 1 %, stresses within 1–5 %); sharp corners give mesh-dependent peaks – use the fine mesh for thin bridges. Linear solver: SuperLU for the coarse mesh; larger systems by conjugate gradients with a smoothed-aggregation multigrid preconditioner and iterative refinement to the accuracy of the direct solver (same results; normal and fine mesh need a fraction of the memory of a direct factorisation)

The technical documentation (German handbook with all methods, models and formulas, the scripting API, TorqueForge
3D) is built into the program: **Help** (F1) opens it, and the "?" of every input links to its entry. Sources in
[docs/handbook](handbook) (build: `uv run python docs/handbook/build.py`).

The **Results** tab has up to nine sub-tabs (Data Table, Fields | Single OP, Flux Maps, Torque–Speed, Efficiency, Load Profile, Demagnetisation, Mechanics; the tabs of the analyses appear when there are results). Every graph has a toolbar (Home, Pan, Zoom, Save); a click on a legend entry hides its curve:

- **Data Table:** all key figures, one section at a time – a dropdown with the symbol of each analysis chooses the section (*All Sections* lists everything); long sections have sub-headings, notes and warnings sit in a box below the table. The section **Machine Constants** collects what is defined for the machine and known from the runs: phase and field resistance, PM flux linkage ψ_PM (open circuit, else flux maps / angle sweep), back-EMF constant k_E, L_d / L_q (flux maps or angle sweep at MTPA, else at the operating point of the rotation), torque constant k_T = T/I_rms, motor constant k_M = T/√P_Cu, the active masses (laminations, windings incl. end windings, magnets, pole separators), torque per active mass and the rotor inertia
- **Single OP:** the graphs of a single operating point – single position, rotation, open circuit, losses
- **Flux Maps**, **Torque–Speed**, **Load Profile:** the graphs of these analyses, each in its tab (shown when there are results) – Torque–Speed: torque and power (with the electrical limit and the load profile on request), voltage, current and current angle, the current angle sweep; Load Profile: quantities over time, losses and loss energy over time, loss energy by component, loss energy over speed and torque
- **Fields:** every field view, named by the tab of its analysis – *Single OP – Single Position / Rotation / Open Circuit / … Loss Density*, *Flux Maps – Field*, *Torque–Speed – Current Angle Sweep*, *Efficiency – Loss Map*, *Demagnetisation – <case>* (one view per load case: H_d/H_k by default, H_d and the field quantities of its solution), *Mechanics – Von Mises Stress (Pole) / (Rotor)*, *Mechanics – Deformation*; |B|, |H|, A_z or J_z (quantity menu), a point menu for the map views and, with a rotor step skew, a slice menu; **Section | Full Machine** switches between the modelled section and the whole machine – the solved section repeated around the axis with the symmetry of the model (anti-periodic: every other copy with the opposite sign), exact and without an extra solution; the animation then turns the whole rotor
- **Efficiency** (after a loss-map run): one map per strategy, the comparison, and the loss map – every map over speed with torque or mechanical power P = T·ω on the ordinate (*over speed:* selector, the choice applies to all map tabs)
- **Demagnetisation** (after the demagnetisation check or the critical current): *Cases* – the sections of the check and the critical current (also in the Table); *Graphs* – demagnetised share vs. current, the short-circuit transient, the critical current over the magnet temperature, the d-q and short-circuit maps; their field views are *Demagnetisation – <case>* in Fields
- **Mechanics** (after the mechanics run): the centrifugal stress over speed with the strength lines of every part (its field views in Fields)

"Export CSV" writes the table and the raw data of every analysis (`,` and `.` for MATLAB / Python; the column names carry the unit and say peak or rms, phase or line; efficiency maps as the full grid with NaN outside the limit, plus the limit curve and the generator part; `export_info.txt` describes every file); "Export Excel" writes the same tables as one `.xlsx` workbook, which opens with numbers in every language setting of Excel; "Export Figure" saves the shown graph, field or efficiency map (PNG/SVG/PDF), "Export All Plots" every graph, every efficiency-map quantity, the loss map and the field plot as PNG.

**Results are collected over several runs, and nothing is solved twice.** Running further analyses later (e.g. first a single position, then the flux maps) adds them to the results already shown. Every analysis whose results exist for the current inputs and its own settings (rotation range and positions, map grid and resolution, loss-map resolution, mechanical mesh, …) shows *Complete* in its card of the Analyses tab and is skipped by the next run – only the new or changed analyses are solved (the head of the Analyses tab counts the complete analyses and the solutions still to be solved; its tooltip lists them). **The Analyses tab** is a list of cards, one per analysis: its symbol inside a progress ring, the tick, a summary line (what it solves with its settings and how many solutions), its status (*Running* with the share and the number of points solved, *Queued*, *Complete*) and its own **Run** – it solves only this analysis, the ticks of the others stay as they are; once the analysis is complete the button reads **Results ›** and opens its results. *Run Analyses* at the bottom runs every ticked analysis. A card's settings fold away with its chevron (or a click on its head); *Compact* folds every card to its summary line. Changing a setting of an analysis removes its mark and runs it again. **Stale results are never shown as current:** an analysis whose own inputs or settings changed since it was solved – its currents (operating point or drive limits), its settings, the mechanical inputs of the centrifugal stresses (sleeve, interference, mesh, Young's modulus, magnet bond, wedge data), the R_s, U_dc and flux basis of the short circuit of the demagnetisation check, the efficiency-map inputs until Run Analysis recomputes the maps (and the drive-cycle losses with them) – is left out of the table, the graphs and the field views, and one notice *⚠ Stale – re-run: …* above the table and in the status line names it. The other results stay, and going back to the earlier inputs shows the part again; Run Analysis solves it anew. All results are discarded only when an input of the magnetic model changes: topology, geometry, winding (slot/pole combination, coil span, turns, parallel paths, fill factors), excitation, the model materials or the FEMM model settings (extent, stack length, rotor position, mesh, precision). Inputs that are evaluated live from the FEMM data keep the results: iron-loss data (not the stacking factor, which is part of the FEMM steel), conductor material, yield and sleeve / wedge strengths, phase resistance and coil temperatures, the loss and resistance calibration factors, speed, U_dc, n_max, the star / delta connection, the strands in hand, the slot liner and conductor enamel thickness and the evaluation settings in the Analyses tab (strategies, …). If an input changes while FEMM is running, that run is discarded. Results of a project whose inputs this version reads differently (materials replaced by database grades, an odd number of conductors per slot of a double layer) or whose solver changed since are not used either.

Iron losses and the torque–speed curve are recomputed without a new FEMM run when their inputs change: loss data, speed, U_dc, R_s, and the efficiency strategies (incl. k_R).

### Iron losses

Iron losses come from a rotation over a full electrical period. For every iron element, B_x(t) and B_y(t) are Fourier-decomposed, and each harmonic contributes

k_h·f·B^α + k_c·(f·B)² + k_e·(f·B)^1.5 [W/kg] (Bertotti).

B is the flux density in the steel: FEMM returns the average over steel and insulation, so B_k is divided by the stacking factor k_s of the lamination; the loss in W follows with the iron mass k_s·ρ·V.

The coefficients come from:

- **Database grades** (Materials tab › loss model):
  - *Coefficients over B* (the preset): k_h(B), k_c(B), k_e(B) as tables over the flux density, fitted to all
    data points P(B, f) of the grade (50 Hz … 2 kHz, up to the highest B of the data – 1.8 T at 50 Hz,
    1.6 T at 0.4–1 kHz, 2.0 T for CoFe); each harmonic uses the coefficients at its own B. Error against the
    data points: rms ≤ 2 %, max ≤ 4 %.
  - *Constant coefficients* (k_h, α, k_c, k_e, or with the classical k_c): fitted only up to 1.5 T (CoFe 2.0 T);
    above, up to about 20 % off.
  - **Extrapolation:** above the highest B of the data of a frequency the coefficients continue their trend, beyond
    the table (below the lowest / above the highest B) they stay constant. The grade info in the
    Materials tab names the range of the data and every model's fit error (rms / max, a poor fit is marked).
- **Own data** (linear / custom): k_c from the classical eddy-current formula (sheet thickness, conductivity), k_h
  from the specific loss P_ref at B_ref / f_ref, k_e optional (excess losses).

Results are split into stator teeth, stator yoke and rotor, and into hysteresis, eddy current and excess. A loss-density map is shown too. Changing the speed or the loss data updates the result without re-running FEMM.

FEMM 5 has no transient (time-stepping) magnetics solver; it offers only magnetostatic and harmonic analysis. So voltage-fed operation is not included, and the eddy currents do not act back on the field. For a constant-speed operating point with sinusoidal currents, the multistatic sweep gives the same torque, flux linkage and induced voltage.

**Magnet eddy-current losses** are computed in post-processing from the full-period rotation (also in the loss and efficiency maps): A_z of every magnet element is Fourier-decomposed in the rotor frame, the mean over each insulated magnet segment is removed (zero net current per segment), and the loss is σ·ω_n²·|Â_n − ⟨Â_n⟩|²/2 per harmonic. Segmentation across the width is applied in post-processing, segmentation along the stack and the finite length by an analytical end factor of a rectangular segment; conductivity and segmentation are evaluated live, the loss scales with f². Limit: resistance limited – the reaction of the eddy currents on the field is neglected, so the loss is overestimated when the segments are not narrow compared with the skin depth (a warning is given). Ferrite is an insulator (no magnet losses).

**AC winding losses** (an option of the cards *Single OP*, *Open Circuit* and *Efficiency Map*, `torqueforge_transient/ac_multistatic.py`, `ac_femm.py`) – skin, proximity and circulating-current losses of the stator conductors with the multistatic FEMM analyses. FEMM homogenises the current over a coil side; for the AC losses the slots are split into their conductors (the slot fill of the Winding panel: hairpins or round wires with strands in hand) on a mesh of their own (Netgen). The field without conductor eddy currents comes by default **from the FEMM solutions of the analysis itself** – A_z on the outline of every slot (iron walls, bore) at each rotor position FEMM solves, the inside of the slot solved again with the conductors drawn (linear, one LU per slot for all positions) – with no further FEMM steps and the same run time (the loss map reads A_z at every position, a few ms, and keeps the outline values of every point); it needs a full electrical period and at least 4 rotor positions per slot pitch (the defaults of the rotation and the Standard/Accurate maps). Alternatively (*Field of A and B: own field run*) the whole machine is solved again on the mesh with the conductors drawn at its own rotor positions. Four methods, selectable per card:

| | method | what it solves | speed |
|---|---|---|---|
| A | hybrid | the resistance-limited eddy currents J = −σ(∂A/∂t − mean) of that field per conductor – exact for conductors much smaller than the skin depth, too high above; no circulating currents | ∝ n² exactly (one field solution) |
| B | slot submodel | every slot with its opening in the frequency domain on that field: the eddy currents with their reaction inside the slot and the circuit of the parallel paths (δA free on the iron walls, 0 at the bore) | solved again per frequency (ms per slot and harmonic) – one field solution |
| B+ | iterated submodel | B with the slot current densities fed back into the field until the loss changes < 0.1 % – the coupled solution | solved at the speed |
| C | transient | time stepping with eddy currents in every conductor (reference) | solved at the speed |

The AC losses of the **rotation** (the Operating Point; the stator copper loss of the loss table becomes the DC loss of the resistance estimate, end windings included, plus the AC excess P_AC − P_DC of the active part; A and B follow a speed change without a new run), the **open circuit** (the proximity losses of the magnet field) and the **efficiency map** (A or B: one field solution per loss-map point with the currents fixed in the rotor frame; A gives P_AC/n² per point, B the loss on a frequency grid up to n_max, splined over the current grid like the iron losses – in every objective and quantity of the maps, *Stator copper losses – AC excess* as a map of its own, and through the maps in the torque–speed losses and the drive-cycle losses). Optionally the map method is **calibrated** with B+ or C (the ratio at no load and at the Operating Point current at ⅓, ⅔ and 1 × n_max, linear in the frequency and the current in between – a labelled correction). Graphs: AC excess and k_AC over the speed, the loss per conductor position. A skewed rotor: every slice and the mean. B from the FEMM solutions needs at least 48 positions per period (4 per slot pitch); with fewer positions it is a few percent low. Limits: 2D – the end windings carry DC losses only; strands in hand ideally transposed; hairpins need parallel-sided slots; the field solution has no rotor eddy currents (as the multistatic FEMM rotation); from FEMM, the field outside the slots is FEMM's with the slot current spread over the coil side (the same total current).

**Demagnetisation** – two analyses (cards *D Demagnetisation check* and *Ic Critical current*, `torqueforge/femm/demag.py`), each with its own ✓ done mark and fingerprint: the **check** solves only the load cases (single current points: no load, overcurrent, short-circuit peak, a custom operating point Î, γ) and gives per case the demagnetised share and *safe* / *DEMAGNETISED* – fast, its shares follow the coercivity, knee factor and tolerance live; the **critical current** re-solves the cases along their current direction and over the magnet temperature (below) – an option of the check: it runs only with the check ticked (unticked, its tick is kept but nothing of it runs) and takes the check's solutions; a new grade, H_cJ, knee factor or tolerance makes only it stale. The d-q map and the short-circuit map are checks at many single current points: options of the check. All results are in the **Demagnetisation** tab of the results (*Cases* – the table sections, which are also in the Table; *Graphs* – share vs. current, short-circuit transient, critical current over the temperature, the maps; the field views *Demagnetisation – <case>* – H_d/H_k, H_d and the field of the solution – are in Fields), shown only when there are demagnetisation results. Projects of earlier versions (one combined check) tick both analyses, and their stored check counts as both while its settings match. From the linear FEMM magnets, the field component along the magnetisation, H_∥ = B·m̂/(μ0·μr) − H_c, is compared per element with the knee field H_k(T) = k·H_cJ(T) (knee factor k, H_cJ with its temperature coefficient at the magnet temperature) in the load cases no load, overcurrent −i_d = k_OC·Î_max, a custom operating point and the peak of a three-phase short circuit ("Automatic": the flux maps if they cover the whole transient – i_q < 0 by the mirror symmetry of the rotor, continuous at i_q = 0 also for a map from one rotor position –, else saturated characteristics from FEMM solutions on its path, re-solved at the peak – independent of the other analyses; the linear model is labelled not conservative), each over one slot pitch. Results: margin per element, demagnetised volume share per magnet, and (critical current) the current at which more than a tolerated share of the magnet volume, default 1 %, is past the knee, also over the magnet temperature. Limit: the FEMM model stays linear, so the check finds the *onset* of irreversible demagnetisation – the field after demagnetisation and the resulting loss of remanence are not computed. The critical current is re-solved with FEMM at the estimate until two solutions bracket it within 1 % (a linear extrapolation from one load case is off by up to 80 %, for buried magnets on the unsafe side); over the magnet temperature the no-load field scales with B_r(T), and the curve is re-solved until solutions bracket it within ×1.5 (dashed where not). A warning appears when Î_max lies above the critical current. **HESM:** the d-axis is the axis of the field winding and of its magnets; the field winding acts on the magnets like a second, rotor-fixed d-axis current over the field current range I_f,min … I_f,max. Which end is worse depends on the flux path: magnets in series with the field winding's flux are demagnetised by the field current that weakens them, magnets in a parallel path can also be by the one that strengthens the air-gap flux (the winding then drives part of its flux back through them) – neither is assumed. H_∥ is (up to saturation) linear in i_f, so the worst field current is an end of the range: no load and the overcurrent (unticked: no load) are solved at both ends (I_f,min and I_f,max), and the end with the lower H_∥ at the tolerated volume share is the field current of every case, of the critical-current re-solve and of the d-q map (both analyses: the critical current takes the end the check chose) (2 × the positions more; the table names the field current and both screening values). Already with I_f,min = 0, i_f = 0 (field off) is usually the worse end – the check of earlier versions at I_f,max was on the unsafe side there (`hesm_v` 70 A instead of 123 A, `hesm_bar` 207 A instead of 340 A). **A negative I_f,min exposes the magnets to the demagnetising end:** with I_f,min = −I_f,max the default HESMs demagnetise at much lower currents (FEMM, coarse mesh, −i_d critical current: `hesm_v` 21 A instead of 123 A, `hesm_surface` 31 A instead of 98 A, `hesm_spoke` 63 A instead of 204 A). No short-circuit case with a field winding.

## TorqueForge 3D (axial- and transverse-flux machines)

`TorqueForge.bat` (or `uv run --group 3d python -m torqueforge3d.gui`) starts the TorqueForge window with the
package `torqueforge3d` (dependency group `3d`: NGSolve/Netgen, pyqtgraph, PyOpenGL). `uv run torqueforge` starts the
2D window without it. TorqueForge 3D adds:

- for the radial-flux machines a **3D Model** view (rotor skew, magnet segments, exploded view; for looking at – the
  GUI solves radial-flux machines with FEMM as above) and the geometry export as **STEP**;
- the machine classes **Axial Flux** (AFM: single stator / single rotor, double rotor, double stator, multi-stack;
  2.5D slices with FEMM, a 3D FEM model with NGSolve, or a hybrid of both) and **Transverse Flux** (TFM: UI, U, claw
  pole, Z, E and toothed-disc cores; 3D FEM with NGSolve): single position, rotation, open circuit, flux maps,
  torque–speed and demagnetisation check. Losses are copper losses only – iron and eddy-current losses are not
  modelled for them, so the efficiency map, the drive-cycle losses and (for now) the rotor mechanics are not offered.

Documentation: [docs/3d/README.md](3d/README.md), [AFM](3d/AFM.md), [TFM](3d/TFM.md),
[analyses](3d/ANALYSES3D.md). The Windows installer contains TorqueForge 3D (`packaging/build.ps1`, see below);
from the source tree it runs with `uv sync --group 3d`.

## Setup (Windows)

**Installer:** `packaging/build.ps1` builds `TorqueForge3D.exe` / `TorqueForge3DScript.exe` (compiled with Nuitka) and the Inno Setup
installer. FEMM 5 is optional and has its own installer (https://www.femm.info); a setup built with that installer offers to run it first,
unmodified and with its own license pages. FEMM stays a separate program and is not removed with TorqueForge.
TorqueForge finds FEMM via `FEMM_DIR`, the installation folder registered by FEMM's installer, or `C:\femm-qt`.

There is one installer, that of TorqueForge 3D: it contains the whole program, 2D and 3D, with NGSolve/Netgen
(OpenCASCADE), MKL Pardiso, PyOpenGL and pyqtgraph.

**Scripting from an installed TorqueForge:** the full-edition setup puts the wheels `torqueforge`, `torqueforge3d` and
`pyfemm-qt` into `<installation folder>\wheels`; install them into an own Python 3.12 and point MATLAB's `pyenv` to
it – see [docs/scripting](scripting/README.md#scripting-from-an-installed-torqueforge).

**Development:**

1. Install [uv](https://docs.astral.sh/uv/).
2. Only for *Field solver = FEMM 5*: install FEMM 5 (found as above; otherwise set `FEMM_DIR`).
3. In the project folder:

```
uv sync
uv run python scripts/check_setup.py
uv run pytest
```

## Geometry conventions

- **Spoke rotor polarity**: the magnetisation alternates per spoke, so each pole sees the same polarity from its two spokes.
- **Region seed points** use the pole of inaccessibility (`shapely.polylabel`) for every region. Rotor-air slivers are ignored.
- **SynRM full rotor core** is built in one piece, without seams between poles.
- **Rotor outer radius ≥ bore radius** is reported as an error.

## License

TorqueForge is source-available, not open source: © 2026 Felix Burkard and Adrian Schäfer. It is free for noncommercial purposes under the
[PolyForm Strict License 1.0.0](../LICENSE), which includes universities and public research organizations. Passing on
copies, changing the program and new works based on it are not permitted. Companies and
self-employed persons need a commercial license for their business, including an evaluation; none is available yet (contact:
licence@torqueforge.de). Third-party components (parts of FEMM 5, Qt, Python libraries) keep their own licenses, see
[packaging/THIRD_PARTY_NOTICES.txt](../packaging/THIRD_PARTY_NOTICES.txt). Details, also on trademarks, sanctions and privacy:
[README](../README.md#license).

## Disclaimer

TorqueForge is an engineering tool based on simplified numerical models; its results are approximations and must be
verified independently before any design, manufacturing or safety decision. It is not intended as the sole basis for
safety-critical decisions. The full disclaimer (shown at the start until it is accepted with *Yes, don't show again*) is in
[torqueforge/gui/resources/DISCLAIMER.txt](../torqueforge/gui/resources/DISCLAIMER.txt), in German in
[DISCLAIMER_DE.txt](../torqueforge/gui/resources/DISCLAIMER_DE.txt).
