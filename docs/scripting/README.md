# TorqueForge scripting API

Build a complete machine model, run every analysis and read every result – from Python or MATLAB, with or without
the TorqueForge window. The API covers everything the GUI does: it uses the same inputs, the same couplings between
them, the same FEMM models and the same evaluations. A model built by a script opens in the GUI, and a model built in
the GUI can be saved as a script.

| Document | Content |
|---|---|
| **This guide** | Concepts, workflow, every class and method, MATLAB, examples |
| [Input reference](reference.md) | Every input: name, unit, default, allowed values, description (generated) |
| [Results reference](results.md) | Every result: path, shape, unit, meaning |

## Contents

1. [Quick start](#quick-start)
2. [Running scripts](#running-scripts)
3. [Scripting from an installed TorqueForge](#scripting-from-an-installed-torqueforge) – own Python, MATLAB
4. [Concepts](#concepts)
5. [Naming convention](#naming-convention)
6. [Building a model](#building-a-model)
7. [Running analyses](#running-analyses)
8. [Reading results](#reading-results)
9. [Invisible and visible mode](#invisible-and-visible-mode)
10. [Projects as templates](#projects-as-templates) – changing single parameters
11. [Files: projects and model scripts](#files-projects-and-model-scripts)
12. [MATLAB](#matlab)
13. [API reference](#api-reference)
14. [Examples](#examples)
15. [Axial- and transverse-flux machines (3D)](#axial--and-transverse-flux-machines-3d)
16. [Errors and troubleshooting](#errors-and-troubleshooting)

## Quick start

```python
from torqueforge.api import Model

model = Model("ipmsm_v")                                   # inner runner, IPM, single V – default geometry
model.set_stator(stator_outer_radius=120.0, stack_length=80.0)
model.set("magnet_grade", "N45")
model.set_excitation(phase_current=150.0, current_angle=30.0, max_phase_current=150.0)  # Î and the drive limit Î_max
model.set_analyses(run_static=True, run_rotation=True, rotation_span="full")

results = model.run(progress=print)                        # FEMM solves in the background
print(results.summary_text())                              # the results table of the GUI

torque = results.get("rotation.torque")                    # numpy array, Nm per rotor position
print(f"mean torque {torque.mean():.1f} Nm, ripple {torque.max() - torque.min():.2f} Nm")

model.save("my_machine.tqf")                               # project with results – opens in the GUI
```

## Running scripts

| How | Command |
|---|---|
| Development environment | `uv run python my_script.py` or `uv run torqueforge my_script.py` |
| Python with TorqueForge installed | `python my_script.py` or `python -m torqueforge my_script.py` (TorqueForge installed from the wheels of the setup, see [below](#scripting-from-an-installed-torqueforge)) |
| Installed program (Windows) | `TorqueForge3DScript.exe my_script.py` (console, shows the output; `torqueforge3d` can be imported too); `TorqueForge3DScript.exe -m torqueforge3d ipmsm_v --step m.step` runs the command line of `python -m torqueforge3d` |
| From the GUI | **Open** → a `.py` model script: loads the model the script builds (see [Files](#files-projects-and-model-scripts)) |
| MATLAB | see [MATLAB](#matlab) |

Scripting is part of the full edition; the time-limited **demo edition** runs no scripts (command line and
*Open → model script* are refused). Arguments after the script name are passed on (`sys.argv[1:]`). The built-in field solver needs
nothing else; FEMM 5 must be installed only for `field_solver = "femm"` (it is found as in the GUI; `FEMM_DIR` can point
to its `bin` folder).

## Scripting from an installed TorqueForge

`TorqueForge3DScript.exe` runs a script with the Python that is built into TorqueForge, but that Python cannot be used
from outside (no `python.exe`, no `pip`). For your own Python and for MATLAB, the setup of the full edition installs
TorqueForge as Python packages (wheels) into the folder `wheels` of the installation:

| Wheel in `<installation folder>\wheels` | Content |
|---|---|
| `torqueforge-<version>-py3-none-any.whl` | the program and the scripting API |
| `torqueforge3d-<version>-py3-none-any.whl` | the 3D part (requires NGSolve, MKL, PyOpenGL, pyqtgraph) |
| `pyfemm_qt-<version>-py3-none-any.whl` | FEMM's Python interface |

`wheels\INSTALL.txt` lists the exact file names (Start menu: *Python and MATLAB scripting (wheels)*). The demo setup
contains no wheels. FEMM 5 is needed only for `field_solver = "femm"`, as in the program.

**1. A Python 3.12 (64 bit)**, e.g. from [python.org](https://www.python.org/downloads/windows/), preferably with a
virtual environment for TorqueForge:

```powershell
py -3.12 -m venv C:\TF\venv            # or: uv venv --python 3.12 C:\TF\venv
C:\TF\venv\Scripts\Activate.ps1
```

**2. Install all wheels of the folder with one command.** The other requirements (NumPy, SciPy, PySide6,
Matplotlib, NGSolve, MKL, …) come from PyPI. In PowerShell, with the default installation folder:

```powershell
python -m pip install (Get-ChildItem "C:\Program Files\TorqueForge 3D\wheels\*.whl").FullName
```

In `cmd.exe`, name the files one by one (the names are in `INSTALL.txt`), e.g.
`python -m pip install "C:\Program Files\TorqueForge 3D\wheels\torqueforge-0.1.4-py3-none-any.whl" "C:\Program Files\TorqueForge 3D\wheels\torqueforge3d-0.1.4-py3-none-any.whl" "C:\Program Files\TorqueForge 3D\wheels\pyfemm_qt-0.1.0-py3-none-any.whl"`.
Install the wheels by their file names, not with `pip install torqueforge` (that would search PyPI). After an update
of TorqueForge, run the same command with `--force-reinstall`.

**3. Check:**

```powershell
python -c "from torqueforge.api import Model; print(Model('ipmsm_v').get_value('stator_outer_radius'))"
python my_machine.py                    # a model script, e.g. from Save as… → Python model script
python -m torqueforge3d --help          # TorqueForge 3D
```

**4. MATLAB** needs a release that supports Python 3.12 (R2024b or newer). Point `pyenv` to the `python.exe` of
step 1, once per MATLAB session before the first `py.` call:

```matlab
pyenv('Version', 'C:\TF\venv\Scripts\python.exe', 'ExecutionMode', 'OutOfProcess');
tf = py.importlib.import_module('torqueforge.api');
model = tf.Model('ipmsm_v');
disp(model.get_value('stator_outer_radius'));
```

Everything else works as described under [MATLAB](#matlab). `terminate(pyenv)` ends the Python process (e.g. before
the wheels are reinstalled).

## Concepts

**Model** – one session: the machine type, all inputs, the analyses to run and their results. `Model(type_id)`
starts with the default machine of a type; `torqueforge.api.types()` lists all 68 types
([reference](reference.md#machine-types)): 20 EESM, PMSM, SynRM and PMa-SynRM rotors, each as inner runner, outer
runner (`outer_…`) and double rotor (`double_…`), plus 8 HESM rotors (`hesm_…`) as inner runners only.

**Sections** – the inputs are grouped like the steps of the GUI:

| Section | GUI | Setter |
|---|---|---|
| `stator` | Geometry › Stator | `set_stator(...)` |
| `rotor` | Geometry › Rotor | `set_rotor(...)` |
| – | Windings (coil span) | `set_coil_span(y)` |
| `winding` | Windings | `set_winding(...)` |
| `resistance` | Windings › Phase resistance | `set_resistance(...)` |
| `materials.<group>` | Materials (one group per component) | `set_material(group, ...)` |
| `excitation` | Operating Point › Single Operating Point › Stator winding (Î, J, γ); `max_phase_current` under Drive Limits | `set_excitation(...)` |
| `field` | Operating Point › Single Operating Point › Field winding (EESM/HESM); `max_field_current` and `min_field_current` under Drive Limits | `set_field(...)` |
| `temperature` | Operating Point › Drive Temperatures | `set_temperature(...)` |
| `operating` | Operating Point › Drive Limits (`dc_link_voltage`, `max_speed`) and Single Operating Point (`speed`) | `set_operating(...)` |
| `load_profile` | Operating Point › Load Profile | `set_load_profile(...)` |
| `analyses` | Analyses | `set_analyses(...)` |
| `calibration` | Calibration | `set_calibration(...)` |
| `losses` | Loss Models | `set_losses(...)` |
| `femm` | FEMM | `set_femm(...)` |

Every input has a unique **name** within a machine type, so `model.set(name, value)` works without a section; the
section setters only restrict the names to their section (a typo in the wrong section is an error).

**Couplings** – `set` behaves like editing the field in the GUI:

| You set | Also changes |
|---|---|
| `air_gap` (`outer_air_gap`) | makes the air gap driving (default): the rotor radius at the gap follows, the stator bore stays |
| the rotor radius at an air gap | makes it driving: that air gap follows from the radii (`air_gap_driving_dimension` = `rotor`) |
| `stator_inner_radius`, `stator_outer_radius` | the derived side of each air-gap chain (by default the rotor radius at the gap) |
| `stator_outer_radius` with `scale=True` | every length of stator and rotor by the same factor (`model.scale(k)` does it directly) |
| `pole_pairs`, `slots` | a chosen coil span (not the best one) stays where the new combination has it; otherwise the best one of the new combination (a chosen span that is lost gives a `UserWarning`). A parallel-path number that cannot share the coils of a phase of the new winding is set to the largest possible one below it (`UserWarning`) |
| `slots` | the tooth widths scale with the slot pitch (the teeth keep their share of it) |
| `slot_shape` | the input of the new shape (same slot area: parallel slot ↔ parallel tooth); switching back returns to the start |
| `stator_steel_grade`, `rotor_steel_grade` | the stacking factor of the grade |
| `current_density` / `field_current_density` | makes the density driving: it stays fixed, the phase / field current follows – also when turns, parallel paths or fill factor change |
| `phase_current` / `field_current` | makes the current driving (default): the current density follows |
| winding inputs (turns, parallel paths, fill factor) | the derived one of current and current density |
| `pocket_shape="rounded"` (double V: `layer1_pocket_shape`, `layer2_pocket_shape`) | the pocket length from the magnet drawn so far (as long as the magnet plus its thickness, at most up to the outer bridge) |
| `winding_temperature`, `field_winding_temperature` | stored once, used everywhere |

**Validation** – every value is checked like in the GUI: numbers must lie in the allowed range, integers must be
whole, choices must be one of the listed values. Choices accept the value or the text shown in the GUI, in any case
(`"N45"`, `"n45"`; the lamination `"m270-35a"`); a grade that is not in the material database is refused. Numbers arriving as floats (MATLAB) are converted for integer inputs.

**Active inputs** – some inputs only matter for certain values of others (`phase_resistance` only with
`phase_resistance_mode="manual"`). Inactive inputs keep their value; `model.describe(name)["active"]` tells.

**Results belong to inputs** – results are kept as long as the inputs they depend on stay the same. Inputs that are
evaluated *live* (speed, DC-link voltage, loss data, resistances, temperatures of the windings, limits, connection)
re-evaluate iron losses, torque–speed curve, efficiency maps and mechanics without a new FEMM run. Any other change
(geometry, winding, currents, magnet, FEMM model settings) makes `model.results` `None` until you run again; changing
it back brings the results back.

## Naming convention

The input names follow one convention (defined in `torqueforge/naming.py`):

* **English, lowercase `snake_case`, words written out**: `pole_pairs` (not `Zp`), `slots` (not `N_slot`),
  `slot_opening_width` (not `B_s0`), `efficiency_map_angle_count` (not `em_ng`).
* **Component first, then the quantity**: `stator_outer_radius`, `magnet_thickness`, `stator_steel_grade`,
  `field_winding_temperature`, `rotor_yield_strength`.
* **No units in names.** Units are fixed per kind of quantity and documented for every input:

  | Quantity | Unit |
  |---|---|
  | Lengths | mm |
  | Angles | degree (`current_angle`: electrical, `rotor_start_angle`: mechanical) |
  | Currents | A, **peak** values (`phase_current` is Î) |
  | Current densities | A/mm², peak |
  | Temperatures | °C |
  | Speeds | rpm |
  | Voltages | V |
  | Ratios, factors | dimensionless |

* **Switches** of analyses are `run_<analysis>`; settings start with the analysis: `rotation_*`, `open_circuit_*`,
  `flux_map_*`, `torque_speed_*`, `efficiency_map_*`, `efficiency_strategy_*`, `mechanics_*`.
* **Counts** end in `_count`, `_levels`, `_points` or `_positions`; ratios in `_ratio`; factors in `_factor`.
* **Numbered parts**: `layer1_…`, `layer2_…` – flux-barrier or magnet layers, counted from the air gap.
* **V and bar magnets** of a V + bar rotor: `v_…` and `bar_…` (`v_magnet_width`, `bar_magnet_width`).
* **Double-rotor machines**: the inner rotor uses the plain rotor names, the outer rotor the same names with the
  prefix `outer_rotor_` (a leading `rotor_` is dropped: `outer_rotor_inner_radius`, `outer_rotor_magnet_thickness`).
  The slots on the outside of the stator start with `outer_` (`outer_slot_depth`), the outer air gap is
  `outer_air_gap`.
* **Radii** are named by the part they belong to: `stator_inner_radius` / `stator_outer_radius`,
  `rotor_inner_radius` / `rotor_outer_radius` (for an outer runner, `rotor_inner_radius` is the rotor surface at the
  air gap).

**Project keys** – project files (`.tqf`) store the inputs under short internal keys (`R_out`, `Zp`, `B_s0`, …), and
they stay as they are so every project keeps opening. `set`, `get`, `update` and the setters accept these keys as
well; `model.describe(name)["key"]` and the [reference](reference.md) show them. `model.inputs` is the project
content and therefore uses the keys.

## Building a model

### Topology

```python
from torqueforge.api import Model, types

for type_id, path in types().items():
    print(type_id, "–", path)                 # e.g. outer_spmsm – Outer runner › PMSM › SPM › Arc magnets

model = Model("double_ipmsm_v")               # double rotor, IPM V on both sides
model.set_type("ipmsm_delta")                 # another type: its default stator and rotor, other inputs stay
```

### Geometry

```python
model = Model("ipmsm_v")                      # (the rotor inputs below are those of the single V)
model.set_stator(stator_outer_radius=115.0, stator_inner_radius=73.0, pole_pairs=4, slots=48,
                 stack_length=100.0, slot_depth=22.0, slot_opening_width=2.2)
model.set("air_gap", 0.8)                     # moves the rotor surface
model.set_stator(tooth_width=5.2)             # absolute tooth width [mm]
model.set_rotor(magnet_width=17.0, v_angle=115.0, bridge_width=1.2)
model.set("stator_outer_radius", 130.0, scale=True)   # scale the whole machine
print(model.valid, model.check())             # geometry without overlaps? symmetric winding?
model.plot("cross_section.png", full=True)    # cross-section of the full machine
```

`model.machine()` returns the cross-section (shapely polygons of every region), `model.export_geometry(path)` writes
it as JSON, or – for a path ending in `.dxf` – as a DXF drawing (one closed polyline per region outline – one per
magnet and per slot –, a layer per part and region such as `STATOR_IRON`, `STATOR_COIL` or `ROTOR_MAGNETS_NORTH`, mm;
bore, rotor surface, shaft and the other circles around the axis as exact arcs, as in the FEMM model; `import_dxf`
reads it back to the same machine), as the GUI's *Export Geometry…*.

**Rotor sleeve** (inner runners): a non-magnetic bandage around the rotor. It sits in the air gap, so make the gap wide
enough; its material enters the eddy-current losses and the mechanics.

```python
model = Model("spmsm")
model.set("air_gap", 1.5)
model.set_rotor(rotor_sleeve=True, sleeve_thickness=1.0)
model.set_material("rotor_sleeve", sleeve_material="cfrp")     # cfrp, gfrp, titanium, inconel, steel, custom
```

**Hybrid excitation (HESM)**: field winding plus permanent magnets, types `hesm_<magnets>` (salient-pole rotor) and
`hesm_ns_<magnets>` (non-salient, slotted cylindrical rotor) with `<magnets>` = `surface`, `bar`, `v`, `spoke`. They
have the rotor inputs of the salient-pole or the non-salient EESM plus `hybrid_magnet_*`, the field winding (`field`
section) and the magnets (`materials.magnets`). The magnets magnetise the poles like the field winding at positive
field current; a negative field current weakens them (`min_field_current` < 0). The former `hybrid_magnet_polarity`
("opposing" is the same machine at a negative field current) is no longer an input: `set` names the replacement, and
projects with "opposing" load as the aiding machine with the field current negated and
`min_field_current = -max_field_current` (with a warning).

```python
model = Model("hesm_v")
model.set_rotor(hybrid_magnet_width=12.0, hybrid_magnet_thickness=3.0, hybrid_magnet_v_angle=110.0)
model.set_field(field_current=8.0)
```

### Winding

```python
print(model.coil_span_options())              # [(span, winding factor), …], best first
model.set_coil_span(5)                        # None = best
print(model.parallel_path_options())          # parallel paths with equal branch voltages, e.g. [1, 2, 4]
model.set_winding(turns_per_coil=6, parallel_paths=2, connection="delta", copper_fill_factor=0.45)
model.set_resistance(phase_resistance_mode="estimate", end_winding_factor=1.6)
print(model.copper())                         # estimated phase resistance R_s (and R_f of an EESM)
w = model.winding                             # WindingLayout: layout_string, coil_span, single_layer, …
print(model.radial_force_order())             # lowest radial force order r = gcd(Q, 2p); 1: unbalanced pull
```

Only parallel paths with equal branch voltages are sensible (the GUI offers only those). A value that divides the
coils of a phase but gives unequal branch voltages is kept – `set` gives a `UserWarning`, `model.check()` lists it and
a run is not blocked. A value that cannot share the coils of a phase (e.g. a = 3 with the 4 coils of a 12/10 phase) is
no winding: setting it raises a `ValueError`; a new slot/pole combination or coil span that makes the chosen value
impossible sets the largest possible one below it, with a `UserWarning` (as the GUI). Nothing is computed with a
fractional number of coils per branch.

### Rotor or stator from a DXF drawing

`import_dxf` replaces the parametric rotor, the stator or both by the geometry of a DXF drawing (in the GUI:
Topology › Import DXF…, the points are set by clicking). Every region gets its role from one point inside it; rotated and
mirrored copies of a marked region – the other poles and slots – are found by themselves, everything else of the part
is air:

```python
model = Model().import_dxf(
    "motor.dxf", "both",                          # "rotor", "stator" or "both"
    rotor={"iron": (40, 3), "shaft": (0, 0),      # one point per region (or a list of points)
           "magnet": [(55, 21), (60, 9, 30.0)]},  # (x, y, magnetisation [deg]) sets a magnet by hand
    stator={"iron": (110, 3), "coil": (85, 2), "wedge": (75, 2)},
    magnetisation="normal")                       # magnets without a direction: "normal" | "parallel" | "radial"
print(model.imports["rotor"].zp, model.imports["stator"].n_slot, model.type_id)
model.remove_import("rotor")                      # back to the parametric rotor
```

Rotor roles: `iron`, `magnet`, `coil` (field winding), `shaft`, `wedge`; stator roles: `iron`, `coil`, `wedge`. The
drawing may show the whole machine or a sector of whole poles / slots, in any position and in its own units
(`$INSUNITS`, default mm; the points are always in mm); construction lines (centre and hidden linetypes) are skipped,
`layers=[…]` reads only some layers (block entities on layer `0` lie on the layer of their insert). Arcs, circles,
ellipses and splines are read with every vertex on the curve (chords within 2 µm). A region that has the shape of a
marked magnet, coil or wedge but gets no role is reported (a warning): the pole or slot count is likely wrong. Detected and turned into the frame of the parametric machines: the number of poles and slots, the pole axis
(d-axis: magnets, the pole body of a field-wound pole, the barrier centres of a reluctance rotor) and the slot axis –
so rotor position, current angle and winding mean the same as for a parametric machine. Overrides: `poles`,
`consequent_pole`, `slots`, `rotor_swap_axis`, `stator_swap_axis`, `rotor_outer`. Magnets are magnetised
perpendicular to their long side ("normal"), parallel to the pole axis or radially; a north pole drives its flux
outwards through the air gap. A direction given by hand passes on to the copies of that magnet – give it for every
magnet of one pole (e.g. Halbach segments).

The rotor sets the machine type that fits its regions (magnets: `ipmsm_v`, or `spmsm_cp` for consequent poles; field
coils: `eesm`; both: `hesm_v`; neither: `synrm`; `outer_…` for an outer rotor) and the pole pairs; the stator sets the
slots and radii. A part that stays parametric is scaled to keep the air gap. The imported geometry is stored in the
project file; a model script calls `import_dxf` with the drawing's path and the points again (a drawing in the
script's folder by a path relative to it). Double-rotor machines cannot be imported. What an import fixes cannot be
changed while it is there: `set_type` with an imported rotor, `pole_pairs` with an imported rotor and `slots` with an
imported stator are refused – `remove_import(part)` first. `set_type` keeps an imported stator (the default rotor of the
new type is scaled into its air gap).

### Materials

```python
print(model.material_groups())                # stator_lamination, stator_winding, rotor_lamination, magnets, shaft, …
model.set_material("stator_lamination", stator_steel_grade="M270-35A")
model.set_material("magnets", magnet_grade="custom", magnet_remanence=1.3, magnet_recoil_permeability=1.05)
model.set("shaft_material", "1010 Steel (hot rolled)")
```

Magnets: the grades of the material database – `<grade>` (sintered NdFeB, e.g.
`"n42sh"`) and `ferrite-<grade>` (sintered hard ferrite, e.g. `"ferrite-y30h-2"`), each with B_r, μr,
H_cJ, temperature coefficients, conductivity and density (`model.describe("magnet_grade")` lists them). `custom` takes `magnet_remanence`,
`magnet_recoil_permeability`, `magnet_intrinsic_coercivity`, `magnet_coercivity_temperature_coefficient` and
`magnet_knee_factor`. The magnet eddy-current losses use `magnet_conductivity` and the segmentation
(`magnet_segments_width`, `magnet_segments_axial`) – all evaluated live:

```python
model.set_material("magnets", magnet_grade="n42sh", magnet_segments_width=3, magnet_segments_axial=5)
```

### Operating point

```python
model.set_excitation(phase_current=200.0, current_angle_reference="dq", current_angle=35.0)
model.set_excitation(max_phase_current=250.0)  # drive limit Î_max: range of maps, torque–speed, demagnetisation
model.set_temperature(winding_temperature=120.0, magnet_temperature=100.0)
model.set_operating(speed=4000.0, dc_link_voltage=400.0, max_speed=12000.0)
model.set_field(field_current=12.0, max_field_current=15.0)   # EESM / HESM only
```

#### Current waveform of the single operating point

The single position and the rotation (and their copper / AC losses) can be fed with other currents than sinusoids;
the maps, the current angle sweep, the demagnetisation check and the simulation model stay sinusoidal. Phase A
carries `i_A = Î·w(φ)`, B and C 120° / 240° later; φ = 0 is where a sinusoid would peak, so `current_angle` places
every waveform like the sinusoid. `Î` (`phase_current`) scales `w` as it is: the peak of a block, trapezoid or a table
normalised to 1, the fundamental amplitude of `"harmonics"`.

```python
model.set_current_waveform("block", conduction_width=120)          # 120° block (brushless DC)
model.set_current_waveform("trapezoid", conduction_width=180, flat_top=60)
model.set_current_waveform("harmonics", harmonics=[(5, 0.1, 0.0), (7, 0.05, 0.0)])  # (order, a_n [p.u.], phase [°])
model.set_current_waveform(table=[(0, 1), (60, 1), (60, 0), (120, 0), (120, -1),      # (θ [° el.], i_A [p.u.]):
                                  (240, -1), (240, 0), (300, 0), (300, 1)])           # linear, a repeated θ = a step
model.set_current_waveform(table=[(0, 1, -0.5, -0.5), (180, -1, 0.5, 0.5)])          # own columns for B and C
model.set_current_waveform(path="currents.csv")                    # the table from a CSV file (θ, i_A[, i_B, i_C])
model.set_current_waveform("sine")                                 # back to sinusoidal currents (the tables stay)
w = model.current_waveform()       # CurrentWaveform: values(φ), stats() – peak, rms, fundamental, THD –, describe()
phi, i_abc = model.phase_currents()                                # the three phase currents [A] over one period
```

The same inputs as `set_excitation(current_waveform=…, current_waveform_conduction_width=…,
current_waveform_flat_top=…)`; the tables are stored with the project and written into model scripts. A waveform
without half-wave / 1/6-period symmetry makes the rotation solve a full period. `model.check()` names an invalid table.

`phase_current`, `current_angle`, `speed` (and `field_current`) are the **single operating point** (GUI: Operating
Point › Single Operating Point) of static, rotation and open circuit. `max_phase_current`, `max_field_current`,
`dc_link_voltage` and `max_speed` are the **drive limits**: flux maps, torque–speed curve, efficiency map, load profile
and demagnetisation check use them.

### Loss models

How the iron losses are evaluated from the flux density B(t) of the rotation (GUI: Loss Models tab): `"harmonic"`
(Bertotti per harmonic, the default), `"rainflow"` (time domain; hysteresis from the minor loops by rainflow counting)
or `"lavers"` (time domain; hysteresis of the major loop with the Lavers minor-loop correction, factor
`lavers_factor` ≈ 0.6 … 0.7). Eddy-current and excess terms come from ⟨|dB/dt|²⟩ and ⟨|dB/dt|^1.5⟩ in both time-domain
variants. All three give the same loss for a sinusoidal field.

```python
model.set_iron_loss_method("rainflow")                  # live for the single operating point (no new FEMM run)
model.set_iron_loss_method("lavers", lavers_factor=0.65)
model.set_losses(iron_loss_evaluation="harmonic")       # the same as a section setter
```

The efficiency map stores its loss integrals with the method: after a change it is re-run (`results.stale`). The loss
data of the laminations, magnets, sleeve and wedges stay with their materials (`set_material`), the loss factors with
`set_calibration`.

Mechanical losses (bearing friction, windage), a loss over the speed added to every total – off by default. The
estimate takes the bearing size from the shaft (Palmgren, deep-groove ball bearings) and the windage of the air gap
and the rotor end faces; a loss curve (speed [rpm], loss [W]) replaces it, e.g. from a run-down test:

```python
model.set_mechanical_losses("estimate")                          # bearings + windage from the geometry
model.set_mechanical_losses("estimate", bearing_bore=40, bearing_friction_factor=1.5, windage_factor=2.0)
model.set_mechanical_losses("table", curve=[(5000, 80), (10000, 250), (15000, 520)])
model.mechanical_losses(12000)                                   # [W] at 12 000 rpm with the current inputs
model.set_mechanical_losses("off")
```

They move no operating point, so they are live for the operating point and the efficiency map (no new run):
`results.iron_losses.mechanical` (with `mechanical_parts`), the map quantity `p_fw`, the drive-cycle energy `E_fw`.

### Calibration and FEMM settings

```python
model.set_calibration(stator_iron_loss_factor=1.5, magnet_remanence_factor=0.98)
model.set_femm(mesh_quality="fine", model_extent="sector", femm_processes_mode="manual", femm_processes=8)
```

The FEMM model is the same as in the GUI (details: [feature reference](../REFERENCE.md#femm-5-coupling-all-rotor-types),
handbook chapter *Das FEMM-Modell*, Help window of the program):

- **Torque** from the air-gap element that couples rotor and stator (`mo_gapintegral(AGE, 0)`, already for the
  whole machine; for a rotor outside the stator its reaction; double rotor: the sum of both gaps). The rotor position
  is set on the air-gap element, so a rotation needs no new mesh.
- **Boundary conditions:** A = 0 on the outer contour (stator back; an outer rotor's outside),
  `model_extent="sector"`: the smallest symmetric sector, t = gcd(Q, p), 180°/t with anti-periodic sides if Q/t is
  even (and the rotor anti-periodic, i.e. not a consequent-pole rotor), else 360°/t with periodic sides;
  `"full"`: the whole machine.
- **Mesh sizes** follow the geometry, divided by the factor s of `mesh_quality` (coarse 1.0, normal 1.6, fine 2.5,
  very fine 4.0): air gap δ/(2s), magnets h_m/(2s), iron b_tooth/(1.5s), coils min(B_s1, H_s2)/(2s), shaft 3× iron;
  `"femm_auto"` leaves the sizes to FEMM. `solver_precision` is FEMM's convergence criterion, `mesh_min_angle` its
  minimum element angle. The rotor mechanics use their own mesh (`mechanics_mesh`: 0.25 / 0.125 / 0.0625 mm in the
  lamination).

### Inspecting inputs

```python
model.keys()                                  # all input names, in GUI order
model.keys("rotor")                           # names of one section
model.values("stator")                        # {name: value}
model.get("magnet_thickness")
model.describe("slot_opening_width")          # {'name', 'key', 'section', 'label', 'unit', 'kind', 'value',
                                              #  'default', 'minimum', 'maximum', 'choices', 'active', 'help'}
```

## Running analyses

`model.run()` solves the analyses switched on in the `analyses` section, exactly as the run button of the GUI:

```python
model.set_operating(max_speed=12000.0)  # the speed axis of torque–speed curve and efficiency map
model.set_analyses(run_static=True, run_open_circuit=True, open_circuit_span="full",
                   run_torque_speed=True, torque_speed_method="fast")
results = model.run(progress=print)
```

Or name the analyses – they are switched on, all others off:

```python
results = model.run("static", "rotation")
```

| Name in `run(...)` | Switch | What it solves |
|---|---|---|
| `"static"` | `run_static` | One position: torque, flux linkages, air-gap field, field plot |
| `"rotation"` | `run_rotation` | Rotor turning with the currents (1/6 or full period): torque ripple, flux linkage, voltages; over a full period (`rotation_span="full"`) also the losses |
| `"iron_losses"` / `"losses"` | `run_rotation` + `rotation_span="full"` | Older scripts: the losses are no analysis of their own any more – this runs the full-period rotation |
| `"open_circuit"` | `run_open_circuit` | No-load rotation: cogging torque, back-EMF, harmonics |
| `"flux_map"` / `"fluxmap"` | `run_flux_map` | ψ_d, ψ_q, torque over the current plane; inductances, MTPA |
| `"torque_speed"` | `run_torque_speed` | Torque–speed and power–speed curve (MTPA + field weakening or constant flux) |
| `"efficiency_map"` / `"effmap"` | `run_efficiency_map` | Loss maps → efficiency maps for the selected strategies (motor, or with `efficiency_map_operation` also generator); with `run_drive_cycle_losses` and a load profile also the losses along it |
| `"demagnetization"` / `"demag"` | `run_demagnetization` | Demagnetisation check of the magnets at single current points: overcurrent, short circuit, custom operating point (no search for the critical current) |
| `"critical_current"` | `run_critical_current` | Critical current of the magnets along the cases of the check, re-solved with FEMM, and over the magnet temperature (an option of the check: `run("critical_current")` runs the check too) |
| `"mechanics"` | `run_mechanics` | Centrifugal stresses and deformation of the rotor (with sleeve: its stress and contact pressure; EESM: strength check of the wedges) |

The iron-loss run also gives the **eddy-current losses of the magnets, the sleeve and metallic rotor wedges** (2D
post-processing with segmentation and end correction; `r.wedge_losses`, `iron_losses.wedge_total`), the efficiency map
includes them. The wedge material (`wedge_material`, group `rotor_wedges`) also sets μr in the FEMM model and the
wedge mechanics.

**Current limit**: flux maps, the current angle sweep, the torque–speed curve, the efficiency map (and with it the
drive-cycle losses) and the demagnetisation check use the drive limits `max_phase_current` (Î_max) and, for field-wound
machines, `max_field_current` (I_f,max) – not the current of the single operating point (`phase_current`, which only
static, rotation and their losses use). Raise Î_max to extend the maps. The field levels span
i_f = `min_field_current` … `max_field_current` (I_f,min, default 0). An EESM allows 0 ≤ I_f,min < I_f,max (a minimum
excitation), a HESM −I_f,max ≤ I_f,min < I_f,max: `set_field(min_field_current=-15.0, max_field_current=15.0)` lets a
negative field current weaken aiding magnets – this needs a 4-quadrant field converter and exposes the magnets to the
demagnetising end. `model.check()` names a value outside these limits. The d-axis of a HESM is the axis of the field winding and its
magnets for every field current; the demagnetisation check runs at the more demagnetising end of the range.

**Torque–speed methods** (`torque_speed_method`): `"fast"` sweeps the current angle at Î_max (fewest solutions),
`"medium"` solves flux maps at the fixed rotor position, `"accurate"` flux maps averaged over 1/6 rotation (free of
the slotting ripple). With `run_flux_map` switched on the estimate uses those flux maps. The **operating strategy**
(`torque_speed_strategy`) is `"mtpa"` (MTPA + field weakening) or `"cf"` (constant flux, i_d = 0) – evaluated live.
The efficiency map has the same choice with `efficiency_strategy_constant_flux` (map `efficiency_maps.cf`).

**Demagnetisation check** (`run_demagnetization`, `run("demagnetization")`): load cases over one slot pitch at the
magnet temperature, each a single current vector fixed in the rotor frame – overcurrent (`demagnetization_overcurrent`,
i_d = −k·Î_max with `demagnetization_overcurrent_factor`), a three-phase short circuit (`demagnetization_short_circuit`,
current transient by `demagnetization_short_circuit_method`: `"auto"` – the flux maps if they cover the transient,
else saturated characteristics from FEMM solutions on its path, re-solved at the peak; `"maps"`, `"linear"` (not
conservative), or a manual factor; pre-fault point `demagnetization_prefault_point`) and a custom operating point
(`demagnetization_own_point`, i_d = −Î·sin γ, i_q = Î·cos γ with `demagnetization_own_point_current` [A] and
`demagnetization_own_point_angle` [° el.]). The result is the demagnetised share of the magnet volume per case and
safe / DEMAGNETISED (tolerance `demagnetization_tolerance` in %) – only the cases are solved. The shares are evaluated
live with the coercivity data (`magnet_intrinsic_coercivity`, its temperature coefficient, `magnet_knee_factor`) and
the tolerance (a HESM: the tolerance chooses the field current end of the check and makes it stale). The magnet
temperature and grade enter the FEMM model (remanence) and need a new run.

**Critical current** (`run_critical_current`, `run("critical_current")`): along the cases of the check the current at
which more than the tolerated share is demagnetised, re-solved with FEMM until two solutions bracket it within 1 %
(`cases[k].crit_current`, `cases[k].solved`, `cases[k].crit_confirmed`), and over the magnet temperature
(`cases[k].temps`, `cases[k].crit_curve`: the no-load field scaled with B_r(T), re-solved in the current until solutions
bracket every point within ×1.5, `cases[k].curve_confirmed`); `demagnetization.imax_above_critical` warns when Î_max
lies above the critical current of the overcurrent case. Its settings are those of the check plus the coercivity data
and the tolerance of the run (a new value makes only the critical current stale). It is an option of the check: it
takes the check's solutions and runs only with it – `run("critical_current")` runs the check too, while the input
`run_critical_current=True` with `run_demagnetization=False` runs nothing of either. Without it the critical-current
fields of `demagnetization.cases` are NaN / empty and `demagnetization.critical` is False.

The short circuit starts by default at the **base speed** (`demagnetization_short_circuit_speed_mode="base"`: the
highest speed with full torque at the voltage limit, at most `max_speed`); `"manual"` takes
`demagnetization_short_circuit_speed`. Two maps extend the check – checks at many single current points (switches in
the `analyses` section, solved with `run("demagnetization")`):

* **d-q map** (`demagnetization_dq_map`): the demagnetised share over the current plane (Î = 0 … k·Î_max with
  `demagnetization_dq_map_range` × γ = −90 … 90°) and per current angle the current above the tolerance
  (interpolated between the grid currents, not re-solved) – results
  `demagnetization_map` (FEMM) and `demagnetization.map_share`, `demagnetization.map_critical` (evaluated live).
* **Short-circuit map** (`demagnetization_short_circuit_map`): a short circuit from operating points of the efficiency
  map (`demagnetization_short_circuit_map_strategy`, grid `…_speeds` × `…_torques`), each at its speed – the
  demagnetised share over speed and torque: `short_circuit_map` (FEMM) and `demagnetization.sc_share`. It needs the
  loss maps of the efficiency map (solved in the same run if missing).

Keyword arguments of `run`:

| Argument | Default | Meaning |
|---|---|---|
| `force` | `False` | Solve everything again, also analyses that have results for the current inputs |
| `femm_window` | FEMM setting `femm_window` | `True` shows the FEMM window (kept open until the next run or `model.close()`) |
| `processes` | FEMM setting | Parallel FEMM processes (`0` = automatic) |
| `progress` | `None` | Called with status texts, e.g. `print` |
| `workdir` | system temp folder | Folder for the FEMM model files |

Like the GUI, `run` only solves what is missing: analyses whose results exist for the current inputs are kept and the
new ones are added. `model.plan()` shows what a run would do (number of FEMM solutions per part).

Stored results whose own inputs or settings changed since they were solved (e.g. the sleeve material of the
centrifugal stresses, R_s or U_dc of the short circuit, the rotor positions of a rotation, the currents) are *stale*:
`model.results` leaves them out, `model.stale` and `results.stale` name them, and `results.notes` / `summary()` start
with the notice `⚠ Stale – re-run: …`. They come back when the inputs go back; `run()` solves them again.

## Reading results

`model.run()` returns a `Results` object; `model.results` returns the results for the current inputs (or `None`).

```python
r = model.results
r.analyses                                    # ['static', 'rotation', …] – what exists
print(r.summary_text())                       # the table of the GUI (text)
rows = r.summary()                            # [(section, quantity, value, unit), …]

r.get("static.torque_nm")                     # one value by its path
r.get("rotation.back_emf.e_abc")              # (positions, 3) array of phase voltages [V]
r.get("efficiency_maps.me.data.eta")          # (torques, speeds) efficiency [%]
r.keys()                                      # top level; r.keys("rotation") – what is below a path

r.rotation.torque                             # the same data as Python objects (attributes)
r.torque_speed.base_speed
r.efficiency_maps["me"].peak("eta")           # (η_max, speed, torque)
r.get("iron_losses.magnet_total")             # magnet eddy-current losses [W] (also r.magnet_losses)
r.demagnetization.cases[0].demag_share        # demagnetised share of the magnet volume
r.mtpa_current_angle()                        # MTPA angle γ at Î_max (current angle sweep or flux maps)
model.set_mtpa_current_angle()                # … as the current angle of the operating point ("Set γ to operating point")

r.export_csv("results/")                      # the CSV export of the GUI (export_info.txt describes the files)
r.export_xlsx("results.xlsx")                 # the same tables as one Excel workbook
r.save_mat("results.mat")                     # everything as a MATLAB .mat file
r.to_dict()                                   # everything as nested dicts of numbers and numpy arrays
r.plot("torque", "torque.png")                # a graph (matplotlib figure)
```

The paths, shapes and units of all results are listed in the [results reference](results.md). Available plots
(`Results.PLOTS`): `field`, `gap`, `torque`, `flux_linkage`, `back_emf`, `emf_harmonics`, `open_circuit_torque`,
`current_angle_sweep`, `mtpa`, `operating_plane`, `torque_speed`, `efficiency` (`key=` quantity, `strategy=`),
`total_losses` (all losses incl. copper, W and %), `loss_breakdown` (iron by region and component), `magnet_losses`, `loss_map` (`speed=`), `demag_short_circuit`, `demag_share` (demagnetised share over the current along the cases), `demag_temperature` (needs the critical current),
`demag_dq_map`, `demag_sc_map`, `demag_sc_current`, `mech_stress`, `mech_deformation`, `mech_speed` (`max_speed=`).

## Invisible and visible mode

**Invisible** (default): no window opens, FEMM runs hidden – suitable for batch runs, optimisation, servers and
MATLAB. Qt is not even loaded.

**Visible**: the TorqueForge window shows the model and follows the script.

```python
model = Model("eesm", visible=True)           # window opens and shows every change
model.set("pole_pairs", 3)                    # … the window updates
model.run("static")                           # results appear in the Results tab
model.show()                                  # hand over to the user: blocks until the window is closed
print(model.get("slots"))                     # the script continues with what was changed or solved in the window
```

| Call | Effect |
|---|---|
| `Model(..., visible=True)` / `model.visible = True` | open the window; it mirrors the model from now on |
| `model.show(block=True)` | open the window and wait until it is closed; edits and runs made in it are taken over |
| `model.show(block=False)` | open the window and continue (it updates when the script changes the model) |
| `model.visible = False` / `model.close()` | close the window (and a FEMM window kept open) |
| `model.run(femm_window=True)` | show the FEMM window during the run (independent of the TorqueForge window) |

Between script calls the window only redraws when Qt processes events (in a plain script: at the next change or
run, or during `show()`); in IPython use `%gui qt` for a responsive window.

## Projects as templates

A project saved in the GUI (`.tqf`) is a complete starting point: load it, change what you
need, run, and save the variant under a new name – the template itself is never changed.

```python
from torqueforge.api import Model

model = Model.load("TestModels/ipmsm_vbar.tqf")       # all inputs and the stored results of the GUI session
print(model.results.analyses)                         # results of the template are available right away

model.set_stator(tooth_width=5.2)                     # change single parameters – everything else stays
model.set("bar_magnet_width", 20.0)
model.set_excitation(phase_current=180.0)
print(model.results)                                  # None: the stored results belonged to the old inputs

results = model.run(progress=print)                   # the analyses switched on in the template
model.save("ipmsm_vbar_variant.tqf")                  # a new project – opens in the GUI with these results
```

Sections the API does not read – the axial- / transverse-flux machine and the 3D view of TorqueForge 3D (`afm`,
`tfm`, `view3d`) or those of a later version – are saved again unchanged. A project of an axial- or transverse-flux
machine loads with a note: the model is the radial-flux machine stored alongside it (the 2D window does not open such
a project; open it in TorqueForge 3D).

A variant study loads the template once and copies it for every variant (`copy()` keeps inputs and results, so
analyses that do not depend on the changed input are not solved again):

```python
template = Model.load("TestModels/ipmsm_vbar.tqf")
for b_t in (4.5, 5.0, 5.5):  # tooth width [mm]
    variant = template.copy().set("tooth_width", b_t)
    r = variant.run("rotation")
    print(b_t, r.get("rotation.torque_mean"))
    variant.save(f"variant_tooth_{b_t}.tqf")
```

### Changing single parameters

Every setter changes **only the inputs you pass** – a component is never reset to its defaults:
`set_stator(tooth_width=5.2)` changes the tooth width and nothing else of the stator (the same for
`set_rotor`, `set_material`, `set_winding`, … and for `set(name, value)`). The only further changes are the
[couplings](#concepts) the GUI makes as well, e.g. a new tooth width changes the slot area and with it the derived
`current_density` (the phase current stays). `model.values("stator")` shows the values of a component before and
after. Only `set_type(...)` (another machine type) replaces the geometry with the defaults of the new type.

Values are checked one by one (range, choice), not the geometry as a whole: a combination can make the geometry
invalid (e.g. magnets reaching into the air gap). `model.valid` / `model.check()` tell, `run()` refuses to solve it, and
the GUI still opens such a project and shows the geometry error.

## Files: projects and model scripts

| File | Content | Write | Read |
|---|---|---|---|
| `.tqf` project | all inputs **and** results | `model.save("m.tqf")`, GUI *Save* | `Model.load("m.tqf")`, GUI *Open* |
| `.py` model script | inputs as Python code of this API | `model.save("m.py")` / `model.export_script("m.py")`, GUI *Save as… → Python model script* | `Model.load("m.py")`, GUI *Open*, run it |
| `.m` model script | inputs as MATLAB code (via MATLAB's Python interface) | `model.save("m.m")`, GUI *Save as… → MATLAB model script* | run it in MATLAB |

A model script sets every input of every section (inactive ones are marked `(inactive)` in the comments) and ends
with a main part that runs the switched-on analyses and prints the result table:

```python
from torqueforge.api import Model

model = Model('ipmsm_v')

# --- Geometry – stator
model.set_stator(
    slot_shape='parallel_tooth',  # Slot / Tooth Shape – parallel_tooth | parallel_slot
    stator_outer_radius=115.0,  # Outer Radius R_out [mm]
    ...
)
...
if __name__ == "__main__":
    results = model.run(progress=print)  # the ticked analyses; FEMM runs hidden
    print(results.summary_text())
```

**Loading a script** (`Model.load("m.py")`, GUI *Open*) runs it in import mode: the main part is skipped, and the
model it builds is taken – the variable `model`, else the last `Model` the script created. A script is program code:
the GUI asks before it runs one. Derived inputs (air gaps, current densities) are not written to scripts; they follow
from the others.

## MATLAB

MATLAB uses the same Python API through its Python interface. Requirements: a MATLAB release that supports
Python 3.12 (R2024b or newer), and a Python 3.12 with TorqueForge installed – from the wheels of the installation
([Scripting from an installed TorqueForge](#scripting-from-an-installed-torqueforge)) or, in the source folder, the
`.venv` of `uv sync`. Out-of-process execution keeps the Python libraries apart from MATLAB's own.

```matlab
pe = pyenv;
if pe.Status == "NotLoaded"
    pyenv('Version', 'C:\TF\venv\Scripts\python.exe', 'ExecutionMode', 'OutOfProcess');   % a Python 3.12
end
tf = py.importlib.import_module('torqueforge.api');

model = tf.Model('ipmsm_v');
model.set_value('stator_outer_radius', 120);    % set/get are MATLAB names: use set_value/get_value
model.set_value('pole_pairs', 4);               % MATLAB numbers are doubles – integers are converted
model.set_value('run_rotation', true);
model.set_value('rotation_span', 'full');

results = model.run();
disp(char(results.summary_text()));
T     = double(results.get('rotation.torque'));          % row of torques [Nm]
angle = double(results.get('rotation.angle_el'));
plot(angle, T); xlabel('\theta_{el} [°]'); ylabel('T [Nm]');

results.save_mat('results.mat');                % or everything at once as MATLAB structs
S = load('results.mat');                        % S.rotation.torque, S.static.torque_nm, …
model.save('my_machine.tqf');
```

Notes:

* Call methods with positional arguments; keyword arguments need `pyargs` (`model.run(pyargs('force', true))`).
* Ambiguous names take the section as third argument: `model.set_value('magnet_magnetization', 'radial', 'rotor')`.
* Strings come back as Python strings: `char(...)`. Dicts: `struct(...)`; lists: `cell(...)`.
* `TorqueForge3D.exe` contains no Python for MATLAB – install the wheels of the installation into a Python 3.12
  ([Scripting from an installed TorqueForge](#scripting-from-an-installed-torqueforge)) and point `pyenv` to it.

## API reference

### Module `torqueforge.api`

| Name | Description |
|---|---|
| `Model(type_id="ipmsm_v", *, visible=False)` | A new model with the defaults of a machine type |
| `load(path, visible=False)` | `Model.load` |
| `types()` | `{type id: topology path}` of all machine types |
| `ANALYSES` | names accepted by `Model.run` → their switch |
| `coerce(param, value, name=None)` | the checked and converted value of an input (used by `set`) |

`torqueforge.Model`, `torqueforge.load` and `torqueforge.types` are shortcuts.

### Class `Model`

**Creating**

| Method | Description |
|---|---|
| `Model(type_id, *, visible=False)` | new model with the defaults of the type |
| `Model.load(path, *, visible=False)` | from a project (`.tqf`, with results) or a model script (`.py`) |
| `Model.from_inputs(inputs, results=None, *, visible=False)` | from the content of a project file |
| `copy()` | independent copy (inputs and results, invisible) |

**Topology and inputs**

| Member | Description |
|---|---|
| `type_id`, `topology` | machine type id and its path (`"Inner runner › PMSM › IPM › Single V"`) |
| `set_type(type_id)` | another machine type: its default geometry, the other inputs stay |
| `set(name, value, section=None, *, scale=False)` | set one input (couplings, validation); returns the model |
| `get(name, section=None)` | value of one input |
| `set_value`, `get_value` | the same as `set` / `get` (for MATLAB) |
| `update(values=None, section=None, **kw)` | set several inputs (`dict` and/or keywords); all or nothing: a refused value leaves every input of the call unchanged |
| `set_stator`, `set_rotor`, `set_winding`, `set_resistance`, `set_excitation`, `set_field`, `set_temperature`, `set_operating`, `set_load_profile`, `set_analyses`, `set_calibration`, `set_losses`, `set_femm` `(**kw)` | set inputs of one section |
| `set_iron_loss_method(method, lavers_factor=None)` | iron-loss evaluation: `"harmonic"`, `"rainflow"`, `"lavers"` – see [Loss models](#loss-models) |
| `set_mechanical_losses(model="estimate", curve=None, **kw)`, `set_friction_curve(rows)`, `friction_curve`, `mechanical_losses(speed_rpm)` | mechanical losses (friction, windage): `"off"`, `"estimate"`, `"table"`; the loss curve; the loss [W] at a speed – see [Loss models](#loss-models) |
| `import_drive_cycle(path)`, `import_load_profile(path)` | load profile from a CSV file: drive cycle (time [s], vehicle speed [km/h]; `drive_cycle="custom"`) or load profile of the machine (time [s], speed [rpm], torque [Nm]; `load_profile_source="import"`). The data can also be given directly: `import_drive_cycle(time=[…], speed_kmh=[…], name=…)`, `import_load_profile(time=[…], speed_rpm=[…], torque=[…])` – a model script TorqueForge writes carries them so (with the file name as their origin) and runs without the CSV file |
| `load_profile()`, `export_load_profile(path)` | the load profile of the inputs (`loadprofile.LoadProfile`: time, speed, torque of the machine), also when it is switched off; as CSV |
| `set_material(group, **kw)` | set inputs of a material group; `material_groups()` lists the groups |
| `set_display(**kw)` | GUI display options stored with the project (no effect on results) |
| `scale(k)` | scale every length of stator and rotor by `k` > 0 (refused if a length leaves its range) |
| `coil_span`, `set_coil_span(y)`, `coil_span_options()` | coil span of the stator winding |
| `radial_force_order()` | lowest spatial order r = gcd(Q, 2p) of the radial air-gap force waves (no load and load) |
| `set_current_waveform(kind, table=…, harmonics=…, conduction_width=…, flat_top=…, path=…)`, `current_waveform()`, `phase_currents(angle_el=None)` | current waveform of the single operating point (sine, block, trapezoid, harmonics, custom table) – see [Current waveform](#current-waveform-of-the-single-operating-point) |
| `import_dxf(path, part, rotor=…, stator=…, **settings)`, `remove_import(part)`, `imports` | rotor / stator from a DXF drawing (see [Building a model](#rotor-or-stator-from-a-dxf-drawing)) |
| `parallel_path_options()` | parallel paths with equal branch voltages for the current winding |
| `winding` | the winding layout (`WindingLayout`), `None` without a symmetric winding |
| `keys(section=None)`, `values(section=None)`, `sections()` | input names, values, section names |
| `describe(name, section=None)` | name, project key, section, label, unit, kind, value, default, limits, choices, active, help |
| `inputs` | all inputs as plain data – the content of a project file (project keys) |

**Geometry and model**

| Method | Description |
|---|---|
| `machine(full=False, num_poles=1, rotate_rotor_deg=0.0)` | the cross-section (`Machine`: polygons, `valid`) |
| `valid`, `check()` | ready to solve? `check()` lists the problems |
| `plot(path=None, *, full=False, num_poles=1, ax=None, dpi=200, **options)` | draw the cross-section (matplotlib figure) |
| `export_geometry(path, full=False)` | cross-section as JSON, or as DXF for a `.dxf` path (one closed outline per region, a layer per part) |
| `copper()` | phase resistance `R_s` [Ω], field resistance `R_f` [Ω] and field loss coefficient `c_f` (EESM) |
| `femm_model()` | the FEMM model a run sends to FEMM (`FemmModel`) |
| `plan()` | what `run` would solve (`counts`, `solutions`, grids, …) |

**Running and results**

| Member | Description |
|---|---|
| `run(*analyses, force=False, femm_window=None, processes=None, progress=None, workdir=None)` | solve; returns `Results` |
| `results` | `Results` for the current inputs, or `None` (stale parts left out) |
| `stale` | names of the stored results left out because their inputs or settings changed |
| `set_mtpa_current_angle()` | the MTPA angle of the results becomes the current angle γ (returns γ) |
| `clear_results()` | forget all results |
| `close()` | close a kept FEMM window and the TorqueForge window |

**Files and windows**

| Member | Description |
|---|---|
| `save(path)` | `.tqf` project with results; `.py` / `.m` writes a model script |
| `export_script(path, language=None)`, `to_script(language="python")` | model script (`"python"` / `"matlab"`) |
| `visible` | `True` while the TorqueForge window shows the model; assign to open / close it |
| `show(block=True)` | open the window; with `block` wait for it to close and take over its state |

### Class `Results`

| Member | Description |
|---|---|
| `analyses` | parts that have results: `static`, `rotation`, `open_circuit`, `flux_map`, `current_angle_sweep` (basis of the fast torque–speed estimate), `loss_map`, `demagnetization`, `critical_current`, `demagnetization_map`, `short_circuit_map`, `mechanics` |
| `static`, `rotation`, `open_circuit`, `flux_map`, `current_angle_sweep`, `loss_map`, `demagnetization_result`, `critical_current_result`, `demagnetization_map`, `short_circuit_map`, `mechanics_result` | the FEMM results (Python objects, see [results reference](results.md)) |
| `iron_losses`, `magnet_losses`, `sleeve_losses`, `wedge_losses`, `torque_speed`, `efficiency_maps`, `demagnetization`, `mechanics`, `copper`, `machine`, `notes` | quantities evaluated from them for the current inputs |
| `load_profile`, `profile_losses` | the load profile of the inputs (`None`: off) and the losses along it (`loadprofile.ProfileResult`, with drive-cycle losses) |
| `stale`, `stale_notice` | stored parts left out because their inputs changed, and the notice the GUI shows |
| `mtpa_current_angle()` | MTPA current angle γ [° el.] at the current of the angle sweep / flux map, i.e. `max_phase_current` (Î_max) |
| `study`, `elapsed` | the complete study object, run time [s] |
| `summary()`, `summary_text()` | the results table |
| `get(path)`, `keys(path="")`, `to_dict()` | every result as plain data |
| `export_csv(folder)`, `export_xlsx(path)`, `save_mat(path)` | export |
| `plot(name, path=None, *, key="eta", strategy=None, dpi=200, max_speed=None, speed=None)`, `PLOTS` | graphs |

## Examples

### Parameter sweep

```python
from torqueforge.api import Model

model = Model("ipmsm_v").set_excitation(phase_current=150.0, max_phase_current=150.0)
for width in (14.0, 16.0, 18.0, 20.0):
    model.set("magnet_width", width)
    if not model.valid:
        print(width, "invalid geometry:", model.check())
        continue
    r = model.run("rotation")
    t = r.get("rotation.torque")
    print(f"w_m = {width:4.1f} mm: T = {t.mean():6.2f} Nm, ripple {t.max() - t.min():5.2f} Nm")
```

### Efficiency map of an EESM

```python
model = Model("eesm")
model.set_field(field_current=10.0).set_operating(dc_link_voltage=400.0, max_speed=10000.0)
model.set_analyses(efficiency_map_resolution="fast",
                   efficiency_strategy_mtpa=True, efficiency_strategy_max_efficiency=True)
r = model.run("efficiency_map", progress=print)
eta_max, speed, torque = r.efficiency_maps["me"].peak("eta")
print(f"η_max = {eta_max:.2f} % at {speed:.0f} rpm, {torque:.0f} Nm")
r.plot("efficiency", "eta_me.png", strategy="me")
model.set_operating(dc_link_voltage=350.0)               # live: the map is re-evaluated, no new FEMM run
print(model.results.efficiency_maps["me"].peak("eta"))
```

### Back-EMF and cogging torque

```python
model = Model("spmsm").set_analyses(open_circuit_span="full", open_circuit_steps_per_60deg=30)
r = model.run("open_circuit")
print("cogging torque pk-pk:", r.get("open_circuit.torque_ripple"), "Nm")
angle, e_abc = r.get("open_circuit.back_emf.angle_el"), r.get("open_circuit.back_emf.e_abc")
r.plot("emf_harmonics", "emf_harmonics.png")
```

### Drive-cycle losses, generator operation, rotor skew

```python
model = Model("ipmsm_v").set_operating(max_speed=12000.0)
model.set_analyses(run_efficiency_map=True, efficiency_map_operation="both")  # also the generator half of the map
model.set_load_profile(load_profile=True, drive_cycle="udds", vehicle_mass=1500.0, gear_ratio=8.0)
model.set_analyses(run_drive_cycle_losses=True)                       # the losses along it (runs the efficiency map)
# or: duty type   model.set_load_profile(load_profile=True, load_profile_source="duty", duty_type="S6",
#                                        duty_speed=3000.0, duty_torque=60.0)
# or: own data    model.import_drive_cycle("cycle.csv")  /  model.import_load_profile("profile.csv")
#                 (a relative path in a script: from the script's folder, else the working directory)
r = model.run("efficiency_map", progress=print)
e = r.profile_losses.energies                                         # loadprofile.ProfileResult
print(f"η_cycle = {e['eta_cycle']:.2f} %, {e['E_loss']:.0f} Wh losses, {e['wh_per_km']:.1f} Wh/km")
model.load_profile()                                                  # time, speed, torque of the machine
model.export_load_profile("profile.csv")
gen = r.efficiency_maps["me"].generator_map                           # the generator part of the map

model.set_stator(rotor_skew_steps=3, rotor_skew_angle=360.0 / 54)     # step skew: every analysis × 3 slices
```

The standard cycles are the keys of `torqueforge.loadprofile.CYCLES` (`nedc`, `wltc3b`, `wltc3a`, `wltc2`, `wltc1`,
`artemis_urban`, `artemis_rural`, `artemis_mw130`, `artemis_mw150`, `udds`, `ftp75`, `hwfet`, `us06`, `sc03`, `la92`,
`nycc`). `model.export_geometry("machine.dxf")` writes the cross-section as DXF.

### Rotor stresses

```python
model = Model("ipmsm_v").set_operating(max_speed=15000.0)
model.set_analyses(mechanics_overspeed_factor=1.2, mechanics_mesh="fine")
r = model.run("mechanics")
m = r.mechanics
print(f"σ_max = {m['iron_max'] / 1e6:.0f} MPa at {m['speed_rpm']:.0f} rpm, safety {m['safety']:.2f}")
for alert in m["alerts"]:          # every safety factor < 1 (lamination, sleeve, wedges, shaft), opened joints
    print("⚠", alert)
model.set("shaft_hub_joint", "press").set("shaft_interference", 0.02)   # default: free bore (conservative)
```

The shaft–hub joint is a free bore by default (the shaft holds nothing; a non-magnetic shaft is left out). With a
sleeve, `m["sleeve"]["safety"]` is the governing one: the larger stress of the bonded model (with the pre-stress of the
interference) and the sleeve holding the surface magnets alone (`m["sleeve"]["governing"]`).

### Demagnetisation check

```python
import numpy as np

model = Model("ipmsm_v").set_material("magnets", magnet_grade="n42sh")
model.set_temperature(magnet_temperature=120.0)
model.set_analyses(demagnetization_overcurrent=True, demagnetization_overcurrent_factor=2.0,
                   demagnetization_short_circuit=True, demagnetization_tolerance=1.0,   # tolerance in %
                   demagnetization_own_point=True, demagnetization_own_point_current=300.0,
                   demagnetization_own_point_angle=60.0,                                # own case Î, γ
                   demagnetization_dq_map=True)                                         # share over the d-q plane
r = model.run("demagnetization")                       # the check: the cases only (fast)
for case in r.demagnetization.cases:
    print(f"{case.label}: {100 * case.demag_share:.2f} % demagnetised, safe: {case.safe}")
r.plot("demag_share", "demag_share.png")
r.plot("demag_dq_map", "demag_dq_map.png")
model.set_analyses(demagnetization_tolerance=0.5)     # live: the check is re-evaluated, no new FEMM run
print([c.safe for c in model.results.demagnetization.cases])
r = model.run("demagnetization", "critical_current")   # the critical current on the check's solutions
case = r.demagnetization.cases[0]
print(f"critical current {case.crit_current:.0f} A (confirmed: {case.crit_confirmed})")
print(f"critical current at 150 °C ≈ {np.interp(150.0, case.temps, case.crit_curve):.0f} A")
r.plot("demag_temperature", "demag_temperature.png")
```

### Magnet and sleeve losses of a high-speed SPM

```python
model = Model("spmsm").set("air_gap", 1.5).set_rotor(rotor_sleeve=True, sleeve_thickness=1.0)
model.set_material("magnets", magnet_segments_width=4, magnet_segments_axial=10)
model.set_operating(speed=15000.0)
model.set_analyses(rotation_span="full")  # losses are only calculated for a full rotation
r = model.run("rotation")
print(f"iron {r.iron_losses.total:.0f} W, magnets {r.get('iron_losses.magnet_total'):.1f} W, "
      f"sleeve {r.get('iron_losses.sleeve_total'):.1f} W")
r.plot("magnet_losses", "magnet_losses.png")
```

### Hand a model to the GUI and continue

```python
model = Model.load("my_machine.tqf")
model.show()                      # adjust it in the window, run analyses there, close the window
model.save("my_machine_v2.py")    # the edited model as a script
```

## Axial- and transverse-flux machines (3D)

`torqueforge.api` covers the radial-flux machines above. The axial-flux (AFM) and transverse-flux (TFM) machines
and the 3D models live in the package `torqueforge3d` (TorqueForge 3D: its wheel from the installation, see
[above](#scripting-from-an-installed-torqueforge), or `TorqueForge3DScript.exe`; in the source folder
`uv sync --group 3d`) and are scripted with plain parameter dicts instead of a `Model`:

```python
from torqueforge3d.afm import default_params
from torqueforge3d.afm.study import run_study
p = default_params("double_rotor")              # dict of all AFM inputs
p["stator_yoke"] = "yoked"
res = run_study(p, solver="slices", study="rotation")   # "slices" (FEMM 2.5D) | "fem3d" | "hybrid"

from torqueforge3d.tfm.params import template   # TFM: default_params(core, stator_side) or a reference machine
from torqueforge3d.tfm.study import run_rotation
r = run_rotation(template("is_ui"), positions=12)
```

Documentation: [docs/3d](../3d/README.md) (3D model and STEP export of the radial-flux machines),
[AFM](../3d/AFM.md), [TFM](../3d/TFM.md), [analyses of AFM and TFM](../3d/ANALYSES3D.md).

## Errors and troubleshooting

| Error | Meaning |
|---|---|
| `KeyError: 'x' is not an input of a <type> model – did you mean …?` | unknown name; `model.keys()` lists all |
| `ValueError: name = v is below the minimum …` / `not a valid choice` / `expected an integer` | value outside the allowed values ([reference](reference.md)) |
| `ValueError: The model cannot be solved: …` | overlapping geometry or no symmetric winding (`model.check()`) |
| `ValueError: Select at least one analysis` | no `run_*` switch on and no names given to `run` |
| `ValueError: No <result> in the results` (`plot`) | the analysis for that graph has not been run |
| `RuntimeError` from FEMM | (`field_solver = "femm"`) FEMM not installed or a solver problem; try `femm_window=True` to watch it |

* **`model.results` is `None` after a change** – a model input changed; run again (only the missing parts are
  solved for unchanged inputs).
* **Console shows `?` instead of ψ, η, …** – the console cannot show these symbols; set `PYTHONIOENCODING=utf-8`.
* **The window does not react** – a script without a Qt event loop only redraws on changes; use `model.show()`.
