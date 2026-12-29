# TorqueForge 3D – 3D models and 3D FEM from the 2D cross-section

Everything 3D lives in the package `torqueforge3d/`, which builds on `torqueforge/`; its dependencies are the group
`3d` in `pyproject.toml`.

## Setup

```
uv sync --group 3d
uv run pytest tests/test_3d_model.py tests/test_3d_cad.py tests/test_3d_view.py tests/test_3d_fem.py tests/test_afm.py tests/test_afm_shapes.py tests/test_afm_gui.py
```

The group `3d` installs NGSolve/Netgen (LGPL-2.1: CAD kernel `netgen.occ`, meshing, the FEM solver) and pyqtgraph
(MIT) with PyOpenGL (BSD) for the 3D view in the GUI. The layout itself (`torqueforge3d.layout`) needs only shapely.

## GUI

`TorqueForge.bat` (or `uv run --group 3d python -m torqueforge3d.gui`) starts the normal TorqueForge window with
a view **3D Model** next to the Cross-Section (as for the axial- and transverse-flux machines). `uv run torqueforge` and
`torqueforge.gui` start it without them: `torqueforge3d.gui.Flux3dExtension` is an extension of the one main window (`torqueforge.gui.extension`). For the
radial-flux machines the 3D model is for looking at – the GUI runs no 3D simulation of them (the 3D FEM below is
available from Python).

- **3D Model** view: the machine as an interactive OpenGL model (left drag: rotate, wheel: zoom, middle drag: pan).
  It follows every input and Display › show stator / rotor; it is built while it is shown. The Geometry steps keep it
  in front. The rotor has the length of the stator (the inputs rotor overhang and axial rotor offset are not used for
  now; `build_model3d` below still takes them).
- Bar above the view, as in the 3D views of the axial- and transverse-flux machines: **One sector** | **Full
  machine** and **Components** – a menu with a tick per component (stator core, the coils of phase A, B, C, field
  winding, rotor core, magnets, shaft, wedges, sleeve, housing, end caps, bearings, coolant, shaft ends) and per kind
  (e.g. all coils; housing, end caps, bearings, coolant); unticked components are hidden.
- **End windings** (`torqueforge3d/frame3d.py`): every coil of the winding layout continues beyond the stack ends –
  its coil-side cross-section (the slot outline of the conductor region, also hairpins and tooth coils) is swept along
  a path in the unrolled air-gap plane: straight out of the slot, a half arch to the nose, back into the return slot.
  The section morphs from the go to the return slot; crossing coils (span > 1) run as diagonals up to a pointed nose
  and take the inner (go) or outer (return) radial half, changing over within the slot pitch at the nose. The bundle
  widens or flattens (down to 45 % of the slot width) to fill 90 % of the room between neighbours one slot pitch
  apart, so that the basket does not intersect (checked for single and double layer, spans 6–9, hairpins, tooth
  coils, q = 1.5, EESM, outer rotor). The axial reach is the end-
  winding overhang of the Cooling tab (without a thermal model: from the coil span). EESM: the field coils get their
  end turns around the poles.
- **Housing, end caps, bearings, coolant, shaft ends** – from the dimensions of Geometry › Thermal and the Cooling tab (the same as the
  thermal network, `torqueforge.thermal.builder.frame_dims`): housing with overhang beyond the end windings, water
  jacket as spiral or axial channels (or fins with air cooling), end caps with bearing seat, ball bearings (d, D, B per side),
  the shaft beyond the stack (stepped down to the bearing bore when it is smaller). Machines without a thermal model show the end windings only.
- Control bar above the view: **Opacity** (a check box that opens the sliders of stator, coils, rotor, magnets,
  housing and coolant, 10–100 %), **Cut** and **Explode**.
- **Cut** (as in the 3D field view of the axial-flux machine): axial (z), circumferential (θ) and radial (r), each
  with its slider and a button for the side to keep; θ is on first (a quarter of the full machine opened). The
  surfaces are clipped at the cuts and every body shows its face on the cut: prisms (the cross-section bodies, the
  housing, end caps, bearings, channels) exactly from their polygon, end windings, spiral and balls by slicing their
  closed surfaces; the housing leaves out the coolant channels. With the full machine a θ cut also opens the machine at
  θ = 0. With **Temperature** the faces show the temperature inside the bodies.
- **Explode** (0–100 %): with end caps the machine opens in stages – the end caps with their bearings move out, the
  rotor leaves the stator (in its housing, beyond the end windings and its own field end turns), then shaft, sleeve,
  magnets and field coils move apart, magnet segments spread. Embedded magnets (interior magnets, and every magnet of
  an outer rotor in its cup) leave their pockets along the axis first and then move radially outwards, so that no
  part passes through another. The one exception: a field coil wraps its pole under the pole shoe – no way off it
  avoids the shoe, so it lifts radially off the pole through the shoe tips (without end caps: **Explode rotor**) – only transforms change while
  dragging.
- **Magnets** in red (the half their north pole lies in) and green (south half), as in the cross-section – the split
  of the whole magnet (an interior magnet the rotor builder delivers as two regions is not split again).
- **Rotor skew** (Geometry › Active Length): the rotor drawn as its axial segments, each turned by its angle.
- **No field colouring** here: the 3D Model view draws the machine in its material colours. Fields and temperatures
  on the 3D model are results: **Results › Fields › 3D** (below).
- **Segmented magnets**: the magnets are drawn in the segments of Materials › Permanent magnets ("Segments across
  the magnet width", "Segments along the stack"); display only, the FEM model is not split. Magnet pieces cut at the
  sector edge are joined only where they have the same magnetisation, so every Halbach segment keeps its own width.
- **Results › Fields › 3D** (`Field3dPage`, `Flux3dExtension._draw_field3d`): *2D* | *3D* in front of the menus of the
  field view shows the chosen field view on the 3D model of the machine of the results (built from its 2D model, the
  mesh refined for the field) – the same menus (view, quantity, solution, slice, position, animation, Section / Full
  Machine, Outlines) and colour limits as on the cross-section; opacity, cuts, explosion and the Components menu as in
  the 3D Model view. "Show 3D Fields ›" above a graph jumps there ("Show 2D Fields ›": the cross-section).
  - Fields of the magnetic solutions, losses, demagnetisation, mechanics (`torqueforge3d/field2d3d.py`): the value of
    the 2D element that holds the point (piecewise constant, as drawn in 2D) over the whole active length; stator and
    rotor looked up separately, the rotor elements turned back by the rotor angle – the 3D view turns the rotor bodies
    (`Unit.rotor`, `View3D.set_rotor_angle`; a cut cuts them where they are drawn). The field is always built for the
    whole machine, so a rotor that turns out of the sector keeps its values. A skewed rotor: the field of the chosen
    slice on every segment, each rotor segment turned back by its skew angle. End windings, housing … : grey.
  - Thermal – Cross-Section Temperature: the 3D temperature field of the thermal model (`torqueforge3d/thermal3d.py`,
    see `docs/thermal/README.md`).
- The 3D view settings (sector / full machine, hidden components, opacity, explosion, cuts) are stored in the project file
  (key `view3d`). The 2D TorqueForge (`uv run torqueforge`, the scripting API) does not use the keys `view3d`, `afm` and
  `tfm` but keeps them when it opens and saves a radial-flux project; an axial- or transverse-flux project is refused
  by the 2D window with the hint to open it in TorqueForge 3D (the file is not touched).
- **Export Geometry…** (Geometry step) asks for the format: JSON, DXF (radial flux: the cross-section) or **STEP**: the
  3D CAD model of the current machine – radial flux: the model with the rotor as long as the stator, axial flux: the
  layered model at the
  current rotor position. Options: the **whole machine** or the **modelled sector** (the part the FEM solves, with its
  (anti-)periodic sides), **with or without the air regions** (air gap, slots, end region – then every solid shares its
  faces with its neighbours, a model that another FEM program meshes as it is). Units mm; the solids are named after
  the regions of the 3D model.

## 3D model

```python
from torqueforge.api import Model
from torqueforge3d import build_model3d

m3 = build_model3d(Model("ipmsm_v").femm_model(),
                   rotor_length=120.0,   # rotor longer than the stator (default: stator length)
                   rotor_offset=0.0,     # axial shift of the rotor centre
                   end_space=None,       # air beyond the longest part (default 20 % of R_out)
                   half=False)           # True: only z >= 0 (symmetry plane), needs offset 0
print(m3.summary())
m3.preview("ipmsm_v.png", sectors="all")   # 3D view + axial section
m3.write_step("ipmsm_v.step")              # CAD model (the sector with all air regions, as the FEM uses it)
m3.write_step("parts.step", air=False, full=True)   # whole machine, only iron, magnets, coil sides …
mesh = m3.geometry().GenerateMesh(maxh=5)  # tetrahedral mesh of the CAD model (the FEM uses prisms, see below)
```

The rotor position of the 2D model (`rotor_angle_deg`, FEMM: Settings › rotor start angle) is applied: the rotor
regions are turned and, in a sector model, wrapped at the sector sides (anti-periodic: reversed polarity).

How it is built:

1. **Cross-section:** the 2D FEMM model (`Model.femm_model()`). Its closed regions and block labels give the 2D
   regions with material, FEMM group, magnetisation direction and mesh size. The ring between the two arcs of each
   air-gap element becomes a region of its own (part `gap`).
2. **Axial layout** (`AxialLayout`): stator of length `stator_length` centred at z = 0, rotor of length
   `rotor_length` centred at `rotor_offset`, plus `end_space` of air at both ends, cut into slices at every end face.
   In each slice a region keeps its material inside the length of its part, otherwise it is air; the air of a part
   is merged per slice, but the coil sides and field coils continue straight as air conductors (no end windings:
   the currents close at the end planes).
3. **CAD model** (`torqueforge3d.occ`): outlines cut at their corners; between two corners one straight edge, true
   arcs or one spline (fine polylines such as SynRM barriers). Each piece is built once and shared by both
   neighbours; all faces lie on one reference plane (+z), so the glue is conformal.

Every solid/domain is named `part/material/index/slice` (e.g. `rotor/Magnet/21/z2`); `Model3D.region(name)` gives
material, magnetisation direction, group and whether it is active or overhang/end air.

## 3D FEM (magnetostatics)

```python
from torqueforge3d.fem.mesh import build_prism_mesh
from torqueforge3d.fem.solver import solve

pm = build_prism_mesh(m3, mesh_scale=1.5, dz_max=10.0, dz_end=1.5)   # 2D mesh extruded in graded layers
sol = solve(m3, pm, nonlinear=True, anisotropic=False)
sol.torque(), sol.flux_linkage(), sol.field_flux_linkage(), sol.gap_field()
```

Command line: `uv run --group 3d python -m torqueforge3d ipmsm_v --rotor-length 120 --half --solve --compare-2d`
(invalid inputs end with a message and exit code 2).

- **Mesh** (`fem/mesh.py`): the cross-section meshed once by Netgen with the FEMM mesh sizes (sector sides
  identified periodically), extruded in z with fine layers at the stack ends; prisms, metres. Boundaries `outer`,
  `ends`, `sym`, `side0`/`side1`. Every region of the cross-section must be meshed with exactly its own area
  (`check_cross_section`): a face Netgen gave up on or meshed over its neighbours raises `MeshError` instead of a
  result. `mesh_scale`, `maxh`, `dz_max`, `dz_end` must be positive, `growth` ≥ 1.
- **Turned rotor** (`rotor_motion.py`, `occ.EdgeCache`): the cut pieces at the sector sides share their nodes exactly
  (one coordinate per node, no repeated point), a bent 3-point piece stays two segments, the turned corners are found by
  distance (1e-5 mm), a cut snapped onto a circle gets its partner on the other sector side. Torque of the default
  `ipmsm_v` (2.5D setting, `mesh_scale` 1) against FEMM at 0 / 1 / 2 / 3 / 5 / 7.5 / 10 / 13 / 17° mech.: −0.14 /
  +0.11 / +0.00 / +0.01 / +0.05 / +0.18 / +0.04 / −0.38 / +0.12 % (before the fix: −29 … −86 % or no mesh at
  1 … 7.5°).
- **Formulation** (`fem/solver.py`): vector potential A in H(curl) (lowest-order Nédélec, `nograds`, small
  regularisation), energy minimised by damped Newton; B–H curves of the FEMM library with stacking factor and
  calibration as FEMM applies them (`fem/materials.py`), optional anisotropic lamination; magnets via H_c
  (FEMM formulas such as Halbach `theta` evaluated per point); n × A = 0 on `outer`, `ends` (B · n = 0) and `sym`;
  (anti-)periodic sector. Direct solver up to 250 000 prisms, then CG + BDDC.
- **Evaluation** as the 2D model: flux linkage from the mean A_z of every coil side (× turns, sectors, axial
  symmetry), torque by Arkkio over the air-gap band, air-gap field on a circle. With an end region the coil sides
  continue through it to the end planes, where n × A = 0 closes the loop: only that closed-loop flux linkage is
  gauge-invariant (default). The integral over the active length alone (`flux_linkage(end_conductors=False)`)
  depends on the gauge of A and is only reported for comparison.
- `fem/solve2d.py`: the same materials in an NGSolve 2D solver (a step between FEMM and 3D).

## Axial-flux machines

`torqueforge3d/afm/`: single stator/single rotor, double rotor (yokeless or with yoke), double stator (coreless or
iron-core rotor), multi-stack; surface magnets and tooth coils (double layer); shape options in the Geometry step – skewed teeth (curved or straight), tooth corner radius, magnet focal point, magnet skew, magnet overhang; a 2.5D model (FEMM slices at several radii) and a 3D
model (NGSolve); in the GUI via **Radial Flux | Axial Flux** in the Topology step – with the TorqueForge steps and
tabs (Materials, Windings, Operating Point, … as for the radial-flux machines). Details:
[AFM.md](AFM.md).

The full documentation with figures is
`docs/3d/pdf/TorqueForge3D_Documentation.pdf`.

**Export STEP** in the Geometry step writes the CAD model of both machine classes.

Speed of the 3D solvers: MKL Pardiso as the direct solver (pattern analysed once per position, pip
package `mkl`), a tree gauge instead of the regularisation (a quarter fewer unknowns; also in the radial-flux solver),
only the iron evaluated per Newton step (native code), one set-up for all currents at a rotor position, several rotor positions in parallel processes and – for rotations – only the
rotor positions that the winding symmetry does not give (a third, exact): one position 10–28× faster, a rotation 50–100×
(sssr, 12 positions: 24 s instead of ≈ 22 min). A hybrid model (2.5D at every position, corrected with 3D at two) is
offered as a fourth model.

## Not included (later)

End windings and skew (excluded on purpose for now), eddy currents in magnets/sleeve, axial force, a sliding band
(rotation remeshes the 2D cross-section per position, ≈ 3–20 s per position).
