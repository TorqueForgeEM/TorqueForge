# Axial-flux machines (AFM)

Package `torqueforge3d/afm/`. Surface permanent magnets
(SPMSM) and tooth-coil windings (concentrated, coil span one slot, double layer); skewed and rounded teeth,
shaped and skewed magnets (see *Shape options*).

## Topologies

| id | arrangement (along the axis) | options |
|---|---|---|
| `sssr` | rotor (back iron + magnets) – gap – stator (slots, yoke) | – |
| `double_rotor` | rotor – gap – stator – gap – rotor | stator **yokeless** (segmented teeth, one coil per tooth, flux passes axially, "NS") or **with yoke** (slots and coils on both faces, flux closes in the yoke, "NN") |
| `double_stator` | stator – gap – rotor – gap – stator | inner rotor **coreless** (one magnet layer magnetised through) or with an **iron core** (magnets on both faces) |
| `multistack` | `stack_ends` = rotors: `n_stators` stator discs between `n_stators` + 1 rotors; `stack_ends` = stators: `n_stators` stator discs with `n_stators` − 1 rotors between them (end stators slotted on their inner face, with yoke; two stator discs = the double stator) | inner stators yokeless or with yoke; inner rotors coreless or with iron core |

Magnet directions follow the flux path: an iron core or a stator yoke between two magnet layers mirrors them (NN), a
yokeless stator or a coreless rotor keeps them (NS). Every coil current is multiplied by the direction of the magnets
across its air gap, so all coils of a phase add up.

## Geometry (`params.py`, `geometry.py`)

All lengths in mm. Active radial range `R_i … R_o` (magnets, teeth, back irons); air gap `g`; magnets `h_m` thick,
arc `α_m` of the pole pitch (annular sectors); back iron `h_ry` of the end rotors, iron core `h_rc` or through-magnet
`h_mt` of inner rotors; slots with parallel walls (`b_s`, the tooth widens with the radius) of depth `h_s` (= coil
height), tooth shoes `h_s0` with opening `b_s0` (0: open slots), stator yoke `h_sy`. The tooth coil is a ring around
its tooth, width `(b_s − clearance)/2`, with end turns beyond `R_i` and `R_o` of the same width and round outer corners
(radius = coil width about the tooth corners, `geometry.coil_outline`) – the cross-section of a wound coil all the way
round.

The machine is a stack of discs, each cut into axial **layers** (end air, rotor back iron, magnets, air gap, shoes, coil
layer with teeth and coils, stator yoke) whose cross-section (x-y) is a set of faces (`Face`: polygon, material class,
magnet direction, coil). Everything is built exactly in polar terms (arcs on exact circles, slot walls as exact
offset lines), so faces of different layers share their arcs and corners. Only the smallest symmetric sector is
modelled (`torqueforge.femm.model.model_symmetry`, anti-periodic where possible), starting at the centre of a slot,
so no coil of the plain machine is cut by the sector sides.

```python
from torqueforge3d.afm import default_params, build_afm
p = default_params("double_rotor"); p["stator_yoke"] = "yoked"
m = build_afm(p)          # layers, coils, symmetry, phase axes, currents at the rotor position
print(m.summary())
from torqueforge3d.afm.views import overview
overview(m, "afm.png")    # unrolled axial section + front views of the layers
```

### Shape options (`shapes.py`)

Inputs of the Geometry step (stator and rotor forms). Without them the plain construction above is used unchanged; with any of them the shapes of `shapes.py`:

| input | meaning |
|---|---|
| `tooth_skew` Δθ, `tooth_skew_shape` | the teeth turned by Δθ from R_i to R_o. **Curved**: θ = θ0 + Δθ·(r − r_m)/(R_o − R_i), every radius shifted in proportion (the classic skew); **straight**: the slot centre line is the straight line from R_i∠(θ0 − Δθ/2) to R_o∠(θ0 + Δθ/2) – straight, tilted tooth flanks. The slot walls are the parallel curves of the slot centre line at ± b_s/2: slots and coil sides keep their width. |
| `tooth_fillet` r_f | the four corners of every tooth and shoe rounded in the plane of the disc; the corner circle is tangent to the slot wall and meets the arc at R_i / R_o under 20° (`FILLET_JOIN_DEG`): a tangent junction leaves a needle-thin gap against the arcs of the other layers on the same circle (shoes, yoke, magnets) that the 3D mesher cannot mesh. |
| `magnet_focus` d | the straight sides of every magnet run through the point at radius d on its centre line: 0 the axis (sector magnets), d < 0 towards parallel sides, 0 < d < R_i more tapered; α_m holds at the mean radius. |
| `magnet_skew` Δθ, `magnet_skew_shape` | every point of the magnets turned by the skew offset at its radius (the same two shapes). |
| `mag_overhang_i`, `mag_overhang_o` | magnets and rotor back iron from R_i − o_i to R_o + o_o (negative: shorter than the teeth). |

The coil is the tooth outline offset by the coil width – walls, concentric corner arcs and the end-turn arcs on
R_i − w and R_o + w built piece by piece (no polygon buffering: a buffered outline has 1–2° kinks that the CAD joins
with straight pieces into wrong arcs). A skewed tooth crosses the sector sides:
the faces are cut there (`shapes.clip_to_sector`; vertices on a side snapped onto the circles, an arc piece keeps at
least three points so that it stays a true arc in the CAD), a cut coil keeps its whole outline (`Face.full`); the
tooth −1 is the tooth Q − 1 of the machine. The 3D Model view draws every cut coil, tooth, shoe and magnet whole and once – in the sector that holds its centre (`surface.whole_faces`) – also in the sector view and in the exploded view (one moving part each).

* **2.5D**: the slices see the shapes at their radius (a skewed machine as a stepped skew); every coil side has its own
  current density N·i/(a·A) with A of the whole side, a side cut at the sector side counts with its whole area
  (`section.coil_side_area`); the flux linkage is the mean A of every whole side. The slices cover R_i … R_o: a magnet
  overhang is a 3D effect (slices over it, teeth assumed, overestimate the torque by ~8 % at 3 mm).
* **3D**: the coil potential T is solved across the periodic sides (a ring cut by the sector is one ring).
* **Limits**: skew in 2.5D – from slice to slice the teeth (magnets) move by Δθ/n, which must stay well below a cogging
  period 360°/lcm(Q, 2p), else the cogging torque is aliased – the Model card, the Analyses step and the run status warn and give the number of slices needed (`params.skew_warning`; 5 slices and 15° skew on 24/20: no reduction in 2.5D,
  in 3D 4.1 → 0.4 Nm). Strongly tilted straight teeth carry currents that are no longer radial: only the 3D model
  (2.5D −18 % at Δθ = 15°). Skew by one cogging period, not by a slot pitch: for a tooth-coil winding a slot pitch
  is 150° el. (24/20, skew factor 0.74).

Check on the default SSSR (24/20, Î = 40 A), torque [Nm] 2.5D / 3D: plain 65.78 / 65.79; tooth fillet 2 mm 65.79 /
65.49; magnet focus −300 mm
(α_m = 0.7) 59.99 / 60.47; magnet skew 15° 48.72 / 49.36; tooth skew 15° curved 45.85 / 47.54. Skew by one cogging period (3°), 15 slices: tooth skew 63.52 / 63.63 Nm, cogging torque 2.74 → 0.80 Nm (2.5D) and 4.13 → 1.65 Nm (3D); magnet skew 64.67 / 64.92 Nm, cogging 0.78 (2.5D) and 1.77 Nm (3D).

## 2.5D model – FEMM slices (`slices.py`)

The active radial range is split into `n` rings of equal width Δr. The ring at radius r_k is cut out of every layer
and unrolled (x = r_k·θ, y = z): a planar FEMM problem of depth Δr with (anti-)periodic sides. Currents flow radially
(out of the plane), each coil side carries all ampere-turns of its coil over its own cross-section at that radius.
Per slice: circumferential force on the rotor parts (weighted stress tensor) and the flux linkages from the mean A
of the coil sides; machine: T = repeats · Σ r_k F_x,k, ψ = repeats · Σ ψ_k. The slices run in parallel FEMM processes.
No radial edge effects and no end turns (by construction).

## 3D model – NGSolve (`fem3d.py`)

The faces of all layers are glued with OpenCASCADE into one planar arrangement (exact arcs), meshed once in 2D (sector
sides periodic) and extruded through all layers (prisms; two layers across the air gap). Every prism gets the
material of its layer's face. H(curl) vector potential, nonlinear B–H curves (Newton), n × A = 0 on the outer
boundaries beyond the end air and the coil end turns.

**Mesh settings** (GUI: Analyses › Model card › *3D: mesh*; CLI `--mesh`; parameter `mesh3d_quality` – a preset or
`"custom"` – and with *Custom* the values `mesh3d`, `mesh3d_gap_layers`, `mesh3d_dz`; read by `fem3d.build_mesh` unless
given as arguments; as the TFM). A preset name that does not exist, or values of one's own (not those of a preset) with a preset chosen
without `mesh3d_quality = "custom"`, are errors of `check()` (they were ignored before). Three values: the element size h of the 2D mesh in
the cross-section (thin faces – slot openings, coil clearances – are meshed finer anyway), the number of prism layers
across each air gap and the largest prism height in the discs (magnets and shoes get at least two layers, the end air is
graded). Presets fill them (in the GUI shown greyed; clicking one switches to *Custom*):

| preset | h [mm] | gap layers | dz [mm] | prisms (sssr) | time | torque vs very fine | ψ_d (no load) vs very fine |
|---|---|---|---|---|---|---|---|
| coarse | 5 | 1 | 6 | 108 k | 0.65–0.85× | −0.6 … −1.6 % | −0.4 … −0.5 % |
| **normal** (default) | 3 | 2 | 4 | 143 k | 1× | +0.2 … +0.4 % | −0.1 … −0.2 % |
| fine | 2 | 3 | 3 | 225 k | 1.7–1.8× | −0.2 … +0.3 % | −0.1 % |
| very fine | 1.5 | 4 | 2 | 406 k | 4–4.7× | – | – |

Default sssr, yokeless double rotor and double stator with an iron core, rated current, rotor at 0° (time: one rotor
position, rated current).
Mesh values stored without a preset name open with the matching preset, otherwise as *Custom*.
Torque waveform (ripple, cogging torque) over the mesh: [MESH_CONVERGENCE.md](MESH_CONVERGENCE.md) – the mean torque is
converged from *coarse* on, the cogging torque not even at *very fine* (+13 % ΔT; *normal* +40 %).

**Axial mirror symmetry** (`fem3d.mirror_symmetry`, on by default, parameter `axial_symmetry`): the stack is centred at
z = 0; when the mirrored layers are identical and the magnets and coil currents either repeat (+1: yokeless stator, double stator
with a coreless rotor – the flux crosses the mid-plane at right angles) or reverse (−1: double stator with an iron rotor
core, double rotor with a yoked stator – the flux runs along the mid-plane), only z ≥ 0 is meshed. The mid-plane is a boundary `mid`: the natural
condition n × H = 0 for +1, n × A = 0 for −1; a layer through the mid-plane gets an even number of prism layers.
Torque (the gap below the mid-plane as its mirror image) and flux linkage are those of the whole machine. Half model vs
whole model (12 slots / 10 poles, coarse mesh): torque, flux linkage and the field everywhere identical (to the solver
tolerance; also for −1), half the unknowns; the 3D solve 2.7× (yokeless), 2.7–4× (double stator, double rotor with yoke)
and 9× (multi-stack, 3 stators: 1102 s → 120 s) faster. Single-sided
machines (SSSR) have no such symmetry.

**Tooth coils as closed rings.** J = N·i/(a·h) · curl(T e_z) with a scalar T(x, y): 1 on the tooth, 0 outside the
ring, harmonic in the ring (2D Laplace problem). This current is exactly divergence-free, carries N·i/a through any cut
of the ring, and enters the energy functional as −N·i/(a·h) ∫ T B_z dV. The flux linkage of a coil,
ψ = N/(a·h) ∫ T B_z dV, is gauge-invariant (unlike the line integral of A over open coil sides), and it includes the
leakage of the end turns.

**Torque** from the Maxwell stress in each air gap, averaged over the gap volume: T = ±1/(μ0 g) ∫ r B_θ B_z dV
(+: rotor below the gap).

## Speed of the 3D model

Without approximations – the same FEM problem, solved faster:

* **Linear solver: MKL Pardiso** (`fem/pardiso.py`, pip package `mkl` in the `3d` dependency group). Every Newton
  step factors the tangent matrix; its pattern is the same in all steps of a rotor position, so Pardiso analyses it
  once (ordering, symbolic factorisation) and then only refactors the values – in parallel. About 6× faster than
  NGSolve's `sparsecholesky` per factorisation; the same direct solution. Without `mkl` the solver falls back to
  `sparsecholesky` (also used by the radial-flux 3D solver, `fem/solver.py`).
* **Tree gauge** (`fem3d.tree_dofs`): the lowest-order edge unknowns contain the gradients (the null space of curl),
  so far fixed by a small regularisation term. The unknowns on a spanning tree of the mesh edges are now fixed to zero
  instead (periodic partners identified, the Dirichlet boundary one node): a quarter fewer unknowns, a much smaller
  factor (3×), no regularisation – B is unchanged (torque and flux linkage to ~1e-6 of the regularised solution).
* **Newton iteration on arrays** (`fem/newton.py`, `native/iron3d.cpp` in `tfcore.dll`; all 3D models): air, magnets and
  coil sources are quadratic in A – their Hessian K and gradient r0 are assembled by NGSolve once per position. For the
  iron, curl of the shape functions at NGSolve's own integration points is extracted once; energy, gradient and Hessian of
  the B–H curves are then evaluated in native code (7 ms instead of ≈ 150 ms per step) and written straight into the
  matrix of Pardiso. The same discrete problem and the same steps: converged solutions agree to 1e-12 or better. Without
  the library (no AVX2) or MKL, NGSolve's forms are iterated.
* **Several currents at one rotor position** (maps, current angle sweeps, demagnetisation; `parallel.groups`,
  `mesh.keep`): mesh, spaces, K and the symbolic factorisation are used for all of them, the sources are linear in the phase
  currents, and each starts from the nearest solution, with a stopping criterion 100× tighter than from A = 0: 3–5 steps
  instead of 10–12, a fifth of the time of a position.
* **Field per element** (`AfmSolution.element_field`): the L2 projection of B onto the element constants in one pass
  (the mean over each prism) instead of four integrations: 0.1 s instead of 1.8 s per position.
* **Positions in parallel processes** (`parallel.py`, parameter `processes3d`, 0 = automatic): two thirds of a
  position are factorisations, limited by the memory bandwidth; several positions at once with the threads split raise the
  throughput a little (two processes 1.25×, three 1.4×, less their start).
  Automatic: the fastest number for the positions to solve (rounds × time per round + the start of the processes) that
  fits into the free memory (≈ 0.5 GB + 12 kB/prism working set, ≈ 4 GB + 45 kB/prism committed per process), at most
  three. In the GUI the 3D process starts them; *Stop* ends the whole process tree.
* **Winding symmetry of the rotor positions** (`positions.py`, parameter `winding_symmetry`, on): turning the whole
  machine by k slot pitches maps the winding onto itself with the phases interchanged (a permutation π with a sign s).
  When the operating currents at θ + β are the permuted currents of θ (checked numerically for every k), the machine
  at θ + β *is* the machine at θ, turned: T(θ + β) = T(θ), ψ_π(a)(θ + β) = s·ψ_a(θ), the field turned by β. With the
  anti-periodicity, a rotation over 180° el. needs field solutions only in 60° el. for the usual tooth-coil windings –
  a third of the positions (when the positions per 60° el. are an integer; else all are solved). This is no
  approximation: the other positions differ from separately solved ones only by the mesh noise (each position is
  meshed on its own; ≈ 0.1–0.4 % in torque between equivalent positions, the same between any two solutions).
  Used by both models (2.5D and 3D). The field pictures of these positions are those of the solved one, turned
  (`Map.turn_deg`; 2.5D: shifted along the slice, 3D: `Field3d.with_turn`, cut back to the sector in the view).
* **Result** (default machines, rated current): one position 10–28× faster (sssr 112 s → 7.5 s,
  multi-stack with 3 stators 321 s → 11 s), the same Newton steps, torque and ψ to < 1e-6. A rotation over 180° el.
  in 12 positions: sssr 24 s instead of ≈ 1350 s before (56×), multi-stack 39 s instead of ≈ 3850 s (≈ 100×).
  Positions that are physically identical but meshed on their own differ by up to 0.13–0.9 Nm in torque (0.4–0.9 %;
  ψ 0.1 %) – the mesh noise of the 3D torque, the same with and without the symmetry; it limits the torque ripple of
  the 3D model. The hybrid model is now hardly faster than the 3D model (sssr 22 s vs. 24 s for 12 positions); it
  pays off only for many positions.
* **With the native iteration** (i7-14700, one position including mesh and evaluation, before → after): sssr
  7.6 → 4.4 s, double_rotor 4.4 → 2.7 s, TFM IS-UI 1.9 → 1.2 s, TFM CP 2.6 → 1.4 s, radial spmsm 8.0 → 4.7 s, radial ipmsm_v
  (laminated) 10.6 → 5.4 s. sssr, 6 rotor positions: 37 → 24 s; 12 currents at one position: 69 → 15 s.
* Tried and dropped: conjugate gradients with an older factorisation as preconditioner (6–8 iterations per step cost as much as
  the new factorisation). A warm start from the neighbouring rotor position – its A interpolated onto the new mesh, or its
  secant reluctivity in the iron (first error 12× smaller) – saved at most one Newton step of 10–12. The Newton
  matrix is the exact Hessian (checked by finite differences: error ∝ ε²); the iteration of the saturated iron
  converges slowly until close to the solution, also with a perfectly smooth B–H curve (12 steps as well), so the
  number of steps is a property of the problem, not of the curve data or the start. Pardiso's iterative refinement is not needed (the Newton iteration corrects its steps); elements
  of second order lower the mesh noise of the torque (0.13 → 0.05 Nm, sssr) at 20× the time, a finer mesh only a little
  (h = 1.5 mm: 0.09 Nm at 2× the time).

**Hybrid model** (`solver="hybrid"`, `study.run_hybrid`): the 2.5D model at every position, its torque scaled by
T_3D / T_2.5D and ψ_d, ψ_q shifted by ψ_3D − ψ_2.5D at one or two reference positions (`hybrid_reference`: the first
and the one 30° el. later). ψ keeps the harmonics of the 2.5D model (the dq offset added at every position); at no
load the cogging torque is scaled by the square of the |ψ_dq| ratio. An approximation by design (the 3D effects taken
as constant over the rotation) – about the time of the 2.5D model plus two 3D solutions; the correction is listed in
the results table.

## CAD model and STEP export (`cad.py`)

Every face of every layer becomes one prism over the axial extent of its layer – magnets, rotor and stator iron (back
irons, shoes, teeth), the tooth coils (rings around the teeth) and, on request, the air of each layer up to the
boundary of the model domain (r_min … r_max, the end air). The outlines are the exact CAD curves of the 3D mesh
(`occ.EdgeCache`: true arcs, the round coil corners as arcs); the faces of a layer are glued in 2D and extruded
together, all layers glued in 3D, so neighbouring solids share their faces (conformal). Solid names are the domain
names of the 3D mesh (`magnet/L2/0u`: layer 2, magnetised along +z; `coil/L5/c0`, `tooth/L5/c0`, `riron/…`,
`siron/…`, `air/…`, `gap/…`); `cad.manifest(m)` lists every solid with its material, magnetisation, coil (phase, sign)
and a point inside it – what another FEM program needs to set up the model. The air of a layer is the model domain
minus its faces, computed on a 10⁻⁹ mm grid: a plain polygon difference keeps hairline channels (10⁻¹² mm wide) along
the sector sides that join pieces of air that are apart (inside R_i and outside R_o).

```python
from torqueforge3d.afm import build_afm, default_params, cad

m = build_afm(default_params("double_rotor"), full=True)   # whole machine (full=False: the modelled sector)
cad.write_step(m, "afm.step", air=False)                 # machine parts only; air=True: with all air regions
```

GUI: Geometry step › **Export Geometry…** › STEP (whole machine / modelled sector, with / without air). Command line:
`python -m torqueforge3d.afm sssr --step sssr.step [--step-sector] [--step-air]`. Checked: every solid has the
volume of its region (true arcs instead of chords: < 10⁻³), the solids of the sector with air fill the model domain,
their names are those of the FEM mesh, the STEP file keeps names and volumes (10⁻¹²) and Netgen meshes it as it is.

## Analyses (`study.py`), command line

`run_study(p, solver="slices"|"fem3d"|"hybrid", study="static"|"rotation"|"no_load")`: one position, or positions over
half an electrical period (the other half by anti-periodicity) with the currents following the rotor – only those not
given by the winding symmetry solved; mean torque, ripple, ψ_d/ψ_q, back EMF (spectral derivative at the speed of the
parameters), cogging. Defaults: `p["solver"]`, `p["study"]`. The inputs are checked first (`params.check`, ValueError):
every value of the AFM's own parameters in its range and of its kind (e.g. `Zp = 5.5`, `g = 0`, `n_slices = 0`),
choices spelled exactly (`"yokless"`, `"Single"` …), no unknown keys (`zp` → "did you mean 'Zp'?"), a known solver and
study (`"both"`: call it once per model). `build_afm` refuses the same values.

`geometry.masses(p)`: the active masses of the whole machine [kg] (stator and rotor iron with stacking factor and
density, magnets with the density of the grade, coils with conductor density × fill factor incl. the end turns), shown
under Machine Constants › Masses; `AfmModel.summary()` gives `outer_diameter_mm` / `inner_diameter_mm` over the coil
end turns and magnets, `stack_length_mm` (the discs) and `model_length_mm` (with the end air of the FEM model).

Flux maps, torque–speed, demagnetisation check and the centrifugal stresses of the rotor discs: see
[ANALYSES3D.md](ANALYSES3D.md).

```
python -m torqueforge3d.afm sssr --png sssr.png
python -m torqueforge3d.afm double_rotor --set stator_yoke=yoked --solver slices --study rotation
python -m torqueforge3d.afm multistack --set n_stators=3 --solver both
```

## GUI

`TorqueForge.bat`, Topology step: **Radial Flux | Axial Flux**. The axial-flux class uses the steps and tabs of the
radial-flux machines (`afm/gui_afm.py`, `Flux3dExtension` in `gui.py`):

| Step | Axial Flux |
|---|---|
| Topology | the four AFM topologies (schematic buttons) and their options (stator yoke, inner rotor, stator discs) |
| Geometry | sub-tabs *Stator* (Q, R_o, R_i, g, slot, shoes, yoke, coil clearance) and *Rotor* (Z_p, magnets, back iron, core); *Pole Slot Combination Matrix* with the tooth-coil windings only (y = 1, q ≤ ½); hovering / editing a dimension draws it in the Cross-Section view (section and front views); **Export Geometry…** (JSON or STEP – CAD model, see above) |
| Windings | the TorqueForge tab: turns per coil, parallel paths (only the possible ones), connection, fill factor, coil span y = 1; phase resistance estimated from the tooth coils (mean turn incl. end turns) |
| Materials | the TorqueForge tab (material database: laminations, custom B–H curves, magnet grades), only the components of an AFM; hovering a component highlights it |
| Operating Point | the TorqueForge tab: speed, phase current / current density, current angle (γ or φ), winding and magnet temperature |
| Analyses | an *Axial-flux model* card (pictogram buttons 2.5D slices / 3D model / hybrid / both, like the topologies; slices, 3D mesh, winding symmetry) and the TorqueForge cards *Single position*, *Rotor rotation*, *Open circuit* (positions per 60° el. as in TorqueForge; the AFM rotations cover half a period), *Flux map generation*, *Torque–speed envelope* and *Demagnetisation check of the magnets* ([ANALYSES3D.md](ANALYSES3D.md)); done marks, results of the current inputs are kept (others left out with the notice *Stale – re-run: …*; speed, loss data, coercivity, fill factor and processes are no inputs of the solutions) |
| Calibration, FEMM, Display | the TorqueForge tabs (k_H, k_Br, k_R; rotor position, mesh, precision, FEMM processes; colours, phase labels, magnetisation, dimensions); k_H scales the field of the polarisation only, B = J(H/k_H) + μ0·H, as the radial-flux model |

Results table: as radial flux, the drive limits are checked – the voltage limit Û (U_dc/√3 star, U_dc delta) with a
warning where the induced voltage (Rotation, Open circuit) or the phase voltage with R·I (Losses) exceeds it, warnings
for Î > Î_max and n > n_max, and for fewer than 4 rotor positions per cogging period (360° mech. / lcm(Q, 2p)): the
torque ripple / cogging torque is aliased. At Î = 0 the rotation shows no ripple in % and no power or efficiency; a
generator operating point shows (|P| − P_Cu)/|P|. The flux maps, the current angle sweep and the demagnetisation check
are saved in the project file (complete; rotation, open circuit and single position as their summary). Open, New and
Save wait for a running analysis (as FEMM in the radial-flux class).

The right side shows Cross-Section (unrolled axial section at a selectable radius, front views of a magnet and a coil
layer), 3D Model (opacity, exploded view – the discs apart, every air gap opened by what moves into it, then magnets and shoes lift off, then the coils slide axially off their teeth, finally magnets, coils, teeth and shoes move radially outwards level by level like terraces – in every disc the level nearest to its middle first and least far (teeth), then the coils, the shoes furthest; a multi-stack repeats this per disc, the back irons and yokes stay; no part passes through another, `surface.py`; magnet segments, *Components*), Winding (the TorqueForge winding view of the tooth coils),
Results (tables 2.5D / 3D or hybrid / ratio per analysis incl. copper losses and the positions solved, curves, and the
**Field** of the 2.5D slices and of the 3D model – of the hybrid model its 3D reference positions) and the B–H curves. All views use the colours of the TorqueForge cross-section (Display › Colors: magnets N red / S green,
coils by phase; every coil side in the colour of its current direction as in the 2D section – outwards +r light,
inwards dark, the end turns in between – also in the front views and the 3D model). Dragging the section radius
redraws only the section and moves the radius arc in the front views (≈ 0.1 s per step, slider events coalesced).

**Field pictures** (Results › Field, switch *2.5D slices* / *3D model*; always kept – the model card has no option
for them, nor for the iron, which is always nonlinear). Both colour ranges are set with the colour range bar of the TorqueForge field plots (limits typed or dragged,
values above the upper limit in the over-range colour, *Auto*, remembered per quantity).

* *2.5D slices*: every slice keeps B and A on a common grid (fraction of the sector length × z; `slices.field_grid`,
  about a third more 2.5D time). The FEMM element values are smoothed like FEMM's own plots (`fieldmath`): B averaged
  onto the nodes *per material group* (the jumps at iron / air interfaces stay sharp) and A onto the nodes, both
  interpolated linearly inside the FEMM triangle that contains the grid point. A section at any radius is the linear
  interpolation of the two neighbouring slices (outside them the nearest one); the radius slider marks the solved
  slices (▲), a second slider (Play: animation) steps through the rotor positions. Shown: |B|, B_z or B_θ, flux lines
  (contours of A, fixed levels, number adjustable), the outlines of the layers at that radius and, on a solved slice,
  its FEMM mesh (*Mesh*; every slice keeps its mesh, ≈ 2 MB per slice and rotor position for 10⁵ elements).
* *3D model*: B of every prism (`AfmSolution.element_field`, < 1 MB per rotor position; NGSolve numbers the elements by
  domain, `AfmMesh.order` maps them back to layer × triangle), smoothed the same way per domain and interpolated
  linearly over the triangle and along z (`field3d.Field3d`). The 3D model is shown with its surfaces coloured by
  |B|, B_z, B_r or B_θ just inside each body (`Field3d.surface`: the prism faces between a solid and air, so the
  colours follow the solution exactly). *Cut* opens three cuts, each with a slider and a button that chooses the half
  that is kept: **axial** (plane z = const, e.g. through an air gap), **circumferential** (r–z half-plane θ = const)
  and **radial** (cylinder r = const, the unrolled 2.5D slice). The model is cut away beyond every active cut (the
  triangles at a cut refined, `field3d.clip`), the cut faces show the field inside the bodies and in the air gaps
  (the surrounding air on request) with arrows of the in-plane flux density (the flux paths); *Mesh* draws the prism
  mesh on the surfaces and the cut faces. The rotor-position slider (and animation) only for a rotation.
* *Mean |B|* and *Max |B| over one electrical period* (both field views, a rotation over the full range; the iron
  utilisation and how far it saturates): the stored positions span half a period (end point excluded); half a period on
  the field reverses (B → −B in the stator frame, the rotor one pole pitch on), so |B| over the half period is that of
  the whole period. Air gaps and stator layers are averaged at fixed points; the rotor layers in the rotor frame: the
  point is followed with the rotor (turned by the angle travelled) and its second half period is the field one pole
  pitch further on (the mean of the two samples, the larger of the two for the maximum). 2.5D: per grid point of every
  slice (`field_view.period_b_stats`, the rotor rows turned with `study.turn_picture`), interpolated between the slices
  like the other quantities; 3D: per prism of the first position (`field3d.period_magnitude_stats` at the prism centres
  with `Field3d.at`, then averaged onto the corners per domain like the solution, shown at the first position, no
  arrows). Checked against a full period of solved positions (AFM 3D: identical; TFM open circuit, 12 independent
  meshes: within 5 mT). Single positions, stopped runs and the hybrid (3D reference positions only) show a note.
* *Components* (3D Model view and the 3D field view): a menu with a tick per component – every disc's iron (back
  iron, core or teeth/shoes/yoke), magnets and coils, e.g. *Stator 1 – coils* – and per kind (all coils, all magnets,
  rotor iron, stator iron); the menu stays open while ticking (`components.py`, `component_menu.py`). Unticked
  components are left out of the model surface; in the field view also out of the cut faces and arrows, and the field
  surface closes over the shown neighbours exactly as if the hidden bodies were air (hidden coils: the tooth flanks
  appear, coloured by the field inside the teeth). With an axial mirror symmetry the mirrored half gets the components
  of its own disc (hiding *Rotor 2* keeps *Rotor 1*). The model view keeps the hidden components in the project.
* *Whole machine* (3D) / *Whole circumference* (2.5D): the solved part repeated around the axis and mirrored to the lower
  half (`field3d.Machine`) – no extra solve and no approximation: the modelled sector is the period of winding and
  magnets (`model_symmetry`, subharmonics included), the field in every other sector is the rotated copy (anti-periodic:
  reversed in every other one), the lower half the mirror image (B_z · s, B_r and B_θ · −s). Checked against the
  whole model at random points in both halves and the next sector: identical.

**Meshing of the slices**: FEMM's mesher puts no points on the segments of the model; a long layer interface between
the corners of two layers (a magnet edge below, a tooth-shoe edge above) made it fail at some rotor positions of a double
rotor ("meshing failed"). Every interface is drawn in pieces of at most 10 mm (`slices.MAX_SEGMENT_MM`); a stress test of
1280 slices (all topologies, 40 rotor positions, 4 radii) meshes without a failure.

**Meshing of the 3D model**: where a rotor arc lies on a circle of the stator layers (R_i, R_o) but is split at other
corners, OCC sometimes keeps two curves 1e-7 mm apart instead of one – a sliver face of ~1e-5 mm² that the surface
mesher cannot mesh; at a few other positions Netgen cannot triangulate an exact coincidence of rotor and stator edges
(e.g. 24 slots / 14 poles and 18 / 16, some rotor positions). The overlay checks for such slivers and mesh failures
and then shifts the rotor by a negligible angle (`fem3d.NUDGES_DEG`, ≤ 0.03° mech.; kept in the mesh info as
`rotor_nudge_deg`); 6 pole/slot combinations × 3 topologies × 36 positions mesh without a failure. The AFM inputs are stored
in the project file under the key `afm`, the inputs of the shared tabs with the TorqueForge data.

## 2.5D or 3D

* Without saturated iron between the gaps both models give nearly the same ψ_d and torque; the 3D model adds the radial
  edge effect.
* Iron carrying the flux of both gaps (stator yoke, rotor core) saturates when it is thin; the flux can then spread
  radially and leak beyond R_i/R_o, which only the 3D model contains. Use 3D for saturated back irons.
* ψ_q is higher in 3D: end-turn leakage of the closed coil rings, which the 2.5D model does not contain. Use 3D with
  h = 1.5 mm for inductances, field weakening and the power factor.

## Not included yet

Other rotor types (IPM, consequent pole, Halbach), distributed windings, magnet shapes along the axis (bread-loaf
magnets, chamfers – the prism mesh extrudes every layer), eddy-current losses in magnets and solid back irons, iron losses (hence no efficiency map), axial forces between the discs, anisotropic tape-wound cores in
3D (isotropic homogenised curve), sliding interface instead of remeshing per rotor position.
