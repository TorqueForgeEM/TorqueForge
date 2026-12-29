# Transverse-flux machines (TFM)

Package `torqueforge3d/tfm/` (independent of the radial- and axial-flux code – it only reuses the solver
pieces of `torqueforge3d.fem` and `torqueforge3d.afm.fem3d`). First step: permanent-magnet TFM with surface magnets and
one hoop coil per phase (E-core: two), cores **UI**, **U**, **claw pole (CP)**, **Z-core**, **E-core** and **toothed discs (TD)**, surface-magnet (SM) or
flux-concentrating (FC) rotors, inner or outer stator. Model, checks and the reference machines of Kaiser, Schmid,
Parspour (IEMDC 2023); the further topologies from the review of Kaiser and Parspour (IEEE Access 2022); GUI: machine class *Transverse Flux*.

## One phase, one pole pair

A TFM phase is a ring: the hoop coil (current along θ) inside p core elements, facing 2p magnets per row. Three phases
are three rings along the axis, shifted by 120° el. (2τ/3 mechanically) and separated by an axial distance
(`phase_gap`, 5 g in the paper). Only one phase and one pole pair (2τ, periodic) are modelled.

* **Rotation along the current trajectory** (`study.run_rotation`): the phase current follows the rotor,
  i(θ) = −Î sin(θ + γ) (θ = 0 the d-axis: maximum no-load flux linkage; i_d = −Î sin γ, i_q = Î cos γ). n positions
  over half a period are solved; the other half is exact by symmetry (rotor turned by τ: every magnet reversed, the
  current reversed too): T₁(θ + 180°) = T₁(θ), ψ₁(θ + 180°) = −ψ₁(θ).
* **Three phases by superposition**: phase k is phase 0 at θ − k·120°, so T(θ) = Σ T₁(θ − k·120°) and
  ψ_k(θ) = ψ₁(θ − k·120°) – exact for magnetically independent phases, no interpolation (n a multiple of 3).
  dq values, power factor (with the phase resistance), efficiency (copper loss only), masses and torque densities in
  `TfmStudyResult.metrics()`.
* Not modelled (yet): coupling between the phases (leakage across the phase gap, a shared rotor back iron), a
  circumferential or magnetically coupled phase arrangement. A three-ring model to quantify the coupling is a later
  option.

## Cores and parameters (`params.py`)

| `core` | stator | rotor |
|---|---|---|
| `ui` | U-cores (legs at both axial ends, the coil in the window, back) every 2τ; I-cores ("magnetic shunt") offset by τ above the coil, bridging both magnet rows; I-core chamfer `L_I_top`, tapered pole tips `b_tip` | two magnet rows of opposite polarity; flux circumferential in each row – back iron may be split (`rotor_split`) |
| `u` | U-cores only | two rows; the flux returns axially through the back iron (one piece, enforced) |
| `cp` | two halves: side walls (`t_wall`) with interleaved trapezoidal claws (`l_claw`, `alpha_root`, `alpha_tip`, thickness `h_claw`) on the air gap, yoke between them (`h_back`); side-wall cut-out between the claws (below) | one magnet row |
| `e` | E-cores (review, Fig. 4e): three legs – the outer ones `b_leg` at the ends, the middle one `b_mid` – and two hoop coils with opposite currents in series (`params.coils_per_phase`: twice the resistance); pole tips and back chamfer as the U-core | three rows: the outer ones (`l_m`, `z_m`) of one polarity, the middle one (`l_mid`, 0: the space between) reversed |
| `td` | toothed discs: two discs like gear wheels (thickness `t_disc`), p teeth each at the air gap (width `alpha_t`·τ, constant angle; straight part `h_tooth` above the coil window), the hoop coil between them, the yoke below (`h_back`); the disc at −z turned by τ. The slots between the teeth of a disc continue below the straight part beside the coil: `slot_shape` rectangle, trapezoid (bottom width `alpha_slot`) or round (semi-ellipse), depth `h_slot` (0: round / trapezoid half the slot width – round: a semicircle –, rectangle none). Internally a claw pole with claws as long as the walls are thick (`params.claw_dims`) and the slot bottom as its wall cut-out (`params.cutout`): the same exact profiles and the glide half model | one magnet row |
| `z` | Z-cores (review, Fig. 4f): the leg at −z over one pole (u = 0), the leg at +z over the next (u = τ), joined in the back by a diagonal band (a hexagon on the cylinder surface covering both leg feet); `b_leg`, `alpha_U`, `h_pole`, pole tips as the U-core | one magnet row (the two legs see opposite poles) |

**Rotors** (`rotor_type`, review Fig. 3): `sm` – radially magnetised surface magnets (`h_m`, `alpha_m`, `l_m`) on a
back iron (`h_ry`); `fc` – flux concentrating: tangentially magnetised magnets (width `alpha_fc`·τ, height `h_m`)
centred at (k + ½)τ between soft-magnetic pole pieces centred at kτ, alternating so that both neighbours feed a pole
piece, on a non-magnetic hub (air in the model). Signs: the pole piece k carries the flux of SM magnet k (d-axis at
θ = 0 as for SM). Checked for UI, CP and Z: ψ₀ > 0 at θ = 0, ψ₀(90°) ≈ 0, ψ₀(180°) = −ψ₀(0) (coarse mesh).

**Shape parameters** (all exact in the mesh, next section):

| parameter | core | meaning |
|---|---|---|
| `b_tip`, `h_tip` | UI, U, Z | pole tip width at the gap (narrower: taper, wider: pole shoe); kept over the height `h_tip`, then linear to `b_leg` at the coil window (`h_tip ≥ h_p`: a shoe with a flat underside, a step) |
| `c_back`, `c_back_r` | UI, U | chamfer of the outer corners of the U-core back (axial, radial size; radial 0: 45°) |
| `L_I`, `L_I_top`, `h_I` | UI | I-core length at the gap, at the coil; kept over `h_I`, then the chamfer |
| `cut_shape`, `h_cut`, `alpha_cut`, `alpha_cut_top` | CP | side-wall cut-out between the claws of a half, through the wall, right below the claws (above the claw tips of the other half): rectangle, trapezoid or arch (polygonal semi-ellipse, 6 segments, flat top 20 % of the width); width at the claws (0: the whole space between the claw roots), height ≤ `h_win`. An old `h_neck` is the full-width rectangle (`params.migrate`) |

`stator_side`: `inner` (IS, outer rotor) or `outer` (OS, inner rotor). Main dimensions: `p`, `D_g` (mid-gap diameter),
`g`, `L_ph` (axial length of a phase), coil window `h_win`, clearance `coil_clear`, magnets `h_m`, `alpha_m`, `l_m`,
`z_m`, rotor back iron `h_ry`, `L_r`. Materials: the TorqueForge material inputs (`stator_steel`, `rotor_steel`,
`magnet`, temperatures).

**U- and I-cores** are parallel-sided by default (`core_shape = "parallel"`: stacked laminations of constant width
α·τ at every radius) or wedges (constant angle). Parallel sides are exact in the mesh: every radial level moves its
points along θ so that the core edges sit at uc + (u − uc)·r_g/r (the core edges are tracks of the level maps,
`morph.Morph`, built by `TfmModel.morph` – see below; piecewise linear between
the core edges, the sector sides fixed) – no extra edges, the same mesh size as a wedge, the core volume of the mesh
equal to the analytic one.

## Radial profiles – exact in the prism mesh (`morph.py`)

The prism mesh extrudes one 2D mesh of the cylinder surface along r, so a part whose cross-section changes with the
radius used to be a staircase of radial layers. Now the faces of all layers are drawn in one **reference frame** and
edges that move with r are **tracks**: the pole-tip flank (z(r)), the I-core end (z(r)), the back chamfer (z(r)), the
sides of a claw-pole cut-out (u(r)) and the sides of parallel-sided cores (u ∝ 1/r). Every radial level of the mesh
gets a piecewise-linear, monotone map of the cross-section (`morph.Morph`):

* z' = Σ w_Z(u)·g_Z(z) (zones in u: U-core, I-core, the Z-core legs), u' = Σ w_Z(z)·f_Z(u) (zones in z: the two
  side walls of a claw pole);
* g_Z / f_Z interpolate between the **anchors** of the zone on that level: the edges of the faces of the two layers
  next to the level – a track at its position at that radius, any other edge where it is – and the domain bounds;
  lines that are no edge there float;
* between zones the maps blend (C¹ weights, periodic in u).

So every face edge sits exactly on its profile on every level and the prisms between two levels have straight flanks:
chamfers, tapers and cut-outs of any polygonal shape are exact, with the same 2D mesh (no extra elements). The layer
boundaries lie on the kinks of the profiles. Rules that keep the prisms valid and the air gap clean:

* the reference of a track is its position at the air gap: the gap and rotor levels stay untouched (no skewed prisms
  in the gap, where the torque is evaluated); a pole shoe that reaches past the coil edge has its reference at the
  window and is **pinned** at its gap position across the gap and the rotor (all u, no shear in the magnets);
* the anchors keep their order on every level (checked: an error names the radius); the 2D triangles keep their
  orientation on every level (`fem3d.check_levels`);
* **stepped fallback** (`geometry._Edge`): an edge that moves more than 1.5 times the free gap to the neighbouring
  core (e.g. a steep I-core chamfer 2 mm from a straight U-leg) cannot be followed without shearing the air between
  the cores into slivers – any map with this topology must; it is then split into radial steps (about one per gap
  width of movement, at most 8; each step at the mean of its part of the flank, the volume exact). The model notes it
  (`m.info["stepped"]`, the Cross-Section info line). Same for a shoe whose pinned edge would cross a rotor edge, and
  for the pole tips of the Z-core (always). Zones without edges on a level follow their neighbours (the I-core zone in
  the U-back layers: the back chamfer is always exact). Should a mesh fold all the same (a coarse 2D mesh across a
  narrow gap), `fem3d.model_and_mesh` uses stepped profiles – and `study.run_tasks` then every position of the run
  (one model, no artificial ripple).

Checks: the iron volume of the mesh equals the exact volume of the faces (`geometry.face_volume`: ∫ A(r) r/r_g dr,
Gauss over each layer – the masses use it); mesh points of a flank lie on the profile on every level (tests);
500 random geometries (UI, U, CP, Z × SM / FC, all shapes, positions, mesh sizes 0.6 – 1.2 mm; the threshold
calibrated on them): 473 valid, all meshed; 148 with a stepped part, 4 through the fallback.
Tried and dropped: a harmonic extension of the displacement to the free points (folds under strong compression).

## 3D model (`geometry.py`, `fem3d.py`)

The axial-flux model with the axes exchanged. Coordinates u = r_g θ, z, r. The machine is a stack of **radial
layers** (air, yoke / U-back, coil window, pole / claw layer, air gap, magnets, rotor back iron, air); each layer has
faces on the cylinder surface (u, z). The overlay of all faces is meshed once in 2D (sector sides periodic: a
translation in u, a rotation by 360°/p in 3D) and extruded along r into prisms, points (r cos θ, r sin θ, z).
H(curl) vector potential, tree gauge, Newton with the B–H curves, the native Newton iteration of all 3D models
(`fem/newton.py`, MKL Pardiso). n × A = 0 on the inner and outer cylinder and the axial ends.

* **Hoop coils as T-sources** (E-core: two, χ with the sign of each coil – series connection): J = N i/Δz · curl(T χ e_z) with T(r) = 1 inside the coil, linear across it, 0 outside,
  χ(z) the axial band of the coil – exactly divergence-free; energy term −N i/Δz ∫ T χ B_z dV, flux linkage
  ψ = N/Δz ∫ T χ B_z dV (gauge-invariant).
* **Magnets** radially magnetised (H_c along ±e_r).
* **Torque**: Maxwell stress averaged over the air-gap shell, T = ±p/(μ0 g) ∫ r B_r B_θ dV.
* **Axial symmetry** (`axial_symmetry`, only z ≥ 0 meshed, exact): UI, U – a mirror (the rows of opposite polarity
  and the coil give B_z even; the mid-plane a natural boundary); **CP and TD – a glide**: the half at −z is the half at +z
  mirrored and turned by one pole pitch, the magnets reversed by the turn – the whole problem is invariant, so the two
  halves of the mid-plane, u0 … u0 + τ and u0 + τ … u1, are periodic partners (`fem3d`: an identification of the
  mid-plane edges by a translation τ in the 2D mesh, a second periodic identification in 3D). Half model vs whole
  (IS-CP, θ = 47°): ψ within 0.002 %, torque −3.6 / +2.6 / −0.5 % at h = 1.0 / 0.7 / 0.5 mm (the mesh noise of two
  different meshes, falling with h); half the unknowns, 2–5× faster (h = 0.7: 8.7 s vs 43.7 s). The field view draws the
  glide image (`field3d.py`: the mirror image turned by one pitch). **E-core – odd under the mirror** (opposite coil
  currents, outer rows of one polarity): B_z odd, n × A = 0 on the mid-plane (`fem3d.dirichlet`); half vs whole:
  ψ within 0.04 %, torque 2.4 % (h = 1.0). Z-core: no symmetry for all positions – whole.
* **Rotor position**: the magnets are shifted in u (wrapped into the sector), one 2D mesh per position (~0.1 s).

**Open circuit: half the positions** (`study.run_rotation`, no current): the stator of UI, U, CP and E cores is
mirror-symmetric about the centre plane of its core, the mirrored rotor at θ is the rotor at 180° − θ – so
T₀(180° − θ) = −T₀(θ), ψ₀(180° − θ) = −ψ₀(θ): only 0 … 90° are solved (7 of 12 positions), the 3D fields of the others
mirrored (`fem3d.mirrored_field`; not for the Z-core). Normal mesh, 12 positions: IS-UI 16.0 s instead of 28.7 s,
OS-CP 10.9 s instead of 18.0 s – ψ₀ within 3·10⁻⁵ Wb, cogging 20.21 / 20.18 Nm and 12.35 / 12.33 Nm (all positions
solved: the mesh noise of other 2D meshes); `open_circuit_mirror` False solves all.

**Parallel positions** (`study.run_tasks`): the positions of a rotation, the open-circuit rotation and the three phases
of the single position are independent solutions – several processes at once (`afm.parallel`: number from the free
memory and the processors, at most 3; `processes3d`, 0 automatic; the threads split). IS-UI, normal mesh, 12 positions
+ ψ_PM (before the native Newton iteration, which makes a position about 1.7× faster): 1 process 54.0 s, 2: 41.2 s, 3: 35.3 s, 4: 32.6 s – the results identical (≤ 5·10⁻¹² Nm). One position
(normal, IS-UI, 114 000 unknowns): Newton 3.8 s of 4.8 s (10 steps: factorisation 1.6 s, iron assembly 1.1 s), mesh
0.2 s, spanning tree 0.4 s; Pardiso scales weakly beyond 8 threads (20 threads 4.8 s, 8: 5.4 s, 4: 7.5 s) – hence the
processes. Tried and dropped: the 2D overlay without the lines across the whole cross-section at every z of a face
corner (only narrow columns at the sides – `fem3d.STRIPS = "side"`): 15–35 % fewer prisms for UI cores, but less
accurate per mesh setting (IS-UI vs very fine: torque error 1.9 % instead of 1.0 % at *fine*) – not a free speed-up.

Mesh settings (`mesh3d_quality`: coarse / normal / fine / very fine, or the element size on the cylinder surface
`mesh3d`, prism layers across the gap `mesh3d_gap_layers`, largest radial prism height `mesh3d_dr`). Normal: about
40 000–60 000 prisms per pole pair (half model for UI), 2–3 s per rotor position.

## Checks

| check | result |
|---|---|
| θ-invariant machine (pot core, magnet rings) vs axisymmetric 2D NGSolve (`axisym.py`) | ψ within 0.10–0.19 %, linear and nonlinear, with and without current; torque ≈ 0 (tests: < 0.4 %) |
| half model (mirror symmetry) vs whole model | ψ, torque equal (to the mesh difference) |
| claw-pole half model (glide symmetry) vs whole model (OS-CP with arch cut-out, θ = 40°) | ψ within 0.01 %; torque −1.4 / −0.3 / −0.5 % at h = 1.0 / 0.7 / 0.5 mm (two different meshes) |
| exact radial profiles | mesh points of the flanks on the profiles on every level; iron volume of the mesh = exact face volume (0.2 %, arc chords); steps keep the volume exactly |
| toothed discs (IS, OS; coarse mesh, θ = 40°, loaded) | glide half model vs whole: ψ within 1 %, torque within 8 % (two different coarse meshes; IS: ψ 0.3 %, torque 2.6 %); ψ₀ maximal at θ = 0, ≈ 0 at 90°, reversed at 180° |
| Z-core, E-core, FC rotor (UI, CP, Z) | ψ₀ > 0 at θ = 0, ψ₀(90°) ≈ 0, ψ₀(180°) = −ψ₀(0); torque of the sign of the SM machines |
| no-load ψ₀(θ) | maximal and positive at θ = 0, zero at 90°, ψ₀(θ + 180°) = −ψ₀(θ) – all four reference machines |
| energy balance ∮ i dψ = ∮ T₁ dθ over a period | within the trapezoidal error of 12 positions (test: 8 %) |
| linear model: T₁(90°) vs i·dψ_PM/dθ | 47.6 vs 49.7 Nm (IS-UI, sinusoidal estimate) |

Mesh convergence (one loaded position, θ = 60°, torque / ψ vs *very fine*): IS-UI coarse +2.3 % / −4.5 %, normal
−1.9 % / −2.3 %, fine −0.6 % / −0.8 %; OS-CP coarse +4.0 % / −1.0 %, normal −0.5 % / −0.4 %, fine +0.1 % / −0.1 %
(normal 34 000 / 71 000 prisms, 2.7 / 7 s; very fine 230 000 / 505 000 prisms, 32 / 80 s).
Whole torque waveform (ripple, cogging torque) over the mesh: [MESH_CONVERGENCE.md](MESH_CONVERGENCE.md) – mean
torque and the 6th order within ≈ 6 % from *fine* on; peak-to-peak values carry ±0.1–0.2 Nm mesh noise per position.

## Reference machines (Kaiser et al. 2023)

`params.template(key)`, key `is_ui`, `os_ui`, `is_cp`, `os_cp` (the double-stator designs of the paper are left out).
Exact from the paper: p, d_δ, d_o = 180 mm, d_i/d_o, the radial heights filling d_i … d_o, materials (M250-35A,
SMC, N42SH at 80 °C, solid rotor back iron – FEMM "1117 Steel" for 9S20K), 10 A/mm² rms (fill 0.6), i_q only,
30 rpm. Derived: the air gap and the phase length from σ, T, d_δ and l_act of Table II
(σ = T / (2π r_δ² · 3 L_ph), l_act = 3 L_ph + 2·5 g: g = 1.09 … 1.36 mm). Estimated (not published): the inner
dimensions – coil areas from the copper losses, magnet volumes from T/m_PM (both then match Table II within 0–3 %),
core shapes from Fig. 1. `python -m torqueforge3d.tfm.reference_machines [--fit]` compares with Table II;
`--fit` adjusts the uncertain inner dimensions to torque and power factor (a reconstruction consistent with the paper,
not the original geometry).

The torque depends strongly on the leakage between U- and I-cores (I-core chamfer, core
widths) – with the first estimate (wide cores, no chamfer) the coil flux is three times the magnet flux, the iron
saturates and the torque is half of Table II; chamfered I-cores and narrower cores give +60 %.

Fit result (normal mesh, 12 positions; fitted values in `torqueforge3d/tfm/reference_machines.json`, used by
`reference_machines.fitted_template`):

| machine | torque model / paper | power factor | copper loss | ripple model / paper |
|---|---|---|---|---|
| IS-UI | 62.0 / 83.3 Nm (−26 %) | 0.707 / 0.71 | −1 % | 3.7 / 8.3 % |
| OS-UI | 33.4 / 47.6 Nm (−30 %) | 0.787 / 0.79 | −1 % | 4.8 / 5.4 % |
| IS-CP | 57.0 / 66.2 Nm (−14 %) | 0.704 / 0.70 | −1 % | 6.5 / 6.6 % |
| OS-CP | 49.6 / 59.2 Nm (−16 %) | 0.801 / 0.80 | +2 % | 6.6 / 9.3 % |

(Re-run with the exact pole shoes, the finer steps of the steep I-core chamfers, the claw-pole half model and the
parallel positions: torques within 0.5 % of the previous run – CP 56.98 / 49.553 Nm vs 56.93 / 49.555 Nm before, the
glide half model confirmed over whole rotations –, 20–26 s per machine instead of 38–75 s.)

The power factor can be matched, the torque not (with the free inner dimensions: core widths, chamfer, pole / claw
height, claw shape): the magnet flux linkage of the model is too low by about the torque deficit. Likely causes, in
this order: the air gap derived from σ (1.1–1.4 mm) is too large; magnet thickness / arc (only the volume is known);
the core shapes of Fig. 1 (tapers and pole shoes in θ) that the model approximates. For an exact control the original
parameter sets of the paper are needed.

## GUI (`gui_tfm.py`)

Machine class **Transverse Flux** in the 3D window (`TorqueForge.bat`), next to Radial Flux and Axial Flux – the same
workflow as the axial-flux machines: the step bar and the TorqueForge tabs stay, the TFM workspace
(`TfmWorkspace`, the interface of `AfmWorkspace`) supplies its pages and views.

* **Topology**, in stages as the radial-flux machines: *1 · Stator / Rotor Arrangement* (inner runner = outer stator,
  outer runner = inner stator), *2 · Core Topology* (UI, U, claw pole, Z-core, E-core, toothed discs; schematic r–z sections of the
  chosen arrangement and rotor), *3 · Rotor* (surface magnets / flux concentrating); the designation (e.g. IS-UI-TFM)
  below. A new core starts from its stator / rotor defaults (main dimensions kept; its axial dimensions – legs, walls,
  magnets – scaled to the phase length kept, e.g. the E-core defaults belong to L_ph = 40 mm); a new arrangement or
  rotor keeps the dimensions. The first switch to Transverse Flux in an untouched session, and *Reset Defaults*, also
  set the operating point and winding of a slow direct drive (50 turns, fill 0.6, Î = Î_max = 15 A, 30 rpm, n_max
  300 rpm, 12 positions per 180° el.) instead of those of the radial-flux default machine. *Reference machines*: the four designs of
  Kaiser et al. (2023), estimated or fitted inner dimensions (`torqueforge3d/tfm/reference_machines.json`) – *Load* sets
  all inputs, including the TorqueForge tabs (turns, fill factor, current, materials, temperatures).
* **Geometry**: *Stator* (D_δ, g, L_ph, phase distance, the cores) and *Rotor* (p, magnets, back iron) forms; hovering
  or editing an input shows its dimension (or its component) in the Cross-Section view (`dimensions.py`).
* **Windings** (turns of the hoop coil = *turns per coil*, fill factor, connection, phase resistance from the coil
  and the mean turn length), **Materials** (stator and rotor lamination, magnets, air gap, winding), **Operating
  Point**, **Calibration**: the TorqueForge tabs (`shared_values` / `shared_updates` in `tfm/evaluation.py`). The B–H lists of the Materials
  tab also offer the curves only the 3D models know (SMC, solid steels of the FEMM library – the claw-pole stators and
  the solid rotor back irons of the reference machines). A current angle relative to phase A: γ = φ − 90°. The rotor
  position of the views: the rotor angle of the FEMM tab.
* **Analyses**: the *Single position* card (as the AFM: the three-phase machine at the rotor position of the FEMM tab
  – three 1-phase solutions at θ, θ − 120°, θ − 240°, exact for independent phases; `study.run_static`), *Rotor
  Rotation* and *Open Circuit* (*positions per 180° el.*: the rotor positions over half a period, a multiple of 3 –
  stored as the TorqueForge value per 60° el., which the radial- and axial-flux classes keep), the cards *Flux map
  generation*, *Torque–speed envelope* and *Demagnetisation check of the magnets* ([ANALYSES3D.md](ANALYSES3D.md)) and
  the *Transverse-flux model* card
  (3D mesh presets / custom values, the axial symmetry, positions at once; the GUI always solves with the B–H curves).
  Runs in a separate process (`worker.py`, which starts the processes of the parallel positions; *Stop* ends them
  all); results of the current inputs are kept. Results of other inputs (and flux maps / sweep / demagnetisation
  check of another Î_max, magnet temperature or setting) are left out with the notice *Stale – re-run: …*; the
  speed, loss data, coercivity and the number of processes are no inputs of the solutions (the induced voltage,
  power and efficiency follow the speed live).
* Views: **Cross-Section** (r–z sections through both core positions with the true flanks, the θ–r section through the
  +z side wall / leg – the cut-outs –, stator surface at the gap and magnets – unrolled, with the dimension overlay), **3D Model** (one pole pair, one phase ring or the three-phase machine, with
  opacity per part, exploded view (the phase rings apart and the rotor out along the axis, then the magnets lift off, the I-cores move towards the gap, the claw-pole halves apart, then the U- / E- / Z-cores radially off the coil – which stays; no part passes through another) and the *Components* button of the AFM – hide the U- / I-cores, the claw-pole halves, the yoke, the coil, a magnet row or the back iron, in every phase ring; `surface.py`, `components.py`), **Results** – the Results view of the AFM: tables (torque,
  ripple, ψ_d / ψ_q, back EMF, cogging; copper loss, power factor, efficiency, masses, densities; Table II for a
  reference machine) and curves, and the **Field** tab: the 3D field of every rotor position on the body surfaces and
  on cuts in z, θ and r with arrows (`field3d.py`, `field3d_view.py` – the AFM field view on the TFM prism mesh:
  B averaged onto the prism corners per domain, linear on the three tetrahedra of each prism; the whole phase ring by
  copies of the pole pair, the mirror image of a half model always drawn; the same *Components* button – the domains of the mesh mapped to the components, +z and −z exchanged in the mirrored half).
  *Mean |B|* and *Max |B| over one electrical period* (a rotation, also the open circuit with its mirrored positions):
  as for the AFM (see [AFM.md](AFM.md)), the layers on the rotor side of the gap followed in the rotor frame; |B| at the
  prism centres of the first position from `TfmField3d.magnitude_at` (the point located in the cross-section halfway
  between its two levels – exact at the centres –, mapped into the solved pole pair and, below the mid-plane, onto the
  mirror or glide image).
* Flux maps, torque–speed, demagnetisation check and the centrifugal stresses of the rotor ring (the analyses without
  iron losses): see [ANALYSES3D.md](ANALYSES3D.md); the Results view has the table sections and the graph list of the
  radial-flux machines, plus the torque of every phase ring and of the machine, phase A's current and flux linkage and
  its energy loop.
* Results table: the drive limits as for the AFM (voltage limit Û, warnings for U > Û, Î > Î_max, n > n_max; at
  Î = 0 no ripple in % and no efficiency; the generator efficiency (|P| − P_Cu)/|P|).
* Project file: key `"tfm"` (TFM forms, reference machine, view settings, result summaries, and the flux maps, sweep
  and demagnetisation check complete); the machine class under `"afm"`, the TorqueForge tabs with the radial-flux
  data. Open, New and Save wait for a running analysis.
* Inputs: `params.check` and the script functions (`study.run_rotation`, `run_static`) refuse values out of range,
  misspelt choices (`core = "UI"`) and unknown keys; magnet rows beyond the rotor (z_m + l_m/2 > L_r/2) and a back iron
  split as long as the rotor are errors; the claw checks apply to the claw pole only, the back chamfer and pole tip
  checks also to the E-core.

## Usage

```python
from torqueforge3d.tfm.params import template
from torqueforge3d.tfm.fem3d import solve_position
from torqueforge3d.tfm.study import run_rotation, compare_paper
from torqueforge3d.tfm.views import overview

p = template("is_ui")                      # or default_params("cp", "outer"), default_params("z") / ("e") / ("td")
p |= {"b_tip": 7.0, "h_tip": 1.0, "c_back": 3.0}     # pole tips, back chamfer (exact flanks in the mesh)
# claw pole: p |= {"cut_shape": "arch", "h_cut": 4.0, "alpha_cut": 0.9}; FC rotor: p |= {"rotor_type": "fc"}
overview(p, "tfm.png")                     # 3D pole pair, r-z sections, surfaces at the gap
s = solve_position(p, 90.0, -p["current"]) # one position: s.torque(), s.flux_linkage()
r = run_rotation(p, positions=12)          # three-phase machine by superposition (positions in parallel processes)
r.metrics(), compare_paper(r)
```

CLI: `python -m torqueforge3d.tfm is_ui --overview tfm.png --rotation --positions 12`.

Tests: `tests/test_tfm.py` (~1.5 min: model, checks, 3D-view surfaces, field cuts, dimensions, the exact radial
profiles, the stepped fallback, the cut-outs, the glide and the E-core half models, the Z-core / E-core / TD / FC
topologies, the slot bottoms of the toothed discs) and `tests/test_tfm_gui.py` (~30 s: the machine class in the window, reference machines, dimension overlay,
a coarse 3D run with results, field and project file, the catalogue and the new inputs).
