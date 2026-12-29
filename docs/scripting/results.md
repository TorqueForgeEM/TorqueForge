# TorqueForge scripting API – results reference

Every result of a model, by its **path** for `results.get(path)` (the same data as attributes:
`results.rotation.torque`; in a `.mat` file from `results.save_mat()` as struct fields: `S.rotation.torque`).
A part that was not run is `None`. Shapes: `N` rotor positions, `M` mesh elements, `K` mesh nodes.

Conventions of the values:

* Phase quantities refer to one **phase winding** (star or delta: `connection`), currents and voltages are **peak**
  values unless named `…_rms`.
* With current-density excitation (`current_unit` = `"A/mm²"`) flux linkages are per turn (`flux_linkage_per_turn`).
* d-axis = centre of the first rotor pole (PM: magnet axis; reluctance rotors: low-permeance axis); current angle γ
  from the q-axis, positive = field weakening (i_d < 0).
* Torque: on the rotor, full machine (all sectors), motoring positive.
* Mesh data (`nodes`, `elements`, element arrays) are those of the modelled sector (`static.info.symmetry`).

Contents: [Overview](#overview) · [static](#static--single-position) · [rotation / open_circuit](#rotation-and-open_circuit--rotor-rotation)
· [flux_map](#flux_map--flux-maps) · [current_angle_sweep](#current_angle_sweep) · [torque_speed](#torque_speed)
· [loss_map](#loss_map) · [efficiency_maps](#efficiency_maps) · [iron_losses](#iron_losses)
· [mechanics_result](#mechanics_result--centrifugal-solution) · [mechanics](#mechanics--key-figures) · [copper](#copper)

## Overview

| Path | Run by | Content |
|---|---|---|
| `type_id`, `analyses`, `elapsed_s`, `notes` | – | machine type, parts with results, FEMM run time [s], notes of the evaluations |
| `stale` | – | stored parts left out because their inputs or settings changed since they were solved (the notice `⚠ Stale – re-run: …` starts `notes`) |
| `stale_notice` | – | that notice as text (`""` when nothing is stale) |
| `static` | `run_static` | one magnetostatic solution |
| `rotation` | `run_rotation` | rotation with the stator currents |
| `open_circuit` | `run_open_circuit` | rotation without stator current |
| `flux_map` | `run_flux_map` (accurate torque–speed) | flux maps over the current plane |
| `current_angle_sweep` | `run_torque_speed` (fast method) | current angle sweep at Î_max |
| `torque_speed` | `run_torque_speed` | torque–speed curve – evaluated live |
| `loss_map` | `run_efficiency_map` | loss maps (basis of the efficiency maps) |
| `efficiency_maps.<strategy>` | `run_efficiency_map` | efficiency maps – evaluated live |
| `iron_losses` | `run_rotation`, `rotation_span="full"` | losses of a full-period rotation (copper, iron, magnets, …) – evaluated live |
| `mechanics_result` | `run_mechanics` | centrifugal stress solution at 1 rad/s |
| `mechanics` | `run_mechanics` | stresses, safety and growth at k·n_max – evaluated live |
| `demagnetization_result` | `run_demagnetization` (also with `run_critical_current`) | FEMM solutions of the load cases of the demagnetisation check |
| `critical_current_result` | `run_critical_current` | the load cases and the solutions along them (critical current) |
| `demagnetization` | `run_demagnetization` / `run_critical_current` | shares, safe / demagnetised, critical currents – evaluated live |
| `copper` | always | phase / field resistance |

*Evaluated live*: recomputed for the current speed, DC-link voltage, loss data, resistances and limits without a new
FEMM run.

## static – single position

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `static.torque_nm` | scalar | Nm | torque |
| `static.flux_linkage` | (3,) | Wb | flux linkage of phases A, B, C |
| `static.flux_linkage_per_turn` | bool | – | flux linkages per turn (current-density excitation) |
| `static.field_flux_linkage` | scalar | Wb | flux linkage of the whole field winding (EESM; else `None`) |
| `static.gap_angle_deg` | (G,) | ° mech. | positions along the air gap (modelled sector) |
| `static.gap_br`, `static.gap_bt` | (G,) | T | radial / tangential air-gap flux density |
| `static.nodes` | (K, 2) | mm | mesh nodes, rotor nodes turned to the rotor position |
| `static.nodes_unrotated` | (K, 2) | mm | mesh nodes as solved (rotor at 0°) |
| `static.elements` | (M, 3) | – | node indices of every triangle (0-based) |
| `static.element_groups` | (M,) | – | FEMM group of every element (region) |
| `static.element_areas` | (M,) | mm² | element areas |
| `static.element_centroids` | (M, 2) | mm | element centroids (rotor at 0°) |
| `static.b_elements` | (M,) | T | \|B\| per element |
| `static.b_vectors` | (M, 2) | T | (B_x, B_y) per element |
| `static.h_vectors` | (M, 2) | A/m | (H_x, H_y) per element |
| `static.a_elements` | (M,) | Wb/m | vector potential A_z (flux lines) |
| `static.mu_elements` | (M,) | – | relative permeability (secant B/μ0H) |
| `static.j_elements` | (M,) | A/mm² | current density J_z |
| `static.n_elements` | scalar | – | number of mesh elements |
| `static.solve_seconds` | scalar | s | FEMM time: the analysis's share of its run's wall-clock time, by the FEMM time of its own solutions (an analysis run alone: all of it) |
| `static.fem_file` | text | – | FEMM model file of the solution |
| `static.info` | dict | – | `symmetry` (modelled section), `phases` |

## rotation and open_circuit – rotor rotation

The same structure for both (`open_circuit`: stator currents 0; the field winding of an EESM keeps its current).

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `rotation.angle_el` | (N,) | ° el. | electrical angle travelled from the start position |
| `rotation.rotor_angle_mech` | (N,) | ° mech. | absolute rotor position |
| `rotation.torque` | (N,) | Nm | torque per position |
| `rotation.torque_mean` | scalar | Nm | mean torque |
| `rotation.torque_ripple` | scalar | Nm | peak-to-peak torque ripple (open circuit: cogging torque) |
| `rotation.flux_linkage` | (N, 3) | Wb | phase flux linkages ψ_A, ψ_B, ψ_C |
| `rotation.currents` | (N, 3) | A | phase currents (A/mm² with current-density excitation) |
| `rotation.current_unit` | text | – | `"A"` or `"A/mm²"` |
| `rotation.field_flux_linkage` | (N,) | Wb | field winding flux linkage (EESM; else `None`) |
| `rotation.dq.psi_d`, `.psi_q` | (N,) | Wb | d/q flux linkages |
| `rotation.dq.i_d`, `.i_q` | (N,) | A | d/q currents |
| `rotation.flux_linkage_period.angle_el` | (P,) | ° el. | one full electrical period |
| `rotation.flux_linkage_period.psi_abc` | (P, 3) | Wb | flux linkages over the period (1/6 runs: reconstructed by symmetry) |
| `rotation.back_emf.angle_el` | (P,) | ° el. | one full period |
| `rotation.back_emf.e_abc` | (P, 3) | V | induced phase voltages dψ/dt at `speed_rpm` |
| `rotation.line_emf.u_line` | (P, 3) | V | line-to-line voltages AB, BC, CA |
| `rotation.line_emf.e_0` | (P,) | V | zero-sequence voltage (drives the circulating current of a delta) |
| `rotation.speed_rpm` | scalar | rpm | speed of the voltage evaluation (= input `speed`, live) |
| `rotation.connection` | text | – | `"star"` / `"delta"` (live) |
| `rotation.span_el` | scalar | ° el. | range of the rotation (60 or 360) |
| `rotation.solve_seconds` | scalar | s | FEMM time (as for `static`) |
| `rotation.b_steps` | (N, M) | T | \|B\| per element at every position |
| `rotation.b_vec_steps` | (N, M, 2) | T | (B_x, B_y) per element at every position |
| `rotation.h_vec_steps` | (N, M, 2) | A/m | (H_x, H_y) per element at every position |
| `rotation.a_steps` | (N, M) | Wb/m | vector potential A_z per element at every position |
| `rotation.j_steps` | (N, M) | A/mm² | current density per element at every position |
| `rotation.base` | – | – | complete single-position result of the first position: all fields of [`static`](#static--single-position) (mesh, air-gap field, …) |

## flux_map – flux maps

Flux maps at the fixed rotor position. The grid is Cartesian (`kind` = `"dq"`: `i_d` × `i_q`) or polar
(`"polar"`: `currents` × `gammas`); every array of the map has the grid shape (I, J).

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `flux_map.kind` | text | – | `"dq"` or `"polar"` |
| `flux_map.i_d`, `flux_map.i_q` | (I,), (J,) | A | grid axes (Cartesian grid, i_d = −k·Î_max … k·Î_max) |
| `flux_map.currents`, `flux_map.gammas` | (I,), (J,) | A, ° el. | grid axes (polar grid, γ = −90 … 90°) |
| `flux_map.grid.i_d`, `flux_map.grid.i_q` | (I, J) | A | d/q current of every grid point |
| `flux_map.psi_d`, `flux_map.psi_q` | (I, J) | Wb | d/q flux linkage |
| `flux_map.psi_abc` | (I, J, 3) | Wb | phase flux linkages |
| `flux_map.torque` | (I, J) | Nm | FEMM air-gap torque |
| `flux_map.torque_dq` | (I, J) | Nm | torque from the flux linkages 3/2·p·(ψ_d·i_q − ψ_q·i_d) |
| `flux_map.L_d`, `flux_map.L_q` | (I, J) | H | apparent inductances (ψ − ψ_0) / i |
| `flux_map.psi_d0`, `flux_map.psi_q0` | scalar | Wb | no-load flux linkages |
| `flux_map.mtpa.current`, `.gamma`, `.i_d`, `.i_q`, `.torque`, `.psi_d`, `.psi_q` | (41,) | A, ° el., A, A, Nm, Wb, Wb | MTPA trajectory 0 … Î_max |
| `flux_map.characteristic_current` | scalar | A | ψ_d0 / L_d |
| `flux_map.i_rated` | scalar | A | current amplitude Î of the excitation |
| `flux_map.rotor_angle_mech` | scalar | ° mech. | rotor position (start position of an averaged map) |
| `flux_map.rotor_span_el` | scalar | ° el. | 0: fixed rotor position; 60 / 360: every point averaged over that rotation |
| `flux_map.theta_el` | (P,) | ° el. | averaged maps: d-axis angle (from the phase-A axis) of every rotor position of the rotation (None: fixed rotor position) |
| `flux_map.psi_d_pos` | (I, J, P) | Wb | averaged maps: ψ_d at every rotor position (its mean over the positions is `psi_d`) |
| `flux_map.psi_q_pos` | (I, J, P) | Wb | averaged maps: ψ_q at every rotor position |
| `flux_map.torque_pos` | (I, J, P) | Nm | averaged maps: FEMM air-gap torque at every rotor position (cogging and ripple) |
| `flux_map.psi_f` | (I, J) | Wb | field winding (EESM, HESM): its flux linkage (the mean over the positions of an averaged map; None without a field winding) |
| `flux_map.psi_f_pos` | (I, J, P) | Wb | field winding, averaged maps: its flux linkage at every rotor position |
| `flux_map.current_unit`, `flux_map.flux_linkage_per_turn`, `flux_map.solve_seconds` | – | – | as for `rotation` |
| `flux_map.field_current`, `flux_map.field_unit` | scalar, text | A | field current of the map (EESM) |
| `flux_map.fields` | – | – | fields of characteristic points kept while the map ran (no extra solution; see below) |

**Kept fields** (`flux_map.fields`, `current_angle_sweep.fields`, `loss_map.fields`, `demagnetization_result.fields`):
`.base` the full solution whose mesh they share, `.positions` the rotor positions per point (loss map: per period),
and `.snapshots`, a list with one entry per point – no load, the largest torque up to Î, the largest torque of the
map (if it reaches beyond Î), the strongest field weakening (at the highest field current of an EESM), or every
load case of the demagnetisation check. Each has `.label`, `.rotor_angle_mech`, `.torque` (a rotation: its mean),
`.i_d`, `.i_q`, `.field_current`, and per element `.b_vec` (M, 2) [T], `.a` (M,) [Wb/m], `.j` (M,) [A/mm²]; a loss
map point also `.b_mean`, `.b_max` (M,) [T], |B| averaged over its electrical period and the largest |B|. None for
results of older versions. An EESM map with field levels keeps them in `flux_map.fields` (not per level).

**EESM with field levels** (`flux_map_field_levels` > 1): `flux_map.maps` is a list with one map as above per field
current, `flux_map.i_f` (F,) the field currents, `flux_map.field_unit`, and `flux_map.field_curves` with `i_f`,
`psi_d0`, `torque` (MTPA at Î_max), `gamma`, `power_factor` per level. Access a level as `flux_map.maps.2.psi_d`.

## current_angle_sweep

Fast basis of the torque–speed estimate: current angle γ swept at the drive limit Î_max (`max_phase_current`, not the
current of the single operating point), plus the no-load point. Flux maps, loss maps and the demagnetisation check use
Î_max (and I_f,max) as their reference current as well.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `current_angle_sweep.gammas` | (G,) | ° el. | current angles |
| `current_angle_sweep.i_d`, `.i_q` | (G,) | A | d/q currents at Î_max |
| `current_angle_sweep.psi_d`, `.psi_q` | (G,) | Wb | d/q flux linkages |
| `current_angle_sweep.psi_abc` | (G, 3) | Wb | phase flux linkages |
| `current_angle_sweep.torque` | (G,) | Nm | FEMM torque |
| `current_angle_sweep.torque_dq` | (G,) | Nm | torque from the flux linkages |
| `current_angle_sweep.psi_d0`, `.psi_q0`, `.torque0` | scalar | Wb, Wb, Nm | no load |
| `current_angle_sweep.mtpa` | dict | – | MTPA point at Î_max: `current`, `gamma`, `torque`, `kt` (Nm/A), `i_d`, `i_q`, `psi_d`, `psi_q`, `L_d`, `L_q`, `power_factor` (`L_d` = (ψ_d − ψ_d(0, i_q)) / i_d: the magnet flux at the same i_q, defined also at i_d ≈ 0; `L_q` = (ψ_q − ψ_q0) / i_q) |
| `current_angle_sweep.i_rated`, `.rotor_angle_mech`, `.current_unit`, `.flux_linkage_per_turn`, `.solve_seconds`, `.field_current`, `.field_unit` | – | – | as for `flux_map` |
| `current_angle_sweep.fields` | – | – | kept fields: no load, the largest torque (MTPA at Î_max), the largest γ (as `flux_map.fields`) |
| `current_angle_sweep.source` | – | – | `""` (solved by FEMM); the plot `current_angle_sweep` without a fast sweep uses the flux maps (`"flux maps"`, interpolated at Î_max) |
| `current_angle_sweep.field_levels` | – | – | HESM (or an EESM with I_f,min > 0): the sweeps at every field level i_f = I_f,min … I_f,max (`.maps`, `.i_f`, `.field_unit`, as `flux_map` of an EESM); the sweep itself is the one at the strongest excitation. None: one level (EESM: I_f,max) |

## torque_speed

Maximum torque over speed within the current limit Î and the voltage limit (U_dc/√3 per phase in star, U_dc in
delta). Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `torque_speed.speed_rpm` | (S,) | rpm | speeds 0 … `max_speed` |
| `torque_speed.torque` | (S,) | Nm | maximum torque (NaN where no operating point exists) |
| `torque_speed.power` | (S,) | W | mechanical power |
| `torque_speed.current` | (S,) | A | phase current amplitude |
| `torque_speed.gamma` | (S,) | ° el. | current angle |
| `torque_speed.voltage` | (S,) | V | phase voltage amplitude |
| `torque_speed.power_factor` | (S,) | – | cos φ |
| `torque_speed.field_current` | (S,) | A | field current along the curve (EESM; else `None`) |
| `torque_speed.base_speed`, `.base_torque` | scalar | rpm, Nm | corner point |
| `torque_speed.max_power`, `.speed_at_max_power` | scalar | W, rpm | maximum power |
| `torque_speed.max_speed` | scalar | rpm | highest speed with positive torque |
| `torque_speed.v_max`, `.i_max`, `.r_phase` | scalar | V, A, Ω | limits and phase resistance used |
| `torque_speed.method`, `.connection`, `.field_unit`, `.notes` | text | – | method, connection, notes |

## loss_map

Every point of the polar current grid rotated over one electrical period. Shape (F, I, G): field levels × current
amplitudes × current angles (F = 1 without field winding).

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `loss_map.currents` | (I,) | A | current amplitudes 0 … Î_max |
| `loss_map.gammas` | (G,) | ° el. | current angles |
| `loss_map.i_f` | (F,) | A | field currents (`[NaN]` without field winding) |
| `loss_map.torque` | (F, I, G) | Nm | mean torque over the period |
| `loss_map.torque_ripple` | (F, I, G) | Nm | peak-to-peak torque |
| `loss_map.torque_steps` | (F, I, G, P) | Nm | torque at every solved position of a point (a skewed rotor: the mean of its slices) |
| `loss_map.psi_d`, `loss_map.psi_q` | (F, I, G) | Wb | mean d/q flux linkages |
| `loss_map.integrals` | (F, I, G, 3, 3) | – | iron-loss integrals: regions (stator teeth, stator yoke, rotor) × components (hysteresis, eddy current, excess), for 1 Hz – the losses at any speed follow from them |
| `loss_map.alpha` | scalar / (2,) | – | hysteresis exponent(s) of the integrals (stator, rotor) |
| `loss_map.positions` | scalar | – | rotor positions per period (Ultra fast: per point, over 1/6 period) |
| `loss_map.flux_only` | bool | – | Ultra fast: torque and flux linkages only – the loss integrals are zero, no magnet, sleeve or wedge integrals; the efficiency maps are MTPA with copper losses only |
| `loss_map.magnet_integrals` | (F, I, G, P, 16) | W/(S/m·Hz²) | magnet eddy-current loss integrals per magnet piece of the modelled section and number of segments across the width (1 … 16), per metre of stack, for 1 Hz and σ = 1 S/m (None without magnets) |
| `loss_map.magnet_widths` | (P,) | mm | width of every magnet piece |
| `loss_map.sleeve_integrals` | (F, I, G) | W/(S/m·Hz²) | sleeve eddy-current loss integral of the whole machine for 1 Hz and σ = 1 S/m: P = σ·f₁²·S (None without sleeve) |
| `loss_map.wedge_integrals`, `loss_map.wedge_widths` | (F, I, G, P, 1, modes), (P,) | W/m per (S/m·Hz²), mm | rotor wedge eddy-current loss integrals per wedge and width mode (modelled section, per metre, 1 Hz, σ = 1 S/m; as the magnet integrals, unsegmented) and the wedge widths (None without wedges) |
| `loss_map.i_rated`, `.rotor_angle_mech`, `.current_unit`, `.field_unit`, `.flux_linkage_per_turn`, `.solve_seconds` | – | – | as for `flux_map` |
| `loss_map.fields` | – | – | kept fields of characteristic points at their first position, with the flux density over the period (as `flux_map.fields`) |
| `loss_map.slot_edge` | (S, F, I, G, P, n) | Wb/m | A_z on the outlines of the slots (FEMM's nodes there) at every solved position of every point, per skew slice (float32): the field of the AC winding losses from FEMM (None if the slots could not be resolved) |
| `loss_map.slot_edge_mesh` | dict | – | those nodes: FEMM node indices, coordinates [mm], an element of the slot at each node with the offset from its centroid [m], the FEMM edges along the outlines |

## efficiency_maps

One map per operating strategy (`efficiency_strategy_*`): `efficiency_maps.mtpa` (minimum copper losses),
`efficiency_maps.weighted` (weighted losses), `efficiency_maps.me` (maximum efficiency), `efficiency_maps.cf` (constant flux, i_d = 0). Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `efficiency_maps.me.speed_rpm` | (S,) | rpm | speed axis |
| `efficiency_maps.me.torque` | (T,) | Nm | torque axis |
| `efficiency_maps.me.data.<quantity>` | (T, S) | see below | value in every operating point (NaN outside the operating range) |
| `efficiency_maps.me.edge.<quantity>` | (S,) | see below | the same on the envelope (maximum torque) |
| `efficiency_maps.me.envelope` | (S,) | Nm | maximum torque per speed |
| `efficiency_maps.me.peak_eta` | dict | %, rpm, Nm | `eta`, `speed_rpm`, `torque` of the best efficiency |
| `efficiency_maps.me.v_max`, `.i_max`, `.r_phase`, `.field_coefficient` | scalar | V, A, Ω, W/A² | limits and resistances used |
| `efficiency_maps.me.strategy`, `.label`, `.k_rotor`, `.connection`, `.has_field`, `.field_unit`, `.notes` | – | – | strategy and settings |
| `efficiency_maps.me.magnet` | object | – | magnet-loss data used (conductivity, segmentation); None: magnet losses not included |
| `efficiency_maps.me.sleeve` | object | – | sleeve-loss data used (conductivity); None: no sleeve |
| `efficiency_maps.me.wedge` | object | – | wedge-loss data used (rotor wedge material); None: no or insulating wedges |
| `efficiency_maps.me.generator_map` | object | – | the generator part (an `EfficiencyMap` of the braking torque magnitude, solved generator points – `efficiency_map_operation="both"`); None: motor operation only |
| `efficiency_maps.me.friction` | object | – | the mechanical losses included (`FrictionModel`: `method`, `power(speed_rpm)`, `parts(speed_rpm)`, `describe()`); None: not included |
| `efficiency_maps.me.generator` | – | – | True for a generator map: `torque` and `envelope` are braking-torque magnitudes, η = P_el / P_mech, `p_mech` and `p_in` negative, `i_q` < 0, `gamma` > 90° |

Quantities in `data` / `edge`: `eta` efficiency [%], `p_loss` total losses [W], `p_cu` stator copper [W],
`p_field` field copper [W], `p_fe` iron [W] with `p_hyst`, `p_eddy`, `p_excess` [W], `p_pm` magnet eddy currents [W]
(magnet rotors), `p_sleeve` sleeve eddy currents [W] (rotor sleeve), `p_fw` mechanical losses (friction, windage;
with `mechanical_losses` on, else NaN) [W], `p_stator`, `p_rotor` (incl. magnets and sleeve) [W],
`p_mech` mechanical power [kW], `p_in` electrical input power [kW], `current` Î [A], `current_rms` [A],
`current_line` line current rms [A], `i_d`, `i_q` [A], `gamma` [° el.], `load_angle` δ [° el.] (terminal voltage
against the q-axis), `i_f` field current, `voltage` phase voltage
peak [V], `voltage_ll` line voltage rms [V], `power_factor` [–], `psi` |ψ| [Wb].

## load_profile, profile_losses – the load profile and the losses along it

`results.load_profile` (``loadprofile.LoadProfile``, None while it is off): `time` [s], `speed_rpm`, `torque` [Nm]
(> 0 motoring, < 0 braking) of one machine, `name`, `source` ("cycle", "duty", "import"), `notes`; for a drive cycle
also `vehicle_speed_kmh`, `forces` (wheel force components [N]: inertia, rolling, aerodynamic, gradient) and
`distance_km`. `results.profile_losses` (``loadprofile.ProfileResult``, with the analysis `run_drive_cycle_losses`, which runs the
efficiency map): per sample
`torque` (the machine's, limited to its envelopes), `losses` (`p_loss`, `p_cu`, `p_field`, `p_fe`, `p_pm`,
`p_sleeve`, `p_wedge`, `p_fw` [W]), `p_mech`, `p_el`, `p_brake` [W], `current` [A], `short` / `over_speed` /
`infeasible` (bool), `eta` [%]; and `energies` [Wh]: `E_mech_motor`, `E_el_motor`, `E_mech_generator`,
`E_el_generator`, `E_loss`, `E_cu`, `E_field`, `E_fe`, `E_pm`, `E_sleeve`, `E_wedge`, `E_fw`, `E_idle` (no load: T = 0,
n > 0), `E_standstill` (n = 0 with torque: copper only), `E_brake`, `E_el_net`, `eta_motor`, `eta_generator`,
`eta_cycle` [%], `t_short`, `t_over_speed`, `t_standstill`, `t_infeasible`, `duration` [s], `share_evaluated` [%],
`E_mech_motor_infeasible`, `E_mech_generator_infeasible` (shaft energy demanded where the machine has no operating
point), `rms_torque` [Nm], `mean_loss` [W, over the evaluated time], `machines`, `distance_km`, `wh_per_km` (drive
cycles; over `distance_evaluated_km` when samples are infeasible); with several driving machines (all energies are
per machine) also `wh_per_km_vehicle`, `E_el_net_vehicle`, `E_loss_vehicle`. A sample is *infeasible* when the
machine has no operating point there – above n_max, or beyond the speed the efficiency map reaches within Î and the
voltage limit: it is not evaluated (NaN in `torque`, the powers, `current` and the losses – never 0 W), the energies
and `eta_cycle` cover the other samples, and the first note gives its time share. Duty types are sampled exactly at
their segment boundaries (a step is two samples at one time), imported profiles at their own samples; the time step
applies to drive cycles. `generator_model` says where the braking points come from. Any other quantity
of the efficiency map along the profile: `loadprofile.profile_series(results.load_profile, results.profile_losses, key)` with a key of
`loadprofile.series_quantities(...)` (e.g. `"i_d"`, `"voltage"`, `"power_factor"`; motoring from the motor map, braking
from the generator map); `motor_map` / `generator_map` are the maps it was evaluated with.

## ac_losses, ac_losses_open_circuit, ac_losses_map

AC losses of the stator winding – one setting of the winding for every analysis (`set_winding(ac_winding_losses=…)`):
the rotation, the open circuit and the efficiency map each get their part; the loss maps solve A or B (B for B+ and C).
The slots are split into their conductors.
A and B take the field from the FEMM solutions of that analysis (`ac_field_source = "femm"`, the default: A_z on the slot
outlines at its rotor positions, the slots filled again with the conductors drawn – no further FEMM steps) or from an own
2D FE of the whole machine (`"own"`); B+ and C solve their own transient runs. `ac_losses` (the Operating Point) and
`ac_losses_open_circuit` (no load) are `AcOperatingPoint`s, `ac_losses_map` the `AcMapData` of the loss-map points (in
the copper losses of the efficiency maps; the map quantity `p_cu_ac`).

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `ac_losses.method` | text | – | `hybrid` (A), `submodel` (B), `iterated` (B+), `transient` (C) |
| `ac_losses.source` | text | – | field of A / B: `femm` (the FEMM solutions of the rotation) or `own` (own field run) |
| `ac_losses.samples` | scalar | – | rotor positions per electrical period of that field |
| `ac_losses.speed_rpm` | scalar | rpm | speed of `result` |
| `ac_losses.result.p_active` | scalar | W | conductor loss of the active part (2D, whole machine) |
| `ac_losses.result.p_dc_active` | scalar | W | the same currents uniform (DC) |
| `ac_losses.result.k_ac` | scalar | – | p_active / p_dc_active |
| `ac_losses.result.per_conductor` | (n,) | W | per conductor (whole machine) |
| `ac_losses.result.harmonics` | dict | W | loss per harmonic order (A, B, B+) |
| `ac_losses.result.circulating_rms` | scalar | A | largest circulating current between parallel paths |
| `ac_losses.curve_speed_rpm`, `.curve_excess` | (k,) | rpm, W | AC excess over the speed (A, B: from one field solution) |
| `ac_losses.excess_at(n)` | scalar | W | AC excess at the speed n (A ∝ n²; B interpolated; B+, C: run speed only, else NaN) |
| `ac_losses.torque_mean` | scalar | Nm | mean torque of the winding's field solution (a check against FEMM; from FEMM: FEMM's) |
| `ac_losses_map.source` | text | – | `femm` (the loss map's solutions) or `own` (own field run per point) |
| `ac_losses_map.freqs` | (M,) | Hz | frequency columns (A: one) |
| `ac_losses_map.s` | (Nf, Ni, Ng, M) | W/Hz² | AC excess / f₁² per loss-map point and frequency column |
| `ac_losses_map.excess(f1)` | (Nf, Ni, Ng) | W | AC excess at f₁ (calibrated where set) |
| `ac_losses_map.calibration` | dict | – | factors of the calibration with B+ or C (None: off) |

## iron_losses

Losses of a rotation over a full electrical period (`run_rotation`, `rotation_span="full"`; losses are only calculated
for a full rotation) at the current `speed`: iron losses, the DC copper losses of stator and rotor field winding and
(magnet rotors) the magnet eddy-current losses as `iron_losses.magnets` (also `magnet_losses`). Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `iron_losses.total` | scalar | W | total iron losses (full machine) |
| `iron_losses.copper_stator` | scalar | W | stator copper losses R_s·mean(i_a² + i_b² + i_c²), DC (None: resistance unknown); with the AC winding losses plus their excess `copper_ac` |
| `iron_losses.copper_ac` | scalar | W | AC excess P_AC − P_DC of the stator winding's active part at the current speed (None: AC winding losses not computed) |
| `iron_losses.copper_ac_method` | text | – | its method: `hybrid` (A), `submodel` (B), `iterated` (B+), `transient` (C) |
| `iron_losses.copper_ac_circulating` | scalar | W | the part of `copper_ac` from circulating currents (strands of a bundle, parallel paths); the rest is the eddy current inside the conductors (skin, proximity). None: not split (method C) |
| `iron_losses.copper_rotor` | scalar | W | rotor copper losses of the field winding c_f·i_f² (EESM, HESM; None otherwise) |
| `iron_losses.copper_total` | scalar | W | stator + rotor copper losses |
| `iron_losses.mechanical` | scalar | W | mechanical losses (bearing friction, windage) at the speed (None: `mechanical_losses` off) |
| `iron_losses.mechanical_parts` | dict | W | by source: `Bearings`, `Windage (air gap)`, `Windage (end faces)` (estimate) or `Friction and windage` (loss curve) |
| `iron_losses.mechanical_model` | text | – | the model used (bearing size, factors; or the loss curve) |
| `iron_losses.regions` | dict | W | `Stator teeth`, `Stator yoke`, `Rotor` |
| `iron_losses.components` | dict | W | `Hysteresis`, `Eddy current`, `Excess` |
| `iron_losses.masses` | dict | kg | iron masses per region (full machine) |
| `iron_losses.density` | (M,) | W/kg | loss density per element (NaN outside iron) |
| `iron_losses.frequency_hz` | scalar | Hz | electrical frequency |
| `iron_losses.speed_rpm` | scalar | rpm | speed |
| `iron_losses.harmonics` | scalar | – | field harmonics evaluated |
| `iron_losses.warnings` | list | – | notes |
| `iron_losses.magnets` | object | – | magnet losses (below), None without magnets |
| `iron_losses.sleeve` | object | – | sleeve losses (below), None without sleeve |
| `iron_losses.wedges`, `iron_losses.wedge_total` | object, scalar | –, W | rotor wedge losses (below), None without metallic wedges |

## magnet_losses

Eddy-current losses in the magnets from the same rotation (resistance limited: the field reaction of the eddy currents
is neglected), with the conductivity and the segmentation of the Materials tab. Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `magnet_losses.total` | scalar | W | magnet losses of the whole machine |
| `magnet_losses.total_2d` | scalar | W | the same without the axial end correction (infinitely long segments) |
| `magnet_losses.per_magnet` | (P,) | W | loss of every magnet piece of the modelled section (whole stack) |
| `magnet_losses.width_mm`, `.segment_length_mm` | (P,) / scalar | mm | piece width and axial segment length |
| `magnet_losses.k_axial` | (P,) | – | axial end correction per piece |
| `magnet_losses.harmonic_orders`, `.harmonic_losses` | (K,) | –, W | loss per harmonic order of f₁ (rotor frame); with `.rotor_period` > 1 (Q/p not whole) these are bins of one computed period, the field's lines lie between them |
| `magnet_losses.rotor_period` | scalar | – | electrical periods after which the rotor-frame field repeats (1: the spectrum holds whole orders of f₁) |
| `magnet_losses.density` | (M,) | W/m³ | loss density per element (NaN outside the magnets, mean along the stack) |
| `magnet_losses.volume_m3`, `.magnets` | scalar | m³, – | magnet volume and number of magnets (whole machine) |
| `magnet_losses.dominant_order`, `.skin_depth_mm` | scalar | –, mm | dominant harmonic and its skin depth |
| `magnet_losses.current_scale_mm` | scalar | mm | width of the eddy-current loops of the dominant harmonic (segment width / mean width mode) |
| `magnet_losses.segment_width_mm`, `.mean_density` | (P,), scalar | mm, W/m³ | width of one segment per piece, loss per magnet volume |
| `magnet_losses.speed_rpm`, `.frequency_hz` | scalar | rpm, Hz | speed and electrical frequency |
| `magnet_losses.data` | object | – | conductivity, segmentation, μr, calibration factor used |
| `magnet_losses.warnings` | list | – | notes (skin depth, time resolution) |

## sleeve_losses

Eddy-current losses in the rotor sleeve (Rotor › Rotor sleeve) from the same rotation: one closed ring without net
current, every circumferential order with its own end correction; resistance limited (no shielding). Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `sleeve_losses.total` | scalar | W | sleeve losses of the whole machine |
| `sleeve_losses.total_2d`, `.k_end` | scalar | W, – | the same without end correction, and the ratio |
| `sleeve_losses.harmonic_orders`, `.harmonic_losses` | (K,) | –, W | loss per time order of f₁ (rotor frame); with `.rotor_period` > 1 (Q/p not whole) these are bins of one computed period, the field's lines lie between them |
| `sleeve_losses.rotor_period` | scalar | – | electrical periods after which the rotor-frame field repeats (1: the spectrum holds whole orders of f₁) |
| `sleeve_losses.orders`, `.order_losses` | (J,) | –, W | loss (2D) per circumferential order ν |
| `sleeve_losses.density` | (M,) | W/m³ | loss density per element (NaN outside the sleeve) |
| `sleeve_losses.volume_m3`, `.thickness_mm`, `.radius_mm` | scalar | m³, mm, mm | sleeve volume, thickness, mean radius |
| `sleeve_losses.dominant_order`, `.skin_depth_mm`, `.shielding` | scalar | –, mm, – | dominant harmonic, skin depth, field reaction μ₀σωt/α |
| `sleeve_losses.speed_rpm`, `.frequency_hz`, `.data`, `.warnings` | – | – | speed, frequency, conductivity used, notes |

## wedge_losses

Eddy-current losses in metallic rotor slot wedges and pole separators (EESM, Materials › Rotor wedges & pole
separators) from the same rotation: every wedge an insulated bar (net current zero, currents closing over its ends –
the model of an unsegmented magnet piece). None for insulating and magnetic wedges. Evaluated live.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `wedge_losses.total`, `.total_2d` | scalar | W | wedge losses of the whole machine, the same without end correction |
| `wedge_losses.per_wedge` (`.per_magnet`), `.k_axial` | (P,) | W, – | loss per wedge of the modelled section (stack length), end correction |
| `wedge_losses.wedges` (`.magnets`), `.volume_m3` | scalar | –, m³ | number of wedges and their volume (whole machine) |
| `wedge_losses.harmonic_orders`, `.harmonic_losses` | (K,) | –, W | loss per time order of f₁ (rotor frame); with `.rotor_period` > 1 (Q/p not whole) these are bins of one computed period, the field's lines lie between them |
| `wedge_losses.rotor_period` | scalar | – | electrical periods after which the rotor-frame field repeats (1: the spectrum holds whole orders of f₁) |
| `wedge_losses.density` | (M,) | W/m³ | loss density per element (NaN outside the wedges) |
| `wedge_losses.dominant_order`, `.skin_depth_mm`, `.data`, `.warnings` | – | – | dominant harmonic, skin depth, material data used, notes |

## mechanics_result – centrifugal solution

Linear plane-stress solution of the rotor (one pole pitch, cyclic symmetry) at ω = 1 rad/s; stresses scale with ω²,
displacements as well.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `mechanics_result.nodes` | (K, 2) | mm | nodes of the solid parts |
| `mechanics_result.tri` | (M, 3) | – | triangles |
| `mechanics_result.region` | (M,) | – | region per triangle: `iron`, `magnet`, `coil`, `wedge`, `liner`, `shaft`, `sleeve` |
| `mechanics_result.u` | (K, 2) | m | displacement at 1 rad/s |
| `mechanics_result.radial_displacement` | (K,) | m | radial displacement at 1 rad/s |
| `mechanics_result.stress` | (M, 3) | Pa | σ_x, σ_y, τ_xy at 1 rad/s |
| `mechanics_result.von_mises` | (M,) | Pa | von Mises stress at 1 rad/s |
| `mechanics_result.yield_strength` | scalar | Pa | yield strength of the lamination |
| `mechanics_result.mass_kg_per_m`, `.mass_by_region` | scalar, dict | kg/m | rotor mass per metre stack of the mechanical model (lamination without stacking factor, with shaft and sleeve), per region |
| `mechanics_result.sector_deg`, `.repeats`, `.pole_pairs` | scalar | °, –, – | modelled sector |
| `mechanics_result.r_out`, `.r_gap`, `.air_gap`, `.h` | scalar | mm | rotor radii, air gap, element size |
| `mechanics_result.outer`, `.label`, `.warnings`, `.notes` | – | – | outer rotor?, description, warnings, how the model was set up (joints, sleeve) |
| `mechanics_result.shaft_joint`, `.shaft_interference`, `.r_shaft`, `.shaft_strength` | – | –, mm, mm, Pa | shaft–hub joint (`none`: no shaft, `free`: free bore, `press`, `bonded`), press-fit interference, joint radius, shaft yield strength of the run |
| `mechanics_result.u0`, `.stress0` | (K, 2), (M, 3) | m, Pa | pre-stress of the interference fits (sleeve, shaft press fit) at standstill (None without) |
| `mechanics_result.r_sleeve_in`, `.interference`, `.sleeve`, `.surface_magnets` | – | mm, mm, –, – | sleeve inner radius (0: none), radial interference, sleeve material, magnets directly under the sleeve |
| `mechanics_result.materials` | dict | – | mechanical data (E, ν, ρ) per region |
| `mechanics_result.stress_at(n)`, `.von_mises_at(n)`, `.u_at(n)` | – | Pa, Pa, m | stresses / displacement at speed n: pre-stress + ω²·centrifugal |

## mechanics – key figures

At `mechanics_overspeed_factor` · `max_speed` with the yield strength of the Materials. Evaluated live.

| Path | Unit | Meaning |
|---|---|---|
| `mechanics.speed_rpm` | rpm | evaluated speed |
| `mechanics.overspeed` | – | overspeed factor |
| `mechanics.iron_max` | Pa | maximum von Mises stress in the lamination |
| `mechanics.regions.<region>.max`, `.mean`, `.radius` | Pa, Pa, mm | per region (`iron`, `magnet`, …): maximum, mean, radius of the maximum |
| `mechanics.alerts` | – | the failed checks as text: safety factor < 1 (lamination, sleeve, wedges, shaft), joints that open below the speed – empty if everything holds |
| `mechanics.yield` | Pa | yield strength |
| `mechanics.safety` | – | yield strength / maximum stress |
| `mechanics.yield_speed` | rpm | speed at which the lamination reaches the yield strength |
| `mechanics.growth_max`, `mechanics.growth_mean` | mm | radial growth at the air gap |
| `mechanics.growth_gap_pct` | % | maximum growth in % of the air gap |
| `mechanics.u_max` | mm | maximum displacement |
| `mechanics.sleeve.hoop_max`, `.vm_max` | Pa | sleeve: maximum hoop / von Mises stress (None without sleeve) |
| `mechanics.sleeve.strength`, `.safety`, `.failure_speed`, `.checked`, `.governing` | Pa, –, rpm, Pa, – | sleeve strength and the governing check (composite: hoop, metal: von Mises stress): the larger of the bonded model and the magnets held by the sleeve alone (`governing`: `bonded model` or `retention`) |
| `mechanics.sleeve.fe_checked`, `.fe_safety`, `.fe_failure_speed` | Pa, –, rpm | the bonded model alone (pre-stress included) |
| `mechanics.sleeve.retention_hoop`, `.retention_vm`, `.retention_pressure`, `.retention_checked`, `.retention_safety`, `.retention_failure_speed` | Pa, Pa, Pa, Pa, –, rpm | the sleeve alone holding the surface magnets (adhesive without tension; Lamé ring, at its bore) – only with surface magnets |
| `mechanics.sleeve.p0_mean`, `.p0_min`, `.p_mean`, `.p_min` | Pa | contact pressure on the rotor (positive: pressed, negative: the bonded model pulls): at standstill and at the speed (mean, minimum) |
| `mechanics.sleeve.liftoff_speed`, `.liftoff_local` | rpm | speed at which the mean / the first local contact pressure vanishes (∞: never, 0: no pressure at standstill) |
| `mechanics.wedge.max`, `.strength`, `.kind`, `.name` | Pa, Pa, –, – | rotor wedges (EESM): peak von Mises stress, strength of the material (`yield`, `tensile` or `flexural`), material (None without wedges) |
| `mechanics.wedge.safety`, `.failure_speed` | –, rpm | strength / peak stress, speed at which the peak reaches the strength |
| `mechanics.shaft.joint`, `.max`, `.strength`, `.safety`, `.failure_speed` | –, Pa, Pa, –, rpm | shaft (None without one in the model): joint, peak von Mises stress, yield strength, safety, speed at which it yields |
| `mechanics.shaft.p0_mean`, `.p0_min`, `.p_mean`, `.p_min`, `.liftoff_speed`, `.liftoff_local`, `.interference` | Pa, rpm, mm | press fit / bonded joint: joint pressure (negative: tension) and the lift-off speeds, interference |

## demagnetization_result – FEMM solutions of the demagnetisation check

Load cases solved over one slot pitch with the current vector fixed in the rotor frame, magnets at the magnet
temperature: `noload`, `overcurrent` (i_d = −k_OC·Î), `q_axis` (i_q = Î, for the linear short-circuit model),
`short_circuit` (the most demagnetising instant of the short circuit) and `own` (the custom operating point). The
critical current runs only with the check: on these cases.

`critical_current_result` (the analysis "Critical current"): the same structure, the cases (shared with the check when
both ran or the check was stored) plus `ladders`, the solutions along every case; None if it did not run.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `demagnetization_result.cases.<case>.hpar` | (P, M) | A/m | H along the magnetisation per position and magnet element |
| `demagnetization_result.cases.<case>.i_d`, `.i_q` | scalar | A | current of the case |
| `demagnetization_result.cases.<case>.psi_d`, `.psi_q`, `.torque` | scalar | Wb, Wb, Nm | mean over the positions |
| `demagnetization_result.elements`, `.areas`, `.piece` | (M,) | –, mm², – | magnet elements of the mesh, their areas and magnet piece |
| `demagnetization_result.rotor_angles` | (P,) | ° mech. | rotor positions |
| `demagnetization_result.base` | – | – | complete no-load solution of the first position (mesh, field) – the fields of [`static`](#static--single-position) |
| `demagnetization_result.temp`, `.mu_r`, `.hc` | scalar | °C, –, A/m | magnet temperature, recoil permeability, coercivity of the solutions |
| `demagnetization_result.short_circuit.t`, `.i_d`, `.i_q` | (K,) | s, A, A | short-circuit transient (None: manual factor) |
| `demagnetization_result.short_circuit.peak_id`, `.peak_iq`, `.peak_abs` | scalar | A | most demagnetising instant, largest current |
| `demagnetization_result.short_circuit.i_d0`, `.i_q0`, `.steady_id`, `.steady_iq` | scalar | A | before the fault, end of the transient |
| `demagnetization_result.short_circuit.method`, `.speed_rpm`, `.r_phase`, `.psi_pm`, `.l_d`, `.l_q`, `.notes` | – | –, rpm, Ω, Wb, H, H | method (`maps`, `fem` – saturated FEMM characteristics, `linear`, `manual`) and model (`fem`: secants at the peak) |
| `demagnetization_result.short_circuit.solutions` | scalar | – | FEMM solutions at the peak (`fem`: re-solved until the peak changes < 0.5 %) |
| `demagnetization_result.short_circuit.r_cold`, `.cold_id` | scalar | Ω, A | resistance of a cold winding and the peak i_d with it (a cold winding damps less) |
| `demagnetization_result.checks`, `.k_oc`, `.i_rated`, `.current_unit`, `.notes` | – | – | requested cases, overcurrent factor, Î |
| `demagnetization_result.ladders` | dict | – | per checked case the further solutions along its current direction (re-solved critical current, as `cases`): filled in `critical_current_result`, empty in the check |
| `demagnetization_result.sc_basis` | – | – | flux data of the short circuit's operating point and base speed: `fluxmap`, `angle_sweep`, `own_sweep` (the check's own current angle sweep) or empty |
| `demagnetization_result.fields` | – | – | the field of every load case at its first position (as `flux_map.fields`) |
| `demagnetization_result.field_current`, `.field_unit` | scalar | A | HESM: the field current of every case – the more demagnetising end of I_f,min … I_f,max (None otherwise) |
| `demagnetization_result.field_screen` | dict | A → A/m | HESM: per end of the field current range the H_∥ below which the tolerated volume share lies (no load / overcurrent solved at both ends) |
| `demagnetization_result.field_noload_psi` | dict | A → Wb | HESM: the no-load flux ψ_d at both ends of the field current range (mean over the positions; solved for the screening) |

## demagnetization_map, short_circuit_map – demagnetisation maps

`demagnetization_map`: FEMM solutions on a polar grid of current vectors (fixed in the rotor frame, over the positions of
the check). `short_circuit_map`: a three-phase short circuit from operating points of the efficiency map (its strategy),
each at its speed, and the FEMM solution of its most demagnetising instant.

| Path | Shape | Unit | Meaning |
|---|---|---|---|
| `demagnetization_map.currents`, `.gammas` | (I,), (G,) | A, ° el. | grid of the map |
| `demagnetization_map.i_d`, `.i_q` | (I, G) | A | its current vectors |
| `demagnetization_map.hpar_min` | (I, G, M) | A/m | H_∥ per magnet element at the worst position |
| `demagnetization_map.i_rated`, `.temp`, `.current_unit` | scalar | A, °C | Î and the magnet temperature |
| `demagnetization_map.field_current`, `.field_unit` | scalar | A | HESM: the field current of the map (that of the check; None otherwise) |
| `demagnetization_map.field_range` | tuple | A | HESM: the ends of the field current range the check chose from (I_f,min, I_f,max) |
| `short_circuit_map.speed`, `.torque` | (K,) | rpm, Nm | operating points |
| `short_circuit_map.i_d0`, `.i_q0`, `.peak_id`, `.peak_iq` | (K,) | A | current before the fault and at the most demagnetising instant |
| `short_circuit_map.hpar_min` | (K, M) | A/m | H_∥ per magnet element at the worst position |
| `short_circuit_map.strategy`, `.method`, `.env_speed`, `.envelope`, `.temp`, `.notes` | – | – | strategy, short-circuit model, torque envelope, notes |

## demagnetization – evaluation

With the coercivity data of the Materials tab (database grades: their stored values) and the tolerated demagnetised volume.
Evaluated live.

| Path | Unit | Meaning |
|---|---|---|
| `demagnetization.hk`, `.temp` | A/m, °C | knee field H_k = k·H_cJ(T) at the magnet temperature |
| `demagnetization.data` | – | H_cJ at 20 °C, α(H_cJ), α(B_r), knee factor, max. working temperature, grade |
| `demagnetization.cases[k].name`, `.label`, `.i_d`, `.i_q` | –, –, A, A | load case |
| `demagnetization.cases[k].margin` | A/m | H_∥ + H_k per magnet element (minimum over the positions); < 0: demagnetised |
| `demagnetization.cases[k].min_margin`, `.worst_xy` | A/m, mm | smallest margin and where |
| `demagnetization.cases[k].demag_share`, `.piece_share` | – | demagnetised share of the magnet volume (all, per magnet piece) |
| `demagnetization.critical` | – | the critical current was determined (`run_critical_current`); False: the check only – the critical-current fields of the cases are NaN / empty |
| `demagnetization.crit_notes` | – | the notes on the critical current (also in `notes`) |
| `demagnetization.cases[k].crit_factor`, `.crit_current` | –, A | current (factor on the case current) at which more than the tolerated share is demagnetised (NaN without the critical current) |
| `demagnetization.cases[k].temps`, `.crit_curve` | °C, A | critical current over the magnet temperature (no-load field ∝ B_r(T)) |
| `demagnetization.cases[k].solved`, `.crit_bracket`, `.crit_confirmed` | A, A, – | currents of the FEMM solutions along the case; the two next to the critical current; bracketed within 1 % |
| `demagnetization.cases[k].curve_ratio`, `.curve_confirmed` | –, – | per curve point the ratio of the bracketing solutions; within ×1.5 |
| `demagnetization.i_max`, `.imax_above_critical` | A, – | drive current limit Î_max; the overcurrent case if Î_max lies above its critical current (None without the critical current) |
| `demagnetization.cases[k].tolerance`, `.safe` | –, – | tolerated share; demagnetised share within it |
| `demagnetization.map_share`, `.map_critical` | – , A | demagnetised share over the d-q map (I, G); per angle the current above the tolerance |
| `demagnetization.sc_share` | – | demagnetised share after the short circuit per point of the short-circuit map |
| `demagnetization.tolerance` | – | tolerated demagnetised share |
| `demagnetization.notes` | – | notes |

## copper

| Path | Unit | Meaning |
|---|---|---|
| `copper.R_s` | Ω | phase resistance (estimated or manual, with calibration factor) |
| `copper.R_f` | Ω | field resistance, all poles in series (EESM) |
| `copper.c_f` | W/A² | field copper-loss coefficient (EESM) |
| `copper.info` | – | description of the estimate |
| `copper.error` | – | why the resistance could not be estimated (empty if fine) |
