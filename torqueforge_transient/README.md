# torqueforge_transient – transient 2D solver for TorqueForge

Time stepping instead of the multistatic rotation: the rotor turns at constant speed, the stator currents (or the
phase voltages) follow the time, and the eddy currents in magnets, sleeve, wedges, shaft and solid iron are part of
the field solution – with their field reaction. 2D, radial-flux machines (every TorqueForge type with an air-gap
element). The 3D models are a later step.

The result of a run is a `TransientSweep`, a `SweepResult` of the last, steady-state electrical period. Torque,
back-EMF, dq quantities, harmonics, field plots and iron losses of TorqueForge work with it unchanged; the
eddy-current losses come from the solved currents (`losses.py`).

## AC winding losses with the multistatic analyses

The program stays multistatic (FEMM); this package provides the **AC losses of the stator winding** – an option of the
cards *Single OP* (rotation), *Open Circuit* and *Efficiency Map* (`ac_multistatic.py`, `ac_femm.py`, wired into
`torqueforge.core` / `femm.runner` / `femm.efficiency`; settings `ac_rotation`, `ac_open_circuit`, `ac_map_method`,
`ac_source`, `ac_calibration`, …). The transient solver is used where the methods need it (B+ iterates static runs
with sources, C time-steps the conductor eddy currents); it has no switch of its own in the GUI.

* **A, B** need the field without conductor eddy currents over one period – with the currents fixed in the rotor
  frame a sequence of magnetostatic solutions that does not depend on the speed. By default it comes **from FEMM**
  (`ac_femm.py`): A_z on the outline of every slot at each rotor position of the FEMM rotation / open circuit /
  loss-map point (FEMM's element values: exact on its triangles), the inside of the slot solved again with the
  conductors drawn – no further FEMM steps (`ac_multistatic.femm_operating_point`, `femm_map_table`; the loss map keeps
  the outline values per point, `LossMapResult.slot_edge`). Or from an **own field run** of the whole machine with the
  conductors drawn (`ac_multistatic.field_run`, half the period for a half-wave symmetric machine). `evaluate` /
  `excess_curve` give A or B at any speed (A ∝ n² exactly, B solved per frequency).
* **B+, C** at one speed: `ac_multistatic.operating_point` (through `study.run_rotation`, rotor eddy currents off).
* **Efficiency maps**: `femm_map_table` (from the loss map) or `map_table` (one own field run per point) – A as
  P_AC/f₁² per point, B on a frequency grid up to n_max (one sparse LU per slot, harmonic and frequency shared by a
  batch of points); `calibrate` scales A or B with B+ or C (no load and the Operating Point current at ⅓, ⅔, 1 × n_max).
* A skewed rotor: every slice and the mean of the losses.

```python
from torqueforge.api import Model

m = Model("spmsm")
m.set_analyses(run_rotation=True, rotation_span="full", run_effmap=True, rotation_ac_losses="submodel",
               efficiency_map_ac_losses="submodel")
res = m.run()
res.ac_losses.result.p_active, res.ac_losses.result.k_ac       # at the Operating Point
res.iron_losses.copper_stator, res.iron_losses.copper_ac      # DC + AC excess, the excess alone
res.efficiency_maps["me"].data["p_cu_ac"]                     # AC excess over speed and torque
```

## The transient solver (the method of the transient-2d branch)

```python
import torqueforge_transient as tt

sw = tt.transient_rotation(m, speed_rpm=3000)                       # inputs of the model
sw = tt.run_rotation(m.femm_model(), steps_per_60=16, speed_rpm=3000,
                     conductors=tt.conductor_data(magnet_sigma_ms_m=0.67, magnet_segments=2))
```

## Method

**Mesh** (`machine.py`). The faces of the FEMM sketch (the regions of `torqueforge3d.layout.regions_2d`, the same as
the 3D models) are meshed by Netgen with the FEMM mesh sizes of their block labels – without the ring of the
air-gap element (AGE). The two sector edges carry identical nodes. Every AGE ring is split at its middle radius
into a rotor strip and a stator strip, one layer of triangles each, between the Netgen nodes on the AGE arc and a
uniform grid on the middle radius. Rotor and stator share no node.

**Motion.** The rotor stays in its own frame (the drawing). At rotor angle φ the rotor grid node at rotor-frame
angle g lies on the stator grid node g + φ, and the two are identified – with the sign −1 for every crossing of an
antiperiodic sector edge. φ advances in whole grid steps (the grid divides the time step); the start angle of the
rotor is taken care of by an offset of the rotor grid. Exact (A_z is a scalar, the magnetisation turns with the
rotor), no remeshing: one mesh for all time steps, no mesh noise in the ripple, and the eddy-current history stays on
the same nodes (Lagrangian rotor, no motion term).

**Formulation** (`fe2d.py`). Linear triangles in A_z (as FEMM). Per time step the incremental energy

    E(A, v) = Σ ∫ w(|B|) dA − ∫ H_c·B dA − ∫ J_s A dA + c/2 Σ_k ∫_k σ (A − Â − s v_k)² dA

is minimised by Newton's method with a line search on E (as the magnetostatic solvers of `torqueforge3d`); its
matrices are symmetric positive definite. w(b) from the piecewise linear H(b) of the B–H curve (stacking factor,
calibration as FEMM / `torqueforge3d.fem.materials`). The last term is the BDF2 (first step: backward Euler)
discretisation of J = −σ(∂A/∂t − C_k): one unknown v_k per insulated conductor makes its net current zero – the
2D conductor whose currents return over its ends. Conductors: every magnet piece (split into its width segments,
each with its own constraint), every wedge, the sleeve, the shaft and solid iron (one body each; a ring of an
antiperiodic sector has no constraint – its net current vanishes by symmetry). Laminations σ = 0; their losses
come from B(t) with the iron-loss model of TorqueForge.

**Feed** (`solver.py`). Current: the Operating Point currents i_k(t) as in the multistatic rotation. Voltage
(turns excitation): u_k = R·i_k + dψ_k/dt + L_end·di_k/dt with i = C·ξ (star: no zero sequence; delta: three free
currents); the currents are eliminated, which adds a convex rank-≤3 term to the energy, solved exactly with the
Sherman–Morrison–Woodbury formula (the field matrix stays sparse). `voltage_auto` applies the fundamental of the
voltage the Operating Point currents need (found by a current-fed run, from whose steady state the voltage-fed run
starts).

**Steady state.** Whole periods are stepped until the largest period-to-period change of torque, ψ, currents and
eddy-current power is below the tolerance (default 0.2 %). Machines with half-wave symmetry are checked every half
period (ψ and the currents of two halves are opposite) – exact, about half the periods. The result is the last
full period, cyclically aligned to start at the start position (0° el.).

**Time resolution.** BDF2 overestimates the rate of a harmonic resolved by n steps per period (5 steps: +31 %),
converging with the second order. The eddy-current losses contain the slot harmonic seen by the rotor (order Q/p)
and its multiples, so the automatic setting uses ≈ 48 time steps per period of the slot harmonic when eddy currents
are present (SPMSM: losses 1 … 2.5 % above the time-step limit; 24 steps: 6 … 11 %), else 1 step per
output position (then the transient is exactly the multistatic sequence). More steps per position in the settings
reduce the error further (×2 steps: ÷4 error).

**Losses** (`losses.py`). P = ∫J²/σ dV averaged over the last period – the 2D value (`total_2d`). Separately
labelled, `total` adds TorqueForge's analytic end correction of the axial current return (width modes of every
magnet segment / wedge, circumferential orders of the sleeve), taken per harmonic exactly as in the multistatic loss
model but with the transient current density. Axial magnet segments enter only there. Shaft and solid iron: 2D
value, reported as a note of the loss table (TorqueForge has no loss model of their own for them).

## AC losses of the stator winding

`ac_winding.py`, `circuit.py`, `ac_losses.py`. With **AC losses of the stator winding** (card *Rotation solver*,
or `TransientSettings(ac_method=…)` plus a `WindingDetail`) every slot of the model is split into its conductors –
hairpins or round wires (with strands in hand), drawn as the slot fill of the Winding panel (A_Cu = k_Cu·A_slot /
N_slot) – and the skin, proximity and circulating-current losses of the active part are computed:

```python
from torqueforge_transient.ac_winding import detail_from_inputs
wd = detail_from_inputs(m._inp, shape="hairpin")                     # k_Cu, σ(T), R_end of the R_s estimate
sw = tt.run_rotation(m.femm_model(), speed_rpm=20000, winding=wd,
                     settings=tt.TransientSettings(ac_method="iterated"))
sw.transient.ac.p_active, sw.transient.ac.k_ac, sw.transient.ac.by_position()
```

Every conductor carries the current of its turn (equivalent parallel paths: i/(a·strands)); with the paths
**split by radial position** (untransposed) the path currents follow from the circuit (equal path voltages, the
end-winding resistance of the R_s estimate and the end-winding inductance) – circulating currents. Four methods on
the same mesh:

| | method | what it solves | approximation | cost |
|---|---|---|---|---|
| C | `transient` | eddy currents in every conductor in the time stepping, circuit of the paths eliminated exactly (Woodbury) | BDF2 time step (240 steps/period: < 0.1 % for hairpins, +0.6 % for round wire at δ ≈ d) | slowest |
| A | `hybrid` | run without conductor eddy currents, then per conductor the resistance-limited J = −σ(∂A/∂t − mean) | no field reaction (too high once the conductor nears the skin depth), no circulating currents | one run |
| B | `submodel` | the same run, then every slot with its opening in the frequency domain: the change δA of the field by the eddy currents and the current redistribution, δA free on the iron walls (μ_Fe → ∞), 0 at the bore; with the path circuit | δA does not reach iron and air gap | one run + ms per slot and harmonic |
| B+ | `iterated` | B, the run repeated with the slot current densities as sources until the loss changes < 0.1 % (Aitken relaxation, Newton warm start) | none at the fixed point (δA → 0: the coupled solution, conductor eddy currents exact in time) | a few runs |

The stator copper loss of the loss table becomes TorqueForge's DC estimate (end windings included) plus the AC
excess of the active part P_AC − P_DC, with a note naming the method. The mesh in the conductors resolves the skin
depth of the 13th harmonic of f₁ with 2 elements (at least 3 across a conductor); the run without conductor eddy
currents of A/B/B+ has at least 96 time steps per period (harmonics up to the 47th).

Limits: 2D – the end windings carry DC losses only (R_end of the estimate); strands in hand are ideally transposed
(equal currents); hairpins need parallel-sided slots; voltage feed only with C.

## Tests

`tests/test_ac_losses.py` covers the AC losses (Dowell, mesh, methods against C, circulating currents, loss table,
project files, GUI settings). `tests/test_transient.py` is the fast subset (mesh and coupling, static and rotation against FEMM, analytic
cylinder, constraints and energy balance, loss evaluation, project files, voltage feed, GUI hook).

## Limits

* 2D: no end windings (L_end as a lumped inductance in the voltage feed), eddy currents return at infinity
  (the analytic end correction is reported separately).
* Constant speed; the field winding of EESM/HESM is current fed (constant field current).
* The rotor step is a whole multiple of the sliding grid (any start angle, but the time step is fixed per run).
* No hysteresis, no lamination eddy currents in the field (laminations σ = 0, their losses post-processed).
* The mesh is Netgen's, not FEMM's: on the 8 reference machines the static results agree within 0.3 %.
* Runtime: ~0.1 s per time step on a ~15 000-element sector (Pardiso), seconds for a rotation without eddy
  currents, 1 … 2.5 min with eddy currents (SPMSM sector, auto time steps; magnets / magnets and sleeve), several
  minutes for a voltage feed (the currents settle with L/R).

## Stack and licences

Netgen/NGSolve (LGPL-2.1, mesh only), NumPy/SciPy (BSD; assembly, SuperLU fallback), MKL Pardiso via `mkl`
(Intel Simplified Software License; optional, the direct solver of `torqueforge3d.fem.pardiso`), PySide6 (LGPL-3,
GUI). No GPL code; FEMM is not used by the solver (it serves only as reference in the tests).
