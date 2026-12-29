# Mesh convergence of the 3D models – torque waveform (AFM and TFM)

Study with the public study functions of the program. Scripts and
raw data in [mesh_convergence/](mesh_convergence/):

    uv run --group 3d python docs/3d/mesh_convergence/run_study.py all      # every missing run (≈ 6 h)
    uv run --group 3d python docs/3d/mesh_convergence/sensitivity.py        # one mesh value at a time (≈ 1.7 h)
    uv run --group 3d python docs/3d/mesh_convergence/analyse.py            # figures, summary.json, tables

Earlier checks compared one rotor position (mean torque, ψ). This study looks at **the whole torque waveform**: the
mean, the peak-to-peak ripple, the deviation position by position and the harmonics, at load and at open circuit
(cogging torque).

## Set-up

| | AFM | TFM |
|---|---|---|
| machine | default `sssr` (single-sided stator, single rotor), 24 slots / 20 poles | default IS-UI-SM, p = 40 |
| at load | rated current, γ = 0 (`run_study(p, "fem3d", "rotation")`) | rated current (`run_rotation(p)`) |
| open circuit | `run_study(p, "fem3d", "no_load")` | `run_rotation(p, current=0.0)` |
| positions | 72 over 180° el. (2.5° el. steps, 12 per cogging period); the winding symmetry solves 24 of them | 36 over 180° el. (5° el.), shown over one period |
| mesh values | h (element size on the disc), gap layers, dz (largest axial prism height) | h (element size on the cylinder), gap layers, dr (largest radial prism height) |

Levels: the four GUI presets and a finer reference level **extra fine** beyond them (custom values). Every quantity
is compared with extra fine.

| level | AFM h / layers / dz [mm] | AFM prisms | AFM time ¹ | TFM h / layers / dr [mm] | TFM prisms | TFM time ¹ |
|---|---|---|---|---|---|---|
| coarse | 5 / 1 / 6 | 108 k | 98 s | 1.2 / 1 / 2.0 | 27 k | 22 s |
| normal (default) | 3 / 2 / 4 | 143 k | 143 s | 0.8 / 2 / 1.0 | 50 k | 47 s |
| fine | 2 / 3 / 3 | 225 k | 344 s | 0.55 / 3 / 0.7 | 110 k | 163 s |
| very fine | 1.5 / 4 / 2 | 406 k | 807 s | 0.4 / 4 / 0.5 | 235 k | 661 s |
| extra fine (ref.) | 1.1 / 5 / 1.5 | 853 k | 2916 s | 0.3 / 5 / 0.35 | 581 k | 3908 s |

¹ whole rotation at load on this workstation (parallel processes as the GUI chooses them).

Measures (`analyse.py`): mean T̄, peak-to-peak ΔT, **waveform error** e = RMS(T − T_ref) over all positions
(relative to |T̄_ref| at load, to ΔT_ref at open circuit) and the amplitudes of the torque harmonics.

Both studies rebuild the positions they do not solve from the winding symmetry, so every waveform is exactly periodic
in 60° el. – only the orders 6, 12, 18, … exist, whatever the mesh. The mesh error therefore never shows up as
"wrong" orders; it changes the amplitudes of the 6k orders and, from one position to the next, the single values
(mesh noise: each position is meshed on its own).

## AFM

![AFM waveforms](mesh_convergence/figures/afm_waveforms.png)
![AFM deviation](mesh_convergence/figures/afm_deviation.png)

| at load | prisms | T̄ [Nm] | ΔT [Nm] | ΔT̄ | ΔΔT | e | 6th [Nm] | 12th [Nm] |
|---|---|---|---|---|---|---|---|---|
| coarse | 108 k | 32.80 | 5.58 | −0.2 % | +37 % | 1.6 % | 0.313 | 2.52 |
| normal | 143 k | 33.01 | 5.03 | +0.4 % | +24 % | 1.4 % | 0.329 | 2.40 |
| fine | 225 k | 33.10 | 4.87 | +0.7 % | +20 % | 1.2 % | 0.341 | 2.24 |
| very fine | 406 k | 32.91 | 4.48 | +0.2 % | +10 % | 0.4 % | 0.329 | 2.00 |
| extra fine | 853 k | 32.86 | 4.07 | – | – | – | 0.318 | 1.83 |

| open circuit | prisms | ΔT [Nm] | ΔΔT | e (of ΔT_ref) | 12th [Nm] | Δ 12th |
|---|---|---|---|---|---|---|
| coarse | 108 k | 4.81 | +54 % | 17 % | 2.23 | +45 % |
| normal | 143 k | 4.36 | +40 % | 14 % | 2.12 | +38 % |
| fine | 225 k | 4.11 | +32 % | 10 % | 1.96 | +28 % |
| very fine | 406 k | 3.53 | +13 % | 4.0 % | 1.69 | +10 % |
| extra fine | 853 k | 3.12 | – | – | 1.53 | – |

![AFM convergence](mesh_convergence/figures/afm_convergence.png)
![AFM harmonics](mesh_convergence/figures/afm_harmonics.png)

* **Mean torque: converged from coarse on** – within 0.7 % of the reference at every level (no trend, the mesh noise
  of single positions averages out).
* **Torque ripple: not converged**, not even at extra fine. The ripple of this machine is the cogging order 12
  (24 slots / 20 poles: LCM = 120 per revolution, 12 per electrical period); its amplitude falls steadily with the mesh
  (2.23 → 1.53 Nm at open circuit) and does not level out. The shape of the curve is right at every level (phase of the
  12th order the same, see the deviation plot: a scaled copy of the waveform); only its amplitude is too large.
  A fit a + c·h^p through fine, very fine and extra fine (h ∝ prisms^−1/3) puts the limit at about ΔT ≈ 2.7 Nm open
  circuit (12th order ≈ 1.4 Nm) – extra fine still ≈ 15 % above, normal ≈ 60 % above. An estimate, not a converged value.
* The 6th order at load (the interaction of the current with the field harmonics, 0.32 Nm) is converged within
  ±7 % at every level.
* At load the ripple is the cogging torque plus the 6th order; its error is the cogging error (ΔΔT +24 % at normal).

**Which mesh value matters** (`sensitivity.py`, open circuit: very fine with one value set to its extra-fine value):

| open circuit | prisms | time | ΔT [Nm] | e (of ΔT_ref) | 12th [Nm] | share of the step very fine → extra fine (12th) |
|---|---|---|---|---|---|---|
| very fine | 406 k | 762 s | 3.53 | 4.0 % | 1.691 | – |
| + h 1.5 → 1.1 mm | 620 k | 1427 s | 3.28 | 1.8 % | 1.612 | 50 % |
| + dz 2 → 1.5 mm | 545 k | 1444 s | 3.36 | 2.5 % | 1.615 | 48 % |
| + gap layers 4 → 5 | 418 k | 801 s | 3.52 | 3.9 % | 1.688 | 2 % |
| extra fine (all three) | 853 k | 2772 s | 3.12 | – | 1.534 | 100 % |

The element size in the plane of the disc and the axial prism height each give half of the change, and the two add up;
more prism layers across the air gap change nothing (four are enough). The cogging torque of the AFM is set by how
finely the slot openings and the magnet edges are resolved, in the plane (h) as well as along the axis (dz in the
shoes and magnets), not by the air gap.

## TFM

![TFM waveforms](mesh_convergence/figures/tfm_waveforms.png)
![TFM deviation](mesh_convergence/figures/tfm_deviation.png)

| at load | prisms | T̄ [Nm] | ΔT [Nm] | ΔT̄ | ΔΔT | e | 6th [Nm] | 12th [Nm] |
|---|---|---|---|---|---|---|---|---|
| coarse | 27 k | 42.47 | 8.39 | +6.0 % | +25 % | 6.3 % | 4.16 | 0.28 |
| normal | 50 k | 40.80 | 6.99 | +1.9 % | +4.5 % | 2.0 % | 3.42 | 0.42 |
| fine | 110 k | 40.41 | 6.81 | +0.9 % | +1.8 % | 1.0 % | 3.40 | 0.35 |
| very fine | 235 k | 40.19 | 7.07 | +0.4 % | +5.7 % | 0.4 % | 3.39 | 0.23 |
| extra fine | 581 k | 40.05 | 6.69 | – | – | – | 3.37 | 0.24 |

| open circuit | prisms | ΔT [Nm] | ΔΔT | e (of ΔT_ref) | 6th [Nm] | Δ 6th |
|---|---|---|---|---|---|---|
| coarse | 27 k | 3.53 | +118 % | 45 % | 1.82 | +110 % |
| normal | 50 k | 2.32 | +44 % | 11 % | 0.98 | +14 % |
| fine | 110 k | 1.82 | +13 % | 9.0 % | 0.92 | +6 % |
| very fine | 235 k | 1.94 | +20 % | 6.2 % | 0.89 | +3 % |
| extra fine | 581 k | 1.62 | – | – | 0.87 | – |

![TFM convergence](mesh_convergence/figures/tfm_convergence.png)
![TFM harmonics](mesh_convergence/figures/tfm_harmonics.png)

* **Mean torque: converges monotonically** (+1.9 % normal, +0.9 % fine, +0.4 % very fine); extrapolated limit about
  39.9 Nm, i.e. extra fine is within ≈ 0.4 %. Coarse is 6 % off – not for results.
* **Ripple, the 6th order** (the dominant order at load and at open circuit) converges as well: within 1.5 % at load from
  normal on, at open circuit +14 / +6 / +3 % (normal / fine / very fine).
* **Peak-to-peak ΔT does not converge monotonically** (very fine further off than fine). The reason is the mesh noise
  of single positions: the deviation from the reference alternates from one position to the next (a zigzag with 10° el.,
  the Nyquist order 36 of the 5° steps) by ±0.1–0.2 Nm – each position is meshed on its own, including the reference.
  A peak-to-peak value picks the two worst positions; the harmonic amplitudes average over all of them.
  For the TFM, read the ripple from the 6th (12th) order, not from max − min.
* Cogging torque: shape and amplitude from normal on (6th order); the flat tops of the curve (the higher orders, 0.1 Nm)
  are within the mesh noise up to very fine.

**Which mesh value matters** (open circuit, very fine with one value set to its extra-fine value):

| open circuit | prisms | time | ΔT [Nm] | e (of ΔT_ref) | 6th [Nm] |
|---|---|---|---|---|---|
| very fine | 235 k | 352 s | 1.94 | 6.2 % | 0.895 |
| + h 0.4 → 0.3 mm | 387 k | 850 s | 1.70 | 2.0 % | 0.909 |
| + dr 0.5 → 0.35 mm | 348 k | 745 s | 1.84 | 5.6 % | 0.855 |
| + gap layers 4 → 5 | 239 k | 368 s | 1.93 | 6.1 % | 0.888 |
| extra fine (all three) | 581 k | 2011 s | 1.62 | – | 0.865 |

The element size on the cylinder surface (h) removes most of the position-to-position mesh noise (waveform error
6.2 → 2.0 %, ΔT close to the reference). The radial prism height (dr) moves the amplitude of the 6th order (by −4 %,
past the reference; h alone moves it +2 %: the two effects partly cancel, so the 6th order is only good to a few % at
any of these levels). The gap layers change nothing, as for the AFM.

## Conclusions and recommendation

| quantity | AFM (sssr) | TFM (IS-UI-SM) |
|---|---|---|
| mean torque (≤ 1 %) | from **coarse** | from **fine** (normal +1.9 %) |
| ripple / cogging torque, dominant order (≤ 10 %) | **very fine** (+10 %); still falling at extra fine | from **fine** (6th order +6 %); normal +14 % |
| peak-to-peak ripple | over-estimated: normal +40 %, very fine +13 % (open circuit) | mesh noise ±0.1–0.2 Nm per position; use the harmonics |
| whole waveform, e ≤ 2 % at load | from **coarse** (1.6 %) | from **normal** (2.0 %) |

* **Normal** (default) is right for mean torque, flux linkages, flux maps and efficiency of both machines.
* **AFM torque ripple and cogging torque**: the default overestimates the cogging torque of the default machine by about
  40 % (ΔT) – no preset gives a converged cogging torque. Use *very fine* for trends and comparisons of designs (the
  error is systematic: same shape, a factor on the amplitude, similar for similar designs) and extra fine (custom
  h = 1.1 mm, 5 gap layers, dz = 1.5 mm, ≈ 45 min per rotation) for an absolute number; even then about 15 % above the
  extrapolated value. Refine h and dz together; more gap layers cost time and change nothing.
* **TFM torque ripple**: *fine* (6th order within 6 %, 3× the time of normal); take ripple values from the harmonics.
  For a smooth waveform (single position values, ΔT) refine h on the cylinder surface first.
* **Gap layers**: in neither machine does a fifth layer change the torque waveform – the presets' 2–4 layers are enough
  at their element sizes.
* The mesh noise of single positions (each position meshed on its own) is the floor of the 3D torque ripple: AFM
  0.1–0.4 % of T̄ (see [AFM.md](AFM.md)), TFM ±0.1–0.2 Nm (0.3–0.5 %). A sliding interface instead of remeshing per
  position would remove it (not part of this study).
