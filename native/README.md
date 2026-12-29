# Own 2D field solver (`tfcore.dll`)

TorqueForge can solve its 2D field problems with its own solver (the default) or with FEMM 5 (FEMM tab › *Field
solver*; input `field_solver`: `own` / `femm`). Both get the same model and the same mesh; `torqueforge/femm/own/session.py` offers the
FEMM commands the program uses, so everything above it is shared.

| Part | Origin | Licence |
|---|---|---|
| `solver.cpp`, `mesh_api.cpp`, `iron3d.cpp` | written for TorqueForge | as TorqueForge (`LICENSE`) |
| `tangle/` | FEMM's mesher (femm-oct), numbers read with `std::from_chars`, air-gap rings renumbered with the nodes | MIT, `tangle/LICENSE` |
| `torqueforge/femm/own/matlib.dat` | nine blocks of FEMM's material library, used only without FEMM | distributed with FEMM |

FEMM's field solvers (`solvers/`) are GPL. **Nothing of them was used or read, and nothing of them may be copied here.**

## Method

- First-order triangles for A; B–H curves as cubic splines; Newton with a line search on the energy.
- Direct solution: multifrontal Cholesky on a nested-dissection order. The nodes of the air gap come last, so one
  order serves all rotor positions, currents and threads.
- The factorisation is in single precision and only gives the direction of a step. Residual, line search and convergence
  are in double precision: the result does not depend on it. If a direction fails, it is repeated in double precision.
- Iterations start from the most similar known solution, or from zero.
- Converged: relative step < 1e-6 **and** relative residual < 1e-9.
- Not supported (clear error): axisymmetric and time-harmonic problems, anisotropic materials, circuits.

## 3D models (`iron3d.cpp`)

The 3D models (NGSolve, MKL Pardiso) use the library for the iron part of their Newton iteration, whatever the 2D field solver
is: `torqueforge3d/fem/newton.py`, described with its measurements in `docs/3d/AFM.md`, *Speed of the 3D model*. Tests:
`tests/test_3d_newton.py`.

## Build

`sh native/build.sh` writes `torqueforge/femm/own/tfcore.dll` (AVX2). The compiler is `ziglang` (PyPI, MIT) in `.tools/cc`;
it is only a build tool and is not shipped. `SOLVER_ONLY=1` keeps the object files of the mesher.

Tests: `tests/test_own_solver.py`.

## Measured (2026-12-25, Intel i7-14700, 20 parallel solutions, whole run of the program)

| Machine | Analyses | FEMM 5 | Own | Factor |
|---|---|---|---|---|
| `ipmsm_v` | static, efficiency map (1657 solutions) | 116.0 s | 11.1 s | 10.5 |
| `eesm` | static, rotation, open circuit, flux map | 46.4 s | 5.2 s | 8.9 |
| `double_eesm` | static, rotation | 27.2 s | 4.2 s | 6.5 |
| `outer_ipmsm_v` | static, rotation, open circuit | 12.6 s | 2.0 s | 6.3 |
| `hesm_spoke` | static, rotation | 8.5 s | 1.4 s | 6.1 |
| `synrm` | static, rotation, torque–speed | 15.0 s | 2.6 s | 5.8 |
| `spmsm` | static, demagnetisation | 9.1 s | 3.6 s | 2.5 |
| `spmsm` | static, mechanics (mostly the stress calculation) | 9.1 s | 6.8 s | 1.3 |

Agreement: against FEMM at precision 1e-12 the largest difference of B in any element was 0.05 mT and of the torque 1e-9 Nm
(rotations of `hesm_spoke` and `outer_ipmsm_v`). At FEMM's default 1e-8 single small elements of FEMM's own solution are off by up
to 0.2 T, torques by 1e-5 Nm. The results tables of the reference models (`tests/reference/baseline`) are reproduced in 308 of 309
rows; the other is a mean no-load torque that is zero in theory (0.139 against 0.144 mNm).
