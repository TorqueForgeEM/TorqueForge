"""Command line: build the 3D model of a machine type or a project and export it.

    uv run python -m torqueforge3d ipmsm_v --rotor-length 110 --png ipmsm_v.png --step ipmsm_v.step
    uv run python -m torqueforge3d --project my_machine.tqf --rotor-length 110 --offset 5 --png out.png
"""

from __future__ import annotations

import argparse
import sys
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m torqueforge3d", description=__doc__.splitlines()[0])
    ap.add_argument("type_id", nargs="?", default="ipmsm_v", help="machine type (default ipmsm_v)")
    ap.add_argument("--project", help="TorqueForge project (.tqf) instead of a machine type with default values")
    ap.add_argument("--full", action="store_true", help="full machine instead of the smallest symmetric sector")
    ap.add_argument("--stator-length", type=float, help="stator length [mm] (default: stack length)")
    ap.add_argument("--rotor-length", type=float, help="rotor length [mm] (default: stator length)")
    ap.add_argument("--offset", type=float, default=0.0, help="axial shift of the rotor centre [mm]")
    ap.add_argument("--end-space", type=float, help="air beyond the longest part [mm] (default 20 %% of R_out)")
    ap.add_argument("--half", action="store_true", help="axially half model (z >= 0)")
    ap.add_argument("--step", help="write the CAD model as STEP")
    ap.add_argument("--step-parts", action="store_true",
                    help="STEP without the air regions (only iron, magnets, coil sides, ...)")
    ap.add_argument("--png", help="write a picture (3D view and axial section)")
    ap.add_argument("--sectors", default="1", help="sectors in the picture: a number or 'all'")
    ap.add_argument("--mesh", type=float, metavar="MAXH",
                    help="also mesh the CAD model with tetrahedra (max. element size [mm], about 5 for thin pockets)")
    ap.add_argument("--solve", action="store_true", help="3D magnetostatic FEM (prism mesh, NGSolve)")
    ap.add_argument("--compare-2d", action="store_true",
                    help="with --solve: also the 2.5D model on the same mesh (= 2D) and the ratio 3D / 2D")
    ap.add_argument("--mesh-scale", type=float, default=1.5, help="FEM: cross-section element sizes × this factor")
    ap.add_argument("--dz-end", type=float, default=1.5, help="FEM: layer thickness at the stack ends [mm]")
    ap.add_argument("--anisotropic", action="store_true", help="FEM: laminated iron anisotropic along the stack")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (ValueError, RuntimeError, OSError) as e:  # bad input, failed mesh: a message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    from torqueforge.api import Model, load

    from . import build_model3d

    if a.project:  # an axial- / transverse-flux project: not silently the radial machine stored with it
        from torqueforge.core import machine_class
        from torqueforge.project import load as load_project

        kind = machine_class(load_project(a.project, with_results=False).inputs)
        if kind != "radial":
            article = "an" if kind == "axial" else "a"
            raise ValueError(f"{a.project} holds {article} {kind}-flux machine; this command builds radial-flux "
                             f"machines – use python -m torqueforge3d.{'afm' if kind == 'axial' else 'tfm'} or the 3D window.")
    m = load(a.project) if a.project else Model(a.type_id)
    if a.full:
        m.set_femm(extent="full")
    m3 = build_model3d(m.femm_model(), stator_length=a.stator_length, rotor_length=a.rotor_length,
                       rotor_offset=a.offset, end_space=a.end_space, half=a.half)
    print(f"{m.type_id}: {m3.summary()}")
    if a.png:
        m3.preview(a.png, sectors=a.sectors if a.sectors == "all" else int(a.sectors))
        print(f"picture: {a.png}")
    if a.step or a.mesh:
        t0 = time.time()
        shape = m3.shape
        print(f"CAD model: {len(shape.solids)} solids, {shape.mass / 1000:.2f} cm³ ({time.time() - t0:.1f} s)")
    if a.step:
        m3.write_step(a.step, air=not a.step_parts)
        print(f"STEP: {a.step}")
    if a.mesh is not None:
        from .fem.mesh import check_mesh_args

        check_mesh_args(maxh=a.mesh)
        t0 = time.time()
        mesh = m3.geometry().GenerateMesh(maxh=a.mesh)
        print(f"mesh: {mesh.ne} tetrahedra, {len(mesh.Points())} nodes ({time.time() - t0:.1f} s)")
    if a.solve:
        _solve(m3, a)
    return 0


def _solve(m3, a) -> None:
    import numpy as np

    from .fem.mesh import build_prism_mesh, check_mesh_args
    from .fem.solver import solve

    check_mesh_args(mesh_scale=a.mesh_scale, dz_end=a.dz_end)

    def run(model):
        ax = model.axial
        flat = ax.end_space == 0 and ax.rotor_length == ax.stator_length and not ax.rotor_offset
        pm = build_prism_mesh(model, mesh_scale=a.mesh_scale, dz_max=ax.stator_length if flat else 10.0,
                              dz_end=a.dz_end)
        sol = solve(model, pm, anisotropic=a.anisotropic)
        psi = sol.flux_linkage()
        return {"T": sol.torque(), "psi": psi, "psi_dq": float(np.sqrt(2 / 3 * np.sum(psi**2))),
                "psi_f": sol.field_flux_linkage(), "ndof": sol.ndof, "s": sol.seconds}

    r = run(m3)
    pf = f", field winding {r['psi_f']:.5f} Wb" if r["psi_f"] is not None else ""
    print(f"3D FEM: torque {r['T']:.3f} Nm, flux linkage A/B/C {np.round(r['psi'], 5)} Wb (|psi_dq| "
          f"{r['psi_dq']:.5f} Wb){pf}; {r['ndof']} unknowns, {r['s']:.1f} s")
    if a.compare_2d:
        from . import build_model3d

        b = run(build_model3d(m3.model2d, stator_length=m3.axial.stator_length, end_space=0.0))
        print(f"2.5D (= 2D): torque {b['T']:.3f} Nm, |psi_dq| {b['psi_dq']:.5f} Wb -> 3D / 2D: torque "
              f"{r['T'] / b['T'] if abs(b['T']) > 1e-9 else float('nan'):.4f}, flux linkage "
              f"{r['psi_dq'] / b['psi_dq']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
