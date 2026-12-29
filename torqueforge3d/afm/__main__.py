"""Command line for axial-flux machines.

Examples::

    python -m torqueforge3d.afm sssr --png sssr.png
    python -m torqueforge3d.afm sssr --step sssr.step              # whole machine, without air
    python -m torqueforge3d.afm sssr --step sector.step --step-sector --step-air   # the FEM model
    python -m torqueforge3d.afm double_rotor --set stator_yoke=yoked --solver slices --study rotation
    python -m torqueforge3d.afm multistack --set n_stators=3 --solver both
    python -m torqueforge3d.afm sssr --solver fem3d --mesh fine        # 3D mesh preset (coarse … very_fine)
"""

from __future__ import annotations

import argparse
import json

from .geometry import build_afm
from .params import ALL_PARAMS, MESH3D_KEYS, MESH3D_PRESETS, TOPOLOGIES, check, default_params, mesh3d_preset


def _value(key: str, text: str):
    q = next((q for q in ALL_PARAMS if q.key == key), None)
    if q is None:
        from torqueforge3d.paramcheck import unknown_key_errors

        raise SystemExit(unknown_key_errors({key: text}, ALL_PARAMS)[0])
    try:
        if q.kind == "int":
            return int(text)
        if q.kind == "float":
            return float(text)
    except ValueError:
        raise SystemExit(f"{key}: '{text}' is not a {'whole ' if q.kind == 'int' else ''}number.") from None
    if q.kind == "bool":
        if text.lower() not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
            raise SystemExit(f"{key}: '{text}' is not true or false.")
        return text.lower() in ("1", "true", "yes", "on")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m torqueforge3d.afm", description="Axial-flux machine models")
    ap.add_argument("topology", choices=[t for t, _ in TOPOLOGIES])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="parameters (see afm/params.py)")
    ap.add_argument("--solver", choices=("none", "slices", "fem3d", "hybrid", "both"), default="none")
    ap.add_argument("--study", choices=("static", "rotation", "no_load"), default="static")
    ap.add_argument("--positions", type=int, default=None)
    ap.add_argument("--mesh", choices=tuple(MESH3D_PRESETS), default=None,
                    help="3D mesh preset (default normal; single values: --set mesh3d=… mesh3d_gap_layers=… "
                         "mesh3d_dz=…)")
    ap.add_argument("--png", help="overview figure (axial section, layers)")
    ap.add_argument("--json", help="write the results to this file")
    ap.add_argument("--step", help="write the CAD model as STEP (whole machine, machine parts only)")
    ap.add_argument("--step-sector", action="store_true", help="STEP of the modelled sector instead")
    ap.add_argument("--step-air", action="store_true", help="STEP with the air regions (a model ready for FEM)")
    a = ap.parse_args(argv)
    p = default_params(a.topology)
    if a.mesh:
        p |= MESH3D_PRESETS[a.mesh] | {"mesh3d_quality": a.mesh}
    given = set()
    for item in a.set:
        key, sep, text = item.partition("=")
        if not sep:
            raise SystemExit(f"--set {item}: expected KEY=VALUE.")
        p[key] = _value(key, text)
        given.add(key)
    if given & set(MESH3D_KEYS) and "mesh3d_quality" not in given:  # single mesh values: their preset or custom
        p["mesh3d_quality"] = mesh3d_preset(p)
    if a.solver == "none" and (a.study != "static" or a.positions is not None):
        print("note: --study / --positions take effect with --solver (slices, fem3d, hybrid, both).")
    errors = check(p)
    if errors:
        raise SystemExit("Invalid parameters:\n- " + "\n- ".join(errors))
    m = build_afm(p)
    print(json.dumps(m.summary(), indent=1, ensure_ascii=False))
    if a.png:
        from .views import overview

        overview(m, a.png)
        print("figure:", a.png)
    if a.step:
        from .cad import export_step

        export_step(p, a.step, full=not a.step_sector, air=a.step_air)
        print("STEP:", a.step)
    out = {}
    if a.solver != "none":
        from .study import run_study

        for solver in (("slices", "fem3d") if a.solver == "both" else (a.solver,)):
            r = run_study(p, solver, a.study, positions=a.positions, progress=lambda msg: print(msg, flush=True))
            out[solver] = r.summary()
            print(solver, json.dumps(out[solver], indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"params": p, "model": m.summary(), "results": out}, fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
