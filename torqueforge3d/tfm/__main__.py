"""Command line of the TFM models.

    python -m torqueforge3d.tfm is_ui --overview tfm.png
    python -m torqueforge3d.tfm is_ui --static 90 --current -17.5
    python -m torqueforge3d.tfm os_cp --rotation --positions 12 [--mesh coarse|normal|fine|very_fine]

The first argument is a reference machine (``is_ui``, ``os_ui``, ``is_cp``, ``os_cp``: Kaiser et al. 2023, current for
10 A/mm²) or a JSON file with parameters (missing ones: the defaults).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .params import MESH3D_PRESETS, PAPER_TABLE, default_params, template


def load(arg: str) -> dict:
    if arg in PAPER_TABLE:
        return template(arg)
    data = json.loads(Path(arg).read_text())
    p = default_params(data.get("core"), data.get("stator_side"))
    p.update(data)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m torqueforge3d.tfm")
    ap.add_argument("machine")
    ap.add_argument("--overview", metavar="PNG")
    ap.add_argument("--static", type=float, metavar="THETA_EL")
    ap.add_argument("--current", type=float)
    ap.add_argument("--rotation", action="store_true")
    ap.add_argument("--positions", type=int, default=None, help="rotor positions over 180° el. (default: the "
                    "machine's, 12)")
    ap.add_argument("--mesh", default=None, choices=(*MESH3D_PRESETS, "custom"))
    ap.add_argument("--linear", action="store_true")
    a = ap.parse_args()
    p = load(a.machine)
    if a.mesh:
        p["mesh3d_quality"] = a.mesh
        p |= MESH3D_PRESETS.get(a.mesh, {})
    from .study import validate

    try:
        validate(p)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.overview:
        from .views import overview

        overview(p, a.overview)
        print(f"written {a.overview}")
    from .geometry import build_tfm

    print(build_tfm(p).summary())
    if a.static is not None:
        from .fem3d import solve_position

        cur = p["current"] if a.current is None else a.current
        s = solve_position(p, a.static, cur, nonlinear=not a.linear)
        print(json.dumps(s.summary(), indent=1))
    if a.rotation:
        from .study import compare_paper, run_rotation

        r = run_rotation(p, positions=a.positions, current=a.current, nonlinear=not a.linear,
                         progress=lambda k, n, txt: print(f"  {k}/{n} {txt}", flush=True))
        for k, v in r.metrics().items():
            print(f"  {k:20s} {v:.5g}")
        for name, x, y in compare_paper(r):
            print(f"  {name:24s} {x:9.3f}  Table II {y:9.3f}  ({(x / y - 1) * 100:+.1f} %)")


if __name__ == "__main__":
    main()
