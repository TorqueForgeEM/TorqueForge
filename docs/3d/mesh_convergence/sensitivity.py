"""Which mesh value drives the torque ripple? Starting from ``very_fine``, one of the three mesh values at a time is
set to its ``extra_fine`` value (open circuit, cogging torque – the most mesh-sensitive waveform).

    uv run --group 3d python docs/3d/mesh_convergence/sensitivity.py            # every missing run

Writes ``data/<machine>_vf+<key>_no_load.json`` in the format of ``run_study.py``.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import run_study as rs

VARIANTS = {"afm": ("mesh3d", "mesh3d_gap_layers", "mesh3d_dz"),
            "tfm": ("mesh3d", "mesh3d_gap_layers", "mesh3d_dr")}


def run(machine: str, key: str, study: str = "no_load") -> None:
    out = rs.DATA / f"{machine}_vf+{key}_{study}.json"
    if out.exists():
        return
    levels = rs.AFM_LEVELS if machine == "afm" else rs.TFM_LEVELS
    p = (rs.afm_params if machine == "afm" else rs.tfm_params)("very_fine")
    p |= {key: levels["extra_fine"][key], "mesh3d_quality": "custom"}
    t0 = time.time()
    if machine == "afm":
        from torqueforge3d.afm.study import run_study

        r = run_study(p, "fem3d", study, positions=rs.AFM_POSITIONS)
        res = {"theta_el": (r.p * (np.asarray(r.angles) - r.angles[0])).tolist(),
               "torque": np.asarray(r.torque).tolist(), "prisms": r.info.get("prisms"), "ndof": r.info.get("ndof")}
    else:
        from torqueforge3d.tfm.study import _prisms, run_rotation

        r = run_rotation(p, current=0.0 if study == "no_load" else None, positions=rs.TFM_POSITIONS)
        res = {"theta_el": np.asarray(r.theta).tolist(), "torque": np.asarray(r.torque).tolist(),
               "prisms": _prisms(p, {})}
    mesh_keys = VARIANTS[machine]
    res |= {"machine": machine, "level": f"vf+{key}", "study": study, "mesh": {k: p[k] for k in mesh_keys},
            "seconds": time.time() - t0}
    out.write_text(json.dumps(res, indent=1))
    print(f"{machine} vf+{key:18s} pk-pk {np.ptp(res['torque']):8.4f} Nm  {res['seconds']:7.1f} s  "
          f"prisms {res['prisms']}", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["tfm", "afm"]:
        for k in VARIANTS[m]:
            run(m, k)
