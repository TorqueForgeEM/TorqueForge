"""Mesh convergence of the 3D models (AFM and TFM): the whole torque waveform, not only the mean torque.

Every run: the default machine of its class, the 3D model (NGSolve) at one mesh level, a rotation at load and an
open circuit (cogging torque) over half an electrical period – the torque at every rotor position, the flux linkage,
mesh size, unknowns and run time are written to ``data/<machine>_<level>_<study>.json``.

    uv run --group 3d python docs/3d/mesh_convergence/run_study.py afm normal rotation
    uv run --group 3d python docs/3d/mesh_convergence/run_study.py all          # every run that is missing

The levels are the presets of the GUI (coarse … very_fine) and a finer reference level ``extra_fine`` beyond them
(not a preset; set through the single mesh values). No change of the software: the public study functions only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# AFM: element size on the disc [mm], prism layers across the gap, largest axial prism height [mm]
AFM_LEVELS = {"coarse": None, "normal": None, "fine": None, "very_fine": None,
              "extra_fine": {"mesh3d": 1.1, "mesh3d_gap_layers": 5, "mesh3d_dz": 1.5}}
# TFM: element size on the cylinder surface [mm], prism layers across the gap, largest radial prism height [mm]
TFM_LEVELS = {"coarse": None, "normal": None, "fine": None, "very_fine": None,
              "extra_fine": {"mesh3d": 0.3, "mesh3d_gap_layers": 5, "mesh3d_dr": 0.35}}
AFM_POSITIONS = 72  # over 180° el.: 2.5° el. steps, 12 per cogging period (30° el. for 24 slots / 20 poles)
TFM_POSITIONS = 36  # over 180° el.: 5° el. steps


def afm_params(level: str) -> dict:
    from torqueforge3d.afm.params import MESH3D_PRESETS, default_params

    p = default_params("sssr")
    p |= (MESH3D_PRESETS[level] | {"mesh3d_quality": level}) if AFM_LEVELS[level] is None else (
        AFM_LEVELS[level] | {"mesh3d_quality": "custom"})
    return p


def tfm_params(level: str) -> dict:
    from torqueforge3d.tfm.params import MESH3D_PRESETS, default_params

    p = default_params()
    p |= (MESH3D_PRESETS[level] | {"mesh3d_quality": level}) if TFM_LEVELS[level] is None else (
        TFM_LEVELS[level] | {"mesh3d_quality": "custom"})
    return p


def run_afm(level: str, study: str) -> dict:
    from torqueforge3d.afm.study import run_study

    p = afm_params(level)
    t0 = time.time()
    r = run_study(p, "fem3d", study, positions=AFM_POSITIONS)
    return {"machine": "afm", "level": level, "study": study, "mesh": {k: p[k] for k in
                                                                        ("mesh3d", "mesh3d_gap_layers", "mesh3d_dz")},
            "theta_el": (r.p * (np.asarray(r.angles) - r.angles[0])).tolist(), "torque": np.asarray(r.torque).tolist(),
            "psi_abc": np.asarray(r.psi).tolist(), "current": float(p["current"]) if study == "rotation" else 0.0,
            "ndof": r.info.get("ndof"), "prisms": r.info.get("prisms"), "processes": r.info.get("processes"),
            "positions_solved": r.info.get("positions_solved"), "seconds": time.time() - t0}


def run_tfm(level: str, study: str) -> dict:
    from torqueforge3d.tfm.study import _prisms, run_rotation

    p = tfm_params(level)
    cur = None if study == "rotation" else 0.0
    t0 = time.time()
    r = run_rotation(p, current=cur, positions=TFM_POSITIONS)
    return {"machine": "tfm", "level": level, "study": study, "mesh": {k: p[k] for k in
                                                                        ("mesh3d", "mesh3d_gap_layers", "mesh3d_dr")},
            "theta_el": np.asarray(r.theta).tolist(), "torque": np.asarray(r.torque).tolist(),
            "torque1": np.asarray(r.torque1).tolist(), "psi1": np.asarray(r.psi1).tolist(),
            "current": float(p["current"]) if cur is None else 0.0, "prisms": _prisms(p, {}),
            "seconds": time.time() - t0, "info": {k: v for k, v in r.info.items() if isinstance(v, int | float)}}


def run(machine: str, level: str, study: str) -> Path:
    DATA.mkdir(exist_ok=True)
    out = DATA / f"{machine}_{level}_{study}.json"
    res = (run_afm if machine == "afm" else run_tfm)(level, study)
    out.write_text(json.dumps(res, indent=1))
    print(f"{machine} {level:10s} {study:8s} mean {np.mean(res['torque']):9.4f} Nm  pk-pk {np.ptp(res['torque']):8.4f} "
          f"Nm  {res['seconds']:7.1f} s  prisms {res.get('prisms')}", flush=True)
    return out


def main(argv: list[str]) -> None:
    if argv and argv[0] == "all":
        machines = argv[1:] or ["afm", "tfm"]
        for machine in machines:
            levels = AFM_LEVELS if machine == "afm" else TFM_LEVELS
            for level in levels:
                for study in ("rotation", "no_load"):
                    if not (DATA / f"{machine}_{level}_{study}.json").exists():
                        run(machine, level, study)
        return
    machine, level, study = argv
    run(machine, level, study)


if __name__ == "__main__":
    main(sys.argv[1:])
