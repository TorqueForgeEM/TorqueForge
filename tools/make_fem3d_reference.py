"""2D FEMM reference data for the tests of the 3D FEM solver.

For every machine type of the tests (:data:`CASES`, each with its default inputs) this script solves
the 2D FEMM model of ``torqueforge.api.Model`` and writes one JSON file ``<out>/<type_id>.json``. The 3D solver
rebuilds exactly the same machine from the stored inputs (``Model.from_inputs(inputs).femm_model()``), extrudes it
(rotor length = stator length, no end space, B·n = 0 on the end planes) and has to reproduce the stored numbers.

FEMM settings of every case: smallest symmetric sector (the default ``model_extent``), mesh quality ``"fine"``,
the default rotor start position (``rotor_start_angle`` = 0° mech.).

Load variants (:data:`VARIANTS`):

* ``open_circuit`` – (a) no stator current (``phase_current`` = 0); EESM / HESM keep their field current.
* ``rated`` – (b) the default operating point: rated current ``phase_current`` at the default current angle.
* ``rated_linear`` – (c) as (b) with linear iron: stator and rotor lamination ``"linear"`` with μr = 1000 and
  stacking factor 1 (so the iron is exactly μr = 1000, no lamination homogenisation). The shaft of every case is
  non-magnetic and the magnets are linear, so this variant is completely linear.
* ``rated_gamma45``, ``rated_gamma45_linear`` – reluctance rotors only (SynRM, IPM V, double IPM V;
  :data:`CASE_EXTRA_VARIANTS`): as (b) and (c) at the current angle γ = 45° el. The default γ = 0 puts the whole
  current on the q-axis, where the reluctance torque vanishes: the SynRM would check no torque at all (its open
  circuit is field-free), and with linear iron the unsaturated bridges of the IPM rotors short-circuit most of the
  magnet flux (ψ_d ≈ 0.01 Wb instead of 0.16 Wb), so (c) has only a few Nm left.

Analyses of every variant:

* ``static`` – one position: torque, flux linkages ψ_abc, field flux linkage (EESM / HESM), air-gap field
  (angle, B_r, B_t at the centre radius of the first air-gap element).
* ``rotation`` – 1/6 electrical period (60° el., end point excluded) with :data:`ROTATION_STEPS_PER_60` positions,
  the stator currents advancing with the rotor: rotor angles, torque, ψ_abc, phase currents, ψ_d, ψ_q.

Besides the inputs and results every variant stores ``femm_model``: what the 3D side needs to evaluate the same
quantities in the same way (symmetry, stack length, turns per coil side, parallel paths, coil sides with their
areas and current densities, AGE radii, materials with the B–H curves).

Run (FEMM 5 must be installed; it runs hidden)::

    .venv/Scripts/python.exe -m tools.make_fem3d_reference [--cases spmsm eesm] [--out tests/data/fem3d]
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CASES = ("spmsm", "ipmsm_v", "synrm", "eesm", "hesm_v", "outer_spmsm", "double_ipmsm_v", "spmsm_halbach")
VARIANTS = {
    "open_circuit": "(a) open circuit: phase_current = 0 (stator currents zero); a field winding (EESM, HESM) keeps "
                    "its field current",
    "rated": "(b) default operating point: rated phase_current (peak) at the default current angle, nonlinear iron "
             "(B–H curve of the lamination grade, with its stacking factor)",
    "rated_linear": "(c) as (b) with linear iron: stator and rotor lamination 'linear', mu_r = 1000, stacking "
                    "factor 1 (the whole model is linear)",
    "rated_gamma45": "(b') as (b) at the current angle gamma = 45 deg el. (reluctance rotors: the default gamma = 0 "
                     "gives no reluctance torque)",
    "rated_gamma45_linear": "(c') as (c) at the current angle gamma = 45 deg el.",
}
BASE_VARIANTS = ("open_circuit", "rated", "rated_linear")  # every case
CASE_EXTRA_VARIANTS = {t: ("rated_gamma45", "rated_gamma45_linear") for t in ("synrm", "ipmsm_v", "double_ipmsm_v")}
GAMMA_EXTRA = 45.0  # current angle of the *_gamma45 variants [deg el.]
MESH_QUALITY = "fine"
ROTATION_SPAN = "sixth"  # 60° el.
ROTATION_STEPS_PER_60 = 8
LINEAR_MU_R = 1000.0
SCHEMA_VERSION = 1
DEFAULT_OUT = Path("tests") / "data" / "fem3d"

PSI_FORMULA = (
    "psi_X = repeats * turns_per_side / parallel_paths * sum over the coil-side groups g of phase X of "
    "sign_g * (integral of A_z over all coil sides of group g, times depth) / area_g, with area_g = area_mm2 of ONE "
    "coil side of that group (all coil sides of a group have the same area); sign_g = +1 for 'Coil X+', -1 for "
    "'Coil X-' (torqueforge/femm/runner.py::_torque_psi). Only the coil sides of the modelled sector enter; repeats "
    "= sectors in the full machine."
)
FIELD_PSI_FORMULA = (
    "psi_f = repeats * turns_per_pole * (integral of A_z*depth over 'Field +' / side_area_mm2 - the same over "
    "'Field -'); a double rotor adds its outer field winding 'Field o+/-' with side_area_outer_mm2 "
    "(torqueforge/femm/runner.py::_field_psi)"
)
TORQUE_FORMULA = (
    "torque on the rotor of the full machine (all sectors), motoring positive: sum over the air-gap elements of "
    "(+1 if rotor_inside else -1) * FEMM mo_gapintegral(AGE, 0); FEMM's AGE integral already refers to the full "
    "machine"
)
GAP_FIELD = (
    "B_r and B_t from FEMM mo_getgapb on the first air-gap element (ages[0]) at its centre radius "
    "(r_in + r_out) / 2 = r_age_mm, at the angles gap_angle_deg (0 ... sector angle, measured from the x-axis); "
    "the rotor sits at rotor_angle_deg (0° by default, then stator and rotor frame coincide)"
)
UNITS = {
    "length": "mm", "angle_mech": "deg mech.", "angle_el": "deg el.", "torque": "Nm", "flux_linkage": "Wb",
    "flux_density": "T", "current": "A (peak)", "current_density": "A/mm^2", "time": "s",
    "field_strength": "A/m", "area": "mm^2",
}


# ---------------------------------------------------------------------------------------------- models
def case_variants(type_id: str) -> tuple[str, ...]:
    """The load variants solved for a case."""
    return BASE_VARIANTS + CASE_EXTRA_VARIANTS.get(type_id, ())


def variant_model(type_id: str, variant: str, *, mesh: str = MESH_QUALITY, steps_per_60: int = ROTATION_STEPS_PER_60):
    """The ``torqueforge.api.Model`` of one case and load variant (default inputs of the type otherwise)."""
    from torqueforge.api import Model

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'; known: {', '.join(VARIANTS)}")
    m = Model(type_id)
    m.set_femm(mesh_quality=mesh)  # model extent (smallest sector) and rotor start angle stay at their defaults
    m.set_analyses(run_static=True, run_rotation=True, rotation_span=ROTATION_SPAN,
                   rotation_steps_per_60deg=steps_per_60)
    if variant == "open_circuit":
        m.set_excitation(phase_current=0.0)
    if "gamma45" in variant:
        m.set_excitation(current_angle_reference="dq", current_angle=GAMMA_EXTRA)
    if variant.endswith("_linear"):
        for part in ("stator", "rotor"):  # grade first: selecting a grade sets the stacking factor
            m.set_material(f"{part}_lamination", **{f"{part}_steel_grade": "linear"})
            m.set_material(f"{part}_lamination", **{f"{part}_linear_permeability": LINEAR_MU_R,
                                                    f"{part}_stacking_factor": 1.0})
    return m


def _plain(v):
    """JSON-safe plain data (numpy → lists, tuples → lists, NaN/inf → None)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.generic):
        return _plain(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def femm_model_info(fm) -> dict:
    """What the 3D side needs from the ``FemmModel`` to evaluate ψ, torque and the air-gap field the same way."""
    from torqueforge.femm.materials import bh_curve

    sym = fm.symmetry
    bh = {}
    for spec in fm.materials.values():
        name = spec.get("curve") or spec.get("library")
        if name and name != "Air" and name not in bh:
            h, b = bh_curve(name)
            bh[name] = {"h_a_per_m": h, "b_t": b}
    return _plain({
        "symmetry": {"kind": sym.kind, "angle_deg": sym.angle_deg, "n_slots": sym.n_slots, "n_poles": sym.n_poles,
                     "repeats": sym.repeats, "description": sym.description},
        "depth_mm": fm.depth_mm,
        "rotor_angle_deg": fm.rotor_angle_deg,
        "pole_pairs": fm.pole_pairs,
        "slots": fm.slots,
        "arrangement": fm.arrangement,
        "half_wave": fm.half_wave,
        "a_axis_el_deg": fm.a_axis_el,
        "turns_per_side": fm.turns_per_side,
        "parallel_paths": fm.parallel_paths,
        "r_age_mm": fm.r_age,
        "ages": [dict(a) for a in fm.ages],
        "coil_sides": [{"slot": c.slot, "side": c.side, "phase": c.phase, "sign": c.sign, "point_mm": c.point,
                        "area_mm2": c.area_mm2, "material": c.material, "group": c.group} for c in fm.coil_sides],
        "excitation": fm.excitation,
        "field_excitation": fm.field_excitation,
        "materials": fm.materials,
        "bh_curves": bh,
        "boundaries": fm.boundaries,
        "precision": fm.precision,
        "min_angle_deg": fm.min_angle,
        "r_yoke_inner_mm": fm.r_yoke_inner,
        "yoke_band_mm": fm.yoke_band,
    })


def coil_current_densities(fm, phase_angle_el: float) -> dict[str, float]:
    """Source current density [A/mm²] of every coil material at the phase angle of the currents (as
    ``FemmStudy.current_densities``): 'Coil X±' follows the phase current, 'Field ±' stays."""
    from torqueforge.femm.model import OUTER_SIDE_SUFFIX, phase_current_factors

    factors = phase_current_factors(phase_angle_el)
    j = fm.excitation["J_peak"]
    j_outer = fm.excitation.get("J_peak_outer", 0.0)
    out = {}
    for name, spec in fm.materials.items():
        if name.startswith("Coil "):
            ph, sign = "ABC".index(name[5]), (1 if name[6] == "+" else -1)
            out[name] = sign * (j_outer if name.endswith(OUTER_SIDE_SUFFIX) else j) * factors[ph]
        elif name.startswith("Field "):
            out[name] = float(spec["J"])
    return out


# ---------------------------------------------------------------------------------------------- solving
def solve_variant(type_id: str, variant: str, *, processes: int, mesh: str = MESH_QUALITY,
                  steps_per_60: int = ROTATION_STEPS_PER_60, progress=None) -> dict:
    """Solve one variant: ``{"inputs", "femm_model", "results", "meta"}``."""
    from torqueforge.femm.analysis import park
    from torqueforge.femm.runner import dq_angle

    model = variant_model(type_id, variant, mesh=mesh, steps_per_60=steps_per_60)
    fm = model.femm_model()
    workdir = tempfile.mkdtemp(prefix=f"tf_ref2d_{type_id}_{variant}_")
    t0 = time.perf_counter()
    try:
        r = model.run("static", "rotation", processes=processes, workdir=workdir, progress=progress)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    wall = time.perf_counter() - t0
    st, rot = r.static, r.rotation
    inputs = model.inputs
    inputs["done"] = {}  # inputs only – the results are stored below

    phi0 = float(fm.excitation.get("phase_angle", 0.0))
    psi_s = np.asarray(st.flux_linkage, dtype=float)
    psi_d_s, psi_q_s = park(psi_s[None, :], dq_angle(fm, np.array([fm.rotor_angle_deg])))
    exc_currents = fm.excitation.get("phase_currents", [0.0, 0.0, 0.0])
    static = {
        "rotor_angle_mech_deg": fm.rotor_angle_deg,
        "phase_angle_el_deg": phi0,
        "phase_currents_a": exc_currents,
        "coil_current_density_a_per_mm2": coil_current_densities(fm, phi0),
        "torque_nm": st.torque_nm,
        "flux_linkage_wb": psi_s,
        "psi_d_wb": float(psi_d_s[0]),
        "psi_q_wb": float(psi_q_s[0]),
        "field_flux_linkage_wb": st.field_flux_linkage,
        "gap_radius_mm": fm.r_age,
        "gap_angle_deg": st.gap_angle_deg,
        "gap_br_t": st.gap_br,
        "gap_bt_t": st.gap_bt,
    }
    dq = rot.dq()
    rotation = {
        "angle_el_deg": rot.angle_el,
        "rotor_angle_mech_deg": rot.rotor_angle_mech,
        "phase_angle_el_deg": phi0 + rot.angle_el,
        "phase_currents_a": rot.currents,
        "coil_current_density_a_per_mm2": {
            name: [coil_current_densities(fm, phi0 + d)[name] for d in rot.angle_el]
            for name in coil_current_densities(fm, phi0)},
        "torque_nm": rot.torque,
        "torque_mean_nm": float(rot.torque.mean()),
        "torque_ripple_nm": float(rot.torque.max() - rot.torque.min()),
        "flux_linkage_wb": rot.flux_linkage,
        "psi_d_wb": dq["psi_d"],
        "psi_q_wb": dq["psi_q"],
        "i_d_a": dq["i_d"],
        "i_q_a": dq["i_q"],
        "field_flux_linkage_wb": rot.field_flux_linkage,
    }
    meta = {
        "phase_current_peak_a": float(fm.excitation.get("current_peak", 0.0)),
        "current_angle_el_deg": float(model.get("current_angle")),
        "field_current_a": fm.field_excitation.get("value") if fm.field_excitation else None,
        "n_elements": int(st.n_elements),
        "femm_solve_s": float(st.solve_seconds),  # static and rotation are solved in one batch
        "wall_s": wall,
        "femm_processes": processes,
        "checks": consistency_checks(static, rotation),
    }
    return _plain({"inputs": inputs, "femm_model": femm_model_info(fm), "results": {"static": static,
                                                                                    "rotation": rotation},
                   "meta": meta, "model": model})


def consistency_checks(static: dict, rotation: dict) -> dict:
    """Static solution vs. the first rotation position (same rotor angle and currents: must agree)."""
    t_s, t_r = float(static["torque_nm"]), float(rotation["torque_nm"][0])
    psi_s, psi_r = np.asarray(static["flux_linkage_wb"]), np.asarray(rotation["flux_linkage_wb"])[0]
    psi_amp = float(np.hypot(static["psi_d_wb"], static["psi_q_wb"]))
    return {
        "static_vs_rotation0_torque_nm": t_s - t_r,
        "static_vs_rotation0_psi_wb": float(np.max(np.abs(psi_s - psi_r))),
        "psi_amplitude_wb": psi_amp,
        "psi_sum_abc_wb": float(psi_s.sum()),
    }


# ---------------------------------------------------------------------------------------------- files
def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent, check=False)
        return out.stdout.strip() or None
    except OSError:
        return None


def make_case(type_id: str, out_dir: Path, *, variants: tuple[str, ...] | None = None, processes: int = 4,
              mesh: str = MESH_QUALITY, steps_per_60: int = ROTATION_STEPS_PER_60, progress=None) -> Path:
    """Solve the variants (default: :func:`case_variants`) of one case and write ``<out_dir>/<type_id>.json``."""
    import torqueforge
    from torqueforge.femm.locate import find_femm_dir
    from torqueforge.materials.renamed import DATA_REVISION

    variants = tuple(variants or case_variants(type_id))

    solved = {}
    for v in variants:
        say = (lambda msg, v=v: progress(f"{type_id}/{v}: {msg}")) if progress else None
        solved[v] = solve_variant(type_id, v, processes=processes, mesh=mesh, steps_per_60=steps_per_60,
                                  progress=say)
    first = solved[variants[0]]
    model = first.pop("model")
    for s in solved.values():
        s.pop("model", None)
    fm = first["femm_model"]
    femm = first["inputs"]["femm"]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "type_id": type_id,
        "topology": model.topology,
        "variants": list(variants),
        "meta": {
            "torqueforge_version": getattr(torqueforge, "__version__", None),
            "git_commit": _git_commit(),
            "material_data": DATA_REVISION,
            "date_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "femm_dir": find_femm_dir(),
            "generator": "tools.make_fem3d_reference",
            "femm_settings": {"model_extent": femm.get("extent"), "mesh_quality": femm.get("mesh"),
                              "solver_precision": femm.get("precision"), "mesh_min_angle_deg": femm.get("min_angle"),
                              "rotor_start_angle_deg": femm.get("rotor_angle")},
            "symmetry": fm["symmetry"],
            "stack_length_mm": fm["depth_mm"],
            "rotation": {"span_el_deg": 60.0, "steps_per_60": steps_per_60, "end_point": "excluded"},
            "linear_mu_r": LINEAR_MU_R if any(v.endswith("_linear") for v in variants) else None,
            "variants": {v: {"description": VARIANTS[v]} | solved[v]["meta"] for v in variants},
            "units": UNITS,
            "formulas": {"flux_linkage": PSI_FORMULA, "field_flux_linkage": FIELD_PSI_FORMULA,
                         "torque": TORQUE_FORMULA, "air_gap_field": GAP_FIELD,
                         "psi_dq": "amplitude-invariant Park transform with theta = pole_pairs * rotor_angle_mech "
                                   "+ 90 - a_axis_el_deg (d-axis = centre of the first rotor pole)",
                         "phase_currents": "i_X = I_peak * cos(phase_angle_el - 120 deg * k), k = 0, 1, 2 for A, B, C"},
            "rebuild": "torqueforge.api.Model.from_inputs(inputs[variant]).femm_model()",
        },
        "inputs": {v: solved[v]["inputs"] for v in variants},
        "femm_model": {v: solved[v]["femm_model"] for v in variants},
        "results": {v: solved[v]["results"] for v in variants},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{type_id}.json"
    path.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return path


def summary_line(doc: dict) -> str:
    """One line of key numbers per variant of a written reference file."""
    parts = [doc["type_id"]]
    for v in doc["variants"]:
        s, rot = doc["results"][v]["static"], doc["results"][v]["rotation"]
        psi = math.hypot(s["psi_d_wb"], s["psi_q_wb"])
        parts.append(f"{v}: T={s['torque_nm']:.3f} Nm |psi|={psi * 1e3:.2f} mWb "
                     f"Tmean={rot['torque_mean_nm']:.3f} ripple={rot['torque_ripple_nm']:.3f} Nm")
    return " | ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES, metavar="TYPE_ID",
                    help=f"machine types (default: all of {', '.join(CASES)})")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                    help="only these variants (default: every variant of the case; the file then holds only these)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    ap.add_argument("--processes", type=int, default=4, help="parallel FEMM processes per rotation (default 4)")
    ap.add_argument("--mesh", default=MESH_QUALITY, help=f"FEMM mesh quality (default {MESH_QUALITY})")
    ap.add_argument("--steps", type=int, default=ROTATION_STEPS_PER_60, help="rotor positions per 60° el.")
    ap.add_argument("--quiet", action="store_true", help="no progress messages")
    args = ap.parse_args(argv)
    progress = None if args.quiet else (lambda msg: print(msg, flush=True))
    failed = []
    for type_id in args.cases:
        t0 = time.perf_counter()
        try:
            chosen = [v for v in case_variants(type_id) if v in args.variants] if args.variants else None
            path = make_case(type_id, args.out, variants=chosen, processes=args.processes,
                             mesh=args.mesh, steps_per_60=args.steps, progress=progress)
        except Exception as exc:  # noqa: BLE001 – report and go on with the next case
            print(f"FAILED {type_id}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            failed.append(type_id)
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB, {time.perf_counter() - t0:.0f} s)", flush=True)
        print(summary_line(doc), flush=True)
    if failed:
        print(f"failed cases: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
