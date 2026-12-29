"""2D FEMM reference data of the 3D solver tests (``tests/data/fem3d``, written by
``tools/make_fem3d_reference.py``): schema, internal consistency and that the stored inputs still
rebuild the same 2D model. FEMM is not run."""

import json
import math
from pathlib import Path

import pytest

from torqueforge.api import Model
from torqueforge.materials.renamed import DATA_REVISION
from tools.make_fem3d_reference import (
    CASES,
    LINEAR_MU_R,
    ROTATION_STEPS_PER_60,
    SCHEMA_VERSION,
    VARIANTS,
    case_variants,
    femm_model_info,
)

DATA = Path(__file__).parent / "data" / "fem3d"
FILES = sorted(DATA.glob("*.json"))

# FemmModel quantities the 3D side evaluates ψ, torque and the air-gap field with: they must not drift
MODEL_KEYS = ("symmetry", "depth_mm", "rotor_angle_deg", "pole_pairs", "slots", "arrangement", "a_axis_el_deg",
              "turns_per_side", "parallel_paths", "r_age_mm", "ages", "coil_sides", "materials", "field_excitation")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _close(a, b, path: str = "") -> None:
    """Recursive comparison of plain JSON data, numbers relative 1e-9."""
    if isinstance(a, dict):
        if isinstance(b, dict) and "limit" in set(b) - set(a) and "value" in a:
            # the drive limit I_f,max came after the stored references: it is their field current
            assert b["limit"] == pytest.approx(a["value"]), f"{path}.limit"
            b = {k: v for k, v in b.items() if k != "limit"}
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: length differs"
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{path}[{k}]")
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        assert a == b, f"{path}: {a!r} != {b!r}"
    else:
        assert b == pytest.approx(a, rel=1e-9, abs=1e-12), f"{path}: {a!r} != {b!r}"


def _finite(values) -> bool:
    flat = values if isinstance(values, list) else [values]
    out = []
    for v in flat:
        out.extend(v if isinstance(v, list) else [v])
    return all(isinstance(v, int | float) and math.isfinite(v) for v in out)


def test_every_case_has_a_file():
    assert {p.stem for p in FILES} == set(CASES)


@pytest.fixture(scope="module", params=FILES, ids=[p.stem for p in FILES])
def ref(request):
    return _load(request.param)


def test_schema(ref):
    assert ref["schema_version"] == SCHEMA_VERSION
    assert ref["type_id"] in CASES
    assert ref["variants"] == list(case_variants(ref["type_id"]))
    assert set(ref["variants"]) <= set(VARIANTS)
    meta = ref["meta"]
    assert meta["femm_settings"]["mesh_quality"] == "fine"
    assert meta["femm_settings"]["model_extent"] == "sector"
    assert meta["torqueforge_version"] and meta["date_utc"] and meta["units"]
    assert meta["stack_length_mm"] > 0
    assert set(meta["symmetry"]) >= {"kind", "angle_deg", "repeats"}
    n = ROTATION_STEPS_PER_60
    for v in ref["variants"]:
        vm = meta["variants"][v]
        assert vm["n_elements"] > 1000 and vm["femm_solve_s"] > 0
        assert set(ref["inputs"][v]) >= {"type_id", "stator", "rotor", "winding", "excitation", "materials", "femm"}
        assert ref["inputs"][v]["type_id"] == ref["type_id"]
        fm = ref["femm_model"][v]
        assert set(fm) >= set(MODEL_KEYS)
        assert fm["symmetry"] == meta["symmetry"] and fm["depth_mm"] == meta["stack_length_mm"]
        st, rot = ref["results"][v]["static"], ref["results"][v]["rotation"]
        assert _finite(st["torque_nm"]) and len(st["flux_linkage_wb"]) == 3 and _finite(st["flux_linkage_wb"])
        g = len(st["gap_angle_deg"])
        assert g > 90 and len(st["gap_br_t"]) == g and len(st["gap_bt_t"]) == g and _finite(st["gap_br_t"])
        assert st["gap_angle_deg"][-1] == pytest.approx(meta["symmetry"]["angle_deg"])
        assert (st["field_flux_linkage_wb"] is None) == (not fm["field_excitation"])
        for key in ("angle_el_deg", "rotor_angle_mech_deg", "torque_nm", "psi_d_wb", "psi_q_wb"):
            assert len(rot[key]) == n and _finite(rot[key]), key
        assert len(rot["flux_linkage_wb"]) == n and all(len(row) == 3 for row in rot["flux_linkage_wb"])
        assert len(rot["phase_currents_a"]) == n
        assert all(len(js) == n for js in rot["coil_current_density_a_per_mm2"].values())
        assert rot["angle_el_deg"][1] == pytest.approx(60.0 / n)


def test_internal_consistency(ref):
    """The first rotation position is the static solution; open circuit: torque = cogging only."""
    res = ref["results"]
    for v in ref["variants"]:
        st, rot = res[v]["static"], res[v]["rotation"]
        assert rot["torque_nm"][0] == pytest.approx(st["torque_nm"], abs=1e-6 + 1e-6 * abs(st["torque_nm"]))
        assert rot["flux_linkage_wb"][0] == pytest.approx(st["flux_linkage_wb"], abs=1e-9)
        assert rot["rotor_angle_mech_deg"][0] == pytest.approx(st["rotor_angle_mech_deg"])
        assert rot["torque_mean_nm"] == pytest.approx(sum(rot["torque_nm"]) / len(rot["torque_nm"]))
    loads = [v for v in ref["variants"] if v != "open_circuit"]
    t_load = max(abs(res[v]["rotation"]["torque_mean_nm"]) for v in loads)
    assert t_load > 1.0
    assert abs(res["open_circuit"]["rotation"]["torque_mean_nm"]) < 0.05 * t_load
    assert all(res[v]["rotation"]["torque_mean_nm"] > -0.01 * t_load for v in loads)  # motoring (or none)
    # the AGE torque agrees with the torque from the flux linkages 3/2·p·(ψ_d·i_q − ψ_q·i_d): ψ normalisation
    p = ref["femm_model"]["rated"]["pole_pairs"]
    for v in loads:
        rot = res[v]["rotation"]
        t_dq = [1.5 * p * (pd * iq - pq * id_) for pd, pq, id_, iq in
                zip(rot["psi_d_wb"], rot["psi_q_wb"], rot["i_d_a"], rot["i_q_a"], strict=True)]
        assert sum(t_dq) / len(t_dq) == pytest.approx(rot["torque_mean_nm"], abs=0.01 * t_load + 0.05), v
    assert all(c == 0.0 for row in res["open_circuit"]["rotation"]["phase_currents_a"] for c in row)


def test_rebuild_2d_model(ref):
    """``Model.from_inputs(inputs).femm_model()`` gives the stored model – without running FEMM."""
    if ref["meta"].get("material_data", 1) != DATA_REVISION:
        pytest.skip("stored with earlier material data: run tools/make_fem3d_reference.py (FEMM 5)")
    for variant in ref["variants"]:
        _check_rebuild(ref, variant)


def _check_rebuild(ref: dict, variant: str) -> None:
    m = Model.from_inputs(ref["inputs"][variant])
    assert m.type_id == ref["type_id"]
    fm = m.femm_model()
    info = json.loads(json.dumps(femm_model_info(fm)))
    stored = ref["femm_model"][variant]
    for key in MODEL_KEYS:
        _close(stored[key], info[key], key)
    assert fm.depth_mm == pytest.approx(ref["meta"]["stack_length_mm"])
    assert fm.symmetry.repeats == ref["meta"]["symmetry"]["repeats"]
    assert fm.symmetry.angle_deg == pytest.approx(ref["meta"]["symmetry"]["angle_deg"])
    exc = stored["excitation"]
    for key in ("current_peak", "phase_angle", "J_peak", "coil_side_area_mm2", "turns_per_side"):
        assert fm.excitation[key] == pytest.approx(exc[key], rel=1e-9, abs=1e-12), key
    if variant == "open_circuit":
        assert fm.excitation["current_peak"] == 0.0
    if variant.endswith("_linear"):
        for part in ("Stator iron", "Rotor iron"):
            assert fm.materials[part]["mu"] == pytest.approx(LINEAR_MU_R) and fm.materials[part]["lam_fill"] == 1.0
    else:
        assert {"curve", "library"} & set(fm.materials["Stator iron"])  # database curve (or FEMM library steel)
