import numpy as np
import pytest

from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model, default_values
from torqueforge.femm.runner import femm_instances, run_study
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan
from torqueforge.winding import generate_winding

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from
from .test_femm_model import _femm_available


def test_instance_count():
    assert femm_instances(4, 100) == 4
    assert femm_instances(8, 3) == 3  # never more processes than solutions
    assert femm_instances(0, 1) == 1
    assert 1 <= femm_instances(0, 1000) <= 20


@pytest.mark.femm
@pytest.mark.parametrize("solver", ["own", "femm"])
def test_parallel_instances_give_identical_results(solver):
    """FEMM: bit-identical. Own solver: every solution starts from the last one of its instance – equal within its
    tolerance."""
    if solver == "femm" and not _femm_available():
        pytest.skip("FEMM 5 not installed")
    same = np.testing.assert_array_equal if solver == "femm" else (
        lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-5))
    p = legacy_params("spmsm")
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"mode": "turns_current"}
    m = build_model("spmsm", p, generate_winding(48, 8, 6), exc, default_values(FEMM_PARAMS))
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {
        "run_static": True, "run_rotation": True, "rotation_span": "sixth", "steps_per_60": 4, "run_fluxmap": True,
        "map_resolution": "custom", "map_ni": 3, "map_ng": 3, "map_rotor": "sixth", "map_steps_per_60": 2,
        "run_torque_speed": True}) | {"field_solver": solver}
    assert plan["solutions"] == 1 + 4 + (2 * 3 + 1) * 2  # flux-map points averaged over 2 positions
    out = {}
    for n in (1, 3):
        msgs = []
        res, f = run_study(m, plan, instances=n, progress=msgs.append)
        f.close()
        assert res.instances == n
        assert sum("solutions" in s for s in msgs) == plan["solutions"]  # one progress line per solution
        out[n] = res
    a, b = out[1], out[3]
    same(a.static.torque_nm, b.static.torque_nm)
    np.testing.assert_array_equal(a.rotation.base.elements, b.rotation.base.elements)  # same mesh
    same(a.rotation.torque, b.rotation.torque)
    for x, y in zip(a.rotation.b_vec_steps, b.rotation.b_vec_steps, strict=True):
        same(x, y)
    same(a.fluxmap.psi_d, b.fluxmap.psi_d)
    same(a.fluxmap.torque, b.fluxmap.torque)
    assert a.fluxmap.rotor_span_el == 60.0
    # (Î, γ = 0) averaged over two positions: the static position and 30° el. further
    assert a.fluxmap.torque[-1, 1] != pytest.approx(a.static.torque_nm, rel=1e-9)


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_cancel_stops_all_instances():
    p = legacy_params("spmsm")
    m = build_model("spmsm", p, generate_winding(48, 8, 6), default_values(WINDING_PARAMS + EXCITATION_PARAMS),
                    default_values(FEMM_PARAMS))
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_rotation": True,
                                                            "steps_per_60": 20})
    solved = []

    def progress(msg):
        if "solutions" in msg:
            solved.append(msg)

    with pytest.raises(RuntimeError, match="Cancelled"):
        run_study(m, plan, instances=2, progress=progress, should_stop=lambda: len(solved) >= 3)
    assert len(solved) < plan["solutions"]


def test_main_model_file_is_unique_per_process(tmp_path):
    """Two TorqueForge processes with the same work folder must not share the main FEMM model file."""
    import os

    from torqueforge.femm.runner import main_fem_path

    path = main_fem_path(str(tmp_path))
    assert str(os.getpid()) in os.path.basename(path)
    assert path.endswith(".fem") and "\\" not in path


def test_documented_solution_counts_match_the_plan():
    """The flux-map presets quoted in the help text and docs/REFERENCE.md are the counts the run really does."""
    import re
    from pathlib import Path

    from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan

    real = {(grid, res): analysis_plan({"run_static": False, "run_fluxmap": True, "map_grid": grid,
                                        "map_resolution": res})["solutions"]
            for grid in ("dq", "polar") for res in ("fast", "accurate")}
    help_text = next(p.help for p in ANALYSIS_PARAMS if p.key == "map_resolution")
    for res, label in (("fast", "Coarse"), ("accurate", "Fine")):
        m = re.search(rf"<b>{label}</b> \(Cartesian (\d+), polar (\d+) ", help_text)
        assert (int(m[1]), int(m[2])) == (real[("dq", res)], real[("polar", res)])
    readme = (Path(__file__).parents[1] / "docs" / "REFERENCE.md").read_text(encoding="utf-8")
    for res, label in (("fast", "Coarse"), ("accurate", "Fine")):
        m = re.search(rf"\*{label}\* \(Cartesian \d+ × \d+ = (\d+), polar \d+ × \d+ = (\d+) solutions\)", readme)
        assert (int(m[1]), int(m[2])) == (real[("dq", res)], real[("polar", res)])
