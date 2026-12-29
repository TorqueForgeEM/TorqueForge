"""The slices of a skewed rotor's rotation keep only what the losses read – the losses stay exactly the same
(also after saving and loading the project), and the project data does not grow by full results per slice. Also the
skew warning of a skew that costs much fundamental, the live speed of the slices, and the generic message of results
that cannot be restored. Synthetic results, no FEMM."""

import dataclasses
import warnings
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge import core, project
from torqueforge.femm import skew
from torqueforge.femm.model import ROTOR_IRON_GROUP, STATOR_IRON_GROUP
from torqueforge.femm.runner import FemmResult, SweepResult
from torqueforge.geometry.catalog import skew_offsets

M, STEPS = 3000, 24


@pytest.fixture(scope="module")
def setup():
    from torqueforge.api import Model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model("ipmsm_v")
        return m.femm_model(), core.material_values(m.inputs)


def _mesh(model):
    rng = np.random.default_rng(1)
    r_in, r_out = 20.0, 80.0
    r = rng.uniform(r_in, r_out, M)
    phi = rng.uniform(0, 2 * np.pi / model.symmetry.repeats, M)
    return {"element_groups": np.where(r < 50.0, ROTOR_IRON_GROUP, STATOR_IRON_GROUP),
            "element_centroids": np.c_[r * np.cos(phi), r * np.sin(phi)],
            "element_areas": rng.uniform(0.5, 2.0, M), "elements": rng.integers(0, M, (M, 3)),
            "nodes_unrotated": rng.uniform(-80, 80, (M, 2))}


def _slice(model, mesh, seed):
    """One slice's full-period rotation, as FEMM would give it: an own full result with the (same) mesh copied."""
    rng = np.random.default_rng(seed)
    f32 = lambda *shape: rng.standard_normal(shape).astype(np.float32)
    base = FemmResult(
        torque_nm=1.0, flux_linkage=[0.1, 0.2, 0.3], flux_linkage_per_turn=False, gap_angle_deg=np.linspace(0, 60, 91),
        gap_br=rng.standard_normal(91), gap_bt=rng.standard_normal(91), nodes=mesh["nodes_unrotated"].copy(),
        elements=mesh["elements"].copy(), element_groups=mesh["element_groups"].copy(), b_elements=f32(M),
        n_elements=M, solve_seconds=1.0, fem_file="x.fem", model=model,
        nodes_unrotated=mesh["nodes_unrotated"].copy(), element_areas=mesh["element_areas"].copy(),
        element_centroids=mesh["element_centroids"].copy(), b_vectors=f32(M, 2), a_elements=f32(M),
        h_vectors=f32(M, 2), mu_elements=f32(M), j_elements=f32(M))
    b_vec = [0.5 * f32(M, 2) for _ in range(STEPS)]
    return SweepResult(
        base=base, angle_el=np.arange(STEPS) * 360.0 / STEPS, rotor_angle_mech=np.arange(STEPS) * 1.0,
        torque=rng.standard_normal(STEPS), flux_linkage=rng.standard_normal((STEPS, 3)),
        currents=rng.standard_normal((STEPS, 3)), current_unit="A", b_steps=[np.hypot(b[:, 0], b[:, 1]) for b in b_vec],
        b_vec_steps=b_vec, span_el=360.0, speed_rpm=3000.0, solve_seconds=1.0, a_steps=[f32(M) for _ in range(STEPS)],
        h_vec_steps=[f32(M, 2) for _ in range(STEPS)], j_steps=[f32(M) for _ in range(STEPS)])


def _losses(rotation, mat):
    res, note = core.losses_of(SimpleNamespace(rotation=rotation), mat, None)
    assert res is not None, note
    return res


def _same(a, b):
    assert a.regions == b.regions and a.components == b.components and a.masses == b.masses
    assert np.array_equal(a.density, b.density, equal_nan=True)


def test_skewed_rotation_keeps_exactly_what_the_losses_need(setup):
    model, mat = setup
    mesh = _mesh(model)
    full = [_slice(model, mesh, seed) for seed in (1, 2, 3)]
    out = skew.combine_sweep(full)
    # the losses of the reduced slices = those of the full slices (exact)
    reference = dataclasses.replace(out)
    reference.skew_slices = full
    _same(_losses(out, mat), _losses(reference, mat))
    for sl, f in zip(out.skew_slices, full, strict=True):
        assert sl.b_vec_steps is f.b_vec_steps and sl.a_steps is f.a_steps and not sl.h_vec_steps and not sl.j_steps
        assert sl.base is full[1].base  # the mesh once (the middle slice's full result)
    assert out.b_vec_steps is full[1].b_vec_steps and out.h_vec_steps  # the field view: the middle slice, complete

    # saved and loaded: the same losses
    back = project.results_from_bytes(project.results_to_bytes(out))
    _same(_losses(back, mat), _losses(out, mat))
    assert np.array_equal(back.torque, out.torque) and len(back.skew_slices) == 3
    assert back.skew_slices[1].b_vec_steps[0] is back.b_vec_steps[0]  # shared arrays stored once, shared again

    # the size: one complete rotation plus B and A of the other slices (not 4 complete rotations for N = 3)
    one = len(project.results_to_bytes(_slice(model, mesh, 1)))
    three = len(project.results_to_bytes(out))
    fields = sum(a.nbytes for a in full[0].b_vec_steps + full[0].a_steps)
    assert three < one + 2 * fields * 1.1 and three < 2.2 * one


def test_a_slice_with_another_mesh_keeps_its_own(setup):
    model, _mat = setup
    mesh = _mesh(model)
    full = [_slice(model, mesh, seed) for seed in (1, 2, 3)]
    full[0].base.element_areas[5] += 1e-9
    out = skew.combine_sweep(full)
    assert out.skew_slices[0].base is full[0].base and out.skew_slices[2].base is full[1].base


def test_live_speed_reaches_the_slices(setup):
    model, mat = setup
    mesh = _mesh(model)
    out = skew.combine_sweep([_slice(model, mesh, seed) for seed in (1, 2, 3)])
    study = SimpleNamespace(rotation=out, open_circuit=None)
    core.set_live(study, 6000.0, "delta")
    assert all(s.speed_rpm == 6000.0 and s.connection == "delta" for s in out.skew_slices)
    assert _losses(out, mat).speed_rpm == 6000.0


def test_skew_warning_for_a_skew_that_costs_much_fundamental():
    offs = lambda n, a: skew_offsets({"skew_steps": n, "skew_angle": a})
    # 54 slots / 6 poles: one slot pitch (6.67°) – k_sk1 ≈ 0.99, no warning; two pole pitches (120°) – k_sk1 = 0
    assert skew.fundamental_factor(6, offs(3, 360.0 / 54)) > 0.99 and skew.skew_warning(54, 6, offs(3, 360.0 / 54)) == ""
    k = skew.fundamental_factor(6, offs(3, 120.0))
    assert k == pytest.approx(0.0, abs=1e-12)
    msg = skew.skew_warning(54, 6, offs(3, 120.0))
    assert "fundamental strongly" in msg and "k_sk1 = 0.000" in msg and "θ_sk = 120° = 2 pole pitches" in msg
    # 1.5 pole pitches: k_sk1 = |1 + 2 cos(90°)| / 3 = 1/3
    assert skew.fundamental_factor(6, offs(3, 90.0)) == pytest.approx(1 / 3)
    assert "k_sk1 = 0.333" in skew.skew_warning(54, 6, offs(3, 90.0))
    # a skew by one pole pitch: k_sk1 = (1 + 2 cos 60°) / 3 = 2/3 – above the threshold
    assert "fundamental" not in skew.skew_warning(54, 6, offs(3, 60.0))


def test_results_that_cannot_be_restored_say_so_without_internals(tmp_path, caplog):
    """Robustness: an array member missing in the results ('results/0.npy') – a generic warning with the kind of
    error, the detail only in the log."""
    path = str(tmp_path / "p.tqf")
    project.save(path, {"type_id": "spmsm"}, results={"x": np.arange(3.0)})
    with zipfile.ZipFile(path) as zf:
        members = {i.filename: zf.read(i) for i in zf.infolist() if i.filename != "results/0.npy"}
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    with caplog.at_level("WARNING"):
        p = project.load(path)
    assert p.results is None and p.inputs == {"type_id": "spmsm"}
    msg = p.warnings[-1]
    assert "could not be restored" in msg and "KeyError" in msg and "results/0.npy" not in msg
    assert "results/0.npy" in caplog.text  # the detail in the log
