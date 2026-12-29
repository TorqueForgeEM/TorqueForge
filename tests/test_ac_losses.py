"""AC losses of resolved stator conductors (torqueforge_transient.ac_winding / circuit / ac_losses): Dowell's exact
solution, the conductor mesh, the conductor currents and the circuit of the paths, agreement of the methods A, B, B+
with the transient reference C, TorqueForge loss table, project files, GUI settings."""

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("netgen.occ", reason="transient solver mesh: uv sync --group 3d")

from torqueforge.api import Model
from torqueforge_transient.ac_winding import WindingDetail, conductor_sigma, detail_from_inputs
from torqueforge_transient.study import TransientSettings, run_rotation

DATA = Path(__file__).parent / "data" / "fem3d"


def _inputs(**stator):
    inp = json.loads((DATA / "spmsm.json").read_text(encoding="utf-8"))["inputs"]["rated"]
    inp["stator"] |= {"slot_type": "parallel_slot", "B_s2": 4.0} | stator
    return inp


@pytest.mark.parametrize("delta", [1.0, 2.0])
def test_slot_solver_matches_dowell(delta):
    from .ideal_slot import frequency_domain

    out = frequency_domain(delta, per_delta=4.0)  # 4 elements per skin depth: mesh error < 1 %
    assert np.max(np.abs(out["fem"] / out["dowell"] - 1)) < 1.5e-2
    assert abs(out["total_rel"]) < 1e-2


def test_time_stepping_matches_dowell():
    from .ideal_slot import time_domain

    out = time_domain(1.0, 120, periods=4, per_delta=4.0)
    assert abs(out["rel"]) < 5e-3


def test_resolved_mesh():
    from torqueforge_transient.machine import build_machine

    inp = _inputs()
    fm = Model.from_inputs(inp).femm_model()
    p = fm.pole_pairs
    wd = WindingDetail(shape="hairpin", k_cu=0.45, sigma=conductor_sigma())
    mach = build_machine(fm, 60 / (8 * p), winding=wd, f1_hz=400.0)
    w = mach.winding
    n_slot = round(2 * fm.turns_per_side)
    assert w.n == fm.symmetry.n_slots * n_slot
    slot_area = sum(cs.area_mm2 for cs in fm.coil_sides) / fm.symmetry.n_slots * 1e-6
    assert w.area == pytest.approx(0.45 * slot_area / n_slot, rel=2e-3)  # A_Cu = k_Cu·A_slot/N_slot
    homog = build_machine(fm, 60 / (8 * p))
    assert np.allclose(mach.coils.q_psi.sum(axis=0), homog.coils.q_psi.sum(axis=0))
    assert w.lumped and w.n_paths == 3


@pytest.fixture(scope="module")
def runs():
    inp = _inputs()
    fm = Model.from_inputs(inp).femm_model()
    wd = detail_from_inputs(Model.from_inputs(inp)._inp, shape="hairpin")
    out = {}
    for m in ("hybrid", "submodel", "iterated", "transient"):
        out[m] = run_rotation(fm, steps_per_60=4, speed_rpm=20000, settings=TransientSettings(eddy=False, ac_method=m),
                              winding=wd)
    return out


def test_methods_agree_with_the_transient_reference(runs):
    c = runs["transient"].transient.ac
    assert c.k_ac > 1.5  # 1.3 kHz: a clear skin and proximity effect
    b, bp, a = (runs[m].transient.ac for m in ("submodel", "iterated", "hybrid"))
    assert bp.p_active == pytest.approx(c.p_active, rel=3e-3)  # the coupled solution
    assert b.p_active == pytest.approx(c.p_active, rel=3e-2)
    assert a.p_active >= b.p_active  # no reaction: too high
    assert a.p_dc_active == pytest.approx(c.p_dc_active, rel=1e-9)
    # the loss falls from the slot opening to the bottom
    pos = c.by_position()
    assert pos[0] > pos[max(pos)]
    assert len(bp.iterations) >= 2


def test_transient_conductor_currents_and_energy(runs):
    sw = runs["transient"]
    tr = sw.transient
    eb = tr.energy_balance(sw.model)
    assert abs(eb["error"]) < 5e-3
    assert tr.eddy_mean["copper"] == pytest.approx(tr.ac.p_active, rel=1e-9)
    i = sw.model.excitation["current_peak"]
    assert np.max(np.abs(tr.currents[:, 0])) == pytest.approx(i, rel=1e-6)


def test_parallel_paths_by_layers_circulate():
    inp = _inputs()
    inp["winding"]["parallel_paths"] = 2
    fm = Model.from_inputs(inp).femm_model()
    wd = detail_from_inputs(Model.from_inputs(inp)._inp, shape="hairpin", paths="layers")
    assert wd.r_end_phase > 0
    out = {}
    for m in ("submodel", "transient"):
        out[m] = run_rotation(fm, steps_per_60=4, speed_rpm=20000, settings=TransientSettings(eddy=False, ac_method=m),
                              winding=wd).transient.ac
    c, b = out["transient"], out["submodel"]
    assert c.circulating_rms > 0.02 * fm.excitation["current_peak"] / 2  # untransposed paths: circulating currents
    assert b.circulating_rms == pytest.approx(c.circulating_rms, rel=5e-2)
    assert b.p_active == pytest.approx(c.p_active, rel=5e-2)


def test_loss_table_and_project_file(runs):
    from torqueforge import core, project
    from torqueforge.femm.runner import StudyResult
    from torqueforge_transient import losses
    from torqueforge_transient.study import register_project_classes

    sw = runs["submodel"]
    losses.install()
    try:
        study = StudyResult(model=sw.model, fem_file="", rotation=sw)
        inp = Model.from_inputs(_inputs())._inp
        cu = core.copper_of(inp)
        res, _ = core.losses_of(study, core.material_values(inp), cu)
        dc = cu["R_s"] * float(np.mean(np.sum(sw.currents**2, axis=1)))
        ac = sw.transient.ac
        assert res.copper_stator == pytest.approx(dc + ac.p_active - ac.p_dc_active, rel=1e-9)
        assert any("AC losses" in w for w in res.warnings)
    finally:
        losses.uninstall()
    register_project_classes()
    back = project.results_from_bytes(project.results_to_bytes(StudyResult(model=sw.model, fem_file="", rotation=sw)))
    assert back.rotation.transient.ac.p_active == pytest.approx(sw.transient.ac.p_active)
    assert back.rotation.transient.winding.shape == "hairpin"


def test_bundled_strands_circulate():
    """Round wire with 3 strands in hand: as compact untransposed bundles (parallel at the ends) the strands carry
    circulating currents – far more loss than transposed; B agrees with the transient reference C, which couples the
    strands of a bundle to one conductor unknown."""
    inp = _inputs()
    fm = Model.from_inputs(inp).femm_model()
    out = {}
    for bundles in ("transposed", "bundled"):
        wd = detail_from_inputs(Model.from_inputs(inp)._inp, shape="round", strands=3, bundles=bundles)
        for m in ("hybrid", "submodel", "transient"):
            sw = run_rotation(fm, steps_per_60=4, speed_rpm=20000, settings=TransientSettings(eddy=False, ac_method=m),
                              winding=wd)
            out[bundles, m] = sw.transient.ac
    exc = {k: r.p_active - r.p_dc_active for k, r in out.items()}
    assert exc["bundled", "submodel"] > 3 * exc["transposed", "submodel"]
    assert exc["bundled", "submodel"] == pytest.approx(exc["bundled", "transient"], rel=5e-2)
    assert exc["transposed", "submodel"] == pytest.approx(exc["transposed", "transient"], rel=5e-2)
    assert exc["bundled", "hybrid"] >= exc["bundled", "submodel"]  # no reaction: too high
    # the split of the excess: circulating currents (unequal net strand currents) + eddy currents inside
    for m in ("hybrid", "submodel"):
        t, b_ = out["transposed", m], out["bundled", m]
        assert abs(t.p_circulating) <= 1e-6 * exc["transposed", m]  # equal strand currents: none
        assert 0.5 * exc["bundled", m] < b_.p_circulating < exc["bundled", m]
        assert b_.p_eddy > 0 and b_.p_eddy + b_.p_circulating == pytest.approx(exc["bundled", m], rel=1e-12)
    assert np.isnan(out["bundled", "transient"].p_circulating)  # C: not split


def test_compact_bundles():
    """The strands of a turn: compact groups of ``strands`` wires of one coil side, closer together than rows."""
    from torqueforge3d.layout import regions_2d
    from torqueforge_transient.ac_winding import resolve_slots

    inp = _inputs()
    fm = Model.from_inputs(inp).femm_model()
    wd = detail_from_inputs(Model.from_inputs(inp)._inp, shape="round", strands=4, bundles="bundled")
    _regs, lay = resolve_slots(fm, regions_2d(fm), wd, 400.0)
    groups: dict = {}
    for cd in lay.conductors:
        groups.setdefault(cd.bundle, []).append(cd)
    assert min(groups) == 0 and len(groups) == len(lay.conductors) // 4
    def spread(gs):
        out = []
        for g in gs:
            xy = np.array([[c.polygon.centroid.x, c.polygon.centroid.y] for c in g])
            out.append(np.sqrt(((xy - xy.mean(axis=0)) ** 2).sum(axis=1)).max())
        return np.mean(out)

    for g in groups.values():
        assert len(g) == 4 and len({(c.slot, c.side, c.phase, c.turn) for c in g}) == 1
    rows: dict = {}
    for cd in lay.conductors:  # the same wires taken four by four from the slot opening
        rows.setdefault((cd.slot, cd.side, cd.rank // 4), []).append(cd)
    assert spread(groups.values()) < 0.95 * spread(rows.values())  # narrow coil side (3 wires): 7 % here
