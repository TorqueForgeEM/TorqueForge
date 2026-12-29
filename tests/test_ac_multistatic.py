"""AC losses of the stator winding next to the multistatic analyses (torqueforge_transient.ac_multistatic): the
field solution, A/B at any speed, the efficiency-map table and its use in the maps, the parts of a run, the loss
table, project files and the AC options of the Analyses cards; with FEMM: the field from the FEMM solutions of the
rotation and the loss map against the own field run."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.gui import window_common
from torqueforge.gui.cards import card_line

pytest.importorskip("netgen.occ", reason="resolved winding mesh: uv sync --group 3d")

from torqueforge.api import Model
from torqueforge_transient import ac_multistatic as am
from torqueforge_transient.ac_winding import detail_from_inputs

SAMPLES = 24  # positions per period (the harmonics up to the 11th: enough for the checks of the operations)


HAIRPIN_SLOT = {"slot_type": "parallel_slot", "B_s2": 4.0}
DATA = Path(__file__).parent / "data" / "fem3d"


def inputs(case: str, **changes) -> dict:
    """The stored rated inputs of a machine, sections updated with ``changes``."""
    inp = json.loads((DATA / f"{case}.json").read_text(encoding="utf-8"))["inputs"]["rated"]
    inp["excitation"].setdefault("current_max", inp["excitation"]["current_peak"])  # the maps up to the rated current
    for section, values in changes.items():
        inp[section] = inp.get(section, {}) | values
    return inp


def _inputs() -> dict:
    inp = inputs("spmsm", stator=HAIRPIN_SLOT)
    inp["winding"]["conductor_shape"] = "hairpin"
    return inp


@pytest.fixture(scope="module")
def case():
    m = Model.from_inputs(_inputs())
    fm = m.femm_model()
    wd = detail_from_inputs(m._inp, shape="hairpin")
    mach = am.build_winding_machine(fm, wd, samples=SAMPLES, f1_mesh_hz=15000 / 60 * fm.pole_pairs)
    wf = am.field_run(mach, samples=SAMPLES)
    return SimpleNamespace(m=m, fm=fm, wd=wd, mach=mach, wf=wf, p=fm.pole_pairs)


def test_field_run_half_wave_and_torque(case):
    full = am.field_run(case.mach, samples=SAMPLES, half_wave=False)
    scale = np.abs(full.a_nodes).max()
    assert np.abs(case.wf.a_nodes - full.a_nodes).max() <= 1e-9 * scale  # the second half by symmetry: exact
    np.testing.assert_allclose(case.wf.currents, full.currents, atol=1e-9)
    assert np.mean(case.wf.torque) == pytest.approx(101.0, rel=2e-2)  # the FEMM rotation: 100.98 Nm


def test_batch_equals_the_single_evaluation(case):
    """The several-right-hand-sides version (efficiency maps) is the same computation as ac_losses.hybrid/submodel."""
    for method in am.SPEED_METHODS:
        for n in (6000.0, 15000.0):
            f1 = n / 60 * case.p
            r = am.evaluate(case.mach, case.wf, method, f1)
            ex, p_dc = am.excess_curve(case.mach, case.wf, method, [f1])
            assert p_dc == pytest.approx(r.p_dc_active, rel=1e-12)
            assert ex[0] == pytest.approx(r.p_active - r.p_dc_active, rel=1e-9)


def test_speed_scaling(case):
    f = np.array([200.0, 400.0, 800.0])
    a, _ = am.excess_curve(case.mach, case.wf, "hybrid", f)
    np.testing.assert_allclose(a / a[0], (f / f[0]) ** 2, rtol=1e-12)  # A: exactly ∝ n²
    b, _ = am.excess_curve(case.mach, case.wf, "submodel", f)
    assert np.all(np.diff(b) > 0) and np.all(b <= a * (1 + 1e-9))  # B: the field reaction lowers it below A
    assert b[0] == pytest.approx(a[0], rel=2e-2)  # … where the conductors are small against the skin depth


def test_operating_point_and_live_speed(case):
    op = am.operating_point(case.fm, case.wd, "submodel", speed_rpm=6000.0, n_max_rpm=12000.0, samples=SAMPLES,
                            curve_points=4)
    assert op.speed_dependent and op.curve_speed_rpm.max() == pytest.approx(12000.0)
    assert op.excess_at(6000.0) == pytest.approx(op.result.p_active - op.result.p_dc_active, rel=1e-12)
    k = int(np.argmin(np.abs(op.curve_speed_rpm - 9000.0)))
    n = float(op.curve_speed_rpm[k])
    assert op.excess_at(n) == pytest.approx(op.curve_excess[k], rel=1e-12)  # on its curve: the evaluated value
    assert math.isnan(op.excess_at(20000.0))  # above the curve: a new run
    a = am.operating_point(case.fm, case.wd, "hybrid", speed_rpm=6000.0, n_max_rpm=12000.0, samples=SAMPLES,
                           curve_points=2)
    assert a.excess_at(3000.0) == pytest.approx(a.excess_at(6000.0) / 4, rel=1e-9)  # A: n² at any speed


def test_map_table_matches_the_operating_point(case):
    """The loss-map point Î = I_max, γ = 0 equals the operating point (q-axis current at the start position)."""
    n_max = 12000.0
    tab = am.map_table(case.fm, case.wd, "submodel", current_fractions=[0.0, 0.5, 1.0], gammas=[-30.0, 0.0, 90.0],
                       n_max_rpm=n_max, samples=SAMPLES, n_freq=4)
    assert tab.s.shape == (1, 3, 3, 4) and tab.f_max == pytest.approx(n_max / 60 * case.p)
    f1 = tab.freqs[2]
    r = am.evaluate(case.mach, case.wf, "submodel", f1)  # (mesh at 15 000 rpm, the table's at 12 000: close)
    assert tab.excess(f1)[0, 2, 1] == pytest.approx(r.p_active - r.p_dc_active, rel=1e-2)
    assert np.allclose(tab.excess(f1)[0, 0], tab.excess(f1)[0, 0, 0])  # no load: one point for every angle
    # between the grid frequencies: linear in f₁ for P/f₁²; below the first: P/f₁² of the first
    f_mid = 0.5 * (tab.freqs[1] + tab.freqs[2])
    s_mid = 0.5 * (tab.s[0, 2, 1, 1] + tab.s[0, 2, 1, 2])
    assert tab.excess(f_mid)[0, 2, 1] == pytest.approx(s_mid * f_mid**2, rel=1e-12)
    assert tab.excess(1.0)[0, 2, 1] == pytest.approx(tab.s[0, 2, 1, 0], rel=1e-12)
    # motor / generator parts as the loss map's
    mot, gen = tab.motor_part(), tab.generator_part()
    np.testing.assert_allclose(mot.gammas, [-30.0, 0.0, 90.0])
    np.testing.assert_allclose(gen.gammas, [90.0])
    # the calibration factor: 1 at f → 0, linear in f and the current between its points
    tab.calibration = {"reference": "iterated", "base": "submodel", "freqs": np.array([100.0, 200.0]),
                       "speeds_rpm": np.array([1500.0, 3000.0]), "k_noload": np.array([1.1, 1.2]),
                       "k_load": np.array([1.0, 0.9]), "current": 50.0}
    assert tab.factor(0.0, 50.0) == pytest.approx(1.0)
    assert tab.factor(150.0, 25.0) == pytest.approx(0.5 * (1.15 + 0.95))
    assert "calibrated with B+" in am.calibration_text(tab.calibration)
    # the factor k_AC,cal of the Calibration tab on top (core.calibrated_ac_map: a copy, set – not multiplied)
    from torqueforge import core

    cal = core.calibrated_ac_map(tab, {"cal_ac": 1.5})
    assert cal is not tab and tab.scale == 1.0
    assert cal.factor(150.0, 25.0) == pytest.approx(1.5 * 0.5 * (1.15 + 0.95))
    assert core.calibrated_ac_map(cal, {"cal_ac": 1.5}).scale == 1.5  # twice: the same
    assert core.calibrated_ac_map(tab, {}) is tab and core.calibrated_ac_map(None, {"cal_ac": 2.0}) is None
    tab.calibration = None
    np.testing.assert_allclose(core.calibrated_ac_map(tab, {"cal_ac": 0.5}).factor(np.array([10.0, 99.0]), 5.0),
                               0.5)


def test_efficiency_maps_with_ac():
    """A constant AC table (A-like: P_AC = S·f₁²): the stator copper losses of the map grow by exactly that."""
    from torqueforge.femm.efficiency import efficiency_map, efficiency_maps

    from .test_efficiency import CORE, _linear_lossmap

    lm = _linear_lossmap()
    s0 = 1e-4  # W/Hz² at every point (also at no load)
    shape = lm.torque.shape
    ac = am.AcMapData("hybrid", lm.currents, lm.gammas, lm.i_f, np.array([1.0]), np.full((*shape, 1), s0),
                      np.zeros(shape), math.inf)
    kw = {"u_dc": 400.0, "r_phase": 0.1, "field_coefficient": 0.0, "core": CORE, "n_max": 6000, "n_speed": 12, "n_torque": 12}
    plain = efficiency_map(lm, **kw)
    with_ac = efficiency_maps(lm, strategies=("me",), ac=ac, **kw)["me"]
    p = lm.model.pole_pairs
    f1 = with_ac.speed_rpm / 60 * p
    ok = np.isfinite(with_ac.data["p_cu_ac"])
    np.testing.assert_allclose(with_ac.data["p_cu_ac"][ok], np.broadcast_to(s0 * f1**2, ok.shape)[ok], rtol=1e-9)
    # the efficiency falls by the AC loss where the operating point stays the same (copper-dominated: the same
    # current; AC is equal at every point here, so the choice of the point does not change)
    both = ok & np.isfinite(plain.data["p_loss"])
    extra = with_ac.data["p_loss"][both] - plain.data["p_loss"][both]
    np.testing.assert_allclose(extra, np.broadcast_to(s0 * f1**2, ok.shape)[both], rtol=1e-6, atol=1e-6)
    assert any("AC excess" in n for n in with_ac.notes)
    assert any("AC copper losses" in n for n in plain.notes) and not any("AC copper losses (skin" in n
                                                                         for n in with_ac.notes)
    # the calibration factor k_AC,cal scales the AC excess exactly (and is not taken from the cache of k = 1)
    from torqueforge import core

    scaled = efficiency_maps(lm, strategies=("me",), ac=core.calibrated_ac_map(ac, {"cal_ac": 2.0}), **kw)["me"]
    ok2 = np.isfinite(scaled.data["p_cu_ac"])
    np.testing.assert_allclose(scaled.data["p_cu_ac"][ok2], np.broadcast_to(2 * s0 * f1**2, ok2.shape)[ok2],
                               rtol=1e-9)
    assert any("k_AC,cal = 2" in n for n in scaled.notes)


def test_plan_parts_and_signatures():
    from torqueforge import core

    m = Model.from_inputs(_inputs())
    m.update({"run_rotation": True, "rotation_span": "full", "run_effmap": True}, "analyses")
    m.update({"ac_method": "submodel"}, "winding")  # one setting for every analysis (Windings tab)
    plan = m.plan()
    assert plan["ac_rotation"] and plan["ac_map"] and not plan["ac_open_circuit"]  # (no open circuit ticked)
    assert plan["ac_settings"]["map_method"] == "submodel"
    assert plan["counts"]["ac_rotation"] == 1 and plan["ac_inputs"]["winding"].shape == "hairpin"  # from FEMM
    assert core.ac_from_femm("ac_rotation", plan) and core.ac_from_femm("ac_map", plan)
    mat, a = core.material_values(m._inp), m._inp["analyses"]
    sig = core.part_signature("ac_rotation", plan, mat, a)
    # from FEMM: the rotor positions of the rotation are its positions too
    m.update({"steps_per_60": int(plan["steps_per_60"]) + 2}, "analyses")
    assert core.part_signature("ac_rotation", m.plan(), mat, m._inp["analyses"]) != sig
    m.update({"ac_source": "own"}, "winding")
    own = core.part_signature("ac_rotation", m.plan(), mat, m._inp["analyses"])
    assert m.plan()["counts"]["ac_rotation"] > 1
    m.update({"steps_per_60": int(plan["steps_per_60"])}, "analyses")
    assert core.part_signature("ac_rotation", m.plan(), mat, m._inp["analyses"]) == own  # own runs: not FEMM's
    m.update({"ac_source": "femm"}, "winding")
    assert core.part_signature("ac_rotation", m.plan(), mat, m._inp["analyses"]) == sig
    # A, B: the speed of the Operating Point below n_max is evaluated live – the same fingerprint
    m.update({"speed_rpm": 0.5 * float(plan["n_max"])}, "operating")
    assert core.part_signature("ac_rotation", m.plan(), mat, a) == sig
    # the winding (k_Cu: an input of the resistance only, not of the FEMM model) changes it
    m.update({"cu_fill": 0.4}, "winding")
    assert core.part_signature("ac_rotation", m.plan(), core.material_values(m._inp), a) != sig
    # B+: the speed enters the solution
    m.update({"ac_method": "iterated"}, "winding")
    assert not core.ac_from_femm("ac_rotation", m.plan())  # B+: own runs
    assert m.plan()["ac_settings"]["map_method"] == "submodel"  # the loss maps: B (B+ only at one speed)
    s1 = core.part_signature("ac_rotation", m.plan(), core.material_values(m._inp), m._inp["analyses"])
    m.update({"speed_rpm": 0.25 * float(plan["n_max"])}, "operating")
    assert core.part_signature("ac_rotation", m.plan(), core.material_values(m._inp), m._inp["analyses"]) != s1


def test_loss_table_and_project_file(case):
    from torqueforge import core, project
    from torqueforge.femm.losses import IronLossResult
    from torqueforge.femm.runner import StudyResult

    op = am.operating_point(case.fm, case.wd, "hybrid", speed_rpm=6000.0, n_max_rpm=12000.0, samples=SAMPLES,
                            curve_points=2)
    res = IronLossResult(100.0, 6000.0, {}, {}, {}, np.zeros(0), 1, copper_stator=500.0)
    core.add_ac_losses(res, op, 3000.0)
    assert res.copper_ac == pytest.approx(op.excess_at(3000.0))
    assert res.copper_stator == pytest.approx(500.0 + op.excess_at(3000.0))
    assert any("AC" in w for w in res.warnings)
    res_k = IronLossResult(100.0, 6000.0, {}, {}, {}, np.zeros(0), 1, copper_stator=500.0)
    core.add_ac_losses(res_k, op, 3000.0, 1.5)  # k_AC,cal: on the excess (and its circulating part), not on DC
    assert res_k.copper_ac == pytest.approx(1.5 * op.excess_at(3000.0))
    assert res_k.copper_stator == pytest.approx(500.0 + 1.5 * op.excess_at(3000.0))
    if res.copper_ac_circulating is not None:
        assert res_k.copper_ac_circulating == pytest.approx(1.5 * res.copper_ac_circulating)
    assert any("k_AC,cal = 1.5" in w for w in res_k.warnings)
    op_c =am.AcOperatingPoint("iterated", 6000.0, op.result)  # B+: its run speed only
    res2 = IronLossResult(100.0, 6000.0, {}, {}, {}, np.zeros(0), 1, copper_stator=500.0)
    core.add_ac_losses(res2, op_c, 3000.0)
    assert res2.copper_ac is None and res2.copper_stator == 500.0 and "run the analysis again" in res2.warnings[-1]
    study = StudyResult(model=case.fm, fem_file="", ac_rotation=op)
    back = project.results_from_bytes(project.results_to_bytes(study))
    assert back.ac_rotation.result.p_active == pytest.approx(op.result.p_active)
    assert back.ac_rotation.winding.shape == "hairpin"
    assert back.ac_rotation.excess_at(3000.0) == pytest.approx(op.excess_at(3000.0))
    rows = __import__("torqueforge.femm.report", fromlist=["summary_rows"]).summary_rows(study, "spmsm")
    names = [r[1] for r in rows if r[0] == "AC winding losses"]
    assert "k_AC = P / P_DC (active part)" in names


def test_analyses_card():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import torqueforge.gui.app as tf_app

    w = tf_app.MainWindow()
    try:
        assert "ac_losses" not in [c.key for c, _rk, _s, _b in w._analysis_cards]
        assert not any(k.startswith("ac_") for k in w.analysis_form.values())  # not in the Analyses tab
        w.analysis_form.set_values({"run_rotation": True, "rotation_span": "full", "run_effmap": True})
        w.ac_form.set_values({"ac_method": "hybrid"})  # Windings tab: one setting for every analysis
        w.on_ac_changed("ac_method")
        text = w.analysis_info.text()
        assert "AC winding losses at the operating point" in text and "AC winding losses of the efficiency map" in text
        assert "no further FEMM steps" in text
        plan, _pending = w.sync_session().plan_status()
        assert plan["ac_inputs"]["winding"].shape == w.winding_panel.conductor_shape
        assert "AC losses A (from FEMM)" in card_line("rotation", plan, ())
        assert "AC losses A (from FEMM)" in card_line("effmap", plan, ())
        assert w._collect_inputs()["winding"]["ac_method"] == "hybrid"  # saved with the winding
        assert "ac_shape" not in w.ac_form.values() and "conductor_shape" in w.winding_form.values()
        w.winding_form.set_values({"conductor_shape": "hairpin"})
        w.winding_form.changed.emit("conductor_shape")
        assert w.winding_panel.wanted_conductor_shape == "hairpin"
        assert w._collect_inputs()["winding"]["conductor_shape"] == "hairpin"
        assert "ac_rotation" in window_common.CARD_PARTS["rotation"] and "ac_map" in window_common.CARD_PARTS["effmap"]
    finally:
        w._changed = lambda *a, **k: None
        w.removeEventFilter(w)  # (no unsaved-changes question at the close)
        w.close()


# ---------------------------------------------------------------------------------------------- with FEMM
@pytest.fixture(scope="module")
def femm_case(case):
    pytest.importorskip("femm")
    from torqueforge.femm.runner import FemmStudy

    try:
        study = FemmStudy(case.fm, headless=True, instances=4)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"FEMM not available: {e}")
    try:
        rot = study.execute([study.rotation_jobs(360.0, 8, 6000.0, True)])[0]  # 48 positions (4 per slot pitch)
        lm = study.execute([study.loss_map_jobs([0.0, 1.0], [0.0], 48, half=True)])[0]
    finally:
        study.close()
    return SimpleNamespace(rot=rot, lm=lm)


@pytest.mark.femm
def test_rotation_field_from_femm_matches_the_own_run(case, femm_case):
    """A and B from the FEMM rotation's slot outlines (no field run of their own) against the own field run with the
    conductors drawn: within 2 % (this machine: −1.0 % at 48 positions and more)."""
    n_max = 15000.0
    own = {m: am.operating_point(case.fm, case.wd, m, speed_rpm=6000.0, n_max_rpm=n_max, samples=48, curve_points=3)
           for m in am.SPEED_METHODS}
    for method in am.SPEED_METHODS:
        fem = am.femm_operating_point(case.fm, case.wd, method, femm_case.rot, speed_rpm=6000.0, n_max_rpm=n_max,
                                      curve_points=3)
        assert fem.source == "femm" and fem.samples == 48
        for n in (6000.0, 15000.0):
            assert fem.excess_at(n) == pytest.approx(own[method].excess_at(n), rel=2e-2)
        assert not any("fewer than 4 per slot pitch" in x for x in fem.notes)


@pytest.mark.femm
def test_loss_map_keeps_the_slot_outlines_and_gives_the_ac_table(case, femm_case):
    lm = femm_case.lm
    assert lm.slot_edge is not None and lm.slot_edge.dtype == np.float32
    assert lm.slot_edge.shape[:4] == (1, 1, 2, 1) and lm.slot_edge.shape[4] == 24  # half of 48 solved
    assert lm.motor_part().slot_edge is None or lm.motor_part() is lm  # (the parts of the maps leave them out)
    n_max = 15000.0
    data = am.femm_map_table(case.fm, case.wd, "submodel", lm, n_max_rpm=n_max, n_freq=4)
    assert data.source == "femm" and data.matches(lm)
    own = am.map_table(case.fm, case.wd, "submodel", current_fractions=[0.0, 1.0], gammas=[0.0], n_max_rpm=n_max,
                       samples=48, n_freq=4)
    f1 = n_max / 60 * case.p
    np.testing.assert_allclose(data.excess(f1), own.excess(f1), rtol=2e-2)
    np.testing.assert_allclose(data.p_dc, own.p_dc, rtol=1e-6)


def test_ac_parts_from_femm_share_one_mesh(monkeypatch):
    """Rotation, open circuit and map with the same top speed (n_max ≥ the speed) mesh the resolved conductors once."""
    from types import SimpleNamespace

    from torqueforge.femm import runner
    from torqueforge_transient import ac_multistatic as am

    built, used = [], []
    monkeypatch.setattr(am, "_unskewed", lambda m: m)
    monkeypatch.setattr(am, "build_winding_machine", lambda m, wd, **k: built.append(k["f1_mesh_hz"]) or object())
    monkeypatch.setattr(am, "femm_operating_point", lambda *a, mach=None, **k: used.append(mach) or SimpleNamespace())
    monkeypatch.setattr(am, "femm_map_table", lambda *a, mach=None, **k: used.append(mach) or SimpleNamespace())
    sweep = SimpleNamespace(slot_edge=1)
    plan = {"ac_rotation": True, "ac_open_circuit": True, "ac_map": True, "span_el": 360.0, "oc_span_el": 360.0,
            "ac_settings": {"source": "femm", "rotation": "hybrid", "open_circuit": "hybrid", "map_method": "submodel",
                            "map_freqs": 4, "samples": 24, "calibration": "off"},
            "ac_inputs": {"winding": None, "speed_rpm": 3000.0, "n_max": 12000.0}}
    res = SimpleNamespace(rotation=sweep, open_circuit=sweep, lossmap=sweep)
    runner.run_ac_parts(SimpleNamespace(pole_pairs=4), plan, res)
    assert built == [12000.0 / 60 * 4] and len(used) == 3 and len({id(m) for m in used}) == 1
