"""Stale results are never shown as current: every stored part carries a complete
fingerprint; the API, ``engine.evaluate``, the GUI and the 3D classes show a part only while it belongs to the current
inputs, the others are left out with one stale notice – and come back when their inputs do. No FEMM run."""

from __future__ import annotations

import pytest

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.runner import StudyResult


def _stored(m: Model, **parts) -> Model:
    """``m`` with stored results ``parts`` (part -> placeholder object) stamped with the fingerprints of now."""
    sigs = core.part_signatures(m._inp, tuple(parts))
    done = core.stamp_currents(sigs, core.current_signatures(core.excitation_values(m._inp)))
    m._study = StudyResult(model=None, fem_file="", **{core.RESULT_FIELD[p]: v for p, v in parts.items()})
    m._done, m._sig = done, core.signature_of(m._inp)
    return m


def _sleeved() -> Model:
    return Model("spmsm").set_rotor(rotor_sleeve=True, sleeve_thickness=1.0)


# ---------------------------------------------------------------------------------------------- mechanics
def test_sleeve_material_makes_only_the_mechanics_stale():
    """CFRP -> titanium changes the solution of the centrifugal stresses: they are left out with the notice
    (not evaluated with the titanium strength), the rotation stays; back to CFRP they are current again."""
    m = _stored(_sleeved(), rotation="R", mechanics="M")
    assert m.stale == [] and m._valid()[0].mechanics == "M"
    for key, value in (("sleeve_material", "titanium"), ("sleeve_interference", 0.05)):
        before = m.get(key)
        m.set(key, value)
        study, done = m._valid()
        assert study.mechanics is None and study.rotation == "R" and m.stale == ["mechanics"]
        assert "mechanics" not in done and "rotation" in done and "mechanics" not in m.inputs["done"]
        m.set(key, before)
        assert m.stale == [] and m._valid()[0].mechanics == "M"


def test_mechanics_mesh_is_a_setting_of_the_mechanics():
    """The mechanical mesh changes the solution (another element size)."""
    m = _stored(_sleeved(), mechanics="M")
    m.set_analyses(mechanics_mesh="fine" if m.inputs["analyses"]["mech_mesh"] != "fine" else "coarse")
    assert m._valid()[0] is None and m.stale == ["mechanics"]


def test_mechanics_only_inputs_keep_the_other_results():
    """The lamination's Young's modulus, the magnet bond and the wedge data enter only the mechanics: they
    make it stale instead of discarding every result. The strengths only enter its evaluation (live)."""
    for key, value in (("mech_E_iron", 210.0), ("mech_magnet", "bonded")):
        m = _stored(_sleeved(), rotation="R", fluxmap="F", mechanics="M")
        model = core.signature_of(m._inp)
        m.set(key, value)
        assert core.signature_of(m._inp) == model, key  # not an input of the magnetic model
        study, _ = m._valid()
        assert study is not None and study.rotation == "R" and study.fluxmap == "F" and study.mechanics is None, key
    m = _stored(_sleeved(), mechanics="M")
    m.set("mech_yield", 420.0)
    assert m.stale == [] and m._valid()[0].mechanics == "M"  # yield strength: the safety factor only
    for key in core.MECH_KEYS:
        assert key in core.LIVE_KEYS


def test_shaft_joint_makes_only_the_mechanics_stale_and_its_strength_is_live():
    """The shaft–hub joint and its interference enter the mechanics solution (its fingerprint), the shaft's
    yield strength only its safety factor."""
    for key, value in (("shaft_hub_joint", "press"), ("shaft_hub_joint", "bonded")):
        m = _stored(_sleeved(), rotation="R", mechanics="M")
        m.set(key, value)
        study, _ = m._valid()
        assert study is not None and study.rotation == "R" and study.mechanics is None, (key, value)
    m = _stored(_sleeved(), mechanics="M")
    m.set("shaft_yield_strength", 500.0)
    assert m.stale == [] and m._valid()[0].mechanics == "M"


def test_stored_fingerprints_without_the_solver_version_are_stale():
    """A part whose solver changed (``core.PART_VERSION``) is stale in projects of earlier versions."""
    m = _stored(_sleeved(), mechanics="M")
    plan = core.plan_of(m._inp | {"analyses": m._inp["analyses"] | {"run_mech": True}})
    sig = core.part_signature("mechanics", plan, core.material_values(m._inp), m._inp["analyses"])
    assert sig == m._done["mechanics"] and "'v2'" in sig
    m._done["mechanics"] = sig.replace(", 'v2')", ")")  # the fingerprint of an earlier version
    assert m.stale == ["mechanics"]


# ---------------------------------------------------------------------------------------------- demagnetisation
def _demag_model() -> Model:
    m = Model("ipmsm_v")
    m.set_analyses(run_demag=True, demag_sc=True, run_torque_speed=True, torque_speed_method="fast", run_fluxmap=False)
    return m


def test_winding_temperature_and_dc_voltage_make_the_short_circuit_stale():
    """R_s (winding temperature) and U_dc enter the short circuit: the check is stale, the coercivity and the
    tolerance stay live."""
    for key, value in (("cu_temp", 20.0), ("u_dc", 300.0)):
        m = _stored(_demag_model(), angle_sweep="A", demag="D")
        assert m.stale == []
        m.set(key, value)
        study, _ = m._valid()
        assert study.demag is None and study.angle_sweep == "A" and m.stale == ["demagnetization"], key
    m = _stored(_demag_model(), angle_sweep="A", demag="D")
    m.set("magnet_hcj", 1500.0)
    assert m.stale == []


def test_the_flux_basis_is_part_of_the_demagnetisation_fingerprint():
    """A check whose short circuit used the current angle sweep is stale once the flux maps are ticked (a new
    run takes them); unticked again it is current."""
    m = _stored(_demag_model(), angle_sweep="A", demag="D")
    m.set_analyses(run_fluxmap=True)
    assert m.stale == ["demagnetization"]
    plan = core.plan_of(m._inp)
    core.prepare_demag(plan, m._inp, *m._valid())
    assert plan["demag_basis"] is None and "fluxmap" in plan["demag_basis_sig"]  # the run's own maps, not the sweep
    m.set_analyses(run_fluxmap=False)
    assert m.stale == []
    plan = core.plan_of(m._inp)
    core.prepare_demag(plan, m._inp, *m._valid())
    assert plan["demag_basis"] == "A"  # the stored sweep


def test_unticked_parts_stay_current_and_settings_changes_make_them_stale():
    """A part is checked with the settings it would be solved with – ticked or not; a changed setting makes it
    stale, going back makes it current again."""
    m = _stored(Model("spmsm").set_analyses(run_rotation=True), rotation="R", fluxmap="F")
    m.set_analyses(run_rotation=False, run_fluxmap=False, run_torque_speed=False)
    assert m.stale == []
    steps = m.inputs["analyses"]["steps_per_60"]
    m.set_analyses(steps_per_60=steps + 6)
    assert m.stale == ["rotation"] and m._valid()[0].fluxmap == "F"
    m.set_analyses(steps_per_60=steps)
    assert m.stale == []


def test_evaluate_leaves_stale_parts_out_with_the_notice():
    """``engine.evaluate`` with the fingerprints: only current parts, the stale ones named with the one notice."""
    m = _stored(_sleeved(), mechanics="M")
    m.set("sleeve_material", "titanium")
    from torqueforge.engine import evaluate

    out = evaluate(m._inp, m._study, m._done)
    assert out["mechanics"] is None and out["study"] is None and out["stale"] == ["centrifugal stresses"]
    assert out["notes"].startswith(core.STALE_PREFIX) and "centrifugal stresses" in out["notes"]


# ---------------------------------------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def win():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.close()


def test_gui_shows_the_stale_notice_and_brings_the_part_back(win, monkeypatch):
    """In the GUI: the mechanics are left out with the notice over the results and in the status line."""
    w = win
    w.type_combo.set_type("spmsm")
    w.on_type_changed()
    shown = []
    monkeypatch.setattr(w.results_panel, "show_study", lambda study, *a, **k: shown.append(study))
    monkeypatch.setattr(w, "_derived", lambda study, *a: {})
    w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "cfrp"})
    done = core.stamp_currents(core.part_signatures(w._collect_inputs(), ("rotation", "mechanics")),
                               core.current_signatures(w.excitation_values()))
    try:
        w._set_stored(StudyResult(model=None, fem_file="", rotation="R", mechanics="M"), done)
        assert shown[-1].mechanics == "M" and not w.results_panel.stale_parts
        w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "titanium"})
        w._check_results_current()
        rp = w.results_panel
        assert shown[-1].mechanics is None and shown[-1].rotation == "R" and "mechanics" not in w._done
        assert rp.stale_parts == ["centrifugal stresses"] and rp.status.text().startswith(core.STALE_PREFIX)
        assert rp.stale_label.text() == rp.stale_text() and not rp.stale_label.isHidden()
        w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "cfrp"})
        w._check_results_current()
        assert shown[-1].mechanics == "M" and not rp.stale_parts and rp.stale_label.isHidden()
        assert w._done.get("mechanics") == done["mechanics"]
    finally:
        w.results_panel.study = None
        w._set_stored(None, {})


def _spec(w, *parts):
    """The run of ``parts`` prepared for the inputs of the window ``w`` (without a FEMM model)."""
    from torqueforge.engine import RunSpec

    s = w.sync_session()
    return RunSpec(model=None, plan={}, run_parts=core.part_signatures(s.inputs, parts), signature=w._result_signature(),
                   currents=core.current_signatures(core.excitation_values(s.inputs)), kept=None, kept_done={},
                   inputs=s.inputs)


def test_gui_run_whose_currents_changed_reports_no_torque(win, monkeypatch):
    """Î changed while FEMM was running – the run's single position belongs to the old current: the status
    says so, no torque, and the position label of the field is cleared."""
    from types import SimpleNamespace

    w = win
    monkeypatch.setattr(w, "_derived", lambda study, *a: {})
    w.results_panel.pos_label.setText("Position 1/4: T = 62.68 Nm")
    w._run_spec, w._run_timing = _spec(w, "static"), None
    i_peak = w.excitation_form.values()["current_peak"]
    w.excitation_form.set_values({"current_peak": i_peak * 0.8})
    try:
        w._on_femm_done(StudyResult(model=None, fem_file="", static=SimpleNamespace(torque_nm=64.69), elapsed=2.8,
                                    instances=1), None)
        text = w.results_panel.status.text()
        assert "Nm" not in text and core.STALE_PREFIX in text and "single position" in text
        assert w.results_panel.study is None and w.results_panel.pos_label.text() == ""
    finally:
        w.excitation_form.set_values({"current_peak": i_peak})
        w._set_stored(None, {})


def test_gui_stale_efficiency_maps_leave_the_cycle_losses_out(win, monkeypatch):
    """After a change of an efficiency-map input the maps are not recomputed on the fly – the maps and
    the drive-cycle losses are left out together (no old motor map with a new generator map)."""
    from types import SimpleNamespace

    w = win
    lossmap = SimpleNamespace()
    study = SimpleNamespace(rotation=None, open_circuit=None, lossmap=lossmap, mechanics=None, demag=None,
                            fluxmap=None, angle_sweep=None, torque_speed_basis=None)
    w.analysis_form.set_values({"run_effmap": True, "run_cycle_losses": True})
    w.lp_form.set_values({"lp_on": True})
    monkeypatch.setattr(core, "load_profile_input", lambda *a: (object(), ""))
    monkeypatch.setattr(core, "load_profile_of", lambda *a, **k: pytest.fail("cycle losses from stale maps"))
    w.session.derived._cache["effmaps"] = (lossmap, ("the earlier inputs",), ({"me": object()}, ""))
    try:
        out = w._derived(study, maps="keep")
        assert out["effmaps"] is None and out["profile_losses"] is None  # efficiency maps, cycle losses
        assert out["stale"] == ["efficiency maps", "drive-cycle losses"]
    finally:
        w.session.derived.clear("effmaps")
        w.lp_form.set_values({"lp_on": False})
        w.analysis_form.set_values({"run_effmap": False, "run_cycle_losses": False})


# ---------------------------------------------------------------------------------------------- 3D classes
def test_3d_tables_follow_the_speed_live():
    """The induced voltages, the air-gap power and the efficiency follow the speed of the inputs (the field
    solutions do not depend on it)."""
    from torqueforge3d.report3d import at_speed, loss_rows, study_rows

    run = {"fem3d": {"speed": 3000.0, "emf_fundamental": 251.5, "emf_line_fundamental": 435.6, "emf_peak": 260.0,
                     "torque_mean": 34.5, "psi_d": 0.8, "psi_q": 0.3, "positions": 6, "emf_thd_pct": 2.0}}
    now = at_speed(run, 300.0)["fem3d"]
    assert now["speed"] == 300.0 and now["emf_fundamental"] == pytest.approx(25.15)
    assert now["emf_thd_pct"] == 2.0 and run["fem3d"]["speed"] == 3000.0  # (a copy)
    ctx = {"params": {"speed": 300.0, "current": 50.0, "gamma": 0.0, "connection": "star"}, "pole_pairs": 40,
           "copper": {"R_s": 0.025, "error": ""}, "summaries": {"rotation": run}}
    rows = {r[1]: r[2] for r in study_rows(ctx) + loss_rows(ctx)}
    assert rows["Induced voltage at 300 rpm, phase winding (fundamental, peak)"] == "25.15"
    power = next(v for k, v in rows.items() if k.startswith("Air-gap power"))
    assert "300 rpm" in next(k for k in rows if k.startswith("Air-gap power"))
    assert float(power) == pytest.approx(34.5 * 300 * 3.141592653589793 / 30, rel=1e-3)


def test_3d_result_keys_leave_out_what_the_solutions_do_not_use():
    """Speed, loss data, coercivity and the number of processes do not discard 3D solutions; the
    drive limit Î_max is an input of the TFM's flux maps."""
    from torqueforge3d.afm import gui_afm
    from torqueforge3d.tfm import gui_tfm
    from torqueforge3d.workspace3d import LIVE_3D_KEYS

    for key in ("speed", "processes3d", "cal_fe_stator", "cal_pm", "magnet_hcj", "stator_k_e", "magnet_sigma"):
        assert key in LIVE_3D_KEYS and key in gui_tfm.NOT_RESULT_KEYS and key in gui_afm.NOT_RESULT_KEYS
    assert "fill_factor" in gui_afm.NOT_RESULT_KEYS
    for key in ("stator_steel", "stator_bh", "magnet", "magnet_br", "stator_stacking"):  # the field model's data
        assert key not in gui_tfm.NOT_RESULT_KEYS and key not in gui_afm.NOT_RESULT_KEYS


def test_demag_check_gets_the_coercivity_and_a_new_grade_makes_it_stale():
    """The run gets the coercivity data (the critical current is re-solved with them) and the winding
    temperature; a magnet grade with another coercivity makes the critical current stale – the check (its shares are
    evaluated live with the coercivity) stays current."""
    m = _demag_model()
    plan = core.plan_of(m._inp | {"analyses": m._inp["analyses"] | {"run_demag": True}})
    ds = plan["demag_settings"]
    assert ds["coercivity"]["hcj20"] > 0 and ds["winding_temp"] == m._inp["temperature"]["cu_temp"]
    m = _stored(_demag_model().set("magnet_grade", "custom"), angle_sweep="A", demag="D", demag_crit="C")
    m.set("magnet_hcj", 900.0)  # the coercivity of the custom magnet: only the critical current is stale
    assert m.stale == ["critical_current"] and m._valid()[0].angle_sweep == "A" and m._valid()[0].demag == "D"
