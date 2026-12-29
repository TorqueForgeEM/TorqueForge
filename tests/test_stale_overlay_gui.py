"""Stale results greyed: results whose inputs changed stay on show in their result tabs, greyed by the
stale overlay with "Reset Settings" (the inputs of the results again) and "Run Simulation" (the run of the analyses).
Live inputs (evaluated without a new run) grey nothing. No FEMM run: the shown study is recorded by a stand-in of
``ResultsPanel.show_study``."""

from __future__ import annotations

import os

from torqueforge.gui import window_project

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from torqueforge import core
from torqueforge.femm.runner import StudyResult
from torqueforge.gui.results_panel import STALE_CYCLE, STALE_EFFMAPS, stale_tabs


@pytest.fixture(scope="module")
def win():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    w.type_combo.set_type("spmsm")
    w.on_type_changed()
    yield w
    w.close()


@pytest.fixture
def shown(win, monkeypatch):
    """The studies the panel was asked to show (its study is set as show_study would)."""
    rp = win.results_panel
    out = []

    def show(study, *a, **k):
        out.append(study)
        rp.study = study

    monkeypatch.setattr(rp, "show_study", show)
    monkeypatch.setattr(win, "_derived", lambda study, *a, **k: {})
    win.material_forms["rotor_sleeve"].set_values({"sleeve_material": "cfrp"})
    yield out
    win._set_stored(None, {})
    win.material_forms["rotor_sleeve"].set_values({"sleeve_material": "cfrp"})


def _store(w, *parts, **fields):
    done = core.stamp_currents(core.part_signatures(w._collect_inputs(), parts), core.current_signatures(w.excitation_values()))
    w._set_stored(StudyResult(model=None, fem_file="", **fields), done)
    return done


def _overlay_shown(rp) -> bool:
    return not rp.stale_overlay.isHidden() and rp.stale_overlay.parent() is rp.tabs.currentWidget()


def test_stale_tabs_of_the_parts():
    assert stale_tabs([]) == set()
    assert stale_tabs(["mechanics"]) == {"mechanics", "fields", "table"}
    assert stale_tabs([STALE_EFFMAPS]) == {"efficiency", "load_profile", "table"}
    assert stale_tabs([STALE_CYCLE]) == {"load_profile", "table"}
    assert stale_tabs(["all", "rotation"]) == {"all"}


def test_a_stale_part_stays_shown_greyed_and_reset_brings_its_inputs_back(win, shown):
    w, rp = win, win.results_panel
    done = _store(w, "rotation", "mechanics", rotation="R", mechanics="M")
    assert shown[-1].mechanics == "M" and not rp.stale_tabs and rp.stale_overlay.isHidden()
    n = len(shown)
    w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "titanium"})  # a setting of the mechanics
    w._check_results_current()
    # shown as they were (not redrawn), greyed where the mechanics are; the current results lack them
    assert len(shown) == n and rp.study.mechanics == "M" and w._frozen
    assert rp.stale_tabs == {"mechanics", "fields", "table"}
    assert w._results_study().mechanics is None and w._results_study().rotation == "R"
    assert "mechanics" not in w._done and "mechanics" not in w._collect_inputs()["done"]
    rp.tabs.setCurrentIndex(0)  # Data Table: greyed
    assert _overlay_shown(rp)
    assert rp.stale_overlay.reset_btn.text() == "Reset Settings" and rp.stale_overlay.run_btn.text() == "Run Simulation"
    assert rp.stale_overlay.run_btn.objectName() == "primary"  # (the brand blue of the primary buttons)
    rp.tabs.setCurrentIndex(rp._eff_index)  # not affected: not greyed
    assert rp.stale_overlay.isHidden()
    rp.tabs.setCurrentIndex(0)
    rp.stale_overlay.reset_btn.click()
    assert w.material_forms["rotor_sleeve"].values()["sleeve_material"] == "cfrp"
    assert not w._frozen and not rp.stale_tabs and rp.stale_overlay.isHidden()
    assert w._done.get("mechanics") == done["mechanics"] and rp.study.mechanics == "M"
    assert core.STALE_PREFIX not in rp.status.text() and rp.stale_label.isHidden()


def test_going_back_by_hand_ends_the_grey(win, shown):
    w, rp = win, win.results_panel
    _store(w, "rotation", "mechanics", rotation="R", mechanics="M")
    w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "titanium"})
    w._check_results_current()
    assert rp.stale_tabs
    w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "cfrp"})
    w._check_results_current()
    assert not rp.stale_tabs and not w._frozen and shown[-1].mechanics == "M"


def test_live_inputs_grey_nothing(win, shown):
    w, rp = win, win.results_panel
    _store(w, "rotation", "mechanics", rotation="R", mechanics="M")
    speed = w.speed_form.values()["speed_rpm"]
    try:
        w.speed_form.set_values({"speed_rpm": speed + 500.0})  # evaluated live (no new run)
        w._check_results_current()
        assert not rp.stale_tabs and not w._frozen and rp.stale_overlay.isHidden()
    finally:
        w.speed_form.set_values({"speed_rpm": speed})


def test_a_model_change_keeps_the_results_greyed_and_reset_restores_them(win, shown):
    w, rp = win, win.results_panel
    done = _store(w, "rotation", "mechanics", rotation="R", mechanics="M")
    length = w.stator_form.values()["stack_length"]
    w.stator_form.set_values({"stack_length": length + 10.0})  # the model: every result
    w._check_results_current()
    assert w.session.outdated and rp.study.rotation == "R" and rp.stale_tabs == {"all"}
    assert w._results_study() is None and w._collect_inputs()["done"] == {} and not w._done
    rp.tabs.setCurrentIndex(rp._field_index)
    assert _overlay_shown(rp) and "Reset Settings" in rp.stale_text()
    rp.stale_overlay.reset_btn.click()
    assert w.stator_form.values()["stack_length"] == pytest.approx(length)
    assert not w.session.outdated and not rp.stale_tabs and rp.stale_overlay.isHidden()
    assert w._done.get("rotation") == done["rotation"] and rp.study.mechanics == "M"


def test_a_model_change_undone_by_hand_brings_the_results_back(win, shown):
    w, rp = win, win.results_panel
    _store(w, "rotation", rotation="R")
    length = w.stator_form.values()["stack_length"]
    w.stator_form.set_values({"stack_length": length + 10.0})
    w._check_results_current()
    assert w.session.outdated
    w.stator_form.set_values({"stack_length": length})
    w._check_results_current()
    assert not w.session.outdated and not rp.stale_tabs and w._results_study().rotation == "R"


def test_run_simulation_starts_the_run(win, shown):
    w, rp = win, win.results_panel
    _store(w, "rotation", "mechanics", rotation="R", mechanics="M")
    w.material_forms["rotor_sleeve"].set_values({"sleeve_material": "titanium"})
    w._check_results_current()
    runs = []
    rp.run_requested.connect(lambda: runs.append(1))
    rp.tabs.setCurrentIndex(0)
    rp.stale_overlay.run_btn.click()
    assert runs == [1]
    rp.set_running(True)  # (while it runs: no Reset / Run over the results)
    assert rp.stale_overlay.isHidden()
    rp.set_running(False)
    assert _overlay_shown(rp)


def test_stale_efficiency_maps_stay_shown_greyed(win):
    """Changed efficiency-map settings: the maps shown stay (greyed) instead of being left out."""
    w, rp = win, win.results_panel
    maps, prof = {"me": object()}, object()
    rp.derived_shown = {"effmaps": maps, "load_profile": "LP", "profile_losses": prof}
    try:
        out = w._keep_shown_derived({"load_profile": "LP", "stale": [STALE_EFFMAPS, STALE_CYCLE]})
        assert out["effmaps"] is maps and out["profile_losses"] is prof and w._grey_derived == [STALE_EFFMAPS, STALE_CYCLE]
        out = w._keep_shown_derived({"effmaps": {"me": 1}, "load_profile": "LP", "profile_losses": "NEW", "stale": []})
        assert out["effmaps"] == {"me": 1} and out["profile_losses"] == "NEW" and w._grey_derived == []
    finally:
        rp.derived_shown, w._grey_derived = None, []


def test_the_inputs_of_the_results_are_saved_with_the_project(win, shown, monkeypatch, tmp_path):

    w = win
    _store(w, "rotation", rotation="R")
    saved = {}
    monkeypatch.setattr(window_project, "save_project_file", lambda path, inputs, *_results: saved.update(inputs=inputs))
    monkeypatch.setattr(w.session.derived, "snapshot", lambda study: None)
    assert w._write_project(str(tmp_path / "p.tqf"))
    ri = saved["inputs"]["result_inputs"]
    assert ri["stator"] == saved["inputs"]["stator"] and "done" not in ri and "result_inputs" not in ri
    assert "result_inputs" not in core.extra_sections(saved["inputs"])  # (read, not carried over as foreign)
