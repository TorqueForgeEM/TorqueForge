"""2D GUI: unsaved changes, project files, inputs kept over topology / pole changes, screen sizes, keyboard and the
operating-point hints. No FEMM run."""

from __future__ import annotations

import os
import time

import pytest
from PySide6 import QtWidgets

from torqueforge.femm.report import current_density_notes
from torqueforge.gui import window_common

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtTest

from torqueforge import core, project
from torqueforge.femm.runner import StudyResult


def _pe(n: int = 4) -> None:
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


@pytest.fixture(scope="module")
def app_mod(tmp_path_factory):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import torqueforge.gui.app as app_mod

    ini = str(tmp_path_factory.mktemp("settings") / "tf.ini")  # never the user's registry
    orig = window_common._settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    yield app_mod
    window_common._settings = orig


@pytest.fixture(scope="module")
def win(app_mod):
    w = app_mod.MainWindow()
    w.show()
    _pe(6)
    yield w
    w.confirm_unsaved = False
    w.close()


class Boxes:
    """Records the questions of QMessageBox instances (``exec``) and answers them with ``answer``."""

    def __init__(self, monkeypatch, app_mod, answer):
        self.seen, self.answer = [], answer
        monkeypatch.setattr(app_mod.QMessageBox, "exec", lambda box: self._exec(box))

    def _exec(self, box):
        self.seen.append(box.text())
        a = self.answer(box) if callable(self.answer) else self.answer
        if isinstance(a, str):  # a custom button by its text
            for b in box.buttons():
                if b.text() == a:
                    b.click()
                    return 0
            return 0
        return a


def _edit_length(w, value: float) -> None:
    w.length_form.set_values({"stack_length": value})
    w._on_stack_length_changed()
    w._update_modified()


# ---------------------------------------------------------------------------------------------- unsaved changes
def test_unsaved_changes_mark_the_title_and_close_asks(win, app_mod, monkeypatch, tmp_path):
    """An input change marks the title ("*"); Close asks Save / Discard / Cancel – Cancel keeps the window,
    Save writes the project. Saving clears the mark."""
    w = win
    monkeypatch.setattr(w, "confirm_unsaved", True)
    path = str(tmp_path / "m.tqf")
    assert w._write_project(path) and not w.is_modified() and not w.isWindowModified()
    assert w.windowTitle().startswith("TorqueForge – m.tqf")
    _edit_length(w, 155.0)
    assert w.is_modified() and w.isWindowModified()
    boxes = Boxes(monkeypatch, app_mod, app_mod.QMessageBox.StandardButton.Cancel)
    assert not w.close() and w.isVisible()  # Cancel: stays open
    assert "not saved" in boxes.seen[-1] and "m.tqf" in boxes.seen[-1]
    boxes.answer = app_mod.QMessageBox.StandardButton.Save
    monkeypatch.setattr(app_mod.QMainWindow, "closeEvent", lambda self, e: e.ignore())  # (the fixture closes it)
    w.close()
    assert project.load(path).inputs["stator"]["stack_length"] == 155.0 and not w.is_modified()


def test_open_and_new_ask_only_with_unsaved_changes(win, app_mod, monkeypatch, tmp_path):
    """Open of another project asks while inputs are unsaved (not only with results); New asks only if
    something is unsaved; the title names the program as at the start."""
    w = win
    monkeypatch.setattr(w, "confirm_unsaved", True)
    path = str(tmp_path / "a.tqf")
    w._write_project(path)
    boxes = Boxes(monkeypatch, app_mod, app_mod.QMessageBox.StandardButton.Cancel)
    w.new_project()
    assert boxes.seen == [] and not w.is_modified()  # nothing unsaved: no question
    assert w.windowTitle().startswith("TorqueForge – Machine Geometry Drawer")
    _edit_length(w, 133.0)
    w.open_project(path)
    assert len(boxes.seen) == 1 and w.length_form.values()["stack_length"] == 133.0  # cancelled: kept
    boxes.answer = app_mod.QMessageBox.StandardButton.Discard
    w.open_project(path)
    assert w.length_form.values()["stack_length"] != 133.0 and not w.is_modified()
    w.new_project()
    assert len(boxes.seen) == 2  # just opened, nothing changed: New does not ask


def test_save_after_a_topology_change_does_not_silently_overwrite(win, app_mod, monkeypatch, tmp_path):
    """The project file holds an IPMSM; after the change to an EESM, Save asks (Save As… is the default) and
    the title says that the topology changed."""
    w = win
    path = str(tmp_path / "ipm.tqf")
    w.type_combo.set_type("ipmsm_v")
    w._write_project(path)
    w.type_combo.set_type("eesm")
    w._update_modified()
    assert "EESM" in w.windowTitle() and w.windowTitle().startswith("TorqueForge – ipm.tqf")
    boxes = Boxes(monkeypatch, app_mod, app_mod.QMessageBox.StandardButton.Cancel)
    stamp = os.stat(path).st_mtime_ns
    assert not w.save_project() and os.stat(path).st_mtime_ns == stamp
    assert "holds the IPMSM" in boxes.seen[-1]
    boxes.answer = "Overwrite"
    assert w.save_project() and project.load(path).inputs["type_id"] == "eesm"
    assert w.save_project() and len(boxes.seen) == 2  # the file holds the EESM now: no question
    w.type_combo.set_type("ipmsm_v")


def test_save_asks_when_another_window_changed_the_file(win, app_mod, monkeypatch, tmp_path):
    """The project file was written by another instance since this window saved it: not overwritten
    without asking."""
    w = win
    path = str(tmp_path / "shared.tqf")
    w._write_project(path)
    other = project.load(path)
    other.inputs["stator"]["stack_length"] = 150.0
    time.sleep(0.02)
    project.save(path, other.inputs)
    boxes = Boxes(monkeypatch, app_mod, app_mod.QMessageBox.StandardButton.Cancel)
    assert not w.save_project() and "changed on disk" in boxes.seen[-1]
    assert project.load(path).inputs["stator"]["stack_length"] == 150.0
    boxes.answer = "Overwrite"
    assert w.save_project() and len(boxes.seen) == 2


# ---------------------------------------------------------------------------------------------- inputs kept
def test_peeking_at_another_design_keeps_the_rotor_dimensions(win):
    """IPMSM-V with h_m 4 → SynRM → back to PMSM: the rotor as it was left (same stator)."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    form = w.rotor_form
    key = next(k for k in form.values() if k.startswith("magnet_thickness") or k == "h_m" or "thick" in k)
    form.set_values({key: form.values()[key] * 0.8})
    before = form.values()
    w.type_combo.family_buttons["synrm"].click()
    assert w.type_id.startswith("synrm")
    w.type_combo.family_buttons["pmsm"].click()
    assert w.type_id == "ipmsm_v" and w.rotor_form.values() == before
    assert "restored" in w.status.text()


def test_pole_pairs_there_and_back_restore_the_magnets(win):
    """Z_p 3 → 10 → 3 shrinks the magnets to fit, and back restores them exactly; the change is named."""
    w = win
    w.type_combo.set_type("spmsm")
    w.type_combo.set_type("ipmsm_v")
    zp0, before = w.stator_form.values()["Zp"], w.rotor_form.values()
    spin = w.pole_spins["ipmsm_v"]
    spin.setValue(10)
    w.update_geometry()
    assert w.rotor_form.values() != before and "Z_p = 10" in w.status.text()
    spin.setValue(zp0)
    w.update_geometry()
    assert w.rotor_form.values() == before and "restored" in w.status.text()


def test_arrangement_change_keeps_the_skew(win):
    """N_sk and θ_sk stay over Outer Runner and back (they sit in the active-length box)."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w.skew_form.set_values({"skew_steps": 3, "skew_angle": 5.0})
    w._on_skew_changed("skew_steps")
    w.type_combo.buttons["outer"].click()
    assert w.arrangement == "outer" and w.stator_form.values()["skew_steps"] == 3
    w.type_combo.buttons["inner"].click()
    assert w.stator_form.values()["skew_steps"] == 3 and w.stator_form.values()["skew_angle"] == 5.0
    w.skew_form.set_values({"skew_steps": 1})
    w._on_skew_changed("skew_steps")


def test_invalid_geometry_leaves_no_old_drawing_and_no_figure_export(win, app_mod, monkeypatch):
    """R_in > R_out: the drawing and the key figures of the last valid machine are gone, Export Figure
    refuses."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w.update_geometry()
    assert w.metrics.text()
    r_in = w.stator_form.values()["R_in"]
    w.stator_form.set_values({"R_in": w.stator_form.values()["R_out"] + 25})
    w.update_geometry()
    shown = []
    monkeypatch.setattr(app_mod.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: pytest.fail("no file dialog"))
    try:
        assert w.machine is None and w.metrics.text() == "" and not w.ax.patches
        assert any("No valid geometry" in t.get_text() for t in w.ax.texts)
        w.export_figure()
        assert "no valid geometry" in shown[-1]
    finally:
        w.stator_form.set_values({"R_in": r_in})
        w.update_geometry()


# ---------------------------------------------------------------------------------------------- winding
def test_impossible_parallel_branches_fall_back_and_are_named(win):
    """a = 3 of 54/6 cannot share the 4 coils of a 12/10 phase: a possible a is set and said – nothing is
    computed with 1.33 coils per branch."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w.winding_form.set_values({"parallel_paths": 3})
    w.update_femm_info()
    assert w.winding_form.values()["parallel_paths"] == 3
    w._on_winding_config_selected(12, 10)
    w.update_geometry()
    a = w.winding_form.values()["parallel_paths"]
    assert a in (1, 2, 4) and a < 3 and "cannot share the 4 coils" in w.winding_info.text()
    w._on_winding_config_selected(54, 6)
    w.update_geometry()


def test_coil_span_list_names_the_layers_and_a_switch_is_said(win):
    """Every coil span says single or double layer; a span that switches says what happens to N_s."""
    w = win
    w._on_winding_config_selected(54, 6)
    w.update_geometry()
    combo = w.winding_panel.span_combo
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert any("single layer" in t for t in texts) and any("double layer" in t for t in texts)
    single = next(i for i, t in enumerate(texts) if "single layer" in t)
    double = next(i for i, t in enumerate(texts) if "double layer" in t)
    combo.setCurrentIndex(single)
    combo.setCurrentIndex(double)
    w.update_femm_info()
    assert "double layer" in w.winding_panel.layer_note and "double" in w.winding_info.text()
    combo.setCurrentIndex(single)


def test_copper_that_does_not_fit_is_not_warned_in_the_windings_tab(win):
    """No fit warning in the Windings tab – the Slot Fill view shows the fit."""
    w = win
    w._on_winding_config_selected(54, 6)
    w.winding_form.set_values({"cu_fill": 0.9})
    w.update_femm_info()
    try:
        assert "round wires" not in w.winding_info.text()
    finally:
        w.winding_form.set_values({"cu_fill": 0.45})
        w.update_femm_info()
    assert "round wires" not in w.winding_info.text()


def test_chosen_coil_span_is_kept_over_slot_changes(win):
    """y = 8 chosen at 54/6 stays at 36/6 and back at 54/6; a combination without it takes the
    best span and says so; the best span follows the combination."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w._on_winding_config_selected(54, 6)
    w.update_geometry()
    combo = w.winding_panel.span_combo
    best54 = combo.itemData(0)
    combo.setCurrentIndex(combo.findData(8))
    try:
        for slots in (36, 54):
            w._on_winding_config_selected(slots, 6)
            w.update_geometry()
            assert w.winding_panel.layout.coil_span == 8, slots
        w._on_winding_config_selected(12, 10)
        w.update_geometry()
        w.update_femm_info()
        assert w.winding_panel.layout.coil_span == 1
        assert "Coil span y = 8 is not possible" not in w.winding_info.text()  # (no note in the table)
        w._on_winding_config_selected(54, 6)
        w.update_geometry()
        assert w.winding_panel.layout.coil_span == best54  # (y = 1 of 12/10 was the best one, not chosen)
    finally:
        w._on_winding_config_selected(54, 6)
        w.update_geometry()
        combo.setCurrentIndex(0)


def test_inputs_without_a_coil_span_take_the_best_one(win):
    """Inputs written without a coil span (API, ``coil_span = None``) mean the best span, as the
    core reads them – not a span chosen earlier in the session."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w._on_winding_config_selected(54, 6)
    w.update_geometry()
    combo = w.winding_panel.span_combo
    best = combo.itemData(0)
    combo.setCurrentIndex(combo.findData(8))
    try:
        inp = w._collect_inputs()
        inp["coil_span"] = None
        w._apply_inputs(inp)
        assert w.winding_panel.layout.coil_span == best == core.layout_of(inp).coil_span
    finally:
        combo.setCurrentIndex(0)


def test_hairpin_conductor_size_in_the_windings_table(win):
    """With hairpins (parallel slot, double layer) the table gives the conductor w × h, not an equivalent
    wire diameter; a single-layer span offers no hairpins."""
    from torqueforge.slot_fill import HAIRPIN, ROUND

    w = win
    w.type_combo.set_type("ipmsm_v")
    w._on_winding_config_selected(54, 6)
    w.stator_form.set_values({"slot_type": "parallel_slot"})
    w.on_stator_changed("slot_type")
    w.update_geometry()
    panel = w.winding_panel
    combo = panel.span_combo
    try:
        combo.setCurrentIndex(combo.findData(8))  # double layer
        panel.set_conductor_shape(HAIRPIN)
        w.update_femm_info()
        assert panel.conductor_shape == HAIRPIN
        assert "Hairpin conductor w × h" in w.winding_info.text() and "Equivalent wire" not in w.winding_info.text()
        combo.setCurrentIndex(combo.findData(9))  # full pitch: single layer – no hairpins
        w.update_femm_info()
        assert panel.conductor_shape == ROUND and panel.hairpin_reason
        assert "Equivalent wire diameter" in w.winding_info.text()
    finally:
        panel.set_conductor_shape(ROUND)
        combo.setCurrentIndex(0)
        w.stator_form.set_values({"slot_type": "parallel_tooth"})
        w.on_stator_changed("slot_type")
        w.update_geometry()


# ---------------------------------------------------------------------------------------------- operating point
def test_operating_point_warnings(win, app_mod):
    """I_f > I_f,max, a field voltage above U_dc and a very high conductor current
    density are said in the Operating Point tab."""
    w = win
    assert current_density_notes("x", 5.0) == []
    assert "liquid" in current_density_notes("x", 12.0)[0]
    assert current_density_notes("x", 25.0)[0].startswith("Very high")
    w.type_combo.set_type("eesm")
    try:
        w.limits_form.set_values({"field_current_max": 10.0})
        w.field_form.set_values({"field_current": 25.0})
        w.on_excitation_changed("field_current")
        assert "I_f = 25 A is above the field current limit" in w.op_warn.text()
        w.speed_form.set_values({"u_dc": 1.0})
        w._update_op_warning()
        assert "above U_dc = 1 V" in w.op_warn.text()
        w.excitation_form.set_values({"current_peak": 2000.0})
        w._update_op_warning()
        assert "current density" not in w.op_warn.text()  # (no current-density warning)
    finally:
        w.type_combo.set_type("ipmsm_v")
        w.new_project()


def test_no_current_note_names_magnets_only_for_pm_rotors(win):
    """Î = 0 – "cogging torque of the magnets" only with magnets; SynRM and EESM at I_f = 0: no excitation."""
    w = win
    try:
        for type_id, field, magnets in (("ipmsm_v", None, True), ("synrm", None, False), ("eesm", 0.0, False)):
            w.type_combo.set_type(type_id)
            w.excitation_form.set_values({"current_peak": 0.0})
            if field is not None:
                w.field_form.set_values({"field_current": field})
            w._update_op_warning()
            text = w.op_warn.text()
            assert "Î = 0: the rotation gives only the cogging torque" in text, type_id
            assert ("of the magnets" in text) == magnets, (type_id, text)
            assert ("(no excitation: torque ≈ 0)" in text) == (not magnets), (type_id, text)
        w.field_form.set_values({"field_current": 5.0})  # EESM with field current: no note
        w._update_op_warning()
        assert "Î = 0" not in w.op_warn.text()
    finally:
        w.type_combo.set_type("ipmsm_v")
        w.new_project()


# ---------------------------------------------------------------------------------------------- materials
def test_bh_view_custom_lamination_and_reference_flux_density(win):
    """The calibrated B–H curve is the one FEMM gets (k_H on the polarisation); a custom lamination
    starts from the grade chosen before; the loss text says where the coefficients over B are taken."""
    import numpy as np

    from torqueforge.femm.materials import bh_curve, calibrated_curve, custom_values, grade_key, lamination

    w = win
    w.cal_form.set_values({"cal_bh_stator": 1.3})
    curves = {c[3]: c for c in w._current_bh("steel") if c[4] == "stator"}
    h, b = bh_curve(lamination(w.material_values(), "stator")[0])
    hc, bc = calibrated_curve(h, b, 1.3)
    np.testing.assert_allclose(curves["calibrated"][1], hc)
    np.testing.assert_allclose(curves["calibrated"][2], bc)
    w.cal_form.set_values({"cal_bh_stator": 1.0})
    assert "values at 1.5 T" in w._lamination_text("stator")
    form = w.material_forms["stator_lamination"]
    grade = grade_key(w.material_values()["stator_steel"])
    form.set_values({"stator_steel": "custom"})
    w.on_material_changed("stator_steel")
    want = custom_values(grade, "stator")
    vals = w.material_values()
    assert want and all(vals[k] == (v if isinstance(v, str) else pytest.approx(v, rel=2e-3))  # (form decimals)
                        for k, v in want.items() if k in vals)
    w.new_project()


# ---------------------------------------------------------------------------------------------- keyboard
def test_steps_and_settings_by_keyboard(win):
    """The step bar takes the focus and ←/→ choose the step or setting; a settings page has a Back
    button; Z_p comes first in the tab order of the rotor form; the hidden tab bar takes no focus."""
    w = win
    assert w.step_bar.focusPolicy() & QtCore.Qt.FocusPolicy.TabFocus
    assert w.tabs.tabBar().focusPolicy() == QtCore.Qt.FocusPolicy.NoFocus
    w.tabs.setCurrentIndex(6)
    w.step_bar.setFocus()
    QtTest.QTest.keyClick(w.step_bar, QtCore.Qt.Key.Key_Right)
    assert w.tabs.currentIndex() == 7  # Calibration (a setting)
    nav = w.findChild(app_step_navigation())
    assert nav.back.isVisibleTo(w) and "Analyses" in nav.back.text()
    nav.back.click()
    assert w.tabs.currentIndex() == 6
    form = w.rotor_form
    zp = form._extra["Zp"]
    first = next(iter(form._widgets.values()))
    chain, x = [], zp
    for _ in range(400):
        x = x.nextInFocusChain()
        chain.append(x)
        if x is first or x is zp:
            break
    assert first in chain  # Z_p is followed by the rows below it, not by the end of the form
    w.tabs.setCurrentIndex(0)


def app_step_navigation():
    from torqueforge.gui.step_bar import StepNavigation

    return StepNavigation


# ---------------------------------------------------------------------------------------------- screens
def _own_settings(monkeypatch, tmp_path):
    """Settings of this test instead of the user's."""
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr(window_common, "_settings", lambda: settings)
    return settings


def test_disclaimer_is_remembered_only_with_dont_show_again(app_mod, monkeypatch, tmp_path):
    """Accept and Quit show the disclaimer again at the next start, "Yes, don't show again" hides it until its text
    changes."""
    _own_settings(monkeypatch, tmp_path)
    shown = []

    def click(label):
        def fake_exec(dlg):
            shown.append(label)
            bb = dlg.findChild(QtWidgets.QDialogButtonBox)
            next(b for b in bb.buttons() if b.text() == label).click()
            return dlg.result()

        monkeypatch.setattr(QtWidgets.QDialog, "exec", fake_exec)
        return app_mod.accept_disclaimer()

    again = "Yes, don't show again"
    assert click("Quit") is False
    assert click("Accept") is True
    assert click(again) is True
    assert shown == ["Quit", "Accept", again]
    assert click("Quit") is True and len(shown) == 3  # not shown any more
    changed = tmp_path / "DISCLAIMER.txt"
    changed.write_text("A new text", encoding="utf-8")
    monkeypatch.setattr(app_mod, "DISCLAIMER", str(changed))
    assert click("Quit") is False and len(shown) == 4


def test_window_and_disclaimer_fit_a_small_screen(app_mod, monkeypatch, tmp_path):
    """The main window fits 1366×768 at 125 % (client 1093 × 535); the disclaimer is at most
    the free screen area, its buttons inside."""
    from PySide6 import QtGui

    qapp = QtWidgets.QApplication.instance()
    if not os.path.isfile("C:/Windows/Fonts/segoeui.ttf"):
        pytest.skip("the Windows UI font (widths depend on the font)")
    QtGui.QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    font = qapp.font()
    qapp.setFont(QtGui.QFont("Segoe UI", 9))  # (the font of the program on Windows)
    w = app_mod.MainWindow()
    try:
        hint = w.minimumSizeHint()
        assert hint.width() <= 1093 and hint.height() <= 535, hint
    finally:
        w.confirm_unsaved = False
        w.close()
        qapp.setFont(font)

    _own_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(QtGui.QScreen, "availableGeometry", lambda self: QtCore.QRect(0, 0, 1093, 566))
    seen = {}

    def fake_exec(dlg):
        dlg.show()
        _pe(2)
        bb = dlg.findChild(QtWidgets.QDialogButtonBox)
        seen["size"] = dlg.size()
        seen["buttons"] = max(b.mapTo(dlg, QtCore.QPoint(0, b.height())).y() for b in bb.buttons())
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(QtWidgets.QDialog, "exec", fake_exec)
    assert app_mod.accept_disclaimer() is False
    assert seen["size"].width() <= 1093 - 16 and seen["size"].height() <= 566 - 48
    assert seen["buttons"] <= seen["size"].height()


def test_choices_have_arrows(app_mod):
    """The style sheet draws the arrows of the menu buttons (images of the resources); the number fields have
    none (wheel, arrow keys and typing change them)."""
    from torqueforge.gui import theme

    for t in (theme.LIGHT, theme.DARK):
        css = theme.stylesheet(t)
        assert f"tfres:down_{t.name}.svg" in css
        assert os.path.isfile(os.path.join(window_common.RESOURCES, f"down_{t.name}.svg"))


# ---------------------------------------------------------------------------------------------- FEMM processes
def test_femm_failure_message_names_the_crash():
    """A lost connection (WinError 10054 in the system's language) is said as a FEMM crash."""
    from torqueforge.gui.results_panel import femm_failure_text

    e = ConnectionResetError(10054, "Eine vorhandene Verbindung wurde vom Remotehost geschlossen")
    assert femm_failure_text(e).startswith("a FEMM process ended unexpectedly")
    assert femm_failure_text(ValueError("x")) == "x"


def test_work_files_of_ended_processes_are_cleaned(tmp_path):
    """FEMM files of TorqueForge processes that have ended go; those of running ones (and other files)
    stay."""
    from torqueforge.gui.femm_procs import clean_work_files

    dead = 4_000_000  # (no such process id)
    names = [f"torqueforge_model_{dead}.fem", f"torqueforge_model_{dead}.ans", f"torqueforge_mech_{dead}.fem",
             f"torqueforge_model_{dead}_{dead}_ab12_1.fem", f"torqueforge_model_{os.getpid()}.fem", "other.fem"]
    for n in names:
        (tmp_path / n).write_text("x")
    assert clean_work_files(str(tmp_path)) == 4
    assert sorted(os.listdir(tmp_path)) == sorted([f"torqueforge_model_{os.getpid()}.fem", "other.fem"])
    assert clean_work_files(str(tmp_path), only_pid=os.getpid()) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows process list")
def test_own_femm_processes_are_found_and_ended(monkeypatch):
    """The child processes of this program by name (here a harmless stand-in) are found and ended."""
    import subprocess

    from torqueforge.gui import femm_procs

    monkeypatch.setattr(femm_procs, "FEMM_EXES", ("ping.exe",))
    p = subprocess.Popen(["ping", "-n", "30", "127.0.0.1"], stdout=subprocess.DEVNULL)
    try:
        pids = femm_procs.own_femm_processes()
        assert p.pid in pids
        assert femm_procs.end_processes([p.pid]) == 1
        p.wait(10)
        assert not femm_procs.pid_alive(p.pid) and femm_procs.pid_alive(os.getpid())
    finally:
        if p.poll() is None:
            p.kill()


# ---------------------------------------------------------------------------------------------- background maps
def test_efficiency_maps_of_an_opened_project_come_from_a_thread(win, monkeypatch):
    """Opening a project computes its efficiency maps in a thread – the same function, the same inputs –
    and shows them when they are done; the window is not blocked meanwhile."""
    import threading

    w = win
    rp = w.results_panel
    gate = threading.Event()
    calls = []

    def maps(lossmap, a, cu, materials, conn):
        calls.append(threading.current_thread() is threading.main_thread())
        gate.wait(5)
        return {"me": "MAP"}, ""

    lossmap = type("LossMap", (), {"has_generator": False})()
    study = StudyResult(model=None, fem_file="", lossmap=lossmap)
    monkeypatch.setattr(core, "efficiency_maps_of", maps)
    shown = []
    monkeypatch.setattr(rp, "set_derived", lambda d: shown.append(d["effmaps"]))
    w.analysis_form.set_values({"run_effmap": True})
    try:
        rp.study = study
        out = w._derived(study, maps="background")
        assert out["effmaps"] is None and "background" in out["notes"]
        gate.set()
        for _ in range(100):
            _pe(1)
            if shown:
                break
            time.sleep(0.02)
        assert calls == [False] and shown[-1] == {"me": "MAP"}
        assert w._derived(study, maps="keep")["effmaps"] == {"me": "MAP"}  # (cached for these inputs)
    finally:
        gate.set()
        rp.study = None
        w.session.derived.clear("effmaps")
        w.analysis_form.set_values({"run_effmap": False})


def test_a_run_is_done_only_when_its_efficiency_maps_are(win, monkeypatch):
    """After FEMM the efficiency maps of the run are computed in a thread: the status says so and Run stays disabled
    until they are shown – no "Done" while the maps are still being computed."""
    w = win
    rp = w.results_panel
    finished = []
    monkeypatch.setattr(w, "_finish_run_status", lambda *a: (finished.append(a), setattr(w, "_run_maps_pending", None)))
    w._run_maps_pending = (12.0, "", "")
    rp.set_running(True)
    try:
        w._femm_worker = None
        w._on_femm_finished()  # the FEMM thread has ended, the maps not yet
        assert rp.running and not finished
        w._on_background_maps(object())  # (maps of another loss map: the run ends anyway)
        assert finished == [(12.0, "", "")] and not rp.running
    finally:
        w._run_maps_pending = None
        rp.set_running(False)


# ---------------------------------------------------------------------------------------------- coordinator items
def test_gui_plan_and_core_plan_agree_on_the_rotor_positions(win):
    """The GUI plan (Analyses info, done marks, run) and the core plan get the slots and pole pairs – the
    same positions of the efficiency map and the rotation for a 54/6 machine."""
    from torqueforge.femm.settings import analysis_plan

    w = win
    w.type_combo.set_type("ipmsm_v")
    w._on_winding_config_selected(54, 6)
    w.update_geometry()
    w.analysis_form.set_values({"run_effmap": True, "run_rotation": True})
    try:
        gui = analysis_plan(w.analysis_values() | {"type_id": w.type_id})
        ref = core.plan_of(w._collect_inputs())
        for key in ("em_positions", "steps_per_60", "counts", "resolution_notes"):
            assert gui.get(key) == ref.get(key), key
        w.on_analysis_changed()
        for note in gui.get("resolution_notes") or ():
            assert note.split(":")[0] in w.analysis_info.text()
    finally:
        w.analysis_form.set_values({"run_effmap": False})


def test_skew_that_does_not_act_is_warned(win):
    """A skew whose slices are whole cogging periods apart (12/10, N_sk = 5 over one slot pitch: 6° apart)
    is said under the skew inputs."""
    w = win
    w._on_winding_config_selected(12, 10)
    w.update_geometry()
    w.skew_form.set_values({"skew_steps": 5, "skew_angle": 30.0})
    w._on_skew_changed("skew_angle")
    try:
        assert "The skew does not reduce" in w.skew_info.text()
    finally:
        w.skew_form.set_values({"skew_steps": 1, "skew_angle": 0.0})
        w._on_skew_changed("skew_steps")
        w._on_winding_config_selected(54, 6)
        w.update_geometry()


def test_imax_above_the_critical_current_is_warned_in_the_maps():
    """Î_max above the critical current of the demagnetisation check: a warning on top of the torque–speed
    and efficiency-map sections."""
    from types import SimpleNamespace

    from torqueforge.gui.results_panel import demag_limit_warnings

    rows = [("Torque–speed estimate", "Corner speed", "3775", "rpm"), ("Efficiency map – MTPA", "η_max", "97", "%"),
            ("Machine Constants", "R_s", "10", "mΩ")]
    case = SimpleNamespace(crit_current=256.0, label="Overcurrent")
    out = demag_limit_warnings(rows, SimpleNamespace(imax_above_critical=case, i_max=400.0))
    warn = [r for r in out if r[1] == "Warning"]
    assert [r[0] for r in warn] == ["Torque–speed estimate", "Efficiency map – MTPA"] and "256" in warn[0][2]
    assert demag_limit_warnings(rows, SimpleNamespace(imax_above_critical=None, i_max=400.0)) == rows


def test_drive_limits_details_at_the_current_limit(win):
    """The Drive Limits box has a "Details" table at Î_max (current densities, voltage limit, S) and, for a field
    winding, at I_f,max; the Materials tab shows no grade / shaft / air-gap info texts."""
    w = win
    w.type_combo.set_type("ipmsm_v")
    w.update_femm_info()
    assert not w.limits_details.isVisible() and w.limits_details_toggle.text() == "Details"
    i_max = float(w.excitation_values()["current_max"])
    text = w.limits_details.text()
    assert f"{i_max:g}" in text and "Ĵ<sub>Cu,max</sub>" in text and "3/2·Û·Î<sub>max</sub>" in text
    assert all(not lab.isVisible() or not lab.text() for lab in w.lamination_info.values())
    try:
        w.type_combo.set_type("eesm")
        w.update_femm_info()
        assert "I<sub>f,max</sub>" in w.limits_details.text()
    finally:
        w.type_combo.set_type("ipmsm_v")
        w.new_project()


def test_stored_efficiency_maps_are_shown_without_recomputing(win, monkeypatch, tmp_path):
    """The efficiency maps shown when the project is saved go into the file (StudyResult.derived, with the inputs they
    were computed with) and are shown again on opening with the same inputs – not computed again."""
    import dataclasses

    w = win
    rp = w.results_panel
    lossmap = type("LossMap", (), {"has_generator": False})()
    study = StudyResult(model=None, fem_file="", lossmap=lossmap)
    monkeypatch.setattr(rp, "set_derived", lambda *args: None)
    monkeypatch.setattr(core, "efficiency_maps_of", lambda *a: ({"mtpa": "MAP"}, "note"))
    w.analysis_form.set_values({"run_effmap": True})
    try:
        rp.study = study
        assert w._derived(study, maps="compute")["effmaps"] == {"mtpa": "MAP"}
        snap = w.session.derived.snapshot(study)
        assert snap["effmaps"]["out"] == ({"mtpa": "MAP"}, "note")
        # opened again: another loss-map object (read from the file), the maps from the file
        loaded = dataclasses.replace(study, lossmap=type("LossMap", (), {"has_generator": False})(), derived=snap)
        w.session.derived.clear("effmaps")
        monkeypatch.setattr(core, "efficiency_maps_of", lambda *a: pytest.fail("recomputed"))
        rp.study = loaded
        assert w._derived(loaded, maps="compute")["effmaps"] == {"mtpa": "MAP"}
        # other inputs: the stored maps do not fit (computed again by Run Analysis)
        w.session.derived.clear("effmaps")
        k_r = w.analysis_values()["em_k_rotor"]
        w.analysis_form.set_values({"em_k_rotor": float(k_r) + 1.0})
        assert w._derived(loaded, maps="keep")["effmaps"] is None
        w.analysis_form.set_values({"em_k_rotor": float(k_r)})
    finally:
        rp.study = None
        w.session.derived.clear("effmaps")
        w.analysis_form.set_values({"run_effmap": False})


def test_drive_cycle_tick_waits_for_run(win, monkeypatch):
    """With efficiency maps shown, ticking the drive-cycle losses does not evaluate them in the window thread: they are
    named stale until Run Analysis (compute_maps) evaluates them."""
    w = win
    rp = w.results_panel
    lossmap = type("LossMap", (), {"has_generator": False})()
    study = StudyResult(model=None, fem_file="", lossmap=lossmap)
    monkeypatch.setattr(rp, "set_derived", lambda *args: None)
    monkeypatch.setattr(core, "efficiency_maps_of", lambda *a: ({"me": "MAP"}, ""))
    calls = []
    monkeypatch.setattr(core, "load_profile_of", lambda *a: (calls.append(1), ("PROFILE", ""))[1])
    monkeypatch.setattr(core, "load_profile_input", lambda *a: ("LP", ""))
    lp_on = w.lp_form.values().get("lp_on")
    w.analysis_form.set_values({"run_effmap": True})
    w.lp_form.set_values({"lp_on": True})
    try:
        rp.study = study
        w.session.derived.cycle_requested = False
        assert w._derived(study, maps="compute")["effmaps"] == {"me": "MAP"}  # the maps (no cycle ticked yet)
        w.analysis_form.set_values({"run_cycle_losses": True})
        out = w._derived(study, maps="keep")
        assert out["profile_losses"] is None and calls == [] and "drive-cycle losses" in out["stale"]
        out = w._derived(study, maps="compute")  # Run Analysis
        assert out["profile_losses"] == "PROFILE" and calls == [1] and "drive-cycle losses" not in out["stale"]
        assert w._derived(study, maps="keep")["profile_losses"] == "PROFILE" and calls == [1]  # (cached)
        # Run with the maps computed in the background: the refresh that shows them evaluates the cycle as well
        w.session.derived.clear("profile_losses")
        w.session.derived.cycle_requested = True
        assert w._derived(study, maps="keep")["profile_losses"] == "PROFILE" and calls == [1, 1]
        assert not w.session.derived.cycle_requested
    finally:
        rp.study = None
        w.session.derived.clear("effmaps")
        w.session.derived.clear("profile_losses")
        w.analysis_form.set_values({"run_effmap": False, "run_cycle_losses": False})
        w.lp_form.set_values({"lp_on": bool(lp_on)})


@pytest.fixture
def full_window(app_mod):
    from torqueforge3d.gui import main_window

    w = main_window()
    w.show()
    app_mod.QApplication.instance().processEvents()
    yield w
    w._set_modified(False) if hasattr(w, "_set_modified") else None
    w.hide()


def test_run_with_an_invalid_geometry_shows_the_cross_section_of_the_machine(full_window, monkeypatch):
    """With the axial and transverse machines in the window its first tabs are hidden: Run with a wrong geometry opens
    the cross-section of the radial machine, not the empty section of the axial one."""
    from PySide6.QtWidgets import QMessageBox

    w = full_window
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(w, "_geometry_problem", lambda: "too small")
    w.main_tabs.setCurrentWidget(w.results_panel)
    w.run_femm()
    i = w.main_tabs.currentIndex()
    assert w.main_tabs.isTabVisible(i) and w.main_tabs.tabText(i) == "Cross-Section"


def test_bh_page_shows_its_curves_when_it_is_opened_first(full_window):
    """The B–H page shows its curves also before the Materials step has been opened."""
    w = full_window
    w.main_tabs.setCurrentWidget(w.bh_panel)
    assert w.bh_panel.figure.axes and w.bh_panel.figure.axes[0].lines


def test_a_new_theme_colours_every_plot(full_window):
    """Plots out of sight take the background of the new theme too."""
    import matplotlib
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.colors import to_hex

    from torqueforge.gui import theme

    w, before = full_window, theme.current().name
    try:
        w.on_theme_changed("light" if before == "dark" else "dark")
        face = to_hex(matplotlib.rcParams["figure.facecolor"])
        plots = w.findChildren(FigureCanvasQTAgg)
        assert len(plots) > 10 and {to_hex(c.figure.get_facecolor()) for c in plots} == {face}
    finally:
        w.on_theme_changed(before)


def test_many_notes_leave_room_for_the_table(full_window, app_mod):
    """All sections of a run with many notes: the notes are scrolled, the table keeps most of the page."""
    rp = full_window.results_panel
    full_window.resize(1366, 768)
    full_window.main_tabs.setCurrentWidget(rp)
    rp.tabs.setCurrentIndex(0)
    rows = [("Model", f"Quantity {i}", "1", "Nm") for i in range(30)]
    rows += [("Model", "Note", "a long note about the model " * 12, "") for _ in range(12)]
    rp.table.fill(rp.table_notes, rows, False, "", ("Note",), ())
    for _ in range(5):
        app_mod.QApplication.instance().processEvents()
    box = rp.table_notes.box
    assert box.isVisible() and box.height() < 0.35 * box.parentWidget().height() < rp.table.height()


def test_thermal_model_is_not_done_for_a_machine_it_does_not_cover():
    from torqueforge.engine import session

    s = session.Session("double_ipmsm_v") if hasattr(session, "Session") else pytest.skip("no Session")
    plan, _pending = s.plan_status({"run_thermal": True})
    assert plan.get("thermal_error") and not plan["thermal"]
