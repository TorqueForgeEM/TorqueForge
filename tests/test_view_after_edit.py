"""An input changed while the results are on show brings the view of its step to the front (geometry: the cross-section,
windings: the winding, calibration: the B–H curves …), in all three machine classes; any other view stays in front.
No field solution here."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def win():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    yield w
    w.close()


def _show(win, name: str) -> None:
    tabs = win.main_tabs
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == name and tabs.isTabVisible(i)))


def _view(win) -> str:
    tabs = win.main_tabs
    assert tabs.isTabVisible(tabs.currentIndex())
    return tabs.tabText(tabs.currentIndex())


def _step(form, key: str) -> None:
    """The input changed by the user: one step of its spin box."""
    w = form._widgets[key]
    old = w.value()
    w.stepBy(1)
    if w.value() == old:
        w.stepBy(-1)
    assert w.value() != old


def test_radial_geometry_and_topology(win):
    for form, key in ((win.stator_form, "R_out"), (win.rotor_form, "h_m"), (win.length_form, "stack_length")):
        _show(win, "Results")
        _step(form, key)
        assert _view(win) == "Cross-Section", key
    for view in ("3D Model", "Winding"):  # only the results are left
        _show(win, view)
        _step(win.stator_form, "R_out")
        assert _view(win) == view
    _show(win, "Results")
    win.type_combo.set_type("spmsm")
    win.on_type_changed()
    assert _view(win) == "Cross-Section"


def _edit(win, step: str, key: str) -> str:
    """The view in front after an edit of ``key`` in the input step ``step`` with the results on show."""
    from torqueforge.gui.widgets import ParamForm

    i = next(i for i in range(win.tabs.count()) if win.tabs.tabText(i) == step)
    win.tabs.setCurrentIndex(i)
    _show(win, "Results")
    form = next(f for f in win.tabs.widget(i).findChildren(ParamForm) if key in f._params)
    form.changed.emit(key)  # (as its input does)
    return _view(win)


def test_every_step_shows_its_own_view(win):
    for step, key, view in (("Windings", "turns_per_coil", "Winding"), ("Materials", "magnet", "Cross-Section"),
                            ("Operating Point", "speed_rpm", "Cross-Section"),
                            ("Operating Point", "current_peak", "Cross-Section"),
                            ("Operating Point", "cu_temp", "Cross-Section"),
                            ("Cooling", "th_j_flow", "Cross-Section"), ("Calibration", "cal_br", "B–H Curves"),
                            ("Solver", "mesh", "Cross-Section")):
        assert _edit(win, step, key) == view, (step, key)


def test_the_winding_starts_with_the_stator_view(win):
    for panel in (win.winding_panel, win.extension.afm.winding_panel):
        assert panel._tabs.tabText(panel._tabs.currentIndex()) == "Stator View"


def test_load_profile_and_mechanical_losses_have_views_of_their_own(win):
    assert _edit(win, "Operating Point", "lp_repeat") == "Cross-Section"  # (no load profile)
    win.lp_form.set_values({"lp_on": True})
    win._schedule_lp_view()
    try:
        assert _edit(win, "Operating Point", "lp_repeat") == "Load Profile"
    finally:
        win.lp_form.set_values({"lp_on": False})
        win._schedule_lp_view()
    old = win.friction_form.values()["fw_model"]
    win.friction_form.set_values({"fw_model": "estimate"})
    try:
        assert _edit(win, "Loss Models", "fw_model") == "Mechanical Losses"
    finally:
        win.friction_form.set_values({"fw_model": old})


def test_live_inputs_and_analyses_keep_the_results_in_front(win):
    assert _edit(win, "Loss Models", "rs_mode") == "Results"
    assert _edit(win, "Analyses", "run_rotation") == "Results"
    win.on_loss_settings_changed()  # (called by the program itself, not an edit)
    assert _view(win) == "Results"


@pytest.mark.parametrize("cls, stator, rotor", [("axial", "R_o", "h_m"), ("transverse", None, None)])
def test_axial_and_transverse_flux_geometry(win, cls, stator, rotor):
    ext = win.extension
    ext.set_machine_class(cls)
    try:
        ws = ext.ws
        for form, key in ((ws.stator_form, stator), (ws.rotor_form, rotor)):
            key = key if key in form._widgets else next(
                k for k, w in form._widgets.items() if isinstance(w, QtWidgets.QDoubleSpinBox) and w.isEnabled())
            _show(win, "Results")
            _step(form, key)
            assert _view(win) == "Cross-Section", key
            assert win.main_tabs.currentWidget() is ws.section_view
            _show(win, "3D Model")
            _step(form, key)
            assert _view(win) == "3D Model"
        # the mesh and solver settings (a card of the step Analyses)
        win.tabs.setCurrentIndex(next(i for i in range(win.tabs.count()) if win.tabs.tabText(i) == "Analyses"))
        _show(win, "Results")
        ws._on_changed(next(iter(ws.solver_form._params)))
        assert _view(win) == "Results"
    finally:
        ext.set_machine_class("radial")
