"""2D GUI wiring: the load-profile info and view (the map's limit first), the view choices saved with the project, the
theme recolouring, the animation in a minimised window, cut combo boxes and the overlap hint after a topology change.
No FEMM run."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.gui import window_common

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore

from torqueforge.loadprofile import LoadProfile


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


def _profile(speed: float, n: int = 11) -> LoadProfile:
    t = np.linspace(0.0, 10.0, n)
    return LoadProfile("test", t, np.full(n, speed), np.full(n, 20.0), source="duty")


def test_load_profile_info_and_the_n_max_warning(win, monkeypatch):
    """The info names the lowest speed of the profile (not 0); the n_max warning says the points above it
    are not evaluated."""
    w = win
    monkeypatch.setattr(w, "load_profile", lambda: (_profile(3000.0), ""))
    w.lp_form.set_values({"lp_on": True})
    w.speed_form.set_values({"n_max": 10000.0})
    w._update_load_profile_info()
    assert "n = 3000 … 3000 rpm" in w.lp_info.text()
    monkeypatch.setattr(w, "load_profile", lambda: (_profile(12000.0), ""))
    w._update_load_profile_info()
    assert "they are not evaluated (reported with their time share)" in w.lp_warn.text()
    assert "evaluated at n_max" not in w.lp_warn.text()
    w.lp_form.set_values({"lp_on": False})
    w._update_load_profile_info()


def test_load_profile_view_takes_the_limit_of_the_efficiency_map(win, monkeypatch):
    """The Load Profile view draws the torque limit of the efficiency map (the reference of the drive-cycle losses)
    before the torque–speed estimate."""
    w, rp = win, win.results_panel
    em = SimpleNamespace(speed_rpm=np.array([0.0, 1000.0]), envelope=np.array([50.0, 40.0]))
    ts = SimpleNamespace(speed_rpm=np.array([0.0, 1000.0]), torque=np.array([60.0, 45.0]), base_torque=60.0)
    seen = {}
    monkeypatch.setattr(w, "_lp_view_shown", lambda: True)
    monkeypatch.setattr(w, "load_profile", lambda: (_profile(500.0), ""))
    monkeypatch.setattr(w.lp_view, "set_profile", lambda prof, note, n_max, limit, el: seen.update(limit=limit))
    monkeypatch.setattr(rp, "effmaps", {"me": em})
    monkeypatch.setattr(rp, "torque_speed", ts)
    monkeypatch.setattr(rp, "profile_result", None)
    w._update_lp_view()
    assert seen["limit"][1] is em.envelope
    monkeypatch.setattr(rp, "effmaps", {})
    w._update_lp_view()
    assert seen["limit"][1] is ts.torque


def test_view_choices_are_saved_with_the_project(win):
    """The graph chosen per tab, the load-profile plots and the "Show load profile" ticks come back with the
    project – browsing them is no unsaved change."""
    w, rp = win, win.results_panel
    state = {"graphs": {"load_profile": "Load profile: loss energy by component"},
             "stack_rows": [["speed"], ["torque", "p_loss"], ["eta", "current"]], "ts_profile": True,
             "eff_profile": True}
    rp.set_view_state(state)
    inp = w._collect_inputs()
    saved = inp["display"]["results_view"]
    assert saved["stack_rows"] == state["stack_rows"] and saved["ts_profile"] and saved["eff_profile"]
    assert saved["graphs"]["load_profile"] == "Load profile: loss energy by component"
    w._mark_clean()
    rp.set_view_state({})  # another choice: not an unsaved change
    assert not w.is_modified()
    w._apply_inputs(inp)
    assert rp._stack_rows == state["stack_rows"]
    assert rp.ts_profile_check.isChecked() and rp.eff_profile_check.isChecked()
    assert rp._graph_choice["load_profile"] == "Load profile: loss energy by component"
    rp.set_view_state(None)
    assert rp._stack_rows is None and not rp.ts_profile_check.isChecked()


def test_theme_change_recolours_the_load_profile_and_map_views(win, monkeypatch):
    """The Load Profile view and the efficiency / loss-map views take the face colour of the new theme."""
    import matplotlib
    from matplotlib.colors import to_hex

    w, rp = win, win.results_panel
    calls = []
    monkeypatch.setattr(rp, "_redraw_theme_stale", lambda *_: calls.append(1))
    monkeypatch.setitem(matplotlib.rcParams, "figure.facecolor", "#123456")
    w.refresh_theme()
    # (a view out of sight is redrawn when it is shown next: both are opened)
    w.show()
    tabs = [w.main_tabs.tabText(i) for i in range(w.main_tabs.count())]
    for name in ("Load Profile", "Results"):
        if name in tabs:
            w.main_tabs.setCurrentIndex(tabs.index(name))
            QtWidgets.QApplication.processEvents()
    assert to_hex(w.lp_view.time_fig.get_facecolor()) == "#123456"
    assert to_hex(w.lp_view.map_fig.get_facecolor()) == "#123456"
    assert calls  # the map view shown is redrawn


def test_theme_switch_styles_the_shown_widgets_at_once_and_the_rest_before_they_show(win):
    """The light / dark switch re-styles only what is shown; the hidden widgets follow while idle, and all of them
    before another page is shown."""
    from torqueforge.gui import theme

    w = win
    before = theme.current().name
    app = QtWidgets.QApplication.instance()
    sheet = app.styleSheet()
    theme.flush_pending()  # (a switch of an earlier test that is not finished)
    theme.apply(app, before)  # (the sheet the switch replaces)
    w.show()
    QtWidgets.QApplication.processEvents()
    try:
        w.on_theme_changed("dark" if before == "light" else "light")
        assert theme._repolisher.pending  # (the other pages: later)
        w.tabs.setCurrentIndex((w.tabs.currentIndex() + 1) % w.tabs.count())
        assert not theme._repolisher.pending
        polished = QtCore.Qt.WidgetAttribute.WA_WState_Polished
        assert all(x.testAttribute(polished) for x in w.findChildren(QtWidgets.QWidget))
    finally:
        w.on_theme_changed(before)
        theme.flush_pending()
        theme.set_style_sheet(app, sheet)


def test_animation_pauses_in_a_minimised_window(win, monkeypatch):
    """No frames while the window is minimised (the field stays "visible")."""
    rp = win.results_panel
    monkeypatch.setattr(rp.field_view, "isVisible", lambda: True)
    monkeypatch.setattr(rp.slider, "maximum", lambda: 10)
    monkeypatch.setattr(rp.window(), "isMinimized", lambda: True)
    before = rp.slider.value()
    rp._animation_step()
    assert rp.slider.value() == before


def test_cut_combo_box_shows_its_text_as_tooltip(app_mod):
    """A combo box narrower than its entry shows the whole entry as tooltip and in a wide list."""
    from torqueforge.gui.widgets import Combo

    c = Combo()
    c.addItem("Magnet with Triangular End Barriers and a very long description")
    c.resize(120, 24)
    c._sync_cut_tip()
    assert c.toolTip() == c.currentText()
    c.resize(2000, 24)
    c._sync_cut_tip()
    assert c.toolTip() == ""
    c.setToolTip("own")
    c.resize(120, 24)
    c._sync_cut_tip()
    assert c.toolTip() == "own"


def test_overlap_hint_forgets_the_last_input_after_a_topology_change(win, monkeypatch):
    """After a topology change an overlap warning does not name an input of the previous topology."""
    w = win
    monkeypatch.setattr(w, "_confirm_discard_results", lambda: True)
    w._last_geometry_key = (w.stator_form, "B_s0")
    old = w.type_id
    new = "spmsm" if old != "spmsm" else "ipmsm_v"
    w.type_combo.set_type(new)
    _pe()
    if w.type_id == old:  # (the selector applies it without a signal in this Qt build)
        w.on_type_changed()
    assert w._last_geometry_key == (None, "")
    w.type_combo.set_type(old)
    _pe()
