"""2D GUI responsiveness: an edit does no work twice and draws nothing nobody sees – with the same
results. Counts calls instead of measuring time. No FEMM run."""

from __future__ import annotations

import os

import pytest

from torqueforge.gui import window_common

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from matplotlib.figure import Figure
from PySide6 import QtCore

from torqueforge import core
from torqueforge.femm import model
from torqueforge.femm.settings import analysis_plan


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
    w.resize(1400, 900)
    w.show()
    _pe(6)
    yield w
    w.confirm_unsaved = False
    w.close()


# ---------------------------------------------------------------------------------------------- core caches
def test_coil_areas_cached_exactly(monkeypatch):
    inp = core.default_inputs("ipmsm_v")
    geom = core.femm_geom(inp)
    model._AREA_CACHE.clear()
    fresh = model.stator_coil_areas("ipmsm_v", geom)
    calls = []
    orig = model.generate_stator
    monkeypatch.setattr(model, "generate_stator", lambda *a, **k: calls.append(1) or orig(*a, **k))
    again = model.stator_coil_areas("ipmsm_v", dict(geom))
    assert again == fresh and not calls  # the same inputs: not built again
    again["inner"] = -1.0  # a copy: the caller cannot change the kept value
    assert model.stator_coil_areas("ipmsm_v", geom) == fresh
    wider = dict(geom, H_s2=geom["H_s2"] * 1.1)
    assert model.stator_coil_areas("ipmsm_v", wider) != fresh and len(calls) == 1  # other inputs: built
    # exact keys: an int and a float of the same value, or 0.0 and -0.0, are different inputs
    assert model._plain_key(1) != model._plain_key(1.0) != model._plain_key(True)
    assert model._plain_key(0.0) != model._plain_key(-0.0)
    assert model._plain_key(object()) is None and model._plain_key((1.0, [2])) is None
    # a value that is not plain data (e.g. an imported stator): never cached
    n = len(model._AREA_CACHE)
    assert model.stator_coil_areas("ipmsm_v", dict(geom, obj=object())) == fresh
    assert len(model._AREA_CACHE) == n and len(calls) == 2


def test_demag_inputs_memo_same_plans():
    """Several plans of one input state with one memo give the plans computed one by one."""
    inp = core.default_inputs("ipmsm_v")
    vals = core.analysis_values(inp) | {"type_id": "ipmsm_v"}
    memo: dict = {}
    for extra in ({"run_demag": True}, {"run_demag": True, "demag_scmap": True}, {"run_demag_crit": True},
                  {"run_demag": True, "demag_map": True}):
        alone = core.add_demag_inputs(analysis_plan(vals | extra), inp)
        shared = core.add_demag_inputs(analysis_plan(vals | extra), inp, memo)
        assert set(alone) == set(shared)
        for k in alone:
            if k != "demag_effmap":  # (a function of the inputs: built once per strategy)
                assert repr(alone[k]) == repr(shared[k]), k  # (plans hold arrays)
        assert ("demag_effmap" in alone) == ("demag_effmap" in shared)


# ---------------------------------------------------------------------------------------------- canvases
def test_lazy_canvas_renders_only_when_shown(app_mod):
    from torqueforge.gui.widgets import LazyCanvas

    host = QtWidgets.QTabWidget()
    canvas = LazyCanvas(Figure())
    ax = canvas.figure.add_subplot()
    host.addTab(QtWidgets.QWidget(), "first")
    host.addTab(canvas, "plot")
    host.show()
    _pe()
    draws = []
    orig = LazyCanvas.draw
    canvas.draw = lambda: (draws.append(1), orig(canvas))
    ax.plot([0, 1], [0, 1])
    canvas.draw_idle()  # hidden (the other tab): not rendered
    _pe()
    assert not draws and canvas._hidden_stale
    host.setCurrentIndex(1)  # shown: rendered once, with the current figure
    _pe()
    assert len(draws) == 1 and not canvas._hidden_stale
    host.setCurrentIndex(0)
    canvas.draw_idle()
    canvas.grab()  # painted without being shown: brought up to date first
    assert len(draws) == 2
    host.close()


# ---------------------------------------------------------------------------------------------- the window
def test_overlay_not_redrawn_while_typing(win):
    form = win.stator_form
    draws = []
    orig = win.canvas.draw_idle
    win.canvas.draw_idle = lambda: (draws.append(1), orig())
    try:
        form.focused.emit("R_out")
        assert len(draws) == 1 and win._dim_artists  # the dimension of the edited field
        artists = list(win._dim_artists)
        for _ in range(5):  # every key press of the same field: the overlay is already shown
            form.focused.emit("R_out")
        assert len(draws) == 1 and win._dim_artists == artists
        form.hovered.emit("R_in")  # another parameter: drawn once the mouse rests (not for every row passed)
        assert len(draws) == 1 and win._dim_artists != artists and win._dim_timer.isActive()
        form.hovered.emit("R_out")
        form.hovered.emit("R_in")
        win._dim_timer.stop()
        win._dim_timer.timeout.emit()  # (the mouse rests)
        assert len(draws) == 2
        win.update_geometry()  # a new drawing: its overlay is drawn with it, the next one compares to that
        n = len(draws)
        form.hovered.emit("R_in")
        assert len(draws) == n and win._dim_artists
        win.checks["dims"].setChecked(False)
        _pe()
        form.hovered.emit("R_out")
        assert not win._dim_artists  # switched off: no overlay
    finally:
        win.canvas.draw_idle = orig
        win.checks["dims"].setChecked(True)
        form.hovered.emit("")
        form.focused.emit("")
        _pe()


def test_masses_not_rebuilt_for_a_new_current(win, monkeypatch):
    calls = []
    orig = core.masses_of
    monkeypatch.setattr(core, "masses_of", lambda inp: calls.append(1) or orig(inp))
    win.session.derived.clear("masses")
    first = win._machine_masses()
    assert len(calls) == 1
    i0 = win.excitation_form.values()["current_peak"]
    win.excitation_form.set_values({"current_peak": i0 + 7.0})
    try:
        assert win._machine_masses() == first and len(calls) == 1  # the currents do not enter the masses
        fill = win.winding_form.values()["cu_fill"]
        win.winding_form.set_values({"cu_fill": fill + 0.05})
        changed = win._machine_masses()
        assert len(calls) == 2 and changed != first  # the fill factor does
        win.winding_form.set_values({"cu_fill": fill})
    finally:
        win.excitation_form.set_values({"current_peak": i0})
    assert win._machine_masses() == orig(win._collect_inputs())  # the value of a fresh computation


def test_done_marks_memo_same_marks(win, monkeypatch):
    """The "(done)" marks with the inputs evaluated once equal those evaluated for every analysis anew."""
    marks = []
    monkeypatch.setattr(win.analysis_form, "set_done", lambda key, done, tip="": marks.append((key, done, tip)))
    win._update_done_marks()
    shared = list(marks)
    marks.clear()
    orig = win.session.plan_status
    monkeypatch.setattr(win.session, "plan_status", lambda ticks=None, memo=None: orig(ticks))
    win._update_done_marks()
    assert marks == shared and shared
