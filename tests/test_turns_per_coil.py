"""Turns per coil is the input; the conductors per slot follow from the layers."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from torqueforge import core
from torqueforge.api import Model
from torqueforge.winding import generate_winding, series_turns, slot_turns

SINGLE, DOUBLE = generate_winding(48, 8, 6), generate_winding(48, 8, 5)


def test_conductors_per_slot_follow_from_the_layers():
    assert SINGLE.single_layer and not DOUBLE.single_layer
    assert slot_turns(SINGLE, 7) == 7 and slot_turns(DOUBLE, 7) == 14
    for w in (SINGLE, DOUBLE):  # N_s = Q·N_slot/(6a) holds for both
        st = series_turns(w, 7, 2)
        assert st["turns_per_coil"] == 7
        assert st["series_turns"] == pytest.approx(w.slots * st["turns_per_slot"] / (6 * 2))


def test_coil_span_changing_the_layers_halves_the_conductor():
    m = Model("spmsm").set("turns_per_coil", 10).set_coil_span(9)  # full pitch of 54/6: single layer
    single = m.get("current_density")
    assert m.femm_model().excitation["turns_per_slot"] == 10
    m.set_coil_span(8)
    assert m.femm_model().excitation["turns_per_slot"] == 20
    assert m.get("current_density") == pytest.approx(2 * single)  # same current, half the conductor


def test_gui_follows_the_layers():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    win = MainWindow()
    win._apply_inputs(Model("spmsm").set_coil_span(5).set("turns_per_coil", 6).inputs)
    assert win.winding_form.values()["turns_per_coil"] == 6
    assert core.complete(win._collect_inputs())["winding"]["turns_per_coil"] == 6

    # the form explains the input; the same conductor as the scripting API
    win.winding_form.set_values({"turns_per_coil": 10})
    win.update_femm_info()
    assert win._conductor_areas()["stator"] == pytest.approx(
        core.conductor_areas("spmsm", win._femm_geom(), win.excitation_values(), generate_winding(48, 8, 5))["stator"])
    assert "Conductors per slot" in win.winding_info.text() and "must be even" not in win.winding_info.text()
