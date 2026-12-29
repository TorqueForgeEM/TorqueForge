"""The window and the engine agree: the session of the window (``MainWindow.sync_session``) has the fingerprint of the
forms for every machine type, and a run is prepared by the engine – one version of the rules for every front end."""

from __future__ import annotations

import pytest

from torqueforge import core
from torqueforge.engine import Session
from torqueforge.geometry.catalog import MACHINE_TYPES


@pytest.fixture(scope="module")
def win():
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.confirm_unsaved = False
    w.close()
    app.processEvents()


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
def test_window_and_session_have_the_same_inputs(win, type_id):
    s = Session(type_id)
    win._apply_inputs(s.inputs)
    linked = win.sync_session()
    assert core.signature_of(linked.inputs) == win._result_signature()
    if type_id not in ("spmsm_bar", "double_spmsm_bar"):  # (their default air gap has more digits than the form keeps)
        assert win._result_signature() == core.signature_of(s.inputs)
    assert linked.plan()["counts"] == s.plan()["counts"]


def test_a_run_of_the_window_is_the_run_of_the_session(win):
    s = Session("ipmsm_v")
    s.select_analyses("rotation", "open_circuit")  # (the window has no tick for the single position)
    win._apply_inputs(s.inputs)
    a, b = win.sync_session().prepare_run(), s.prepare_run()
    assert (a.signature, a.run_parts, a.currents) == (b.signature, b.run_parts, b.currents)
    assert a.plan["counts"] == b.plan["counts"] and a.kept is None


def test_the_remembered_fingerprint_is_that_of_the_forms(win):
    """``_result_signature`` computes once per set of inputs: after an edit in any form it is the freshly computed one."""
    win._apply_inputs(Session("eesm").inputs)
    seen = {win._result_signature()}
    forms = [win.stator_form, win.rotor_form, win.winding_form, win.excitation_form, win.field_form, win.temp_form,
             win.femm_form, win.cal_form, win.speed_form, *win.material_forms.values()]
    for form in forms:
        for key, p in list(form._params.items()):
            v = form.values()[key]
            if p.kind == "bool":
                new = not v
            elif p.kind == "choice":
                new = next((c for c, _ in p.choices if c != v), v)
            else:
                new = v + 1
            form.set_values({key: new})
            sig = win._result_signature()
            assert sig == core.signature_of(core.complete(win._form_inputs())), key
            seen.add(sig)
            form.set_values({key: v})
    assert len(seen) > 20
