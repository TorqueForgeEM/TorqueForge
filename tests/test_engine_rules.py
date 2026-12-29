"""Input rules, value checks, locking and the FEMM budget of the engine – and the window following the same rules."""

from __future__ import annotations

import threading
import time

import pytest

from torqueforge.engine import Cancelled, CancelToken, Session, femm_budget, set_femm_budget


@pytest.fixture(scope="module")
def win():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.confirm_unsaved = False
    w.close()


CASES = [("ipmsm_v", "stator", "Zp", 4), ("ipmsm_v", "stator", "Zp", 5), ("spmsm", "stator", "N_slot", 36),
         ("eesm", "stator", "Zp", 4), ("ipmsm_v", "stator", "air_gap", 1.2), ("ipmsm_v", "stator", "R_in", 74.0),
         ("synrm_u", "rotor", "num_layers", 4), ("ipmsm_v", "rotor", "r_in", 28.0)]


@pytest.mark.parametrize(("type_id", "section", "key", "value"), CASES)
def test_the_window_follows_the_rules_of_the_session(win, type_id, section, key, value):
    s = Session(type_id)
    win._apply_inputs(s.inputs)
    s.set(key, value, section)
    form = win.stator_form if section == "stator" else win.rotor_form
    form.set_values({key: value})
    (win.on_stator_changed if section == "stator" else win.on_rotor_changed)(key)
    got, want = win.sync_session().inputs, s.inputs
    for sec in ("stator", "rotor"):
        for k, v in want[sec].items():
            assert got[sec][k] == (pytest.approx(v, abs=2e-2) if isinstance(v, float) else v), (sec, k)


def test_more_barrier_layers_still_fit():
    s = Session("synrm_u")
    s.set("num_layers", 4)
    assert s.valid, s.check()


def test_choices_and_switches_of_a_file_are_checked():
    s = Session("ipmsm_v")
    inp = s.inputs
    inp["stator"]["slot_type"] = '1) os.execute("x"'
    assert any("choices" in p for p in Session.from_dict(inp).check())
    inp = s.inputs
    inp["analyses"]["run_rotation"] = "maybe"
    assert any("neither True nor False" in p for p in Session.from_dict(inp).check())
    assert s.check() == []


def test_an_edit_waits_for_the_lock():
    s, seen = Session("ipmsm_v"), []
    with s.lock:
        t = threading.Thread(target=lambda: seen.append(s.set("air_gap", 1.1).get("air_gap")))
        t.start()
        time.sleep(0.1)
        assert not seen
    t.join(5)
    assert seen == [1.1]


def test_the_budget_is_shared_by_all_runs():
    set_femm_budget(4)
    try:
        with femm_budget(3) as a, femm_budget(0) as b:
            assert (a, b) == (3, 1)
            token = CancelToken()
            threading.Timer(0.1, token.cancel).start()
            with pytest.raises(Cancelled), femm_budget(2, token):
                pass
        with femm_budget(0) as n:
            assert n == 4
    finally:
        set_femm_budget(None)
    with femm_budget(0) as n:
        assert n == 0  # (automatic)


@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "double_ipmsm_delta"])
def test_the_schema_lists_every_input_once(type_id):
    import json

    s = Session(type_id)
    schema = json.loads(json.dumps(s.schema()))
    names = [d["name"] for d in schema]
    assert names.count("coil_span") == 1
    temps = [n for n in names if n.endswith("temperature")]
    assert temps and len(temps) == len(set(temps))
    assert set(names) == set(s.keys()) | {"coil_span"}


def test_components_the_machine_lacks_are_inactive():
    active = {tid: {d["section"] for d in Session(tid).schema() if d["active"]} for tid in ("ipmsm_v", "eesm")}
    magnets = {x for x in active["ipmsm_v"] if "magnet" in x}
    assert magnets and not magnets & active["eesm"]
