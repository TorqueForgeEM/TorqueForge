"""Interactive editing without UI (torqueforge.engine.editing): what follows from an edit, what comes back."""

import pytest

from torqueforge.engine import Session
from torqueforge.geometry.catalog import MACHINE_TYPES


def test_going_back_to_a_pole_count_restores_its_rotor():
    s = Session("ipmsm_v")
    before = s.inputs["rotor"]
    notes = s.editor.edit("stator", {"Zp": 5})
    assert s.inputs["rotor"] != before and any("rotor adapted to Z_p = 5" in n for n in notes)
    notes = s.editor.edit("stator", {"Zp": 3})
    assert s.inputs["rotor"] == before and "rotor of Z_p = 3 restored as it was" in notes


def test_an_edited_rotor_is_not_overwritten_by_a_remembered_one():
    s = Session("ipmsm_v")
    s.editor.edit("stator", {"Zp": 5})
    w = s.inputs["rotor"]["w_m"]
    s.editor.edit("rotor", {"w_m": w - 1.0})
    assert not any("restored" in n for n in s.editor.edit("stator", {"Zp": 3}))


def test_parallel_paths_that_do_not_fit_are_lowered_and_told():
    s = Session("ipmsm_v")
    s.editor.edit("winding", {"parallel_paths": 3})
    notes = s.editor.edit("stator", {"N_slot": 12, "Zp": 5})
    assert s.inputs["winding"]["parallel_paths"] == 2 and any("set to a = 2" in n for n in notes)


def test_a_refused_edit_changes_nothing():
    s = Session("ipmsm_v")
    before = s.inputs
    with pytest.raises(ValueError):
        s.editor.edit("stator", {"R_in": before["stator"]["R_in"] + 1.0, "N_slot": -3})
    assert s.inputs == before


def test_a_type_change_keeps_the_stator_and_brings_the_last_rotor_back():
    s = Session("ipmsm_v")
    s.editor.edit("rotor", {"w_m": 20.0})
    before = s.inputs
    s.editor.change_type("synrm")
    assert s.inputs["stator"]["R_out"] == before["stator"]["R_out"] and s.inputs["excitation"]["current_angle"] == 45.0
    notes = s.editor.change_type("ipmsm_v")
    after = s.inputs
    assert after["rotor"] == before["rotor"] and after["stator"] == before["stator"]
    assert after["excitation"]["current_angle"] == before["excitation"]["current_angle"]
    assert any("restored" in n for n in notes)


def test_a_custom_lamination_starts_from_the_grade_before():
    from torqueforge.femm.materials import custom_values

    s = Session("ipmsm_v")
    gid = next(g for g, v in s.inputs["materials"].items() if "stator_steel" in v)
    grade = s.inputs["materials"][gid]["stator_steel"]
    s.editor.edit(f"materials.{gid}", {"stator_steel": "custom"})
    want = custom_values(grade, "stator")
    assert want and {k: s.inputs["materials"][gid][k] for k in want} == want


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
def test_every_type_from_the_start_machine(type_id):
    s = Session("ipmsm_v" if type_id != "ipmsm_v" else "spmsm")
    s.editor.change_type(type_id)
    assert s.type_id == type_id and s.machine().valid


def test_results_of_another_model_are_kept_and_reset_brings_them_back():
    s = Session("spmsm")
    study = type("Study", (), {})()
    s.set_stored(study, {})
    length = s.inputs["stator"]["stack_length"]
    s.editor.edit("stator", {"stack_length": length + 10.0})
    assert s.outdated and s.stored[0] is study
    assert s.reset_inputs() and not s.outdated
    assert s.inputs["stator"]["stack_length"] == length


def test_advice_about_the_operating_point_and_the_load_profile():
    s = Session("eesm")
    assert not any("drive limit" in a for a in s.advice())
    i_max = s.inputs["excitation"]["current_max"]
    s.set("current_peak", i_max * 2)
    assert any("is above the drive limit" in a for a in s.advice())
    s.set("lp_on", True)
    s.set("n_max", 100.0)
    assert any("above the maximum speed of the machine" in a for a in s.advice())
