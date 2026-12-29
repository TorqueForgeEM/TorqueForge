"""Project files and the scripting API: sections of TorqueForge 3D and of later versions kept by every path that opens
and saves a project; imported parts and the inputs they fix; relative paths in model scripts; input checks; results kept
where an input has no effect on them; the "*" of unsaved changes after visiting an EESM; the overlap hint after Open.
No FEMM run."""

from __future__ import annotations

import copy
import os

import pytest

from torqueforge import core, project
from torqueforge.api import Model, input_file
from torqueforge.gui import window_common

SECTIONS_3D = {
    "afm": {"machine_class": "radial", "params": {"n_stators": 2, "r_o": 120.0}, "view": {"x": 1},
            "results": {"torque": [1.0, 2.5]}, "results_params": {"n_stators": 2}},
    "tfm": {"params": {"poles": 24}},
    "view3d": {"full": True, "hidden": ["shaft"], "opacity": {"stator": 0.5}, "explode": 0.2},
    "later_version": {"anything": [1, 2, 3]},  # a section of a later version
}


def _project_with_sections(tmp_path, name: str = "p.tqf", machine_class: str = "radial") -> tuple[str, dict]:
    inputs = Model("ipmsm_v").inputs | copy.deepcopy(SECTIONS_3D)
    inputs["afm"]["machine_class"] = machine_class
    path = str(tmp_path / name)
    project.save(path, inputs)
    return path, {k: inputs[k] for k in SECTIONS_3D}


# --------------------------------------------------------------------------------------------- sections kept by the API
@pytest.mark.parametrize("machine_class", ["radial", "axial", "transverse"])
def test_api_load_set_save_keeps_the_3d_sections(tmp_path, machine_class, capsys):
    """Model.load -> set -> save keeps "afm", "tfm", "view3d" and unknown sections unchanged; an axial /
    transverse project says that the model is the radial machine stored with it."""
    path, sections = _project_with_sections(tmp_path, machine_class=machine_class)
    m = Model.load(path)
    note = capsys.readouterr().err
    assert (f"{machine_class}-flux machine" in note) is (machine_class != "radial")
    m.set("stack_length", 123.0)
    out = m.save(str(tmp_path / "resaved.tqf"))
    got = project.load(out).inputs
    assert {k: got.get(k) for k in sections} == sections
    assert got["stator"]["stack_length"] == 123.0
    # the other ways of the API: copy, from_inputs, a type change, the inputs property
    m2 = m.copy().set_type("spmsm")
    assert {k: m2.inputs.get(k) for k in sections} == sections
    assert {k: Model.from_inputs(got).inputs.get(k) for k in sections} == sections


def test_complete_keeps_unknown_sections_and_drops_unknown_inputs():
    inputs = Model("eesm").inputs | copy.deepcopy(SECTIONS_3D)
    inputs["stator"]["no_such_input"] = 1.0
    done = core.complete(inputs)
    assert {k: done[k] for k in SECTIONS_3D} == SECTIONS_3D
    assert "no_such_input" not in done["stator"]
    assert core.extra_sections(done) == SECTIONS_3D
    assert core.machine_class(done) == "radial" and core.machine_class({"afm": {"machine_class": "axial"}}) == "axial"


# ---------------------------------------------------------------------------------------------- imported parts
def _dxf_spec(tmp_path, type_id: str = "spmsm"):
    from tests.test_dxf_import import write_machine_dxf

    path = tmp_path / f"{type_id}.dxf"
    points = write_machine_dxf(type_id, path)
    spec: dict = {}
    for pt in points:
        spec.setdefault(pt.part, {}).setdefault(pt.role, []).append((pt.x, pt.y))
    return str(path), spec


def test_imported_rotor_fixes_type_and_pole_pairs(tmp_path):
    """An imported rotor sets the type and the pole pairs, an imported stator the slots – a change is refused
    with the way out, the model stays consistent."""
    path, spec = _dxf_spec(tmp_path)
    m = Model("ipmsm_v").import_dxf(path, "rotor", rotor=spec["rotor"])
    tid, zp = m.type_id, m.get("pole_pairs")
    with pytest.raises(ValueError, match=r"remove_import\('rotor'\)"):
        m.set_type("eesm")
    with pytest.raises(ValueError, match=r"fixes the pole pairs.*remove_import\('rotor'\)"):
        m.set("pole_pairs", zp + 1)
    m.set("pole_pairs", zp).set_type(tid)  # the same values: no change, accepted
    assert m.type_id == tid and m.get("pole_pairs") == zp and m.check() == []
    m.remove_import("rotor").set("pole_pairs", zp + 1)  # parametric again: free
    assert m.get("pole_pairs") == zp + 1


def test_imported_stator_fixes_the_slots_and_stays_over_a_type_change(tmp_path):
    path, spec = _dxf_spec(tmp_path)
    m = Model("ipmsm_v").import_dxf(path, "stator", stator=spec["stator"])
    q = m.get("slots")
    with pytest.raises(ValueError, match=r"fixes the slots.*remove_import\('stator'\)"):
        m.set("slots", q + 6)
    m.set_type("synrm")  # same arrangement: the imported stator stays, the new rotor fits into its air gap
    assert m.imports["stator"] is not None and m.get("slots") == q and m.valid
    with pytest.raises(ValueError, match=r"outer runner.*remove_import\('stator'\)"):
        m.set_type("outer_spmsm")
    assert m.type_id == "synrm"


def test_import_dxf_builds_the_machine_before_taking_it_over(tmp_path, monkeypatch):
    """As in the GUI: a drawing whose machine cannot be built leaves the model as it was."""
    from torqueforge import geometry

    path, spec = _dxf_spec(tmp_path)
    m = Model("ipmsm_v")
    before = m.inputs

    def fail(*_a, **_k):
        raise ValueError("does not fit")

    monkeypatch.setattr(geometry, "generate_machine", fail)
    with pytest.raises(ValueError, match="does not fit"):
        m.import_dxf(path, "rotor", rotor=spec["rotor"])
    assert m.inputs == before and m.imports["rotor"] is None


# ---------------------------------------------------------------------------------------------- relative paths
CYCLE = "time_s,speed_kmh\n0,0\n1,10\n2,20\n3,0\n"


def test_relative_paths_in_model_scripts(tmp_path, monkeypatch):
    """A script finds its CSV / DXF files next to itself, wherever it is loaded from; TorqueForge writes the
    path of a file in the script's folder relative to it, with "/"."""
    from torqueforge.scripting import load_script_model, write_script

    folder = tmp_path / "job"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "cycle.csv").write_text(CYCLE)
    m = Model("ipmsm_v").import_drive_cycle(str(folder / "data" / "cycle.csv"))
    assert os.path.isabs(m.inputs["load_data"]["cycle"]["path"])
    script = folder / "model.py"
    write_script(str(script), m.inputs)
    text = script.read_text(encoding="utf-8")
    assert "model.import_drive_cycle(  # the imported cycle from data/cycle.csv" in text
    assert "    'data/cycle.csv',\n" in text and "speed_kmh=[0.0, 10.0, 20.0, 0.0]," in text  # (the data too)
    monkeypatch.chdir(tmp_path)  # another working directory
    again = load_script_model(str(script))
    assert again.inputs["load_data"]["cycle"]["speed_kmh"] == m.inputs["load_data"]["cycle"]["speed_kmh"]
    assert os.path.samefile(again.inputs["load_data"]["cycle"]["path"], folder / "data" / "cycle.csv")
    # outside a script: the working directory as before
    (tmp_path / "here.csv").write_text(CYCLE)
    assert input_file("here.csv") == str(tmp_path / "here.csv")
    # a file outside the script's folder: absolute
    out = Model("ipmsm_v").import_drive_cycle(str(tmp_path / "here.csv"))
    write_script(str(script), out.inputs)
    assert (str(tmp_path / "here.csv").replace(os.sep, "/") + "'") in script.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- input checks
def test_magnet_and_lamination_grades(tmp_path, capsys):
    """An unknown grade is refused (not silently N42); the names in any case; a project with
    an unknown grade opens with a note."""
    m = Model("ipmsm_v")
    for bad in ("maker:foo", "maker:N42", "unobtainium"):
        with pytest.raises(ValueError):
            m.set("magnet_grade", bad)
    assert m.set("magnet_grade", "n45").get("magnet_grade") == "n45"
    assert m.set("magnet_grade", "n42").get("magnet_grade") == "n42"
    assert m.set("stator_steel_grade", "m270-35a").get("stator_steel_grade") == "m270-35a"
    inputs = m.inputs
    inputs["materials"]["magnets"]["magnet"] = "unobtainium"
    project.save(str(tmp_path / "g.tqf"), inputs)
    assert any("unobtainium" in w for w in project.load(str(tmp_path / "g.tqf")).warnings)


def test_input_checks_of_the_api():
    """Scale only by a positive factor within the ranges; coil span an integer; a refused input
    leaves the inputs of the same call unset; clean messages; a number for a choice; describe of the aliases."""
    m = Model("ipmsm_v")
    r_out = m.get("stator_outer_radius")
    for k in (-1, 0, float("nan"), 1e5, "2", True):
        with pytest.raises(ValueError):
            m.scale(k)
    assert m.get("stator_outer_radius") == r_out
    assert m.scale(1.1).get("stator_outer_radius") == pytest.approx(1.1 * r_out)
    for bad in (8.7, True, "abc"):
        with pytest.raises(ValueError, match="coil_span"):
            m.set_coil_span(bad)
    with pytest.raises(ValueError, match="expected a number"):
        m.set("slots", [82])
    with pytest.raises(ValueError, match="turns_per_coil"):
        m.set_winding(turns_per_coil=True)
    length = m.get("stack_length")
    with pytest.raises(ValueError):
        m.update(stack_length=length + 11, slots=-4)
    assert m.get("stack_length") == length  # all or nothing
    with pytest.raises(KeyError, match=r"model\. See keys\(\)"):
        m.get("no_such_input")
    assert m.set("solver_precision", 1e-9).get("solver_precision") == "1e-9"
    d = m.describe("coil_span")
    assert d["value"] == m.coil_span and m.coil_span in d["choices"]


def test_inputs_without_effect_keep_the_results():
    """A skew angle without skew steps and the stator fill factor do not change the FEMM model fingerprint;
    a real skew does (the field fill factor too: the field coils load the rotor in the mechanics)."""
    m = Model("ipmsm_v")
    sig = core.signature_of(m._inp)
    assert core.signature_of(m.copy().set("rotor_skew_angle", 7.5)._inp) == sig
    assert core.signature_of(m.copy().set("copper_fill_factor", 0.5)._inp) == sig
    assert core.signature_of(m.copy().update(rotor_skew_steps=3, rotor_skew_angle=7.5)._inp) != sig
    e = Model("eesm")
    assert core.signature_of(e.copy().set("field_copper_fill_factor", 0.5)._inp) != core.signature_of(e._inp)


# ---------------------------------------------------------------------------------------------- 2D window
QtWidgets = None


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    global QtWidgets
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtCore

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import torqueforge.gui.app as app_mod

    ini = str(tmp_path_factory.mktemp("settings") / "tf.ini")  # never the user's registry
    orig = window_common._settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    w = app_mod.MainWindow()
    w.show()
    for _ in range(6):
        QtWidgets.QApplication.processEvents()
    yield w, app_mod
    w.confirm_unsaved = False
    w.close()
    window_common._settings = orig


def test_2d_window_keeps_the_3d_sections_of_a_radial_project(win, tmp_path):
    """A radial project saved by TorqueForge 3D, opened and saved in the 2D window: "afm", "tfm", "view3d"
    and unknown sections stay; opening it marks nothing unsaved; New forgets them."""
    w, _ = win
    path, sections = _project_with_sections(tmp_path)
    w.open_project(path)
    assert not w.is_modified()
    w.length_form.set_values({"stack_length": 131.0})
    w._on_stack_length_changed()
    out = str(tmp_path / "saved_by_2d.tqf")
    assert w._write_project(out)
    got = project.load(out).inputs
    assert {k: got.get(k) for k in sections} == sections and got["stator"]["stack_length"] == 131.0
    assert w._last_geometry_key == (None, "") or w._last_geometry_key[1] == "stack_length"
    w.new_project()
    assert not core.extra_sections(w._collect_inputs())


@pytest.mark.parametrize("machine_class", ["axial", "transverse"])
def test_2d_window_refuses_an_axial_or_transverse_project(win, tmp_path, monkeypatch, machine_class):
    """The 2D window does not show the hidden radial machine of an AFM / TFM project as if it were the
    project: it says to open it in TorqueForge 3D and keeps its session; the file is not touched."""
    w, app_mod = win
    path, _ = _project_with_sections(tmp_path, f"{machine_class}.tqf", machine_class)
    stamp = os.stat(path).st_mtime_ns
    seen = []
    monkeypatch.setattr(app_mod.QMessageBox, "information", lambda *a, **k: seen.append(a[2]))
    w.new_project()
    before = w._collect_inputs()
    w.open_project(path)
    assert seen and f"{machine_class}-flux machine" in seen[-1] and "TorqueForge 3D" in seen[-1]
    assert w._collect_inputs() == before and w._project_path is None
    assert os.stat(path).st_mtime_ns == stamp


def test_visiting_an_eesm_leaves_no_unsaved_mark(win):
    """A new session, to the EESM and back: the field-current density computed for the EESM stays in the hidden
    field inputs – it has no effect, so it does not mark the session as changed."""
    w, _ = win
    w.new_project()
    assert not w.is_modified()
    j0 = w.field_form.values()["J_f_cu"]
    w.type_combo.set_type("eesm")
    w._update_modified()
    w.type_combo.set_type("ipmsm_v")
    w._update_modified()
    assert w.field_form.values()["J_f_cu"] != j0  # (the derived value of the EESM is still there)
    assert not w.is_modified() and not w.isWindowModified()
    w.field_form.set_values({"field_current": w.field_form.values()["field_current"] + 1.0})
    assert w.is_modified()  # a real input still counts
    w.new_project()


def test_open_resets_the_last_changed_geometry_input(win, tmp_path):
    """After Open, an overlap hint does not name an input changed before (or by the loading itself)."""
    w, _ = win
    w.on_stator_changed("B_s0")
    path = str(tmp_path / "o.tqf")
    project.save(path, Model("ipmsm_v").inputs)
    w.open_project(path)
    assert w._last_geometry_key == (None, "")
