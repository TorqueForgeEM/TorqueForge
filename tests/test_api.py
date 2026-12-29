import math
import os
import warnings

import numpy as np
import pytest

from torqueforge import core
from torqueforge.api import Model, types
from torqueforge.femm.settings import analysis_plan, torque_speed_source
from torqueforge.geometry.catalog import gap_chains
from torqueforge.scripting import load_script_model, matlab_script


def _femm_available() -> bool:
    try:
        from torqueforge.femm.locate import find_femm_dir

        return find_femm_dir() is not None
    except Exception:  # noqa: BLE001
        return False


def test_every_type_round_trips_through_a_python_script(tmp_path):
    for tid in types():
        m = Model(tid)
        path = str(tmp_path / f"{tid}.py")
        m.export_script(path)
        assert load_script_model(path).inputs == m.inputs, tid


def test_changed_model_round_trips_through_script_and_project(tmp_path):
    m = Model("eesm_non_salient")
    m.set_stator(slots=36, pole_pairs=3, stack_length=80.0).set_coil_span(5).set("phase_current", 120)
    m.set_material("stator_lamination", stator_steel_grade="linear", stator_linear_permeability=3000.0)
    m.set_analyses(run_rotation=True, rotation_span="full", rotation_steps_per_60deg=6)
    m.set("winding_temperature", 120.0)
    assert m.coil_span == 5 and m.get("winding_temperature") == 120.0 and m.inputs["excitation"]["cu_temp"] == 120.0
    path = str(tmp_path / "m.py")
    m.save(path)
    assert "slots=36," in (tmp_path / "m.py").read_text(encoding="utf-8")
    assert load_script_model(path).inputs == m.inputs
    tqf = m.save(str(tmp_path / "m"))
    assert tqf.endswith(".tqf") and Model.load(tqf).inputs == m.inputs


def test_couplings_follow_the_gui():
    m = Model("ipmsm_v")
    r_rotor = m.get("stator_inner_radius") - m.get("air_gap")
    m.set("air_gap", 0.8)  # moves the rotor surface, keeps the bore
    assert m.get("air_gap") == pytest.approx(0.8) and m.get("stator_inner_radius") == 73.0
    assert core.femm_geom(m._inp)["r_out"] == pytest.approx(r_rotor + 0.2)
    j = m.get("current_density")
    m.set("phase_current", 2 * m.get("phase_current"))
    assert m.get("current_density") == pytest.approx(2 * j)
    m.set("current_density", j)  # a current density sets the current
    assert m.get("phase_current") == pytest.approx(50.0)
    m.set_analyses(run_torque_speed=True, torque_speed_method="accurate")
    assert m.get("run_flux_map") is False  # the accurate estimate brings flux maps of its own
    plan = analysis_plan(m.inputs["analyses"] | {"type_id": m.type_id})
    assert plan["fluxmap"] and not plan["angle_sweep"] and plan["counts"]["fluxmap"] == (4 * 13 + 1) * 6
    m.set_analyses(run_flux_map=True, flux_map_rotor_position="sixth", torque_speed_method="fast")
    plan = analysis_plan(m.inputs["analyses"] | {"type_id": m.type_id})  # ticked maps feed the estimate
    assert torque_speed_source(m.inputs["analyses"]) == "fluxmap" and not plan["angle_sweep"]
    assert plan["map_span_el"] == 60.0 and plan["counts"]["fluxmap"] == (4 * 13 + 1) * 6
    m.set("stator_steel_grade", "no20")  # a grade brings its stacking factor
    assert m.get("stator_stacking_factor") == core.lamination_stacking("no20") == 0.95
    m.set("stator_steel_grade", "M270-35A")  # the trade name of a grade
    assert m.get("stator_steel_grade") == "m270-35a"
    m.set("slots", 36)
    assert m.coil_span == m.coil_span_options()[0][0]


def test_values_are_checked_and_coerced():
    m = Model("spmsm")
    m.set("slots", 36.0).set("run_rotation", 1)  # MATLAB numbers arrive as floats
    assert m.get("slots") == 36 and isinstance(m.get("slots"), int) and m.get("run_rotation") is True
    m.set("magnet_grade", "n45sh · b_r 1.37 t · h_cj ≥ 1592 ka/m")  # also the shown text of a choice
    assert m.get("magnet_grade") == "n45sh"
    with pytest.raises(ValueError, match="not a valid choice"):
        m.set("mesh_quality", "ultra")
    with pytest.raises(ValueError, match="copper_fill_factor = 0 is below the minimum"):
        m.set("copper_fill_factor", 0.0)
    with pytest.raises(ValueError, match="integer"):
        m.set("pole_pairs", 2.5)
    with pytest.raises(KeyError, match="did you mean pole_pairs"):
        m.set("pole_pair", 1)
    d = m.describe("copper_fill_factor")
    assert d["minimum"] == 0.05 and "opper area" in d["help"] and d["key"] == "cu_fill" and d["unit"] == ""
    assert m.describe("stator_outer_radius")["unit"] == "mm" and m.describe("speed")["unit"] == "rpm"


def test_project_file_keys_are_accepted_as_well():
    m = Model("ipmsm_v").set("R_out", 118.0).set("Zp", 3).update(N_slot=36, magnet="N45")
    assert m.get("stator_outer_radius") == 118.0 and m.get("pole_pairs") == 3 and m.get("slots") == 36
    assert m.get("magnet_grade") == "n45" and m.inputs["stator"]["R_out"] == 118.0


def test_every_input_has_a_clear_unique_name():
    import re

    from torqueforge.naming import index, public_name

    for tid in types():
        m = Model(tid)
        names = m.keys()
        assert len(names) == len(set(names)), tid
        for name in names:
            assert re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", name), name  # lowercase snake_case
            keys = {p.key for _, p in index(tid)[name]}
            assert len(keys) == 1 and public_name(keys.pop()) == name, (tid, name)
    m = Model("double_ipmsm_v")
    assert {"outer_rotor_magnet_thickness", "outer_rotor_inner_radius", "outer_slot_depth", "outer_air_gap"} <= set(
        m.keys())


def test_matlab_script_sets_every_input():
    from torqueforge.naming import public_name

    m = Model("double_spmsm")
    text = matlab_script(m.inputs)
    assert "py.importlib.import_module('torqueforge.api')" in text and "tf.Model('double_spmsm')" in text
    derived = {public_name(k) for k in core.derived_keys(m._inp)}
    for name in m.keys():  # noqa: SIM118 – Model.keys() lists the input names
        if name not in derived:
            assert f"model.set_value('{name}'," in text, name
    assert "model.set_value('run_static', false);" in text and "model.set_value('run_rotation', true);" in text


@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.app import MainWindow

    return MainWindow()


@pytest.mark.parametrize("tid", ["ipmsm_delta", "eesm", "outer_synrm_u", "double_pmasynrm"])
def test_gui_and_api_agree(window, tid):
    m = Model(tid).set("phase_current", 80.0).set("speed", 4000.0)
    window._apply_inputs(m.inputs)
    gui, api = core.complete(window._collect_inputs()), core.complete(m.inputs)
    gui.pop("display"), api.pop("display")  # view options of the window only
    assert gui == api
    assert window._result_signature() == core.signature_of(m._inp)
    a, b = window._copper(), m.copper()
    assert a["R_s"] == pytest.approx(b["R_s"]) and a.get("R_f") == pytest.approx(b.get("R_f"))


def test_gui_exports_a_script_that_rebuilds_its_model(window, tmp_path):
    m = Model("synrm").set("pole_pairs", 3).set("slots", 54).set("turns_per_coil", 12)
    window._apply_inputs(m.inputs)
    for suffix in (".py", ".m"):
        assert window._write_script(str(tmp_path / f"s{suffix}"))
    assert load_script_model(str(tmp_path / "s.py")).inputs == core.complete(window._collect_inputs()) | {
        "done": {}}
    assert "tf.Model('synrm')" in (tmp_path / "s.m").read_text(encoding="utf-8")


def test_visible_mode_mirrors_the_script(window):
    m = Model("spmsm", visible=True)
    try:
        m.set("stator_outer_radius", 120.0).set("turns_per_coil", 14)
        win = m._gui.win
        assert win.type_id == "spmsm" and win.stator_form.values()["R_out"] == 120.0
        assert win.winding_form.values()["turns_per_coil"] == 14
    finally:
        m.close()


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_run_reads_results_and_keeps_them_while_inputs_stay(tmp_path):
    m = Model("spmsm").set("phase_current", 60.0)
    r = m.run("static", "rotation")
    assert r.analyses == ["static", "rotation"] and r.get("static.torque_nm") > 0
    torque = r.get("rotation.torque")
    assert isinstance(torque, np.ndarray) and len(torque) == len(r.get("rotation.angle_el"))
    assert r.get("rotation.torque_mean") == pytest.approx(float(torque.mean()))
    assert m.run("static", "rotation").study is r.study  # nothing to solve again
    m.set("speed", 6000.0)  # evaluated live: results stay
    assert m.results is not None and m.results.rotation.speed_rpm == 6000.0
    m.set("phase_current", 70.0)  # model input: results no longer belong to the inputs
    assert m.results is None
    m.set("phase_current", 60.0)
    path = m.save(str(tmp_path / "spm.tqf"))
    back = Model.load(path)
    assert back.results.get("static.torque_nm") == pytest.approx(r.get("static.torque_nm"))
    assert "Single position" in r.summary_text()
    assert os.path.isfile(r.save_mat(str(tmp_path / "r.mat")))


def test_input_reference_is_current():
    import runpy

    from torqueforge.femm.materials import library

    if not library():  # lamination and magnet choices come from the FEMM material library
        pytest.skip("FEMM material library not available")
    root = os.path.dirname(os.path.dirname(__file__))
    gen = runpy.run_path(os.path.join(root, "tools", "make_scripting_reference.py"))
    with open(os.path.join(root, "docs", "scripting", "reference.md"), encoding="utf-8") as fh:
        assert fh.read() == gen["build"](), "run tools/make_scripting_reference.py"


def test_results_reference_documents_every_result():
    import dataclasses
    import re

    from torqueforge.engine.results import _SKIP_FIELDS
    from torqueforge.femm.demag import DemagEvaluation, DemagMap, DemagResult, ShortCircuitMap
    from torqueforge.femm.efficiency import EfficiencyMap, LossMapResult
    from torqueforge.femm.fluxmap import CurrentAngleSweep, PolarFluxMap, TorqueSpeedResult
    from torqueforge.femm.losses import IronLossResult
    from torqueforge.femm.magnet_losses import MagnetLossResult
    from torqueforge.femm.mechanics import MechResult
    from torqueforge.femm.runner import FemmResult, SweepResult
    from torqueforge.femm.short_circuit import ShortCircuitResult
    from torqueforge.femm.sleeve import SleeveLossResult

    root = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(root, "docs", "scripting", "results.md"), encoding="utf-8") as fh:
        text = fh.read()
    for cls, path in ((FemmResult, "static"), (SweepResult, "rotation"), (PolarFluxMap, "flux_map"),
                      (CurrentAngleSweep, "current_angle_sweep"), (TorqueSpeedResult, "torque_speed"),
                      (LossMapResult, "loss_map"), (EfficiencyMap, "efficiency_maps.me"),
                      (IronLossResult, "iron_losses"), (MechResult, "mechanics_result"),
                      (MagnetLossResult, "magnet_losses"), (SleeveLossResult, "sleeve_losses"),
                      (DemagResult, "demagnetization_result"),
                      (ShortCircuitResult, "demagnetization_result.short_circuit"),
                      (DemagMap, "demagnetization_map"), (ShortCircuitMap, "short_circuit_map"),
                      (DemagEvaluation, "demagnetization")):
        for f in dataclasses.fields(cls):
            if f.name in _SKIP_FIELDS:
                continue
            # documented as `path.field` or in a list `path.a`, `.field`
            assert re.search(rf"`{re.escape(path)}\.{f.name}[`.\[]|`\.{f.name}`", text), f"{path}.{f.name}"


def test_guide_examples_use_existing_names():
    import re

    root = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(root, "docs", "scripting", "README.md"), encoding="utf-8") as fh:
        text = fh.read()
    known = set()
    for tid in types():
        known |= set(Model(tid).keys())
    # keyword arguments of the setters and names passed to set()/get() in the examples
    used = set(re.findall(r"model\.set_\w+\(([^)]*)\)", text))
    names = {m for args in used for m in re.findall(r"(\w+)=", args)}
    names |= set(re.findall(r"model\.(?:set|get|set_value|get_value|describe)\(['\"](\w+)['\"]", text))
    names -= {"scale", "block", "key", "strategy", "path", "curve"}
    import inspect  # (the keywords of set_current_waveform are its own arguments, not inputs)

    names -= set(inspect.signature(Model.set_current_waveform).parameters)
    assert names and names <= known, sorted(names - known)
    from torqueforge.api import ANALYSES

    for name in re.findall(r"model\.run\(([^)]*)\)", text):
        for a in re.findall(r"\"(\w+)\"", name):
            assert a in ANALYSES, a


# couplings of the GUI: setting the key (left) may also change these inputs (besides the derived ones)
_COUPLED = {"air_gap": "rotor", "air_gap_o": "rotor", "Zp": {"coil_span"},
            "N_slot": {"coil_span", "tooth_width", "so_tooth_width"},  # the teeth keep their share of the pitch
            "slot_type": {"B_s2", "tooth_width"}, "so_slot_type": {"so_B_s2", "so_tooth_width"},
            "stator_steel": {"stator_stacking"},
            "rotor_steel": {"rotor_stacking", "mech_yield", "mech_E_iron"}, "J_cu": {"current_peak"},
            "J_f_cu": {"field_current"},
            "run_fluxmap": {"torque_speed_method"}, "run_torque_speed": {"run_fluxmap"},
            "torque_speed_method": {"run_fluxmap"},
            # the rounded pocket starts with a fitting pocket length (and a magnet that fits into it)
            "pocket_shape": {"l_pocket", "w_m"}, "pocket_shape1": {"l_pocket1", "w_m1"},
            "pocket_shape2": {"l_pocket2", "w_m2"},
            # which of current and current density drives: the other one follows
            "current_drive": {"current_peak", "J_cu"}, "field_current_drive": {"field_current", "J_f_cu"},
            "current_peak": {"current_drive"}, "field_current": {"field_current_drive"}}


def _flat(inputs: dict) -> dict:
    out = {"coil_span": inputs["coil_span"]}
    for name, params in core.section_params(inputs["type_id"]).items():
        vals = core.section_values(inputs, name)
        out |= {(name, p.key): vals[p.key] for p in params}
    return out


def _other_value(p):
    if p.kind == "bool":
        return not p.default
    if p.kind == "choice":
        return next(v for v, _ in p.choices if v != p.default)
    if p.kind == "int":
        return p.default + 1 if p.maximum is None or p.default + 1 <= p.maximum else p.default - 1
    v = p.default * 1.05 if p.default else 0.5
    if p.maximum is not None and v > p.maximum:
        v = p.default * 0.95 if p.default else p.maximum - 0.5  # e.g. a default 0 that is also the maximum
    return v


@pytest.mark.parametrize("tid", ["ipmsm_v", "eesm", "eesm_non_salient", "outer_synrm_u", "double_ipmsm_delta",
                                 "spmsm_halbach"])
def test_setting_one_input_changes_only_that_input(tid):
    from torqueforge.naming import public_name

    base = Model(tid)
    derived = core.derived_keys(base._inp)
    for section, params in core.section_params(tid).items():
        for p in params:
            if p.key in derived or (section in ("excitation", "field") and p.key in core._TEMPS):
                continue
            m = base.copy()
            before = _flat(m._inp)
            # (parallel paths: another possible one – a count that shares no coils is refused)
            other = max(m.parallel_path_options()) if p.key == "parallel_paths" else _other_value(p)
            if other == p.default:
                continue
            m.set(public_name(p.key), other, section)
            after = _flat(m._inp)
            changed = {k for k in before if before[k] != after[k]}
            allowed = {(section, p.key)} | {k for k in before if isinstance(k, tuple) and k[1] in derived}
            # air-gap chains: the derived dimension follows (rotor radius at the gap, or the gap) and setting a
            # derived dimension makes it the driving one
            for c in gap_chains(tid, core.params(base.inputs)):
                allowed |= {("rotor", c["rotor"]), ("stator", c["gap"]), ("stator", c["drive"])}
            couple = _COUPLED.get(p.key, set())
            if couple == "rotor":
                allowed |= {k for k in before if isinstance(k, tuple) and k[0] == "rotor"}
            else:
                allowed |= {k for k in before if (k[1] if isinstance(k, tuple) else k) in couple}
            if p.key == "Zp":  # rotor dimensions tied to the pole pitch follow (and shrink if the rotor would overlap)
                from torqueforge.geometry.catalog import rotor_for_pole_pairs
                from torqueforge.geometry.machine import _FIT_GROUPS, _FIT_JOINT

                allowed |= {("rotor", k) for k in rotor_for_pole_pairs(tid, base._inp["rotor"], 1, 2)}
                allowed |= {("rotor", k) for k in base._inp["rotor"]
                            if any(g.match(k.removeprefix("o_")) for g in (*_FIT_GROUPS, _FIT_JOINT))}
            if p.key.removeprefix("o_") == "num_layers":  # (layers that no longer fit are shrunk by one factor)
                pre = p.key[:-len("num_layers")]
                allowed |= {("rotor", k) for k in base._inp["rotor"] if k.startswith((f"{pre}Distance_", f"{pre}Dicke_"))}
            if p.key in core._TEMPS:  # stored in "temperature" and shown in "excitation" / "field"
                allowed |= {("excitation", p.key), ("field", p.key)}
            assert (section, p.key) in changed, (tid, p.key)
            assert changed <= allowed, (tid, p.key, sorted(map(str, changed - allowed)))


def test_component_setters_change_only_the_given_inputs():
    m = Model("ipmsm_v")
    before = m.values()
    m.set_stator(tooth_width=5.2)  # one parameter of one component
    after = m.values()
    # (the slot area: the current densities of the operating point and of the drive limit follow)
    assert {k for k in before if before[k] != after[k]} == {"tooth_width", "current_density", "max_current_density"}
    m.set_rotor(magnet_width=17.0, bridge_width=1.2)
    assert m.get("magnet_width") == 17.0 and m.get("bridge_width") == 1.2 and m.get("v_angle") == before["v_angle"]


def test_gui_project_as_template(window, tmp_path):
    """A project saved by the GUI is loaded, modified, solved and saved; the GUI opens the result."""
    window._apply_inputs(Model("spmsm").set_winding(turns_per_coil=8).inputs)
    window.stator_form.set_values({"tooth_width": 5.1})
    window.update_geometry()
    template = str(tmp_path / "template.tqf")
    assert window._write_project(template)

    m = Model.load(template)  # the template, as the GUI left it
    assert m.get("tooth_width") == 5.1 and m.get("turns_per_coil") == 8
    m.set_stator(tooth_width=5.5)  # change single parameters …
    m.set("magnet_thickness", 3.5)
    assert m.get("turns_per_coil") == 8 and m.get("stator_outer_radius") == Model.load(template).get(
        "stator_outer_radius")  # … everything else stays as in the template
    variant = m.save(str(tmp_path / "variant.tqf"))
    assert Model.load(template).get("tooth_width") == 5.1  # the template itself is untouched

    window.open_project(variant)
    assert window.stator_form.values()["tooth_width"] == 5.5
    assert window.rotor_form.values()["magnet_thickness"] == 3.5
    # a variant with invalid geometry (a driving rotor radius larger than the bore) still opens and
    # reports the error
    m.set("rotor_iron_outer_radius", 100.0)
    assert not m.valid and "Geometry error" in " ".join(m.check())
    window.open_project(m.save(str(tmp_path / "invalid.tqf")))
    assert window.rotor_form.values()["r_iron_out"] == 100.0 and "Error" in window.status.text()


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_template_with_results_is_modified_and_solved_again(tmp_path):
    t = Model("spmsm")
    r0 = t.run("static")
    template = t.save(str(tmp_path / "template.tqf"))

    m = Model.load(template)
    assert m.results is not None and m.results.get("static.torque_nm") == pytest.approx(r0.get("static.torque_nm"))
    m.set("phase_current", 2 * m.get("phase_current"))  # modify: the stored results no longer apply
    assert m.results is None
    r = m.run()  # the analyses switched on in the template
    assert r.analyses == ["static"] and r.get("static.torque_nm") > 1.5 * r0.get("static.torque_nm")
    m.save(str(tmp_path / "variant.tqf"))
    assert Model.load(str(tmp_path / "variant.tqf")).results.get("static.torque_nm") == pytest.approx(
        r.get("static.torque_nm"))


_TEST_MODELS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "TestModels")


@pytest.mark.skipif(not os.path.isdir(_TEST_MODELS), reason="no TestModels folder")
def test_existing_projects_load_with_their_results():
    for name in sorted(os.listdir(_TEST_MODELS)):
        if not name.endswith((".tqf", ".tf")):
            continue
        m = Model.load(os.path.join(_TEST_MODELS, name))
        assert m.valid and m.results is not None, name
        m.set("tooth_width", m.get("tooth_width") + 0.1)
        assert m.results is None and m.valid, name


def test_startup_shows_the_forms_of_the_start_type():
    """The window starts with the stator and rotor form of its start type (they set the drawn geometry)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    rotor_page = w.rotor_stack.currentWidget().widget()
    assert rotor_page is w.rotor_form and w.rotor_form.values()["r_out"] > 0
    assert w.stator_stack.currentWidget().widget() is w.stator_form
    assert w.pole_spins[w.type_id].value() == w.stator_form.values()["Zp"]


def test_demo_edition_runs_no_scripts(tmp_path, monkeypatch):
    from torqueforge import edition
    from torqueforge.scripting import run_script

    path = str(tmp_path / "m.py")
    Model("spmsm").export_script(path)
    monkeypatch.setattr(edition, "is_demo", lambda: True)
    with pytest.raises(PermissionError, match="demo"):
        load_script_model(path)
    with pytest.raises(PermissionError, match="demo"):
        run_script(path)


def test_current_or_current_density_stays_fixed_when_the_winding_changes(tmp_path):
    m = Model("ipmsm_v")
    assert m.get("current_driving_input") == "current"  # default: the current drives
    m.set("turns_per_coil", 20)
    assert m.get("phase_current") == 50.0
    m.set("current_density", 8.0)  # setting the density makes it driving
    assert m.get("current_driving_input") == "density"
    i = m.get("phase_current")
    m.set("turns_per_coil", 10)  # half the turns: twice the conductor, twice the current at the same density
    assert m.get("current_density") == 8.0 and m.get("phase_current") == pytest.approx(2 * i)
    text = m.to_script()  # the script sets the driving input, not the derived one
    assert "    current_density=8.0," in text and "    phase_current=" not in text
    path = str(tmp_path / "m.py")
    m.export_script(path)
    assert load_script_model(path).inputs == m.inputs


def test_parallel_paths_with_unequal_branch_voltages_warn_but_are_kept():
    m = Model("ipmsm_v")  # 54 slots, 6 poles, single layer: a divides the pole pairs
    assert m.parallel_path_options() == [1, 3]
    with pytest.warns(UserWarning, match="unequal branch voltages"):
        m.set("parallel_paths", 9)  # 9 branches of one coil each: the coils of a phase differ in phase
    assert m.get("parallel_paths") == 9 and any(p.startswith("Parallel paths") for p in m.check())
    m.set("parallel_paths", 3)
    assert not m.check()


def test_parallel_paths_that_share_no_coils_are_refused_or_fitted():
    """A branch count that does not divide the coils of a phase is no winding. Set directly it is refused
    (the whole call); left over from another slot / pole combination it is fitted like in the GUI (with a warning);
    nothing is computed with a fractional number of series turns."""
    from torqueforge.winding import generate_winding, series_turns

    m = Model("ipmsm_v")  # 54/6: 9 coils per phase
    with pytest.raises(ValueError, match="cannot share the 9 coils"):
        m.set("parallel_paths", 2)
    with pytest.raises(ValueError, match="cannot share"):
        m.set_winding(turns_per_coil=12, parallel_paths=4)
    assert m.get("parallel_paths") == 1 and m.get("turns_per_coil") == 10  # (all or nothing)
    m.set("parallel_paths", 3)
    with pytest.warns(UserWarning, match=r"cannot share the 4 coils of a phase of the 12/10 winding – set to a = 2"):
        m.set_stator(slots=12, pole_pairs=5)
    assert m.get("parallel_paths") == 2 and not m.check()
    m.set_stator(slots=54, pole_pairs=3)
    m.set("parallel_paths", 3)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m.update({"slots": 12, "pole_pairs": 5, "parallel_paths": 2})  # (valid with the combination of the same call)
    assert m.get("parallel_paths") == 2 and not [w for w in seen if "parallel" in str(w.message)]
    # an older project with a = 3 on 12/10: reported, the run refused, no R_s from 1.33 coils per branch
    inp = Model("ipmsm_v").set_stator(slots=12, pole_pairs=5).inputs
    inp["winding"]["parallel_paths"] = 3
    old = Model.from_inputs(inp)
    problems = old.check()
    assert any("Parallel paths: a = 3 parallel branches cannot share the 4 coils" in p for p in problems)
    assert not any(p.startswith("Copper") for p in problems)  # (said once)
    assert old.copper()["error"].startswith("a = 3 parallel branches cannot share")
    with pytest.raises(ValueError, match="cannot be solved: Parallel paths: a = 3"):
        old.run()  # (the ticked analyses; refused before FEMM)
    with pytest.raises(ValueError, match="cannot share"):
        series_turns(generate_winding(12, 10, 1), 10, 3)
    assert series_turns(generate_winding(12, 10, 1), 10, 2)["series_turns"] == 20


def test_chosen_coil_span_is_kept_over_slot_changes():
    """A chosen coil span stays when the new slot / pole combination has it (54 → 36 → 54: y = 8 stays); the
    best one follows the combination; a chosen span the new combination lacks gives the best one and a warning."""
    m = Model("ipmsm_v")
    best54 = m.coil_span_options()[0][0]
    m.set_coil_span(8)
    m.set("slots", 36)
    assert m.coil_span == 8
    m.set("slots", 54)
    assert m.coil_span == 8
    with pytest.warns(UserWarning, match="coil_span = 8 is not possible for 12 slots / 10 poles"):
        m.set_stator(slots=12, pole_pairs=5)
    assert m.coil_span == m.coil_span_options()[0][0] == 1
    m.set_stator(slots=54, pole_pairs=3)
    assert m.coil_span == best54  # (the best one again: the span of 12/10 was not chosen)
    m.set("slots", 36)
    assert m.coil_span == m.coil_span_options()[0][0]  # the best one follows


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_mtpa_current_angle_becomes_the_operating_point():
    m = Model("ipmsm_v")
    r = m.run("torque_speed")
    gamma = m.set_mtpa_current_angle()
    assert gamma == pytest.approx(round(r.mtpa_current_angle(), 1)) and 0 < gamma < 90
    assert m.get("current_angle") == gamma and m.get("current_angle_reference") == "dq"


@pytest.mark.parametrize("type_id", ["spmsm_bar", "outer_spmsm_bar", "double_spmsm_bar"])
def test_bar_magnets_follow_the_pole_count(type_id):
    """More poles: the bar magnets narrow with the pole pitch, the geometry stays valid and the air gap stays."""
    from torqueforge.geometry import MACHINE_TYPES, generate_machine

    m = Model(type_id)
    gap = lambda p: p["R_in"] - MACHINE_TYPES[type_id].outer_radius(p)
    p0 = core.params(m._inp)
    m.set("slots", 20)
    m.set("pole_pairs", 9)
    p = core.params(m._inp)
    assert p["w_m"] == pytest.approx(p0["w_m"] * math.sin(math.pi / 18) / math.sin(math.pi / 6), abs=1e-3)
    assert generate_machine(type_id, p, num_poles=2).valid
    if MACHINE_TYPES[type_id].arrangement != "outer":
        assert gap(p) == pytest.approx(gap(p0), abs=1e-6)


def test_a_new_operating_point_keeps_the_maps():
    """The single position and the rotation are solved at the operating point, the maps at the drive limits: a new Î
    or γ discards only the former, a new Î_max only the latter."""
    from torqueforge.femm.runner import StudyResult

    m = Model("spmsm")
    sigs = core.current_signatures(core.excitation_values(m._inp))
    done = core.part_signatures(m._inp, ("static", "rotation", "fluxmap", "mechanics"))
    m._study = StudyResult(model=None, fem_file="", static="S", rotation="R", fluxmap="F", mechanics="M")
    m._done, m._sig = core.stamp_currents(done, sigs), core.signature_of(m._inp)
    assert m._valid()[0] is not None
    gamma = m.get("current_angle")
    m.set("current_angle", gamma + 20.0)
    study, done = m._valid()
    assert study.static is None and study.rotation is None and study.fluxmap == "F" and study.mechanics == "M"
    assert set(m.inputs["done"]) >= {"fluxmap", "mechanics"} and not {"static", "rotation"} & set(m.inputs["done"])
    m.set("current_angle", gamma)  # back to the operating point they were solved at: all results again
    assert m._valid()[0].static == "S"
    m.set("max_phase_current", 2 * m.get("max_phase_current"))
    study, _ = m._valid()
    assert study.fluxmap is None and study.static == "S" and study.mechanics == "M"
    back = Model.from_inputs(m.inputs, study)  # stored with the currents they were solved at
    assert back._valid()[0].mechanics == "M" and back._valid()[0].static == "S"


def test_run_of_named_analyses_unticks_the_drive_cycle_losses(monkeypatch):
    """run("rotation") runs the rotation only: ticked drive-cycle losses (which need the efficiency map) are unticked
    like every other analysis; run("drive_cycle_losses") ticks them and the plan takes the efficiency map."""
    from torqueforge.femm import runner

    plans = []

    def stop(model, plan, **kw):
        plans.append(plan)
        raise RuntimeError("stop before FEMM")

    monkeypatch.setattr(runner, "run_study", stop)
    m = Model("ipmsm_v")
    m.update({"run_effmap": True, "run_cycle_losses": True}, "analyses")
    with pytest.raises(RuntimeError, match="stop before FEMM"):
        m.run("rotation", force=True)
    assert not m.get("run_cycle_losses") and not m.get("run_effmap")
    assert plans[-1]["rotation"] and not plans[-1]["effmap"]
    with pytest.raises(RuntimeError, match="stop before FEMM"):
        m.run("drive_cycle_losses", force=True)
    assert m.get("run_cycle_losses") and not m.get("run_rotation")
    assert plans[-1]["effmap"]
