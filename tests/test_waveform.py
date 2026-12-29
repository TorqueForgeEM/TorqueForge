"""Current waveform of the single operating point (torqueforge.waveform) and the radial force order of the slot/pole
matrix: shapes, symmetries, inputs, fingerprints, plan, API and scripts."""

import math

import numpy as np
import pytest

from torqueforge import core
from torqueforge.api import Model
from torqueforge.waveform import PRESETS, CurrentWaveform, read_table, waveform_of
from torqueforge.winding import evaluate_cell, radial_force_order

PHI = np.linspace(-720.0, 720.0, 14401)


def test_sine_is_the_phase_current_factors():
    from torqueforge.femm.model import phase_current_factors

    w = CurrentWaveform()
    for phi in (0.0, 17.0, -133.0, 400.0):
        assert w.factors(phi) == pytest.approx(phase_current_factors(phi))
    assert waveform_of({}) is None and waveform_of({"current_waveform": "harmonics"}) is None  # no harmonic: sine


def test_block_120():
    w = CurrentWaveform("block", conduction=120.0)
    assert w.factors(0.0) == pytest.approx([1.0, -0.5, -0.5])  # B, C at their edges: the mean ½
    assert w.factors(30.0) == pytest.approx([1.0, 0.0, -1.0])
    st = w.stats()
    assert st["peak"] == pytest.approx(1.0)
    assert st["rms"] == pytest.approx(math.sqrt(2 / 3), rel=1e-3)
    assert st["fundamental"] == pytest.approx(2 * math.sqrt(3) / math.pi, rel=1e-4)  # 4/π·sin 60°
    assert st["fundamental_angle"] == pytest.approx(0.0, abs=1e-6)
    assert st["zero_sequence"] == pytest.approx(0.0, abs=1e-12)  # 120° blocks: the currents sum to zero
    assert w.half_wave_symmetric and w.sixth_symmetric


def test_square_wave_has_a_zero_sequence():
    st = CurrentWaveform("block", conduction=180.0).stats()
    assert st["fundamental"] == pytest.approx(4 / math.pi, rel=1e-4)
    assert st["zero_sequence"] == pytest.approx(1.0)


def test_trapezoid():
    w = CurrentWaveform("trapezoid", conduction=180.0, flat_top=60.0)
    assert w.factors(0.0)[0] == pytest.approx(1.0) and w.factors(60.0)[0] == pytest.approx(0.5)
    assert w.factors(90.0)[0] == pytest.approx(0.0, abs=1e-12)
    assert w.stats()["zero_sequence"] == pytest.approx(0.0, abs=1e-9)  # 60° flat top, 180° wide: sum zero
    tri = CurrentWaveform("trapezoid", conduction=180.0, flat_top=0.0)
    assert tri.factors(45.0)[0] == pytest.approx(0.5)
    assert CurrentWaveform("trapezoid", conduction=120.0, flat_top=150.0).problems()


def test_harmonics():
    w = CurrentWaveform("harmonics", harmonics=((5, 0.2, 0.0), (7, -0.1, 30.0)))
    t = np.radians(PHI)
    expect = np.cos(t) + 0.2 * np.cos(5 * t) - 0.1 * np.cos(7 * t + math.radians(30))
    assert np.allclose(w.values(PHI)[:, 0], expect)
    assert np.allclose(w.values(PHI)[:, 1], np.cos(t - 2 * math.pi / 3) + 0.2 * np.cos(5 * (t - 2 * math.pi / 3))
                       - 0.1 * np.cos(7 * (t - 2 * math.pi / 3) + math.radians(30)))
    assert w.half_wave_symmetric and w.sixth_symmetric and w.stats()["fundamental"] == pytest.approx(1.0)
    even = CurrentWaveform("harmonics", harmonics=((2, 0.1, 0.0),))
    assert not even.half_wave_symmetric and not even.sixth_symmetric
    assert CurrentWaveform("harmonics", harmonics=((2.5, 0.1, 0.0),)).problems()


def test_table_matches_the_generated_block_and_steps_take_the_mean():
    table = CurrentWaveform("table", table=PRESETS["120° block"])
    assert np.allclose(table.values(PHI), CurrentWaveform("block").values(PHI))
    assert table.half_wave_symmetric and table.sixth_symmetric
    linear = CurrentWaveform("table", table=((0, 1), (90, 0), (180, -1), (270, 0)))
    assert np.allclose(linear.values(PHI)[:, 0], np.interp(PHI % 360, [0, 90, 180, 270, 360], [1, 0, -1, 0, 1]))
    shifted = CurrentWaveform("table", table=((10, 1), (100, 1), (100, -1), (280, -1), (280, 1)))
    assert shifted.stats()["fundamental_angle"] == pytest.approx(10.0, abs=1e-6)  # γ shifts the table


def test_table_with_own_phases_and_asymmetry():
    own = CurrentWaveform("table", table=((0, 1, 0, 0), (180, 0, 1, 0)))
    assert own.factors(0.0) == pytest.approx([1.0, 0.0, 0.0])
    assert own.factors(90.0) == pytest.approx([0.5, 0.5, 0.0])
    assert not own.half_wave_symmetric and not own.sixth_symmetric
    assert CurrentWaveform("table", table=((0, 1),)).problems()
    assert CurrentWaveform("table", table=((0, 1), (360, 0))).problems()  # more than a period
    assert CurrentWaveform("table", table=((90, 1), (0, 0))).problems()  # decreasing angles
    assert CurrentWaveform("table", table=((0, 1), (90, 0, 1))).problems()  # mixed widths


def test_read_table(tmp_path):
    p = tmp_path / "wave.csv"
    p.write_text("theta;i_A\n0;1\n60;1\n60;0\n120;0\n120;-1\n240;-1\n240;0\n300;0\n300;1\n", encoding="utf-8")
    assert read_table(str(p)) == [list(map(float, r)) for r in PRESETS["120° block"]]
    q = tmp_path / "bad.csv"
    q.write_text("0,1\n90,x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_table(str(q))


def test_fingerprints_keep_sinusoidal_results_of_earlier_versions():
    """Sinusoidal currents: the current fingerprint is that of the version before the waveform (stored results stay
    current); another waveform changes the fingerprint of the single operating point only."""
    inp = core.complete({"type_id": "spmsm"})
    exc = core.excitation_values(inp)
    old_keys = ("current_peak", "current_angle", "phase_angle", "angle_ref", "field_current")
    norm = lambda v: round(float(v), 9) if isinstance(v, int | float) and not isinstance(v, bool) else v
    sig = core.current_signatures(exc)
    assert sig["rotation"] == repr([(k, norm(exc.get(k))) for k in old_keys])
    block = core.current_signatures(exc | {"current_waveform": "block"})
    assert block["rotation"] != sig["rotation"] and block["static"] != sig["static"]
    assert block["fluxmap"] == sig["fluxmap"] and block["effmap"] == sig["effmap"]
    sig_model = core.result_signature("spmsm", inp["stator"], None, exc | {"current_waveform": "block"}, {}, {
        k: 0 for k in core.MODEL_FEMM_KEYS}) if hasattr(core, "MODEL_FEMM_KEYS") else None
    assert sig_model is None or "current_waveform" not in sig_model


def test_plan_solves_a_waveform_without_symmetry_over_the_full_period():
    m = Model("spmsm")
    m.set_analyses(run_rotation=True)
    base = m.plan()
    m.set_current_waveform("block")  # symmetric: as the sinusoid
    assert m.plan()["span_el"] == base["span_el"] and m.plan()["counts"]["rotation"] == base["counts"]["rotation"]
    m.set_current_waveform(table=[(0, 1), (90, 0.2), (180, -0.6), (270, 0)])  # no symmetry at all
    plan = m.plan()
    assert plan["span_el"] == 360.0
    m.set_current_waveform("sine")
    m.set_analyses(rotation_span="full")
    assert plan["counts"]["rotation"] >= m.plan()["counts"]["rotation"]  # no half period either


def test_api_waveform_inputs_and_round_trips(tmp_path):
    m = Model("spmsm").set("phase_current", 40.0)
    assert m.current_waveform().kind == "sine"
    m.set_current_waveform("trapezoid", conduction_width=180, flat_top=60)
    assert m.get("current_waveform") == "trapezoid" and m.get("current_waveform_flat_top") == 60
    phi, cur = m.phase_currents([0.0, 60.0])
    assert cur[0] == pytest.approx([40.0, -20.0, -20.0]) and cur[1][0] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        m.set_current_waveform(table=[(0, 1)])
    assert m.get("current_waveform") == "trapezoid"  # refused: nothing changed
    m.set_current_waveform(table=PRESETS["Six-step (quasi-sine)"])
    assert m.current_waveform().kind == "table" and not m.check()
    # project file, model inputs and the scripts keep the table
    back = Model.load(m.save(str(tmp_path / "w.tqf")))
    assert back.current_waveform() == m.current_waveform()
    assert Model.from_inputs(m.inputs).current_waveform() == m.current_waveform()
    from torqueforge.scripting import load_script_model

    py = str(tmp_path / "w.py")
    m.export_script(py)
    assert load_script_model(py).current_waveform() == m.current_waveform()
    text = m.to_script("matlab")
    assert "set_current_waveform('table'" in text and "py.list({py.list({0.0, 1.0})" in text
    # the FEMM model of the single operating point carries the waveform, its phase currents follow it
    fm = m.femm_model()
    assert fm.excitation["waveform"]["current_waveform"] == "table"
    assert fm.excitation["phase_factors"] == pytest.approx(
        m.current_waveform().factors(fm.excitation["phase_angle"]))
    m.set_current_waveform("sine")
    assert "waveform" not in m.femm_model().excitation


def test_radial_force_order():
    assert radial_force_order(12, 10) == 2
    assert radial_force_order(9, 8) == 1  # unbalanced magnetic pull
    assert radial_force_order(48, 8) == 8
    assert radial_force_order(12, 8) == 4
    st = Model("spmsm").inputs["stator"]
    assert Model("spmsm").radial_force_order() == math.gcd(int(st["N_slot"]), 2 * int(st["Zp"]))


def _lowest_force_order(slots: int, poles: int, load: bool) -> int:
    """The lowest non-zero order |a ± b| of the field waves (rotor (2k+1)p, slotting ± mQ and – under load – the
    stator MMF waves of the winding), from their residues modulo lcm(2p, Q)."""
    from torqueforge.winding import winding_factor

    p = poles // 2
    t = math.gcd(slots, p)
    period = 2 * p * slots // math.gcd(2 * p, slots)
    cell = evaluate_cell(slots, poles)
    waves = {((2 * k + 1) * p) % period for k in range(period)}
    if load:
        waves |= {n % period for n in range(1, period + 1)
                  if n % t == 0 and (n // t) % 3 and winding_factor(slots, poles, cell.coil_span, n / p) > 1e-9}
    waves = {(f + m * slots) % period for f in waves for m in range(period // slots + 1)}
    orders = {(a - b) % period for a in waves for b in waves} | {(a + b) % period for a in waves for b in waves}
    orders.discard(0)
    return min(orders | {period})


@pytest.mark.parametrize("slots,poles", [(12, 10), (9, 8), (9, 6), (27, 6), (36, 8), (18, 16), (15, 4), (24, 22)])
def test_radial_force_order_is_the_lowest_force_wave(slots, poles):
    assert _lowest_force_order(slots, poles, False) == radial_force_order(slots, poles)
    assert _lowest_force_order(slots, poles, True) == radial_force_order(slots, poles)


@pytest.mark.femm
def test_rotation_with_block_currents():
    """FEMM: the rotation is fed with the waveform (a table of the 120° block gives the block's results), half the
    period for the symmetric block, the full period for a waveform without symmetry."""
    from .test_femm_model import _femm_available

    if not _femm_available():
        pytest.skip("FEMM 5 not installed")
    m = Model("spmsm").set("phase_current", 60.0)
    m.set_analyses(rotation_span="full")
    m.set_current_waveform("block", conduction_width=120)
    full = m.plan()["counts"]["rotation"]
    assert m.copy().set_current_waveform(table=[(0, 1), (90, 0.2), (180, -0.6), (270, 0)]).plan()["counts"][
        "rotation"] == 2 * full  # (the block: half the period by symmetry)
    r = m.run("static", "rotation")
    angle, cur = r.get("rotation.angle_el"), r.get("rotation.currents")
    phi0 = m.femm_model().excitation["phase_angle"]
    assert np.allclose(cur, 60.0 * CurrentWaveform("block").values(phi0 + angle))
    block_static, block_mean = r.get("static.torque_nm"), r.get("rotation.torque_mean")
    m.set_current_waveform(table=PRESETS["120° block"])
    r2 = m.run("static", "rotation")
    assert r2.get("static.torque_nm") == pytest.approx(block_static, rel=1e-6)
    assert r2.get("rotation.torque_mean") == pytest.approx(block_mean, rel=1e-6)
    m.close()


@pytest.fixture
def qt_app():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])


def test_matrix_shows_the_radial_force_order(qt_app):
    from torqueforge.gui.winding_panel import WindingPanel

    panel = WindingPanel()
    panel.set_config(12, 10)
    panel.build_matrix()
    slots, poles = panel._matrix_axes
    r, c = slots.index(9), poles.index(8)
    assert "radial force order r = 1" in panel.table.item(r, c).toolTip()
    panel.matrix_value.setCurrentIndex(panel.matrix_value.findData("r"))
    assert panel.table.item(r, c).text() == "1"
    assert panel.table.item(slots.index(48), poles.index(8)).text() == "8"
    assert panel.table.item(slots.index(10 * 3), poles.index(4)).text() == "2"  # (balanced: 30/4)
    panel._on_cell_clicked(slots.index(12), poles.index(8))
    assert "radial force order r = 4" in panel.pending_label.text()
    assert "Radial force order = 2" in panel.kw_label.text()  # the machine: 12 / 10


def test_gui_waveform_inputs(qt_app):
    from torqueforge.gui.app import MainWindow
    from torqueforge.gui.waveform_panel import WaveformEditor

    win = MainWindow()
    try:
        sig = core.current_signatures(win.excitation_values())
        assert win.waveform_box.isHidden()
        win.excitation_form.set_values({"current_waveform": "block"})
        win.on_excitation_changed("current_waveform")
        assert not win.waveform_box.isHidden() and "block" in win.waveform_box.summary.text()
        assert core.current_signatures(win.excitation_values())["rotation"] != sig["rotation"]
        assert core.current_signatures(win.excitation_values())["fluxmap"] == sig["fluxmap"]
        # the editor of a custom table: its rows become the stored table
        dlg = WaveformEditor({"current_waveform": "table"}, {}, 50.0)
        assert dlg.rows() == [list(map(float, r)) for r in PRESETS["120° block"]]  # the template to start from
        dlg.own_phases.setChecked(True)
        assert len(dlg.rows()[0]) == 4 and dlg.rows()[1][2] == pytest.approx(CurrentWaveform("block").factors(60)[1])
        win.excitation_form.set_values({"current_waveform": "harmonics"})
        win.on_excitation_changed("current_waveform")  # no harmonics yet: a template (5th, 7th), no dialog
        assert win.current_waveform().harmonics and not win.current_waveform().problems()
        win._waveform_data = {"table": [[0, 1], [90, 0], [180, -1], [270, 0]]}
        win.excitation_form.set_values({"current_waveform": "table"})
        win.on_excitation_changed("waveform_table")
        inp = win._collect_inputs()
        assert inp["waveform_data"]["table"][1] == [90, 0] and inp["excitation"]["current_waveform"] == "table"
        assert Model.from_inputs(inp).current_waveform().kind == "table"
        win._apply_inputs(core.complete({"type_id": "spmsm"}))
        assert win._waveform_data == {} and win.current_waveform().kind == "sine"
        win._apply_inputs(inp)
        assert win.current_waveform() == Model.from_inputs(inp).current_waveform()
    finally:
        win.close()
