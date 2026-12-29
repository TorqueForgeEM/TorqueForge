"""Mechanical losses (bearing friction, windage): the model, the efficiency map, the drive cycle, API, GUI, projects."""

import math

import numpy as np
import pytest

from torqueforge import core
from torqueforge import loadprofile as L
from torqueforge.api import Model
from torqueforge.femm.efficiency import efficiency_maps
from torqueforge.femm.friction import (
    AIR_MU,
    AIR_RHO,
    FrictionGeometry,
    FrictionModel,
    bearing_bore,
    bearing_mean_diameter,
    friction_model,
)

from .test_load_profile import KW, VEHICLE, _lossmap

GEOM = FrictionGeometry(shaft_diameter=50.0, gaps=((70.0, 0.8),), end_faces=(25.0, 70.0), length=120.0)


def test_bearing_size_from_the_shaft():
    assert bearing_bore(70.0) == 55.0 and bearing_bore(50.0) == 40.0 and bearing_bore(8.0) == 10.0
    assert bearing_mean_diameter(40.0) == pytest.approx(59.5)  # 6208: (40 + 80)/2 = 60
    m = FrictionModel("estimate", GEOM)
    assert m.bearing_d == 40.0
    assert FrictionModel("estimate", GEOM, bore=35.0).bearing_d == 35.0


def test_palmgren_bearings():
    m = FrictionModel("estimate", GEOM, n_bearings=2, f0=1.5, nu=12.0, k_windage=0.0)
    n = 9000.0
    dm = bearing_mean_diameter(40.0)
    m0 = 1e-7 * 1.5 * (12.0 * n) ** (2 / 3) * dm**3 * 1e-3  # [N·m]
    assert float(m.bearings(n)) == pytest.approx(2 * m0 * n * math.pi / 30, rel=1e-12)
    slow = 100.0  # ν·n < 2000: the constant torque
    assert float(m.bearings(slow)) == pytest.approx(2 * 160e-7 * 1.5 * dm**3 * 1e-3 * slow * math.pi / 30, rel=1e-12)
    assert float(m.power(n)) == pytest.approx(float(m.bearings(n)))  # no windage with k_r = 0
    assert float(m.power(0.0)) == 0.0


def test_windage_of_gap_and_end_faces():
    m = FrictionModel("estimate", GEOM, n_bearings=0, k_windage=1.5)
    n = 12000.0
    w = n * math.pi / 30
    r, d, L_ = 0.070, 0.0008, 0.120
    re = AIR_RHO * w * r * d / AIR_MU
    assert 500 < re < 1e4
    cd = 1.03 * (d / r) ** 0.3 / re**0.5
    assert float(m.gap_windage(n)) == pytest.approx(0.5 * 1.5 * cd * math.pi * AIR_RHO * w**3 * r**4 * L_, rel=1e-12)
    re_r = AIR_RHO * w * r**2 / AIR_MU
    cm = max(3.87 / re_r**0.5, 0.146 / re_r**0.2)
    ends = 1.5 * cm * AIR_RHO * w**3 * (r**5 - 0.025**5)
    assert float(m.end_windage(n)) == pytest.approx(ends, rel=1e-12)
    parts = m.parts(n)
    assert set(parts) == {"Bearings", "Windage (air gap)", "Windage (end faces)"} and float(parts["Bearings"]) == 0
    # the windage grows about with n³ (the coefficients fall slowly with Re)
    assert 5 < float(m.power(2 * n)) / float(m.power(n)) < 8


def test_loss_curve():
    m = FrictionModel("table", table=((2000.0, 20.0), (6000.0, 100.0), (4000.0, 50.0)))
    assert float(m.power(0.0)) == 0.0 and float(m.power(1000.0)) == pytest.approx(10.0)  # P(0) = 0
    assert float(m.power(5000.0)) == pytest.approx(75.0)  # linear, the rows sorted
    k = math.log(100 / 50) / math.log(6000 / 4000)  # above: the power law through the last two points
    assert float(m.power(9000.0)) == pytest.approx(100 * 1.5**k)
    steep = FrictionModel("table", table=((1000.0, 1.0), (2000.0, 100.0)))
    assert float(steep.power(4000.0)) == pytest.approx(800.0)  # exponent at most 3
    assert set(m.parts(1.0)) == {"Friction and windage"}
    assert not FrictionModel("table").active and float(FrictionModel("table").power(5000.0)) == 0.0
    assert friction_model({"fw_model": "table", "fw_table": [[0, 0], [1000, 5]]}).table == ((0.0, 0.0), (1000.0, 5.0))
    with pytest.raises(ValueError):
        FrictionModel("measured")


def test_default_is_off_and_live():
    inp = core.default_inputs("spmsm")
    assert inp["losses"]["fw_model"] == "off" and not core.friction_of(inp).active
    inp["analyses"]["run_effmap"] = True
    base = core.part_signatures(inp)
    sig = core.signature_of(inp)
    inp["losses"] |= {"fw_model": "estimate", "fw_f0": 2.0, "fw_table": [[0, 0], [5000, 50]]}
    assert core.part_signatures(inp) == base  # live: nothing to re-run
    assert core.signature_of(inp) == sig  # the FEMM results stay
    assert {"fw_model", "fw_bearings", "fw_bearing_d", "fw_f0", "fw_nu", "fw_windage_k", "fw_table"} <= core.LIVE_KEYS
    back = core.complete(inp)  # (a project file: the loss curve is kept with the inputs of the section)
    assert back["losses"]["fw_table"] == [[0, 0], [5000, 50]] and back["losses"]["fw_model"] == "estimate"


@pytest.mark.parametrize("type_id, gaps", [("spmsm", 1), ("ipmsm_v", 1), ("outer_spmsm", 1), ("double_spmsm", 2),
                                           ("synrm", 1)])
def test_geometry_of_the_machine(type_id, gaps):
    inp = core.default_inputs(type_id)
    g = core.friction_geometry(inp)
    assert len(g.gaps) == gaps and g.length == pytest.approx(float(inp["stator"]["stack_length"]))
    assert 10.0 < g.shaft_diameter < 2 * g.gaps[0][0] and g.end_faces[0] < g.end_faces[1]
    for r, d in g.gaps:
        assert r > 0 and 0 < d < 10
    if type_id == "spmsm":  # the shaft at the lamination: r_in
        assert g.shaft_diameter == pytest.approx(2 * inp["rotor"]["r_in"])
    inp["losses"]["fw_model"] = "estimate"
    m = core.friction_of(inp)
    p = float(m.power(10000.0))
    assert m.active and 20.0 < p < 2000.0  # a sensible size: tens to a few hundred watts at 10 000 rpm


def test_efficiency_map_adds_the_losses_without_moving_the_operating_points():
    lm = _lossmap(-30, 210, 25)
    fw = FrictionModel("estimate", GEOM, k_windage=2.0)
    ref = efficiency_maps(lm, **KW)["me"]
    m = efficiency_maps(lm, friction=fw, **KW)["me"]
    p_fw = fw.power(m.speed_rpm)
    ok = np.isfinite(ref.data["p_loss"])
    assert np.array_equal(ok, np.isfinite(m.data["p_loss"]))
    for key in ("current", "gamma", "i_d", "voltage", "p_cu", "p_fe"):
        assert np.allclose(m.data[key][ok], ref.data[key][ok], equal_nan=True)
    assert np.allclose((m.data["p_loss"] - ref.data["p_loss"])[ok], np.broadcast_to(p_fw, ok.shape)[ok])
    assert np.allclose(m.data["p_fw"][ok], np.broadcast_to(p_fw, ok.shape)[ok])
    pm = m.data["p_mech"] * 1e3
    run = ok & (pm > 0)
    assert np.allclose(m.data["eta"][run], 100 * pm[run] / (pm[run] + m.data["p_loss"][run]))
    assert np.all(m.data["eta"][run] < ref.data["eta"][run])
    assert np.allclose(m.data["p_in"][ok], (pm[ok] + m.data["p_loss"][ok]) / 1e3)
    e_ok = np.isfinite(ref.edge["p_loss"])
    assert np.allclose((m.edge["p_loss"] - ref.edge["p_loss"])[e_ok], p_fw[e_ok])
    assert "p_fw" in m.quantities() and "p_fw" not in ref.quantities() and "friction" in m.quantities()["p_loss"][0]
    assert any("Palmgren" in n for n in m.notes) and not any("and mechanical losses" in n for n in m.notes)
    assert any("mechanical losses" in n for n in ref.notes)
    # generator: P_el = P_mech − losses
    g = efficiency_maps(lm, generator=True, friction=fw, **KW)["me"]
    pm_g = -g.data["p_mech"] * 1e3
    gr = np.isfinite(g.data["p_loss"]) & (pm_g > 1.0)
    assert np.allclose(g.data["eta"][gr], 100 * (pm_g[gr] - g.data["p_loss"][gr]) / pm_g[gr])
    # off / inactive: the map as without
    off = efficiency_maps(lm, friction=FrictionModel("off"), **KW)["me"]
    assert off.friction is None and np.isnan(off.data["p_fw"]).all()


def test_drive_cycle_counts_the_mechanical_losses():
    lm = _lossmap()
    fw = FrictionModel("table", table=((3000.0, 60.0), (12000.0, 600.0)))
    m = efficiency_maps(lm, friction=fw, **KW)["me"]
    g = efficiency_maps(lm, generator=True, friction=fw, **KW)["me"]
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    r = L.evaluate(prof, m, g, "mirror")
    e = r.energies
    assert e["E_fw"] > 0
    assert e["E_loss"] == pytest.approx(sum(e[f"E_{k[2:]}"] for k in L.LOSS_KEYS if k != "p_loss"), rel=1e-9)
    # below the first speed column: the losses at the actual speed (the curve, not the first column's value)
    low = (prof.speed_rpm > 1.0) & (prof.speed_rpm < m.speed_rpm[0]) & np.isfinite(r.losses["p_loss"])
    assert low.any()
    assert np.allclose(r.losses["p_fw"][low], fw.power(prof.speed_rpm[low]))
    base = L.evaluate(prof, efficiency_maps(lm, **KW)["me"], efficiency_maps(lm, generator=True, **KW)["me"],
                      "mirror").energies
    assert e["E_loss"] == pytest.approx(base["E_loss"] + e["E_fw"], rel=1e-6)


def test_single_point_losses_and_report():
    from torqueforge.femm.losses import IronLossResult
    from torqueforge.femm.plots import loss_groups, total_loss_parts
    from torqueforge.femm.report import loss_torque

    res = IronLossResult(frequency_hz=400.0, speed_rpm=6000.0, regions={"Stator teeth": 100.0},
                         components={"Hysteresis": 100.0}, masses={"Stator": 1.0, "Rotor": 1.0},
                         density=np.zeros(1), harmonics=5)
    base_torque = loss_torque(res)
    core.add_mechanical_losses(res, FrictionModel("off"))
    assert res.mechanical is None
    fw = FrictionModel("estimate", GEOM)
    core.add_mechanical_losses(res, fw)
    assert res.mechanical == pytest.approx(float(fw.power(6000.0)))
    assert sum(res.mechanical_parts.values()) == pytest.approx(res.mechanical)
    assert loss_torque(res) == pytest.approx(base_torque + res.mechanical / (6000.0 * math.pi / 30))
    parts = total_loss_parts(res)
    assert parts["Mechanical: Bearings"] == pytest.approx(res.mechanical_parts["Bearings"])
    assert loss_groups(parts)["Mechanical"] == pytest.approx(res.mechanical)
    # materials carry the model with its geometry; without it only a loss curve works
    inp = core.default_inputs("spmsm")
    inp["losses"]["fw_model"] = "estimate"
    mat = core.with_friction(core.material_values(inp), inp)
    assert core.friction_from(mat).active and not core.friction_from(core.material_values(inp)).active


def test_api_and_scripts(tmp_path):
    from torqueforge import scripting

    m = Model("spmsm")
    assert m.get("mechanical_losses") == "off" and m.mechanical_losses(8000.0) == 0.0
    m.set_mechanical_losses("estimate", bearing_friction_factor=1.5, windage_factor=2.0)
    p = m.mechanical_losses(np.array([0.0, 4000.0, 8000.0]))
    assert p[0] == 0.0 and 0 < p[1] < p[2]
    with pytest.raises(ValueError):
        m.set_mechanical_losses("measured")
    with pytest.raises(ValueError):
        m.set_friction_curve([(1000.0, -1.0)])
    m.set_mechanical_losses("table", curve=[(8000, 300), (4000, 100)])
    assert m.friction_curve == [[4000.0, 100.0], [8000.0, 300.0]]
    assert m.mechanical_losses(6000.0) == pytest.approx(200.0)
    text = scripting.python_script(m._inp)
    assert "model.set_friction_curve([" in text and "mechanical_losses='table'" in text
    path = tmp_path / "m.py"
    path.write_text(text, encoding="utf-8")
    loaded = scripting.load_script_model(str(path))
    loaded = loaded[0] if isinstance(loaded, tuple) else loaded
    assert loaded.get("mechanical_losses") == "table" and loaded.friction_curve == m.friction_curve
    ml = scripting.matlab_script(m._inp)
    assert "model.set_friction_curve(py.list({" in ml and "model.set_value('mechanical_losses', 'table');" in ml


def test_project_files_keep_the_model():
    from torqueforge.project import _classes, _decode, _encode

    arrays, memo = [], {}
    fw = FrictionModel("estimate", GEOM, f0=1.7)
    back = _decode(_encode({"fw": fw, "t": FrictionModel("table", table=((0.0, 0.0), (5.0, 1.0)))}, arrays, memo),
                   arrays, {}, _classes())
    assert back["fw"].geometry == GEOM and back["fw"].f0 == 1.7
    assert float(back["fw"].power(7000.0)) == pytest.approx(float(fw.power(7000.0)))
    assert float(back["t"].power(5.0)) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------------------- GUI
@pytest.fixture
def window():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    app = qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.app import MainWindow

    win = MainWindow()
    yield win
    win.close()
    win.deleteLater()
    app.processEvents()


def test_loss_models_tab(window):
    win = window
    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    tab = win.tabs.widget(names.index("Loss Models"))
    assert tab.isAncestorOf(win.friction_form)
    assert win.friction_form.values()["fw_model"] == "off" and "Not included" in win.friction_info.text()
    assert not win.friction_form._layout.isRowVisible(win.friction_form._rows["fw_f0"])
    win.friction_form.set_values({"fw_model": "estimate"})
    win.on_friction_changed("fw_model")
    assert win.friction_form._layout.isRowVisible(win.friction_form._rows["fw_f0"])
    assert "Bearings d = 55 mm" in win.friction_info.text()
    assert core.friction_from(core.with_friction(win.material_values(), win._friction_inputs())).active
    # the loss curve starts with the estimate
    win.friction_form.set_values({"fw_model": "table"})
    win.on_friction_changed("fw_model")
    assert len(win._fw_table) == 11 and win._fw_table[0] == [0.0, 0.0] and win._fw_table[-1][1] > 0
    assert win.friction_form._layout.isRowVisible(win.friction_form._extra_rows["fw_curve"])
    inp = win._collect_inputs()
    assert inp["losses"]["fw_model"] == "table" and len(inp["losses"]["fw_table"]) == 11
    win._fw_table = []
    win.friction_form.set_values({"fw_model": "off"})
    win._apply_inputs(inp)
    assert win.friction_form.values()["fw_model"] == "table" and len(win._fw_table) == 11
    assert "Loss curve, 11 points" in win.friction_info.text()
    # the editor: filled from the table, the estimate on request
    from torqueforge.gui.friction_panel import FrictionCurveEditor

    est = core.friction_of(win._friction_inputs(), win.material_values() | {"fw_model": "estimate"})
    dlg = FrictionCurveEditor([[0.0, 0.0], [5000.0, 40.0]], est, 10000.0, win)
    assert dlg.rows() == [[0.0, 0.0], [5000.0, 40.0]]
    dlg._fill_estimate()
    assert len(dlg.rows()) == 11 and dlg.rows()[-1][1] == pytest.approx(float(est.power(10000.0)), abs=0.01)
    dlg.close()


def test_show_mechanical_losses_view(window):
    """The button shows the right panel "Mechanical Losses": hidden while off (until asked for), the estimate by its
    parts, the loss curve with its points, the operating point marked."""
    win = window
    tabs = win.main_tabs
    index = tabs.indexOf(win.fw_view)
    assert not tabs.isTabVisible(index)  # off and not asked for: no tab
    win.show_friction()
    assert tabs.isTabVisible(index) and tabs.currentWidget() is win.fw_view
    assert "off" in win.fw_view.info.text() and "preview" in win.fw_view.info.text()
    ax = win.fw_view.figure.axes[0]
    assert "Preview" in ax.get_title()
    assert {"Bearings", "Windage (air gap)", "Windage (end faces)"} <= set(ax.get_legend_handles_labels()[1])
    win.friction_form.set_values({"fw_model": "estimate"})
    win.on_friction_changed("fw_model")
    ax = win.fw_view.figure.axes[0]
    assert "Estimate from the Geometry" in ax.get_title()
    assert any(t.startswith("Operating point") for t in ax.get_legend_handles_labels()[1])
    assert "In the totals" in win.fw_view.info.text()
    win.friction_form.set_values({"fw_model": "table"})
    win.on_friction_changed("fw_model")
    ax = win.fw_view.figure.axes[0]
    assert "Loss Curve" in ax.get_title() and "Loss curve" in ax.get_legend_handles_labels()[1]
    assert len(win.fw_view.figure.axes) == 2  # loss and drag torque
