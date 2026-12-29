"""Inputs and outputs of the 2D workflow: the maximum speed at the operating point, the strands in hand of the
Windings tab, the lowest current angle of the efficiency map, the electrical limit of the torque–speed curve and the
one Export Geometry button (JSON or DXF)."""

import os
import warnings

import numpy as np
import pytest

from torqueforge.gui import window_project

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.settings import ANALYSIS_PARAMS, OPERATING_PARAMS, analysis_plan


# ------------------------------------------------------------------------------------------------ maximum speed
def test_max_speed_is_an_operating_point_input():
    assert "n_max" in {p.key for p in OPERATING_PARAMS} and "n_max" not in {p.key for p in ANALYSIS_PARAMS}
    m = Model("ipmsm_v").set_operating(max_speed=12000.0)
    assert m.inputs["operating"]["n_max"] == 12000.0 and core.analysis_values(m.inputs)["n_max"] == 12000.0
    assert "n_max" not in m.inputs["analyses"]


def test_efficiency_map_lowest_current_angle():
    assert next(p for p in ANALYSIS_PARAMS if p.key == "em_gamma_min").default == -30.0
    assert analysis_plan({"run_effmap": True})["em_gammas"][0] == -30.0


# ------------------------------------------------------------------------------------------------ electrical limit
def test_electrical_limit_of_the_torque_speed_curve():
    from torqueforge.femm.fluxmap import torque_speed
    from torqueforge.femm.plots import electrical_limit

    from .test_fluxmap import _linear_machine

    ts = torque_speed(_linear_machine(0.1, 4e-3, 8e-3, 50.0), u_dc=400.0, n_max=15000)
    t_lim, p_lim = electrical_limit(ts)
    s_max = 1.5 * ts.v_max * ts.i_max
    assert t_lim[0] == pytest.approx(ts.base_torque)  # the current limit at zero speed …
    assert p_lim.max() == pytest.approx(s_max)  # … then the apparent power 3/2·Û·Î
    assert np.all(t_lim >= np.nan_to_num(ts.torque) - 1e-9)  # the curve stays below its electrical limit
    assert np.all(p_lim >= np.nan_to_num(ts.power) - 1e-6)


# ------------------------------------------------------------------------------------------------ DXF export
@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "outer_spmsm"])
def test_dxf_export_reads_back_as_the_same_machine(tmp_path, type_id):
    from torqueforge.dxf_import import read_dxf

    m = Model(type_id)
    path = str(tmp_path / "machine.dxf")
    m.export_geometry(path, full=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = Model(type_id)
        machine = m.machine(full=True)
        points = {"rotor": {}, "stator": {}}
        roles = {"iron": "iron", "magnets_north": "magnet", "magnets_south": "magnet", "shaft": "shaft",
                 "coil_left": "coil", "coil_right": "coil"}
        for part, regions in (("rotor", machine.rotor), ("stator", machine.stator)):
            for key, g in regions.items():
                role = roles.get(key)
                if role and g is not None and not g.is_empty:
                    q = max(getattr(g, "geoms", [g]), key=lambda x: x.area).representative_point()
                    points[part].setdefault(role, []).append((q.x, q.y))
        imp.import_dxf(path, "both", rotor=points["rotor"], stator=points["stator"])
    assert (imp.get("Zp"), imp.get("N_slot")) == (m.get("Zp"), m.get("N_slot"))
    import ezdxf

    names = {e.dxf.layer for e in ezdxf.readfile(path).modelspace()}
    assert {"STATOR_IRON", "ROTOR_IRON"} <= names and len(read_dxf(path).faces) > 10


# ------------------------------------------------------------------------------------------------ GUI
@pytest.fixture(scope="module")
def win():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.close()


def test_gui_max_speed_and_strands(win):
    assert "n_max" in win.speed_form.values() and "n_max" not in win.analysis_form.values()
    win.speed_form.set_values({"n_max": 8000.0})
    assert win.analysis_values()["n_max"] == 8000.0
    assert win.analysis_form.values()["em_gamma_min"] == -30.0
    # strands in hand: an input of the Windings tab, drawn as wires in the slot fill
    win.winding_form.set_values({"strands": 1})
    win.update_femm_info()
    win.winding_form.set_values({"strands": 3})
    win.update_femm_info()
    assert win.winding_panel._strands == 3
    win.winding_panel._draw_slot_fill()  # (drawn while the Slot Fill view is shown)
    assert "3 strands in hand" in win.winding_panel.slot_note.text()
    assert "Strands in hand" in win.winding_info.text()
    win.winding_form.set_values({"strands": 1})
    win.update_femm_info()


def test_gui_slot_liner_and_enamel_reach_the_fit_check(win):
    """The insulation inputs of the Windings tab reach the slot-fill check and its warning."""
    assert win.winding_form.values()["slot_liner"] == 0.25 and win.winding_form.values()["wire_enamel"] == 0.045
    win.winding_form.set_values({"slot_liner": 0.4, "wire_enamel": 0.06})
    win.update_femm_info()
    assert win.winding_panel._insulation == (0.4, 0.06)
    win.winding_panel._draw_slot_fill()
    assert "slot liner 0.4 mm and enamel 0.06 mm" in win.winding_panel.slot_note.text()
    win.winding_form.set_values({"cu_fill": 0.9})  # does not fit: shown in Slot Fill, no warning in the table
    win.update_femm_info()
    assert "slot liner 0.4 mm" not in win.winding_info.text()
    win.winding_form.set_values({"slot_liner": 0.25, "wire_enamel": 0.045, "cu_fill": 0.45})
    win.update_femm_info()


def test_gui_export_geometry_asks_for_the_format(win, tmp_path, monkeypatch):
    from PySide6 import QtWidgets

    labels = [label for label, _fn in win.export_formats()]
    assert [x.split()[0] for x in labels] == ["JSON", "DXF"]
    shown = []
    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", lambda *a, **k: (shown.append(a[3]) or labels[1], True))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "x.dxf"), ""))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: None)
    win.export_geometry_btn.click()
    assert shown == [labels] and (tmp_path / "x.dxf").exists()


# ------------------------------------------------------------------------------------------------ shaft material
def test_shaft_is_non_magnetic_or_steel():
    from torqueforge.femm.materials import SHAFT_STEEL, shaft_choices

    assert [v for v, _ in shaft_choices()] == ["Air", SHAFT_STEEL]
    m = Model("ipmsm_v").set_material("shaft", shaft_material=SHAFT_STEEL)
    assert m.inputs["materials"]["shaft"]["shaft"] == SHAFT_STEEL
    with pytest.raises(ValueError, match="shaft_material"):
        m.set_material("shaft", shaft_material="unobtainium")


# ------------------------------------------------------------------------------------------------ generator operation
def test_generator_operation_is_a_choice():
    p = next(p for p in ANALYSIS_PARAMS if p.key == "em_operation")
    assert p.kind == "choice" and [v for v, _ in p.choices] == ["motor", "both"] and p.default == "motor"
    m = Model("ipmsm_v").set_analyses(run_efficiency_map=True, efficiency_map_operation="both")
    assert m.plan()["em_gammas"][-1] == pytest.approx(210.0)
    assert analysis_plan({"run_effmap": True, "em_operation": "motor"})["em_gammas"][-1] == pytest.approx(90.0)


# ------------------------------------------------------------------------------------------------ full-machine field
def test_field_of_the_full_machine_from_the_section():
    """The solved section repeated around the axis: every copy turned by the sector angle, an anti-periodic one
    with the opposite sign; stator and rotor tile the circle without a gap (the rotor turned as a whole)."""
    from types import SimpleNamespace

    from torqueforge.femm.model import ROTOR_GROUPS, STATOR_IRON_GROUP, Symmetry
    from torqueforge.gui.results_panel import _sector_field

    th = 90.0
    ang = np.radians(np.linspace(0.0, th, 7))
    rotor_pts = np.column_stack([np.r_[0.0, 10 * np.cos(ang)], np.r_[0.0, 10 * np.sin(ang)]])
    stator_pts = np.column_stack([np.r_[12 * np.cos(ang), 20 * np.cos(ang)], np.r_[12 * np.sin(ang), 20 * np.sin(ang)]])
    nodes = np.vstack([rotor_pts, stator_pts])
    rotor_el = [[0, k, k + 1] for k in range(1, 7)]
    stator_el = [[8 + k, 9 + k, 15 + k] for k in range(6)]
    el = np.array(rotor_el + stator_el)
    groups = np.array([next(iter(ROTOR_GROUPS))] * 6 + [STATOR_IRON_GROUP] * 6)
    sym = Symmetry("antiperiodic", th, 3, 1, 4)
    base = SimpleNamespace(model=SimpleNamespace(symmetry=sym), element_groups=groups, elements=el,
                           nodes_unrotated=nodes, element_areas=np.ones(len(el)))
    values = np.arange(1.0, 13.0)
    fd = _sector_field(base, 30.0, values, {"x": (values, "u")}, None, signed=True, full=True)
    assert len(fd["elements"]) == 4 * len(el) and len(fd["nodes"]) == 4 * len(nodes) and "clip_deg" not in fd
    assert np.allclose(fd["values"], np.concatenate([values, -values, values, -values]))
    assert np.allclose(fd["extra"]["x"][0], fd["values"])
    c = fd["nodes"][fd["elements"]].mean(axis=1)
    deg = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360
    rotor = np.tile(np.isin(groups, list(ROTOR_GROUPS)), 4)
    assert np.allclose(np.sort(deg[~rotor]), np.sort(np.concatenate([np.degrees(np.arctan2(
        *np.flip(nodes[el[6:]].mean(axis=1), axis=1).T)) + 90 * k for k in range(4)]) % 360))
    r = np.sort(deg[rotor])  # the rotor copies cover the whole circle: 24 elements of 15°, evenly
    assert np.allclose(np.diff(np.r_[r, r[0] + 360.0]), 15.0) and np.isclose(r[0] % 15.0, 7.5)
    unsigned = _sector_field(base, 30.0, values, {}, None, full=True)
    assert np.allclose(unsigned["values"], np.tile(values, 4))


# ------------------------------------------------------------------------------------------------ analysis cards
def test_drive_cycle_losses_are_an_analysis_that_ticks_the_efficiency_map(win):
    """The load profile is defined in the Operating Point tab; the analysis Drive-cycle losses (a tick and the map it
    is evaluated with) ticks the efficiency map, greyed, and says where its profile comes from."""
    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert win.tabs.widget(names.index("Operating Point")).isAncestorOf(win.lp_box)
    card = next(c for c, run_key, _s, _b in win._analysis_cards if run_key == "run_cycle_losses")
    assert win.tabs.widget(names.index("Analyses")).isAncestorOf(card)
    check = win._effmap_check()
    win.analysis_form.set_values({"run_effmap": False})
    win.analysis_form.set_values({"run_cycle_losses": True})
    win.on_analysis_changed("run_cycle_losses")
    assert win.analysis_form.values()["run_effmap"] and not check.isEnabled()  # ticked and greyed
    assert "No load profile" in win.cycle_losses_note.text()  # the profile is not defined yet
    win.lp_form.set_values({"lp_on": True, "lp_source": "cycle", "lp_cycle": "wltc3b"})
    win.on_load_profile_changed("lp_on")
    assert "WLTC Class 3b" in win.cycle_losses_note.text()
    win.analysis_form.set_values({"run_cycle_losses": False})
    win.on_analysis_changed("run_cycle_losses")
    assert not win.analysis_form.values()["run_effmap"] and check.isEnabled()  # the user's tick back
    win.lp_form.set_values({"lp_on": False})
    win.on_load_profile_changed("lp_on")
    m = Model("ipmsm_v").set_analyses(run_drive_cycle_losses=True)  # scripts: the analysis runs the efficiency map
    assert core.plan_of(m.inputs)["effmap"] and not core.plan_of(Model("ipmsm_v").inputs)["effmap"]


def test_graphs_in_tabs_by_analysis(win):
    """Data Table, Fields, then after a line Single OP (rotation, open circuit, losses …), Flux Maps, Torque–Speed,
    Efficiency, Load Profile, Demagnetisation, Mechanics, Thermal, Simulation Model – a graph tab shown while it has graphs
    (the demagnetisation: its graphs in its own tab)."""
    from torqueforge.gui.results_panel import graph_tab_of

    rp = win.results_panel
    names = [rp.tabs.tabText(i) for i in range(rp.tabs.count())]
    assert names == ["Data Table", "Fields", "Single OP", "Flux Maps", "Torque–Speed", "Efficiency", "Load Profile",
                     "Demagnetisation", "Mechanics", "Thermal", "Simulation Model"]
    assert all(not rp.tabs.isTabVisible(i) for i in rp._graph_tabs.values())  # no results yet
    assert not rp.tabs.isTabVisible(rp._demag_index)
    for name in ("Demagnetisation: short-circuit current", "Critical current: over the magnet temperature"):
        assert graph_tab_of(name) == "demag", name
    for name, tab in (("Rotation: torque", "single"), ("Open circuit: cogging torque", "single"),
                      ("Losses: breakdown", "single"), ("Flux map: ψ_d(i_d, i_q)", "fluxmap"),
                      ("MTPA: torque and angle vs. current", "fluxmap"), ("Torque–Speed: Torque and Power", "torque_speed"),
                      ("Current angle sweep: torque", "torque_speed"), ("Load profile: losses over time", "load_profile")):
        assert graph_tab_of(name) == tab, name


def test_load_profile_view_follows_the_inputs(win):
    """The view Load Profile: between B–H Curves and Results as soon as the load profile is ticked (with or without
    the drive-cycle losses), opened by Show Load Profile, redrawn with every input; hovering over the cycle list
    previews another cycle; unticking the load profile hides it."""
    tabs = win.main_tabs
    shown = lambda: [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]
    assert shown() == ["Cross-Section", "Winding", "B–H Curves", "Results"]
    win.lp_form.set_values({"lp_on": True, "lp_source": "cycle", "lp_cycle": "nedc", "lp_ratio": 9.0})
    win.on_load_profile_changed("lp_on")
    assert not win.analysis_form.values().get("run_cycle_losses")  # no drive-cycle losses: the view is there anyway
    assert shown() == ["Cross-Section", "Winding", "B–H Curves", "Load Profile", "Results"]
    assert win.lp_buttons["show_profile"].isEnabled()
    win.lp_buttons["show_profile"].click()
    assert tabs.currentWidget() is win.lp_view
    win._update_lp_view()
    t9 = win.lp_view.map_fig.axes[0].get_title()
    win.lp_form.set_values({"lp_ratio": 6.0})
    win.on_load_profile_changed("lp_ratio")
    win._update_lp_view()
    assert win.lp_view.map_fig.axes[0].get_title() != t9  # T_rms of the new ratio
    win._preview_cycle("udds")
    labels = [t.get_text() for t in win.lp_view.time_fig.axes[0].get_legend().get_texts()]
    assert any(x.startswith("in use") for x in labels) and any(x.startswith("preview") for x in labels)
    win.lp_view.clear_preview()
    for on in (True, False):  # the drive-cycle losses do not change it
        win.analysis_form.set_values({"run_cycle_losses": on})
        win.on_analysis_changed("run_cycle_losses")
        assert "Load Profile" in shown() and win.lp_buttons["show_profile"].isEnabled()
    win.lp_form.set_values({"lp_on": False})
    win.on_load_profile_changed("lp_on")
    assert "Load Profile" not in shown() and tabs.currentWidget() is not win.lp_view
    win.lp_form.set_values({"lp_on": True})
    win.on_load_profile_changed("lp_on")
    assert "Load Profile" in shown()
    win.lp_form.set_values({"lp_on": False})
    win.on_load_profile_changed("lp_on")
    assert "Load Profile" not in shown()
    win.analysis_form.set_values({"run_cycle_losses": False})
    win.on_analysis_changed("run_cycle_losses")


# ------------------------------------------------------------------------------------------------ drive limits
def test_drive_limits_and_the_phase_angle_input():
    """Î_max / I_f,max: the reference of the maps (the model carries both currents); a current angle
    given as φ becomes γ from the q-axis (the same phase angle)."""
    from torqueforge.femm.model import with_phase_angle

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model("eesm").set_excitation(phase_current=40.0, max_phase_current=90.0)
        m.set("max_field_current", 12.0, "field")
        fm = m.femm_model()
    assert fm.excitation["current_peak"] == 40.0 and fm.excitation["current_limit"] == 90.0
    assert fm.field_excitation["limit"] == 12.0
    inp = m.inputs
    inp["excitation"] |= {"angle_ref": "phase_a", "phase_angle": 25.0}
    c = core.complete(inp)
    assert c["excitation"]["angle_ref"] == "dq"
    phi = with_phase_angle(c["excitation"], core.layout_of(c), int(c["stator"]["Zp"]),
                           float(c["femm"]["rotor_angle"]))["phase_angle"]
    assert phi == pytest.approx(25.0)


def test_gui_operating_point_groups(win):
    from PySide6 import QtWidgets

    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    tab = win.tabs.widget(names.index("Operating Point"))
    titles = [g.title() for g in tab.findChildren(QtWidgets.QGroupBox)]
    assert titles[:4] == ["Drive Limits", "Single Operating Point", "Temperatures", "Load Profile"]
    assert not win.excitation_form._layout.isRowVisible(win.excitation_form._rows["angle_ref"])  # γ from q only
    win.limits_form.set_values({"current_max": 120.0})
    inp = win._collect_inputs()
    assert inp["excitation"]["current_max"] == 120.0 and win.excitation_values()["current_max"] == 120.0
    win.limits_form.set_values({"current_max": 50.0})


def test_a_new_operating_point_discards_only_its_results(win, monkeypatch):
    """GUI: a new current angle drops the single position, the flux maps stay shown."""
    from torqueforge.femm.runner import StudyResult

    w = win
    shown = []
    monkeypatch.setattr(w.results_panel, "show_study", lambda study, *a, **k: shown.append(study))
    monkeypatch.setattr(w, "_derived", lambda study, *a: {})
    done = core.stamp_currents(core.part_signatures(w._collect_inputs(), ("static", "fluxmap")),
                               core.current_signatures(w.excitation_values()))
    w._set_stored(StudyResult(model=None, fem_file="", static="S", fluxmap="F"), done)
    try:
        gamma = w.excitation_form.values()["current_angle"]
        w.excitation_form.set_values({"current_angle": gamma + 10.0})
        w._check_results_current()
        assert shown and shown[-1].static is None and shown[-1].fluxmap == "F"
        assert "fluxmap" in w._done and "static" not in w._done
        assert w.results_panel.stale_parts == ["single position"] and "Stale" in w.results_panel.status.text()
        w.excitation_form.set_values({"current_angle": gamma})  # back: the single position is shown again
        w._check_results_current()
        assert shown[-1].static == "S" and not w.results_panel.stale_parts
    finally:
        w.results_panel.study = None
        w._set_stored(None, {})


def test_a_project_that_fails_to_open_keeps_the_session(win, monkeypatch, tmp_path):
    """Half-applied inputs of a broken project are undone (Save would write them into the earlier file)."""
    from types import SimpleNamespace

    from torqueforge.gui import app as app_mod

    before = win._collect_inputs()
    turns = before["winding"]["turns_per_coil"]
    original = win._apply_inputs
    calls = []

    def broken(inputs):
        calls.append(1)
        if len(calls) == 1:  # the project: a part of it applied, then an error
            win.winding_form.set_values({"turns_per_coil": turns + 3})
            raise ValueError("broken project")
        original(inputs)

    monkeypatch.setattr(window_project, "load_project_file", lambda path: SimpleNamespace(inputs={}, results=None))
    monkeypatch.setattr(win, "_apply_inputs", broken)
    monkeypatch.setattr(app_mod.QMessageBox, "critical", lambda *a, **k: None)
    win.open_project(str(tmp_path / "broken.tqf"))
    assert win.winding_form.values()["turns_per_coil"] == turns and len(calls) == 2


def test_closing_during_a_run_stops_the_worker(monkeypatch):
    from PySide6.QtCore import QObject, Signal

    from torqueforge.gui.app import MainWindow

    class FakeWorker(QObject):
        done, failed, progress = Signal(object, object), Signal(str), Signal(str)

        def __init__(self):
            super().__init__()
            self.stopped = False

        def stop(self):
            self.stopped = True

        def wait(self, _ms):
            return True

    w = MainWindow()
    worker = FakeWorker()
    worker.done.connect(lambda *_a: None)
    w._femm_worker = worker
    w.close()
    assert worker.stopped


def test_own_efficiency_map_tick_survives_save_and_open(win):
    """Drive-cycle losses force the efficiency map; the own tick (off) comes back after reopening and unticking."""
    win.analysis_form.set_values({"run_effmap": False, "run_cycle_losses": False})
    win.on_analysis_changed("run_effmap")
    win.analysis_form.set_values({"run_cycle_losses": True})
    win.on_analysis_changed("run_cycle_losses")
    assert win.analysis_form.values()["run_effmap"] and win._effmap_forced is False
    inputs = win._collect_inputs()
    win._apply_inputs(inputs)
    win.on_analysis_changed()
    assert win._effmap_forced is False and not win._effmap_check().isEnabled()
    win.analysis_form.set_values({"run_cycle_losses": False})
    win.on_analysis_changed("run_cycle_losses")
    assert not win.analysis_form.values()["run_effmap"]
