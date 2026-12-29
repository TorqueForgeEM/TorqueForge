"""Axial-flux machines in the TorqueForge 3D window: the machine class switch, the AFM pages in the TorqueForge steps
(Topology, Geometry, Analyses), the shared tabs (Windings, Materials, Operating Point, FEMM), dimension overlays, the
Pole/Slot Matrix of the tooth coils, runs (mocked) and project files. No FEMM / NGSolve solve here –
``run_study`` and the 3D process are replaced by fakes."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def win():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    yield w
    w.close()


@pytest.fixture
def axial(win):
    """The window in the axial-flux class with default AFM inputs; back to radial flux afterwards."""
    win.extension.set_machine_class("axial")
    win.extension.afm.set_params(_defaults())
    yield win.extension.afm
    win.extension.set_machine_class("radial")


def _defaults(topology="sssr") -> dict:
    from torqueforge3d.afm import default_params

    return default_params(topology) | {"run_static": True, "run_rotation": False, "run_open_circuit": False}


def _shown(w) -> bool:
    return w.isVisibleTo(w.parentWidget())


def _visible_tabs(tabs) -> list[str]:
    return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]


def _row_shown(form, key) -> bool:
    return form._layout.isRowVisible(form._rows[key])


def _tick(win, key):
    """The tick of an analysis: a TorqueForge card or the AFM's own single-position card."""
    return next(f._widgets[key] for f in (*win.analysis_form.forms, win.extension.afm.static_form) if key in f._widgets)


def _done(win, key) -> bool:
    """The done mark of an analysis: the "Complete" status of a TorqueForge card, "(done)" on the AFM's own tick."""
    card = next((c for c, run, _s, _b in win._analysis_cards if run == key), None)
    if card is not None:
        return card.state == "done"
    return _tick(win, key).text().endswith("(done)")


def _wait(cond, timeout: float = 20.0) -> bool:
    import time

    app = QtWidgets.QApplication.instance()
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    return cond()


# ------------------------------------------------------------------------------------------------ switch
def test_switch_to_axial_flux_and_back(win):
    assert win.extension.machine_class == "radial"
    steps = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    radial_views = _visible_tabs(win.main_tabs)
    assert radial_views == ["Cross-Section", "3D Model", "Winding", "B–H Curves", "Results"]
    win.extension.class_switch.buttons["axial"].click()
    assert win.extension.machine_class == "axial"
    # the same steps, the same step bar and run button
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == steps
    assert _shown(win.step_bar) and _shown(win.tabs)
    assert _visible_tabs(win.main_tabs) == ["Cross-Section", "3D Model", "Winding", "B–H Curves", "Results"]
    assert win.main_tabs.currentWidget() is win.extension.afm.view3d  # the switch shows the 3D model
    # Topology: the AFM topologies instead of the radial selector; Geometry: AFM forms and the tooth-coil matrix
    assert _shown(win.extension.afm.topology_page) and not _shown(win.type_combo)
    assert _visible_tabs(win.geo_tabs) == ["Stator", "Rotor", "Pole/Slot Matrix"]
    assert win.stator_stack.currentWidget().widget() is win.extension.afm.stator_form
    assert win.rotor_stack.currentWidget().widget() is win.extension.afm.rotor_form
    assert not _shown(win.extension._length_box)
    # Analyses: the model card and the three analyses of the AFM (the single position: the AFM's own card)
    assert _shown(win.extension.afm.model_card) and _shown(win.extension.afm.static_card)
    shown = [run for card, run, _s, _b in win._analysis_cards if run and _shown(card)]
    # rotation, open circuit and the further analyses without iron losses (no efficiency map)
    assert shown == ["run_rotation", "run_open_circuit", "run_fluxmap", "run_torque_speed", "run_demag"]
    win.tabs.setCurrentIndex(steps.index("Windings"))
    assert win.main_tabs.currentWidget() is win.extension.afm.winding_panel
    win.tabs.setCurrentIndex(steps.index("Analyses"))
    assert win.main_tabs.currentWidget() is win.extension.afm.results_view and _shown(win.run_big_btn)
    win.extension.class_switch.buttons["radial"].click()
    assert win.extension.machine_class == "radial" and _visible_tabs(win.main_tabs) == radial_views
    assert _shown(win.type_combo) and not _shown(win.extension.afm.topology_page) and _shown(win.extension._length_box)
    assert _visible_tabs(win.geo_tabs)[2] == "Pole/Slot Matrix"
    assert all(_shown(card) for card, run, _s, _b in win._analysis_cards if run)
    assert not _shown(win.extension.afm.model_card) and not _shown(win.extension.afm.static_card)
    win.tabs.setCurrentIndex(0)


# ------------------------------------------------------------------------------------------------ topologies
@pytest.mark.parametrize(("topology", "options", "present", "absent"), [
    ("sssr", {}, {"stator_yoke", "rotor_yoke"}, {"rotor_core"}),
    ("double_rotor", {"stator_yoke": "yokeless"}, {"rotor_yoke"}, {"stator_yoke"}),
    ("double_rotor", {"stator_yoke": "yoked"}, {"stator_yoke"}, set()),
    ("double_stator", {"rotor_core": "coreless"}, {"stator_yoke"}, {"rotor_core", "rotor_yoke"}),
    ("double_stator", {"rotor_core": "iron"}, {"rotor_core"}, {"rotor_yoke"}),
    ("multistack", {"n_stators": 3, "stator_yoke": "yokeless", "rotor_core": "coreless"}, {"rotor_yoke"},
     {"stator_yoke", "rotor_core"}),
])
def test_topology_through_the_page(win, axial, topology, options, present, absent):
    page = axial.topology_page
    page.buttons[topology].click()
    assert page.topology == topology and page.buttons[topology].isChecked()
    axial.set_params(options)
    assert axial.errors == [] and axial.model is not None
    kinds = {la.kind for la in axial.model.layers}
    assert present <= kinds and not absent & kinds
    if topology == "multistack":
        assert len([e for e in axial.model.elements if e.kind == "stator"]) == 3
    rows = {k: _row_shown(page.form, k) for k in ("stator_yoke", "rotor_core", "n_stators")}
    assert rows == {"stator_yoke": topology in ("double_rotor", "multistack"),
                    "rotor_core": topology in ("double_stator", "multistack"), "n_stators": topology == "multistack"}
    assert not page.buttons[topology].icon().isNull() and "Stack (bottom → top)" in page.info.text()
    # the geometry rows of the topology (yoke, iron core, magnets magnetised through)
    yoked = topology in ("sssr", "double_stator") or options.get("stator_yoke") == "yoked"
    assert _row_shown(axial.stator_form, "h_sy") == yoked
    assert _row_shown(axial.rotor_form, "h_rc") == (options.get("rotor_core") == "iron")
    # the winding table of the Windings tab counts the coils of every stator face
    faces = len(axial.model.coil_layers())
    assert f"{faces} stator face(s)" in win.winding_info.text()
    # the Cross-Section view: the unrolled section and two front views
    win.main_tabs.setCurrentWidget(axial.section_view)
    axial.draw_section()
    axes = axial.section_view.figure.axes
    assert len(axes) == 3 and axes[0].get_title().startswith("Axial section") and axes[0].patches
    # the 3D surface follows the topology
    win.main_tabs.setCurrentWidget(axial.view3d)
    axial.update_3d()
    mesh = axial.view3d.view3d._mesh
    expected = {"stator", "coils", "rotor", "magnets"}
    if "rotor_yoke" not in kinds and "rotor_core" not in kinds:
        expected.discard("rotor")  # coreless inner rotor: no rotor iron
    assert mesh is not None and {u.category for u in mesh.units} == expected
    assert "3D model" in axial.view3d.view3d.info.text()


def test_section_radius_and_3d_controls(win, axial):
    view = axial.section_view
    win.main_tabs.setCurrentWidget(view)
    view.radius_spin.setValue(90.0)
    assert view.radius() == pytest.approx(90.0, abs=0.1) and view.radius_slider.value() == 750
    assert _wait(lambda: "r = 90.0 mm" in view.figure.axes[0].get_title())  # redrawn once the slider events are through
    v3 = axial.view3d
    win.main_tabs.setCurrentWidget(v3)
    axial.update_3d()
    one = len(v3.view3d._mesh.triangles)
    v3.sector_group.button(1).click()  # full machine
    assert len(v3.view3d._mesh.triangles) == axial.model.symmetry.repeats * one
    v3.seg_spins[0].setValue(2)
    v3.seg_spins[1].setValue(3)
    assert v3.view3d._mesh.segments == (2, 3) and "2 × 3 segments" in v3.view3d.info.text()
    v3.seg_spins[0].setValue(1)
    v3.seg_spins[1].setValue(1)
    v3.sector_group.button(0).click()
    view.radius_slider.setValue(500)


def test_invalid_parameters_show_an_error(win, axial):
    axial.set_params({"R_i": 120.0, "R_o": 100.0})
    assert axial.model is None and "R_i must be smaller than R_o" in axial.section_view.info.text()
    assert not win.run_big_btn.isEnabled() and "R_i must be smaller than R_o" in win.winding_info.text()
    win.main_tabs.setCurrentWidget(axial.section_view)
    axial.draw_section()  # the error instead of the drawing
    assert "R_i must be smaller" in axial.section_view.figure.axes[0].texts[0].get_text()
    win.main_tabs.setCurrentWidget(axial.view3d)
    axial.update_3d()
    assert "R_i must be smaller" in axial.view3d.view3d.info.text()
    axial.set_params({"R_i": 60.0, "N_slot": 25})  # no balanced winding
    assert "balanced" in axial.section_view.info.text()
    win.run_femm()  # refused
    assert not axial.running and "Invalid inputs" in axial.results_view.status.text()
    axial.set_params({"N_slot": 24})
    assert axial.model is not None and win.run_big_btn.isEnabled()


# ------------------------------------------------------------------------------------------------ shared tabs
def test_the_torqueforge_tabs_set_the_afm_inputs(win, axial):
    from torqueforge.femm.materials import magnet_properties
    from torqueforge3d.afm.materials import material_specs

    # Materials: only the components of an AFM, the TorqueForge material database
    shown = {g for g, box in win.material_boxes.items() if _shown(box)}
    assert shown == {"stator_lamination", "stator_winding", "rotor_lamination", "magnets"}  # (those with something to choose)
    assert not _row_shown(win.material_forms["magnets"], "magnetization")
    win.material_forms["magnets"].set_values({"magnet": "n48h"})
    win.material_forms["rotor_lamination"].set_values({"rotor_steel": "custom", "rotor_bh": "no20",
                                                      "rotor_stacking": 1.0})
    win.on_material_changed("magnet")
    p = axial.params()
    assert p["magnet"] == "n48h" and p["rotor_steel"] == "custom"
    specs = material_specs(p)
    assert specs["Rotor iron"]["name"] == "no20" and specs["Rotor iron"]["lam_fill"] == 1.0
    # Operating Point: magnet temperature (B_r), phase current, current angle, speed
    win.temp_form.set_values({"magnet_temp": 100.0})
    win.on_temperature_changed("magnet_temp")
    br = magnet_properties(axial.params())["br"]
    assert material_specs(axial.params())["Magnet"]["br"] == pytest.approx(br) and br < 1.4
    assert _shown(win.magnet_box) and not _shown(win.field_box) and "B<sub>r</sub>" in win.temp_info.text()
    win.excitation_form.set_values({"current_peak": 30.0, "angle_ref": "dq", "current_angle": 20.0})
    win.speed_form.set_values({"speed_rpm": 1500.0})
    win.on_excitation_changed("current_peak")
    p = axial.params()
    assert (p["current"], p["gamma"], p["speed"]) == (30.0, 20.0, 1500.0)
    m = axial.model
    # φ relative to phase A gives the same current vector
    from torqueforge3d.afm.geometry import operating_currents

    phi = 20.0 + 90.0 + m.d_axis_el - m.phase_axes_el[0]
    win.excitation_form.set_values({"angle_ref": "phase_a", "phase_angle": phi})
    assert axial.params()["gamma"] == pytest.approx(20.0, abs=1e-9)
    assert np.allclose(operating_currents(m, 30.0, axial.params()["gamma"]), operating_currents(m, 30.0, 20.0))
    win.excitation_form.set_values({"angle_ref": "dq"})
    # Windings: turns, parallel paths (only the possible ones of the tooth coils), fill factor; tables, resistance
    win.winding_form.set_values({"turns_per_coil": 25, "cu_fill": 0.5})
    win.update_femm_info()
    assert win.winding_form._int_options["parallel_paths"] == (1, 2, 4)  # Q = 24, 2p = 20: two base windings
    p = axial.params()
    assert (p["turns"], p["fill_factor"]) == (25, 0.5)
    assert _shown(win.winding_form._extra["afm_coil_span"]) and win.extension.afm.winding_panel.span_combo.count() == 1
    assert "Series turns per phase" in win.winding_info.text() and "<b>200</b>" in win.winding_info.text()
    assert "Ĵ<sub>Cu</sub>" in win.excitation_summary.text()
    assert "R<sub>s</sub> ≈" in win.loss_info.text() and not _row_shown(win.loss_form, "cu_end_factor")
    # FEMM tab: rotor position, mesh, processes
    win.femm_form.set_values({"rotor_angle": 3.0, "mesh": "fine", "instances_mode": "manual", "instances": 3})
    win.update_femm_info()
    p = axial.params()
    assert (p["rotor_angle"], p["slice_mesh"], p["instances"]) == (3.0, "fine", 3)
    assert not _row_shown(win.femm_form, "extent") and "slices at r =" in win.femm_info.text()
    # Analyses: the ticks and positions of the TorqueForge cards
    win.analysis_form.set_values({"run_rotation": True, "steps_per_60": 4})
    win.on_analysis_changed("run_rotation")
    from torqueforge3d.afm.gui_afm import studies

    assert studies(axial.params()) == [("static", None), ("rotation", 12)]
    assert "Rotor Rotation: 12 rotor positions" in win.analysis_info.text()


def test_dimension_overlays(win, axial):
    win.main_tabs.setCurrentWidget(axial.section_view)
    axial.refresh()
    view = axial.section_view
    for key, n_min in (("g", 3), ("h_m", 3), ("b_s", 3), ("b_s0", 3), ("coil_clearance", 3), ("R_o", 3),
                       ("alpha_m", 3), ("group:magnets", 2), ("group:stator_lamination", 2), ("group:air_gap", 2),
                       ("current_peak", 2), ("turns_per_coil", 2)):
        win._set_dimension(hover=key)
        assert len(view._dim_artists) >= n_min, key
    win._set_dimension(hover="")
    assert view._dim_artists == []
    win.checks["dims"].setChecked(False)  # Display › dimensions off
    win._set_dimension(hover="g")
    assert view._dim_artists == []
    win.checks["dims"].setChecked(True)
    win._set_dimension(hover="")


def test_matrix_of_the_tooth_coil_windings(win, axial):
    from PySide6.QtCore import Qt

    panel = axial.winding_panel
    assert not panel.chk["distributed"].isChecked() and panel.chk["concentrated"].isChecked()
    panel.build_matrix()
    slots, poles = panel._matrix_axes
    data = lambda q, p: panel.table.item(slots.index(q), poles.index(p)).data(Qt.ItemDataRole.UserRole)
    assert data(12, 10) == 1 and data(24, 20) == 1  # q = 0.4
    assert data(36, 4) is None and data(24, 4) is None  # q = 3, 2: distributed
    panel._on_cell_clicked(slots.index(12), poles.index(10))
    panel.apply_pending()
    assert _wait(lambda: axial.model is not None and axial.model.Q == 12 and axial.model.p == 5)
    assert axial.stator_form.values()["N_slot"] == 12 and axial.rotor_form.values()["Zp"] == 5
    axial.set_params({"N_slot": 24, "Zp": 10})


# ------------------------------------------------------------------------------------------------ runs (mocked)
def _fake_result(p, solver, study, positions=None, **_kw):
    from torqueforge3d.afm.study import AfmStudyResult, study_angles

    ang = study_angles(p, study, positions)
    th = int(p["Zp"]) * np.radians(ang)
    k = 1.1 if solver == "fem3d" else 1.0
    psi = 0.1 * k * np.cos(th[:, None] - np.radians([0.0, 120.0, 240.0]))
    torque = k * (30.0 + np.sin(6 * th))
    x = np.linspace(0.0, 120.0, 50)
    gap = {"x_mm": x, "b_z": [np.sin(x / 10)]}
    return AfmStudyResult(solver, study, ang, torque, psi, np.zeros((len(ang), 2)) + [0.1, 0.0],
                          np.zeros((len(ang), 3)), dict(p), 0.5, gap, {})


class FakeFem3d:
    """Stands in for the 3D process: answers a run at the next poll."""

    def __init__(self):
        self.jobs, self.busy, self.stopped = [], False, False

    def run(self, job):
        self.jobs.append(job)
        self.busy = True

    def messages(self):
        if not self.busy:
            return []
        self.busy = False
        j = self.jobs[-1]
        return [("progress", "3D: position 1 – solving"),
                ("done", _fake_result(j["params"], "fem3d", j["study"], j["positions"]))]

    def stop(self):
        self.busy, self.stopped = False, True

    def close(self):
        self.stop()


def test_run_both_models_and_several_analyses(win, axial, monkeypatch):
    from torqueforge3d.afm import gui_afm

    calls = []

    def fake(p, solver, study, positions=None, progress=None, should_stop=None, gap_points=0, **kw):
        calls.append((solver, study, positions, gap_points))
        progress("FEMM: 1/5 slices solved")
        return _fake_result(p, solver, study, positions)

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", fake)
    fem3d = FakeFem3d()
    monkeypatch.setattr(axial, "_fem3d", fem3d)
    axial.set_params({"solver": "both", "run_static": False, "run_rotation": True, "steps_per_60": 2,
                      "run_open_circuit": True, "oc_steps_per_60": 3})
    win.run_big_btn.click()
    assert axial.running and not win.run_big_btn.isEnabled() and axial.results_view.stop_button.isEnabled()
    assert _wait(lambda: not axial.running), axial.results_view.status.text()
    assert calls == [("slices", "rotation", 6, gui_afm.GAP_POINTS), ("slices", "no_load", 9, gui_afm.GAP_POINTS)]
    assert [(j["study"], j["positions"]) for j in fem3d.jobs] == [("rotation", 6), ("no_load", 9)]
    assert fem3d.jobs[0]["mesh3d"] == pytest.approx(3.0)
    assert set(axial.results) == {("rotation", "slices"), ("rotation", "fem3d"), ("no_load", "slices"),
                                  ("no_load", "fem3d")}
    rv = axial.results_view
    assert rv.status.property("kind") == "ok" and win.main_tabs.currentWidget() is rv
    text = rv.table_text().lower()  # the sections of the radial-flux table; both models as "2.5D / 3D (× ratio)"
    assert "models compared" in text and "mean torque" in text and "× 1.100" in text and "cogging" in text
    assert "copper losses" in text
    assert [rv.study_combo.itemData(i) for i in range(rv.study_combo.count())] == ["rotation", "no_load"]
    names = rv.graph_names()
    assert "Rotation: Torque" in names and "Open Circuit: Cogging Torque" in names
    rv.graph_list.setCurrentRow(names.index("Rotation: Torque"))
    assert len(rv.figure.axes[0].lines) == 2  # 2.5D and 3D
    # done marks; a second run solves nothing again
    assert _done(win, "run_rotation")
    win.run_femm()
    assert not axial.running and "already done" in rv.status.text() and len(calls) == 2
    # a new analysis: only it is solved; changed inputs: the results are marked, then replaced
    assert axial.static_card.state != "done"
    _tick(win, "run_static").setChecked(True)  # the AFM's own card: refreshes like a TorqueForge card
    assert ("static", None) in gui_afm.studies(axial.params())
    win.run_femm()
    assert _wait(lambda: not axial.running)
    assert calls[-1][:2] == ("slices", "static") and len(axial.results) == 6
    assert axial.static_card.state == "done"
    axial.set_params({"g": 1.5})
    assert "Stale – re-run" in rv.status.text() and "mean torque" not in rv.table_text().lower()  # (left out)
    assert not _done(win, "run_rotation")


def test_stop_a_2d_run(win, axial, monkeypatch):
    import time


    def slow(p, solver, study, positions=None, progress=None, should_stop=None, **kw):
        while not should_stop():
            time.sleep(0.01)
        return _fake_result(p, solver, study, positions)

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", slow)
    axial.set_params({"solver": "slices", "R_o": 101.0})
    win.run_femm()
    assert axial.running
    axial.results_view.stop_button.click()
    assert _wait(lambda: not axial.running)
    assert "Stopped" in axial.results_view.status.text() and not axial.results


def test_run_errors_are_shown(win, axial, monkeypatch):

    def broken(*_a, **_k):
        raise RuntimeError("FEMM is not installed")

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", broken)
    axial.set_params({"solver": "slices", "R_o": 102.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    assert "FEMM is not installed" in axial.results_view.status.text() and win.run_big_btn.isEnabled()


# ------------------------------------------------------------------------------------------------ project file
def test_project_round_trip(win, tmp_path, monkeypatch):

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, **kw: _fake_result(p, solver, study,
                                                                                          kw.get("positions")))
    afm = win.extension.afm
    win.extension.set_machine_class("axial")
    afm.topology_page.buttons["double_stator"].click()
    afm.set_params({"rotor_core": "iron", "R_o": 110.0, "turns": 33, "magnet": "n45", "solver": "slices",
                    "study": "no_load", "positions": 9})
    afm.section_view.radius_slider.setValue(250)
    afm.view3d.sector_group.button(1).click()
    afm.view3d.seg_spins[0].setValue(3)
    afm.view3d.view3d.set_opacity("stator", 0.5)
    win.tabs.setCurrentIndex(2)
    win.run_femm()
    assert _wait(lambda: not afm.running)
    done = afm.results[("no_load", "slices")]
    summary = done.summary()
    params = afm.params()
    assert params["magnet"] == "n45" and params["turns"] == 33 and params["oc_steps_per_60"] == 3
    path = str(tmp_path / "afm.tqf")
    assert win._write_project(path)

    win.extension.set_machine_class("radial")
    afm.set_params(_defaults("sssr"))
    afm.section_view.radius_slider.setValue(500)
    afm.view3d.sector_group.button(0).click()
    afm.view3d.seg_spins[0].setValue(1)
    win.open_project(path)
    assert win.extension.machine_class == "axial" and _shown(afm.topology_page)
    assert afm.params() == params and afm.topology_page.topology == "double_stator"
    assert afm.section_view.radius_slider.value() == 250 and afm.view3d.full()
    assert afm.view3d.magnet_segments() == (3, 1) and afm.view3d.view3d.opacity["stator"] == pytest.approx(0.5)
    back = afm.results[("no_load", "slices")]  # the study itself: curves and key figures
    assert back is not done and back.summary() == summary and np.array_equal(back.psi, done.psi)
    assert afm.stale_names() == [] and not win.is_modified()
    assert "restored" in afm.results_view.status.text() and "Cogging" in afm.results_view.table_text()

    from torqueforge.project import load

    stored = load(path).inputs["afm"]
    assert stored["machine_class"] == "axial" and stored["params"]["rotor_core"] == "iron"
    assert stored["params"]["topology"] == "double_stator" and "magnet" not in stored["params"]

    # a project without the key (radial, older, new model): radial flux with the AFM defaults
    win._apply_inputs({k: v for k, v in win._collect_inputs().items() if k != "afm"})
    assert win.extension.machine_class == "radial" and not _shown(afm.topology_page)
    from torqueforge3d.afm import default_params

    own = afm.own_values()
    assert own.pop("run_static") is False  # the single position: the AFM's own tick, off by default
    assert own == {k: v for k, v in default_params("sssr").items() if k in own}
    win.new_project()
    assert afm.results == {} and afm.stored_results() == {}


def test_single_position_is_an_afm_input(win):
    """TorqueForge has no single-position card any more: the AFM keeps its own tick, stored with the AFM inputs."""
    afm = win.extension.afm
    win.extension.set_machine_class("axial")
    afm.set_params({"run_static": True, "run_rotation": False, "run_open_circuit": False})
    inputs = win._collect_inputs()
    assert inputs["afm"]["params"]["run_static"] is True and "run_static" not in inputs["analyses"]
    afm.set_params({"run_static": False})
    win._apply_inputs(inputs)
    assert afm.params()["run_static"] is True and _tick(win, "run_static").isChecked()
    # the one analysis "study" of the model functions
    afm.set_params({"study": "rotation"})
    assert not afm.params()["run_static"] and afm.params()["run_rotation"]
    win.extension.set_machine_class("radial")


def _with_fields(r, n_slices: int = 3):
    """A fake result with field pictures: B_z = sin of the circumference, scaled with the slice index."""
    p = r.params
    radii = np.linspace(float(p["R_i"]), float(p["R_o"]), n_slices + 2)[1:-1]
    u, z = (np.arange(40) + 0.5) / 40, np.linspace(-30.0, 30.0, 20)
    data = np.zeros((len(r.angles), n_slices, 3, len(z), len(u)), dtype=np.float16)
    for k in range(n_slices):
        data[:, k, 1] = (k + 1) * np.sin(2 * np.pi * u)[None, None, :]
        data[:, k, 2] = 0.01 * np.cos(2 * np.pi * u)[None, None, :] * np.cos(z / 30.0)[None, :, None]
    # a coarse "FEMM mesh" of every slice: 2 triangles per cell of a 10 × 6 grid over the sector length and z
    meshes = []
    for _a in r.angles:
        per = []
        for rk in radii:
            length = np.pi / 2 * rk
            xs, zs = np.meshgrid(np.linspace(0, length, 11), np.linspace(-30.0, 30.0, 7))
            nodes = np.column_stack([xs.ravel(), zs.ravel()]).astype(np.float32)
            i = np.arange(10)[None, :] + 11 * np.arange(6)[:, None]
            tri = np.concatenate([np.stack([i, i + 1, i + 12], -1), np.stack([i, i + 12, i + 11], -1)]).reshape(-1, 3)
            per.append((nodes, tri.astype(np.int32)))
        meshes.append(per)
    r.fields = {"radii": radii, "u": u, "z": z, "sector_deg": 90.0, "angles": np.asarray(r.angles), "data": data,
                "meshes": meshes}
    return r


def test_field_view_of_the_2d_slices(win, axial, monkeypatch):

    seen = {}

    def fake(p, solver, study, positions=None, progress=None, should_stop=None, gap_points=0, field=False, **kw):
        seen["field"] = field
        return _with_fields(_fake_result(p, solver, study, positions))

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", fake)
    axial.set_params({"solver": "slices", "run_static": False, "run_rotation": True, "steps_per_60": 2,
                      "R_o": 103.0})
    win.run_femm()
    assert _wait(lambda: not axial.running) and seen["field"] is True
    fv = axial.results_view.field_view
    axial.results_view.tabs.setCurrentWidget(fv)
    assert fv.result is axial.results[("rotation", "slices")] and len(fv.radius_slider.marks) == 3
    assert fv.position_slider.maximum() == 5 and fv.play_button.isEnabled()
    radii = fv.result.fields["radii"]
    fv.set_radius(float(radii[0]))
    assert "solved slice" in fv.info.text()
    fv.set_radius(0.5 * (radii[0] + radii[1]))
    assert "interpolated between the slices" in fv.info.text()
    ax = fv.figure.axes[0]
    img = ax.images[0].get_array()
    assert np.nanmax(img) == pytest.approx(1.5, rel=0.02)  # |B| halfway between the slices with B_z 1 and 2
    assert ax.collections  # flux lines and outlines
    fv.quantity.setCurrentIndex(1)  # B_z
    fv.position_slider.setValue(3)
    assert "B_z" in fv.figure.axes[0].get_title() and "4/6" in fv.position_label.text()
    fv.quantity.setCurrentIndex(0)
    # always kept: no option in the model card
    assert "slice_fields" not in axial.solver_form.values() and "nonlinear" not in axial.solver_form.values()


def test_colour_range_bar_of_the_2d_field(win, axial, monkeypatch):

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "slices", "run_static": True, "run_rotation": False, "R_o": 105.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    fv = axial.results_view.field_view
    row = fv.range_row
    assert row.isVisibleTo(fv) and not fv.figure.axes[0].images[0].colorbar  # the bar replaces the colour bar
    lo, hi = row.limits()
    assert lo == 0.0 and hi > 0.5
    row.max_spin.setValue(0.5)
    assert fv.figure.axes[0].images[0].get_clim() == pytest.approx((0.0, 0.5))
    fv.set_radius(fv.radius() + 1.0)  # kept while moving through the slices
    assert fv.figure.axes[0].images[0].get_clim() == pytest.approx((0.0, 0.5))
    fv.quantity.setCurrentIndex(1)  # B_z: own (symmetric) limits
    assert row.limits()[0] == pytest.approx(-row.limits()[1])
    fv.quantity.setCurrentIndex(0)
    row.auto_btn.click()
    assert row.limits() == pytest.approx((lo, hi))
    fv.lines_spin.setValue(6)
    assert fv.lines_check.isChecked()


def _fake_field3d(p, angle: float = 0.0) -> dict:
    """B per prism of a coarse prism mesh of ``p``: B_z = cos(Z_p θ) in the magnets and gaps, 0.1 T elsewhere."""
    from torqueforge3d.afm.fem3d import build_mesh
    from torqueforge3d.afm.geometry import build_afm

    m = build_afm(p, rotor_angle=angle)
    mesh = build_mesh(m, h=8.0, dz_max=8.0)
    ov = mesh.overlay
    cen = ov.pts[ov.tris].mean(axis=1)
    th = np.arctan2(cen[:, 1], cen[:, 0])
    b = np.zeros((len(mesh.levels) - 1, len(ov.tris), 3))
    b[..., 2] = 0.1
    for k, li in enumerate(mesh.owner):
        if m.layers[li].kind in ("magnet", "gap"):
            b[k, :, 2] = np.cos(int(p["Zp"]) * (th - np.radians(angle)))
    return {"pts": ov.pts, "tris": ov.tris, "levels": mesh.levels, "owner": mesh.owner, "dom": mesh.dom_of,
            "domains": mesh.domains, "B": b.astype(np.float16), "rotor_angle": angle}


def test_field_view_of_the_3d_model(win, axial, monkeypatch):
    fem3d = FakeFem3d()
    base = fem3d.messages

    def messages():
        out = base()
        j = fem3d.jobs[-1] if fem3d.jobs else {}
        for msg in out:
            if msg[0] == "done" and j.get("field"):
                msg[1].fields3d = [_fake_field3d(j["params"], float(a)) for a in msg[1].angles]
        return out

    fem3d.messages = messages
    monkeypatch.setattr(axial, "_fem3d", fem3d)
    axial.set_params({"solver": "fem3d", "run_static": True, "run_rotation": False, "R_o": 106.0})
    win.run_femm()
    assert _wait(lambda: not axial.running), axial.results_view.status.text()
    assert fem3d.jobs[-1]["field"] is True
    rv = axial.results_view
    fv = rv.field3d_view
    assert fv.result is axial.results[("static", "fem3d")]
    assert rv.field_group.checkedId() == 1 and rv.field_stack.currentWidget() is fv  # the only field: the 3D one
    assert not rv.field_group.button(0).isEnabled()
    # without a cut: the whole model, its surfaces coloured by the field inside the bodies
    assert not _shown(fv.cut_panel) and fv.cuts() == {}
    surf, b_surf = fv.surface()
    assert len(surf) and np.isfinite(b_surf).all()
    z_all = surf[..., 2]
    # Cut: the sliders appear, the axial cut (in the air gap) is on; the model below it is kept
    fv.cut_check.setChecked(True)
    assert _shown(fv.cut_panel)
    cuts = fv.cuts()
    assert set(cuts) == {"z"} and len(cuts["z"].xyz)
    z_cut = cuts["z"]
    zc = fv._cut_value("z")
    assert np.allclose(z_cut.xyz[:, :, 2], zc)  # the plane in the air gap: B_z = cos(Z_p θ)
    th = np.arctan2(z_cut.xyz[..., 1], z_cut.xyz[..., 0])
    assert np.abs(z_cut.b[..., 2] - np.cos(int(fv.result.params["Zp"]) * th)).mean() < 0.05
    below, _b = fv.surface()
    assert below[..., 2].mean(axis=1).max() <= zc + 1e-6 and len(below) < len(surf)
    fv.invert_buttons["z"].click()  # keep the other half
    above, _b = fv.surface()
    assert above[..., 2].mean(axis=1).min() >= zc - 1e-6 and "keep above" in fv.invert_buttons["z"].text()
    assert z_all.min() < zc < z_all.max()
    fv.invert_buttons["z"].click()
    fv.cut_checks["r"].setChecked(True)
    fv.set_cut("r", 80.0)
    r_cut = fv.cuts()["r"]
    assert np.allclose(np.hypot(r_cut.xyz[..., 0], r_cut.xyz[..., 1]), 80.0, atol=1e-6)
    assert r_cut.xyz[..., 2].mean(axis=1).max() <= zc + 1e-6  # only where the axial cut keeps the model
    kept_r = np.hypot(*fv.surface()[0].mean(axis=1)[:, :2].T)
    assert kept_r.max() <= 80.0 + 1e-6  # keep inside
    fv.cut_checks["theta"].setChecked(True)
    fv.set_cut("theta", 10.0)
    t_cut = fv.cuts()["theta"]
    assert np.allclose(np.degrees(np.arctan2(t_cut.xyz[..., 1], t_cut.xyz[..., 0])), 10.0, atol=1e-6)
    # the surrounding air only on request
    n_without = sum(len(c.xyz) for c in fv.cuts().values())
    fv.air_check.setChecked(True)
    assert sum(len(c.xyz) for c in fv.cuts().values()) > n_without
    fv.air_check.setChecked(False)
    fv.quantity.setCurrentIndex(1)
    assert fv.range_row.limits()[0] == pytest.approx(-fv.range_row.limits()[1])
    assert "rotor 0.00° mech." in fv.info.text() and "radial at 80.00 mm" in fv.info.text()
    # 2.5D and 3D: both fields, the switch chooses
    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "both"})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    assert rv.field_group.button(0).isEnabled() and rv.field_group.button(1).isEnabled()
    rv.field_group.button(0).click()
    assert rv.field_stack.currentWidget() is rv.field_view and rv.field_view.result is not None


def test_section_radius_in_the_front_views(win, axial, monkeypatch):
    from torqueforge3d.afm.views import RADIUS_COLOR

    def radius_lines(ax):
        return [ln for ln in ax.lines if ln.get_color() == RADIUS_COLOR and ln.get_linewidth() >= 2]

    sv = axial.section_view
    assert len(sv.front) == 2 and all(len(radius_lines(ax)) == 1 for ax, _i in sv.front)  # Geometry: bold arc
    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "slices", "run_static": True, "run_rotation": False, "R_o": 107.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    fv = axial.results_view.field_view
    fronts = fv.figure.axes[1:]
    assert len(fronts) == 2  # magnet and coil layer next to the field
    for ax in fronts:
        (arc,) = radius_lines(ax)
        assert np.allclose(np.hypot(*arc.get_data()), fv.radius())
        assert len([ln for ln in ax.lines if ln.get_linestyle() == ":"]) == 3  # the solved slices
    fv.set_radius(fv.radius() + 2.0)
    assert np.allclose(np.hypot(*radius_lines(fv.figure.axes[1])[0].get_data()), fv.radius_spin.value(), atol=0.06)
    fv.front_check.setChecked(False)
    assert len(fv.figure.axes) == 1
    fv.front_check.setChecked(True)


def test_model_switch_with_pictograms(win, axial):
    form = axial.solver_form
    sw = form.model_switch
    assert not _row_shown(form, "solver") and set(sw.buttons) == {"slices", "fem3d", "hybrid", "both"}
    assert all(not b.icon().isNull() for b in sw.buttons.values())
    seen = []
    form.changed.connect(seen.append)
    try:
        sw.buttons["fem3d"].click()
        assert axial.params()["solver"] == "fem3d" and seen[-1] == "solver"
        assert _row_shown(form, "mesh3d") and not _row_shown(form, "n_slices")
        axial.set_params({"solver": "both"})  # set from outside (project, defaults): the buttons follow
        assert sw.buttons["both"].isChecked()
        sw.buttons["hybrid"].click()  # the hybrid model: settings of both models
        assert axial.params()["solver"] == "hybrid" and _row_shown(form, "mesh3d") and _row_shown(form, "n_slices")
    finally:
        form.changed.disconnect(seen.append)


def test_shape_options_in_the_geometry_forms(win, axial):
    """Geometry step: the shape options (skew, corner radius, magnet focal point, skew, overhang) are inputs of the stator / rotor forms; their dependent rows appear with them; the model follows."""
    sf, rf = axial.stator_form, axial.rotor_form
    assert {"tooth_skew", "tooth_fillet"} <= set(sf.values())
    assert not {"winding_layers", "unwound_tooth"} & set(sf.values())  # (the single-layer winding was removed)
    assert {"magnet_focus", "magnet_skew", "mag_overhang_i", "mag_overhang_o"} <= set(rf.values())
    assert not _row_shown(sf, "tooth_skew_shape")
    axial.set_params({"tooth_skew": 3.0, "tooth_fillet": 1.0, "magnet_skew": 3.0})
    assert _row_shown(sf, "tooth_skew_shape") and _row_shown(rf, "magnet_skew_shape")
    assert axial.model is not None and not axial.errors
    warn = axial.solver_form.skew_warning  # Model card: 2.5D of a skewed machine
    assert warn.isVisibleTo(axial.model_card) and "stepped skew" in warn.text()
    assert "stepped skew" in axial.tables()["analyses"]
    text = axial.tables()["winding"]  # the Windings tab: double layer, a coil on every tooth
    assert "double (two coil sides per slot)" in text and "one per tooth" in text
    axial.set_params(_defaults())
    assert axial.model is not None and not shapes_generic(axial.params())
    assert not axial.solver_form.skew_warning.isVisibleTo(axial.model_card)


def shapes_generic(p) -> bool:
    from torqueforge3d.afm import shapes

    return shapes.stator_generic(p) or shapes.rotor_generic(p)


def test_hide_components_in_the_3d_views(win, axial, monkeypatch):
    """*Components* in the 3D Model view and in Results › Field › 3D model: a tick per disc and part and per kind;
    unticked components disappear (the model view, the field surfaces, cuts); the model view keeps them in the
    project."""
    view = axial.view3d
    btn = view.components
    axial.update_3d()
    labels = [btn._actions[c.key].text() for c in btn.components]
    assert labels == ["Rotor 1 – back iron", "Rotor 1 – magnets", "Stator 1 – iron", "Stator 1 – coils"]
    assert set(btn._kind_actions) == {"rotor_iron", "magnets", "stator_iron", "coils"}
    n_all = len(view.view3d._mesh.triangles)
    btn._actions["Stator 1/coils"].trigger()
    axial.update_3d()
    assert 0 < len(view.view3d._mesh.triangles) < n_all and btn.hidden == {"Stator 1/coils"}
    assert "1 component(s) hidden" in view.view3d.info.text() and btn.text() == "Components (1 hidden)"
    btn._kind_actions["magnets"].trigger()  # all magnets at once
    assert btn.hidden == {"Stator 1/coils", "Rotor 1/magnets"} and not btn._actions["Rotor 1/magnets"].isChecked()
    assert view.settings()["hidden"] == ["Rotor 1/magnets", "Stator 1/coils"]
    btn._show_all.trigger()
    assert not btn.hidden and btn.text() == "Components"
    view.apply_settings({"hidden": ["Stator 1/coils"]})  # from a project
    assert btn.hidden == {"Stator 1/coils"} and not btn._actions["Stator 1/coils"].isChecked()
    btn._show_all.trigger()
    axial.update_3d()
    assert len(view.view3d._mesh.triangles) == n_all

    # the field view of a 3D run
    fem3d = FakeFem3d()
    base = fem3d.messages

    def messages():
        out = base()
        j = fem3d.jobs[-1] if fem3d.jobs else {}
        for msg in out:
            if msg[0] == "done" and j.get("field"):
                msg[1].fields3d = [_fake_field3d(j["params"], float(a)) for a in msg[1].angles]
        return out

    fem3d.messages = messages
    monkeypatch.setattr(axial, "_fem3d", fem3d)
    axial.set_params({"solver": "fem3d", "run_static": True, "run_rotation": False, "R_o": 106.0})
    win.run_femm()
    assert _wait(lambda: not axial.running), axial.results_view.status.text()
    fv = axial.results_view.field3d_view
    fb = fv.components
    assert fb.isEnabled() and [c.key for c in fb.components] == [c.key for c in btn.components]
    surf_all = fv.surface()[0]
    fv.cut_check.setChecked(True)
    fv.cut_checks["z"].setChecked(False)  # (the axial cut in the gap would keep only the rotor)
    fv.cut_checks["theta"].setChecked(True)
    fv.set_cut("theta", 7.5)
    n_cut = len(fv.cuts()["theta"].xyz)
    fb._actions["Stator 1/coils"].trigger()
    surf = fv.surface()[0]
    assert len(surf) and not np.array_equal(surf, surf_all)
    assert len(fv.cuts()["theta"].xyz) < n_cut and "1 component(s) hidden" in fv.info.text()
    fb._show_all.trigger()
    assert len(fv.cuts()["theta"].xyz) == n_cut
    fv.cut_checks["theta"].setChecked(False)
    fv.cut_checks["z"].setChecked(True)
    fv.cut_check.setChecked(False)


def test_3d_mesh_presets_and_custom_values(win, axial, monkeypatch):
    """Model card › 3D mesh: a preset fills the three mesh inputs (shown greyed); clicking one makes the preset Custom
    and the value editable; the values go with the parameters into the 3D run; a project keeps them."""
    from torqueforge3d.afm.params import MESH3D_KEYS, MESH3D_PRESETS

    form = axial.solver_form
    combo = form._widgets["mesh3d_quality"]
    axial.set_params({"solver": "fem3d"})
    assert all(_row_shown(form, k) for k in ("mesh3d_quality", *MESH3D_KEYS))
    p = axial.params()
    assert p["mesh3d_quality"] == "normal" and {k: p[k] for k in MESH3D_KEYS} == MESH3D_PRESETS["normal"]
    assert all(form._widgets[k].isReadOnly() for k in MESH3D_KEYS)
    combo.setCurrentIndex(combo.findData("fine"))  # a user edit: emits changed
    p = axial.params()
    assert {k: p[k] for k in MESH3D_KEYS} == MESH3D_PRESETS["fine"]
    # clicking a greyed value: Custom, editable, the values of the preset kept
    axial._on_mesh_customise("mesh3d_gap_layers")
    assert axial.params()["mesh3d_quality"] == "custom"
    assert not any(form._widgets[k].isReadOnly() for k in MESH3D_KEYS)
    form._widgets["mesh3d_gap_layers"].setValue(6)
    p = axial.params()
    assert p["mesh3d_gap_layers"] == 6 and p["mesh3d"] == MESH3D_PRESETS["fine"]["mesh3d"]
    # the 3D job gets the values (with the parameters)
    fem3d = FakeFem3d()
    monkeypatch.setattr(axial, "_fem3d", fem3d)
    win.run_big_btn.click()
    assert _wait(lambda: not axial.running), axial.results_view.status.text()
    job = fem3d.jobs[0]
    assert job["params"]["mesh3d_gap_layers"] == 6 and job["mesh3d"] == pytest.approx(2.0)
    # a project file: custom values come back as Custom, a preset's values as that preset
    for values, want in (({"mesh3d_gap_layers": 6}, "custom"), (MESH3D_PRESETS["very_fine"], "very_fine")):
        axial.set_params(values | {"mesh3d_quality": "normal"})  # (an inconsistent file: the values decide)
        assert axial.params()["mesh3d_quality"] == want
    axial.set_params(MESH3D_PRESETS["normal"] | {"mesh3d_quality": "normal"})
    assert all(form._widgets[k].isReadOnly() for k in MESH3D_KEYS)


def test_coil_sides_in_their_current_direction():
    from torqueforge3d.afm.geometry import build_afm
    from torqueforge3d.afm.params import default_params
    from torqueforge3d.afm.section import coil_side_sign, model_section
    from torqueforge3d.afm.views import coil_parts, face_color

    m = build_afm(default_params())
    li = m.coil_layers()[0]
    face = next(f for f in m.layers[li].faces if f.kind == "coil")
    c = next(c for c in m.coils if c.layer == li and c.tooth == face.coil)
    parts = coil_parts(m, face, li)
    assert sum(pl.area for pl, _c, _a in parts) == pytest.approx(face.poly.area, rel=1e-6)
    r = 0.5 * (float(m.params["R_i"]) + float(m.params["R_o"]))
    for iv in (iv for iv in model_section(m, r)[li] if iv.face is face):  # every side as in the 2D section
        col = face_color(m, face, li, None, True, c.sign * coil_side_sign(m, iv))
        x, ang = r * np.cos(np.radians(iv.mid)), r * np.sin(np.radians(iv.mid))
        import shapely

        (hit,) = [cc for pl, cc, _a in parts if pl.contains(shapely.Point(x, ang))]
        assert hit.lower() == col.lower()
    assert len({cc for _p, cc, _a in parts}) == 3  # light, dark and the end turns in between


def test_section_radius_redraws_only_the_section(win, axial):
    sv = axial.section_view
    win.main_tabs.setCurrentWidget(sv)
    axial.redraw()
    fronts = [ax for ax, _i in sv.front]
    old = list(sv._section_artists)
    sv.radius_slider.setValue(200)
    sv.radius_slider.setValue(300)  # a fast drag: one redraw for both
    assert _wait(lambda: sv._section_artists and sv._section_artists[0] is not old[0])
    assert [ax for ax, _i in sv.front] == fronts  # the front views stay
    assert f"r = {sv.radius():.1f} mm" in sv.ax_section.get_title()
    for arc in sv._arcs:
        assert np.allclose(np.hypot(*arc.get_data()), sv.radius())


def test_rotor_position_slider_only_for_a_rotation(win, axial, monkeypatch):

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    fv = axial.results_view.field_view
    axial.set_params({"solver": "slices", "run_static": True, "run_rotation": False, "R_o": 108.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    assert fv.result is not None and not fv.position_row.isVisibleTo(fv)
    axial.set_params({"run_static": False, "run_rotation": True, "steps_per_60": 2})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    axial.results_view.study_combo.setCurrentIndex(axial.results_view.study_combo.findData("rotation"))
    assert fv.position_row.isVisibleTo(fv) and fv.position_slider.maximum() == 5
    assert not axial.results_view.field3d_view.position_row.isVisibleTo(axial.results_view.field3d_view)


def test_animation_pauses_on_another_tab(win, axial, monkeypatch):
    """A playing rotation draws no frames while another view is shown (no background load) and goes on when the
    field is shown again."""

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "slices", "run_static": False, "run_rotation": True, "steps_per_60": 2,
                      "R_o": 109.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    rv, tabs = axial.results_view, win.main_tabs
    fv = rv.field_view
    win.show()  # show and hide events only for a window on screen
    tabs.setCurrentWidget(rv)
    rv.tabs.setCurrentIndex(rv._field_index)
    assert _wait(fv.isVisible, 5)
    fv.play_button.setChecked(True)
    assert fv._timer.isActive()
    other = next(i for i in range(tabs.count()) if tabs.widget(i) is not rv and tabs.isTabVisible(i))
    tabs.setCurrentIndex(other)
    assert not fv.isVisible() and not fv._timer.isActive() and fv.play_button.isChecked()
    value = fv.position_slider.value()
    fv._step()  # a late tick: no frame
    assert fv.position_slider.value() == value
    tabs.setCurrentWidget(rv)
    assert fv.isVisible() and fv._timer.isActive()
    fv.play_button.setChecked(False)
    assert not fv._timer.isActive()
    rv.tabs.setCurrentIndex(0)  # paused animation: shown again without playing
    rv.tabs.setCurrentIndex(rv._field_index)
    assert not fv._timer.isActive()
    win.hide()


def test_mesh_in_the_field_views(win, axial, monkeypatch):
    from matplotlib.collections import LineCollection


    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "slices", "run_static": True, "run_rotation": False, "R_o": 109.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    fv = axial.results_view.field_view
    radii = fv.result.fields["radii"]
    fv.set_radius(float(radii[1]))

    def mesh_lines():
        return [c for c in fv.figure.axes[0].collections
                if isinstance(c, LineCollection) and c.get_linewidth()[0] == pytest.approx(0.25)]

    assert not mesh_lines()
    fv.mesh_check.setChecked(True)
    (lines,) = mesh_lines()
    assert len(lines.get_segments()) == 10 * 7 + 11 * 6 + 60  # every edge of the 10 × 6 cells once
    assert "Mesh: 120 FEMM elements" in fv.info.text()
    fv.set_radius(0.5 * (radii[0] + radii[1]))  # between the slices: no mesh, a note
    assert not mesh_lines() and "only on the solved slices" in fv.info.text()
    fv.mesh_check.setChecked(False)


def test_mesh_of_the_3d_model():
    from torqueforge3d.afm.field3d import Field3d
    from torqueforge3d.afm.params import default_params

    f = Field3d(_fake_field3d(default_params()))
    surf, _b = f.surface()
    seg = f.surface_mesh
    assert len(seg) and seg.shape[1:] == (2, 3)
    mid = seg.mean(axis=1)
    assert mid[:, 2].min() >= surf[..., 2].min() - 1e-9 and mid[:, 2].max() <= surf[..., 2].max() + 1e-9
    z = 0.5 * (f.z_range[0] + f.z_range[1])
    for cut, test in ((f.cut_z(z), lambda m: np.allclose(m[..., 2], z)),
                      (f.cut_theta(20.0), lambda m: np.allclose(np.degrees(np.arctan2(m[..., 1], m[..., 0])), 20.0)),
                      (f.cut_r(80.0), lambda m: np.allclose(np.hypot(m[..., 0], m[..., 1]), 80.0, atol=1e-6))):
        assert len(cut.mesh) == len(cut.mesh_kind) > 0 and test(cut.mesh)  # the mesh lies in the cut


def test_whole_machine_from_the_modelled_sector():
    from torqueforge3d.afm.field3d import Field3d, Machine
    from torqueforge3d.afm.params import default_params

    p = default_params()
    f = _fake_field3d(p)
    m = __import__("torqueforge3d.afm.geometry", fromlist=["build_afm"]).build_afm(p)
    f.update(sector_deg=float(m.sector_deg), antiperiodic=bool(m.antiperiodic), repeats=int(m.symmetry.repeats),
             mirror=0)
    fld = Field3d(f)
    mach = Machine(fld)
    one, _b, _s = mach.surface(False)
    all_, _b_all, _s = mach.surface(True)
    assert len(all_) == m.symmetry.repeats * len(one)
    th = np.degrees(np.arctan2(all_[..., 1], all_[..., 0])) % 360
    assert th.max() > 360 - fld.sector_deg / 2  # all the way round
    # a point one sector further: the rotated field, reversed for an anti-periodic machine
    pt = np.array([[80.0 * np.cos(np.radians(10)), 80.0 * np.sin(np.radians(10)), 0.0]])
    a = np.radians(fld.sector_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    b0, b1 = fld.at(pt)[0][0], fld.at(pt @ rot.T)[0][0]
    assert np.allclose(b1, (rot @ b0) * (-1 if fld.antiperiodic else 1), atol=1e-6)
    cut = mach.cut("theta", fld.sector_deg + 10.0, whole=True)  # a half-plane in the next sector
    assert np.allclose(np.degrees(np.arctan2(cut.xyz[..., 1], cut.xyz[..., 0])) % 360, fld.sector_deg + 10.0)


def test_whole_machine_in_the_field_views(win, axial, monkeypatch):

    monkeypatch.setattr("torqueforge3d.afm.study.run_study", lambda p, solver, study, positions=None, **kw:
                        _with_fields(_fake_result(p, solver, study, positions)))
    axial.set_params({"solver": "slices", "run_static": True, "run_rotation": False, "R_o": 111.0})
    win.run_femm()
    assert _wait(lambda: not axial.running)
    fv = axial.results_view.field_view
    w0 = fv.figure.axes[0].images[0].get_array().shape[1]
    fv.whole_check.setChecked(True)
    reps = axial.model.symmetry.repeats
    assert fv.figure.axes[0].images[0].get_array().shape[1] == reps * w0
    fv.whole_check.setChecked(False)


# ------------------------------------------------------------------------------------------------ STEP export
@pytest.mark.parametrize("machine_class", ["axial", "radial"])
def test_export_step(win, tmp_path, monkeypatch, machine_class):
    """Export STEP: the options dialog (whole machine / sector, with / without air), the file dialog, the file."""
    pytest.importorskip("netgen.occ")
    from netgen import occ

    from torqueforge3d import gui as gui3d

    win.extension.set_machine_class(machine_class)
    if machine_class == "axial":
        win.extension.afm.set_params(_defaults("sssr"))
    path = tmp_path / f"{machine_class}.step"
    shown = []
    monkeypatch.setattr(gui3d.StepExportDialog, "exec", lambda self: (self.sector.setChecked(True),
                                                                      self.air.setChecked(True),
                                                                      QtWidgets.QDialog.DialogCode.Accepted)[-1])
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "STEP (*.step *.stp)"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: shown.append(("info", a[2])))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: shown.append(("warning", a[2])))
    labels = [label for label, _fn in win.export_formats()]
    assert labels[-1].startswith("STEP") and (machine_class == "radial") == any(x.startswith("DXF") for x in labels)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", lambda *a, **k: (labels[-1], True))
    win.export_geometry_btn.click()
    assert shown and shown[-1][0] == "info", shown
    back = occ.OCCGeometry(str(path)).shape
    names = [s.name for s in back.solids]
    assert any(n.startswith(("air/", "gap/")) or "/Air/" in n for n in names)  # with the air regions
    if machine_class == "axial":
        from torqueforge3d.afm import cad

        assert len(names) == len(cad.regions(win.extension.afm.model, air=True))  # the sector, as the FEM model
    win.extension.set_machine_class("radial")


def test_extras_run_at_the_drive_limit(axial, win):
    """Flux maps, sweep and demagnetisation run at Î_max of the Drive Limits; the operating point is not their input."""
    win.excitation_form.set_values({"current_peak": 40.0})
    win.limits_form.set_values({"current_max": 120.0})
    p = axial.params()
    assert p["current_max"] == 120.0 and p["current"] == 40.0
    key = axial.extras_base_key(p)
    win.excitation_form.set_values({"current_peak": 60.0, "current_angle": 20.0})
    assert axial.extras_base_key(axial.params()) == key  # the operating point: the maps stay
    win.limits_form.set_values({"current_max": 150.0})
    assert axial.extras_base_key(axial.params()) != key
    assert axial.result_key(axial.params()) == axial.result_key(axial.params() | {"current_max": 1.0})


def test_extras_keep_the_inputs_of_their_start_and_their_model(axial, win):
    """Settings changed during an extras run: the parts are stored with the keys of the start (not done for the new
    settings); every part keeps its own field model; a late result of an ended run is ignored."""
    from torqueforge3d.analyses3d import Extras3d

    win.analysis_form.set_values({"run_fluxmap": True, "run_demag": True, "map_resolution": "fast"})
    p = axial.params()
    axial.clear_extras()
    axial.start_extras(p)
    win.analysis_form.set_values({"map_resolution": "accurate"})
    axial.store_extras(Extras3d(fluxmap="F", model="2.5D (FEMM)"), p)
    assert "fluxmap" in axial.extras_todo(axial.params())  # solved for the earlier settings
    win.analysis_form.set_values({"map_resolution": "fast"})
    assert "fluxmap" not in axial.extras_todo(axial.params())
    axial.start_extras(p)
    axial.store_extras(Extras3d(demag="D", model="3D (NGSolve)"), p)
    ex = axial.extras_object()
    assert ex.models == {"fluxmap": "2.5D (FEMM)", "demag": "3D (NGSolve)"}
    before = axial.results_view.status.text()
    axial._on_message(axial._run_no, ("result", "extras", "slices", None))  # (no error, no state change)
    axial._on_message(axial._run_no, ("end", "late"))
    assert axial.results_view.status.text() == before
    axial.clear_extras()
    assert not axial.extras and not axial.extras_models


def test_demagnetisation_check_in_the_3d_field_view(axial, win):
    """The AFM's demagnetisation check is an analysis of the Field tab: the magnets of the 3D model coloured by the
    utilisation H_d/H_k or H_d of a load case (each prism by its nearest sample point), the other bodies grey."""
    from torqueforge.femm.demag import DemagCase, DemagResult, evaluate_demag
    from torqueforge.femm.settings import magnet_demag_data
    from torqueforge3d.afm.field3d import components
    from torqueforge3d.afm.points import AfmBackend

    p = axial.params()
    ms = AfmBackend(p, "fem3d").magnet_samples()
    n = len(ms.volumes)
    r = np.hypot(ms.element_centroids[:, 0], ms.element_centroids[:, 1])
    h0 = -200e3 - 2e3 * (r - r.min())  # H_∥ [A/m]: a radial gradient
    case = lambda name, i_d, h: DemagCase(name=name, i_d=i_d, i_q=0.0, hpar=h[None, :], psi_d=0.0, psi_q=0.0,
                                          torque=0.0)
    cases = {"noload": case("noload", 0.0, h0), "overcurrent": case("overcurrent", -100.0, h0 - 600e3)}
    res = DemagResult(base=ms, elements=np.arange(n), areas=np.asarray(ms.volumes), piece=np.asarray(ms.piece),
                      rotor_angles=np.array([float(p.get("rotor_angle", 0.0))]), temp=20.0, mu_r=1.05, hc=900e3,
                      i_rated=50.0, current_unit="A", cases=cases, checks=("overcurrent",))
    ev = evaluate_demag(res, magnet_demag_data(win.material_values()), 0.01)
    rv = axial.results_view
    rv.show_demag(res, ev, params=p)
    # an entry per load case in the Field tab (named as the radial-flux views), not a tab of its own
    names = {rv.study_combo.itemData(k): rv.study_combo.itemText(k) for k in range(rv.study_combo.count())}
    assert names.get("demag:overcurrent") == "Demagnetisation – Overcurrent (−i_d)"
    assert not rv.tabs.isTabVisible(rv._demag_tab)
    rv.study_combo.setCurrentIndex(rv.study_combo.findData("demag:overcurrent"))
    v = rv.field3d_view
    assert v._demag is not None and v.quantity.currentData() == "demag_ratio"
    assert not v.case_combo.isVisibleTo(v) and v.case_combo.currentData() == "overcurrent"  # (no case menu)
    tri, b = v.surface()
    vals = components(b, tri)["bz"].ravel()
    oc = next(c for c in ev.cases if c.name == "overcurrent")
    expect = (ev.hk - oc.margin) / ev.hk
    fin = vals[np.isfinite(vals)]
    assert len(fin) and np.isnan(vals).any()  # the magnets coloured, the other bodies without a value
    assert fin.min() >= expect.min() - 1e-6 and fin.max() <= expect.max() + 1e-6
    assert "above the knee" in v.info.text() or "Demagnetisation check" in v.info.text()
    v.quantity.setCurrentIndex(v.quantity.findData("demag_field"))
    tri2, b2 = v.surface()
    fin = components(b2, tri2)["bz"]
    fin = fin[np.isfinite(fin)]
    assert fin.max() <= (ev.hk - oc.margin).max() / 1e3 + 1e-3
    v.whole_check.setChecked(True)
    assert len(v.surface()[0]) > len(tri)
    rv.show_demag(None, None, params=p)  # no check any more: the entry goes, the field quantities come back
    assert not any(str(rv.study_combo.itemData(k)).startswith("demag:") for k in range(rv.study_combo.count()))
    assert v._demag is None and v.quantity.findData("demag_ratio") < 0 and v.quantity.findData("bmag") >= 0


def test_topology_choice_shows_the_3d_model(win, axial):
    """A topology picked on the topology page (AFM and TFM) brings the 3D model to the front; a project loaded
    (set_params) does not switch the view."""
    win.main_tabs.setCurrentWidget(axial.section_view)
    axial.set_params(_defaults("double_rotor"))
    assert win.main_tabs.currentWidget() is axial.section_view
    axial.topology_page.select("multistack")
    assert win.main_tabs.currentWidget() is axial.view3d
    win.extension.set_machine_class("transverse")
    win.main_tabs.setCurrentWidget(win.extension.tfm.section_view)
    win.extension.tfm.topology_page.select_core("cp" if win.extension.tfm.topology_page.values()["core"] != "cp" else "ui")
    assert win.main_tabs.currentWidget() is win.extension.tfm.view3d


def test_a_3d_run_is_stopped_at_once_or_ended_for_other_inputs(win, axial, monkeypatch):
    """Stop ends the 3D process; :meth:`end_run` (a project is opened) waits for that, and what the ended run still
    says is ignored."""
    fem3d = FakeFem3d()
    fem3d.messages = lambda: [("progress", "3D: position 1 – solving")]  # (never done)
    monkeypatch.setattr(axial, "_fem3d", fem3d)
    axial.set_params({"solver": "fem3d", "R_o": 108.0})
    win.run_femm()
    assert _wait(lambda: "position 1" in axial.results_view.status.text())
    axial.results_view.stop_button.click()
    assert _wait(lambda: not axial.running, 5) and fem3d.stopped and not axial.results
    assert axial.results_view.status.text().startswith("Stopped")
    win.run_femm()
    assert axial.running
    axial.end_run("Stopped – a project was opened.")
    assert not axial.running and axial._job.done
    _wait(lambda: False, 0.3)
    assert "a project was opened" in axial.results_view.status.text() and win.run_big_btn.isEnabled()


def test_parallel_branches_survive_saving(win, tmp_path, monkeypatch):
    """The branches of an axial-flux machine that the radial-flux winding in the same project does not
    allow (54/6: 1 or 3) are not lowered when the project is opened."""
    from torqueforge.gui.window_project import save_project_file
    from torqueforge.winding import parallel_path_options

    monkeypatch.setattr(win, "_ask_save_changes", lambda *_: True)
    try:
        win.extension.set_machine_class("axial")
        w = win.extension.afm.winding_panel.layout
        a = max(o for o in parallel_path_options(w) if o not in (1, 3))
        win.winding_form.set_values({"parallel_paths": a})
        win.update_femm_info()
        inputs = win._collect_inputs()
        assert inputs["winding"]["parallel_paths"] == a
        save_project_file(str(tmp_path / "p.tqf"), inputs, None, {})
        win.new_project()
        win.open_project(str(tmp_path / "p.tqf"))
        again = win._collect_inputs()
        assert win.extension.machine_class == "axial"
        assert again["winding"] == inputs["winding"] and again["excitation"] == inputs["excitation"]
        assert not win._parallel_note
    finally:
        win.new_project()
        win.extension.set_machine_class("radial")
