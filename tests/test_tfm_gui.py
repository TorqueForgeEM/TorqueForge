"""Transverse-flux machines in the TorqueForge 3D window: the machine class switch, the TFM pages in the TorqueForge
steps (Topology, Geometry, Analyses), the shared tabs (Windings, Materials, Operating Point), the dimension overlay, a
real (coarse) 3D run with its results and 3D field, and the project file."""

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
def tfm(win):
    win.extension.set_machine_class("transverse")
    yield win.extension.tfm
    win.extension.set_machine_class("radial")


def _visible_tabs(tabs):
    return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]


def test_switch_to_transverse_flux_and_back(win, tfm):
    assert win.extension.machine_class == "transverse" and not win.step_bar.isHidden()
    assert _visible_tabs(win.main_tabs) == ["Cross-Section", "3D Model", "B–H Curves", "Results"]
    assert _visible_tabs(win.geo_tabs) == ["Stator", "Rotor"]
    assert win.stator_stack.currentWidget().widget() is tfm.stator_form
    assert win.rotor_stack.currentWidget().widget() is tfm.rotor_form
    assert not tfm.topology_page.isHidden() and win.extension.afm.topology_page.isHidden()
    assert not tfm.model_card.isHidden() and win.extension.afm.model_card.isHidden()
    assert not tfm.static_card.isHidden() and win.extension.afm.static_card.isHidden()
    shown = [run for card, run, _s, _b in win._analysis_cards if run and not card.isHidden()]
    # rotation, open circuit and the further analyses without iron losses (no efficiency map)
    assert shown == ["run_rotation", "run_open_circuit", "run_fluxmap", "run_torque_speed", "run_demag"]
    win.extension.set_machine_class("axial")
    assert "Winding" in _visible_tabs(win.main_tabs) and tfm.topology_page.isHidden()
    win.extension.set_machine_class("transverse")


def test_reference_machine_sets_the_shared_tabs(win, tfm):
    from torqueforge3d.tfm.reference_machines import fitted_template

    tfm.load_template("os_cp", True)
    p, ref = tfm.params(), fitted_template("os_cp")
    for k in ("core", "stator_side", "p", "turns", "stator_bh", "rotor_bh", "magnet", "magnet_temp"):
        assert p[k] == ref[k], k
    assert abs(p["current"] - ref["current"]) < 1e-2 and abs(p["L_ph"] - ref["L_ph"]) < 1e-2
    assert win.winding_form.values()["turns_per_coil"] == ref["turns"]
    assert "hoop coil" in win.winding_info.text()
    assert tfm.model is not None and not tfm.errors


def test_new_core_keeps_the_main_dimensions(tfm):
    tfm.load_template("is_ui", True)
    d_g = tfm.params()["D_g"]
    tfm.topology_page.select(("cp", "inner"))
    tfm.refresh()
    p = tfm.params()
    assert p["core"] == "cp" and abs(p["D_g"] - d_g) < 1e-9 and p["l_m"] == p["L_ph"]
    assert tfm.model is not None


def test_topology_stages(tfm):
    """Topology in stages as the radial-flux machines: the runner sets the stator side, the core buttons keep it, the
    rotor buttons the rotor type; the core schematics follow arrangement and rotor."""
    page = tfm.topology_page
    page.side_buttons["outer"].click()  # inner runner: outer stator
    page.core_buttons["e"].click()
    page.rotor_buttons["fc"].click()
    assert page.values() == {"core": "e", "stator_side": "outer", "rotor_type": "fc"}
    assert page.side_buttons["outer"].text() == "Inner Runner" and page.core_buttons["e"].isChecked()
    assert "OS-E-TFM" in page.designation.text() and "flux-concentrating" in page.designation.text()
    assert not page.core_buttons["ui"].icon().isNull()
    tfm.refresh()
    p = tfm.params()
    assert (p["core"], p["stator_side"], p["rotor_type"]) == ("e", "outer", "fc") and tfm.model is not None
    page.set_values({"core": "cp", "stator_side": "inner", "rotor_type": "sm"})
    assert page.side_buttons["inner"].isChecked() and page.core_buttons["cp"].isChecked()
    assert page.rotor_buttons["sm"].isChecked()


def test_dimension_overlay(win, tfm):
    tfm.load_template("is_ui", True)
    win.main_tabs.setCurrentWidget(tfm.section_view)
    tfm.refresh()
    for key in ("b_leg", "alpha_U", "h_m", "g", "group:magnets", "turns_per_coil"):
        win._set_dimension(hover=key)
        assert tfm.section_view._dim_artists, key
    win._set_dimension(hover="")
    assert not tfm.section_view._dim_artists


def test_run_results_field_and_project(win, tfm, tmp_path):

    tfm.load_template("is_ui", True)
    tfm.solver_form.set_values({"mesh3d_quality": "coarse"})
    tfm._on_changed("mesh3d_quality")
    win.analysis_form.set_values({"run_rotation": True, "run_open_circuit": False, "steps_per_60": 1})
    win.on_analysis_changed()
    win.run_femm()
    assert tfm.running
    assert tfm.wait(600), tfm.results_view.status.text()
    assert ("rotation", "fem3d") in tfm.results, tfm.results_view.status.text()
    r = tfm.results[("rotation", "fem3d")]
    n = 3 * int(win.analysis_form.values()["steps_per_60"])  # (the form's smallest number of steps)
    assert len(r.angles) == n and r.summary()["torque_mean"] > 10 and len(r.fields3d) == n
    assert "Table II" in tfm.results_view.table_text()
    assert tfm.done_studies()["rotation"]
    # another speed is evaluated live (the field solution does not depend on it) – still done, the induced
    # voltage scales with the speed
    n0 = win.speed_form.values()["speed_rpm"]
    emf0 = r.summary()["emf_fundamental"]
    win.speed_form.set_values({"speed_rpm": n0 / 10})
    assert tfm.done_studies()["rotation"]
    tfm.show_results_view()
    text = tfm.results_view.table_text().lower()
    assert f"at {n0 / 10:g} rpm" in text and f"at {n0:g} rpm" not in text
    assert r.summary()["emf_fundamental"] == pytest.approx(emf0 / 10, rel=1e-9)
    win.speed_form.set_values({"speed_rpm": n0})
    tfm.show_results_view()
    fv = tfm.results_view.field3d_view
    assert fv.result is r
    fv.cut_check.setChecked(True)
    for k in ("z", "theta", "r"):
        fv.cut_checks[k].setChecked(True)
    cuts = fv.cuts()
    assert set(cuts) == {"z", "theta", "r"} and all(len(c.xyz) for c in cuts.values())
    n_all = len(fv._surface(0)[0])  # hidden components in the field view
    assert {c.key for c in fv.components.components} >= {"coil", "magnets_pz", "magnets_mz"}
    fv.components._on_component("coil", False)
    assert 0 < len(fv._surface(0)[0]) < n_all
    fv.components._on_show_all()
    path = str(tmp_path / "tfm.tqf")
    assert win._write_project(path)
    n_faces, table = len(fv._surface(0)[0]), tfm.results_view.table_text()
    graphs = tfm.results_view.graph_names()
    win.new_project()
    assert win.extension.machine_class == "radial" and tfm.results == {}
    win.open_project(path)
    assert win.extension.machine_class == "transverse" and tfm.params()["core"] == "ui"
    back = tfm.results[("rotation", "fem3d")]  # the study itself: table, curves and field view as after the run
    assert back is not r and back.summary() == r.summary() and tfm.done_studies()["rotation"]
    assert tfm.results_view.table_text() == table and tfm.results_view.graph_names() == graphs
    assert fv.result is back and len(fv._surface(0)[0]) == n_faces
    assert all(np.array_equal(x["B"], y["B"]) for x, y in zip(r.fields3d, back.fields3d, strict=True))


def test_single_position(win, tfm):
    """The Single position card: the three-phase machine at the rotor position of the FEMM tab (three solutions)."""
    tfm.load_template("os_cp", True)
    tfm.solver_form.set_values({"mesh3d_quality": "coarse"})
    tfm._on_changed("mesh3d_quality")
    win.femm_form.set_values({"rotor_angle": 60.0 / tfm.params()["p"]})
    tfm.static_form.set_values({"run_static": True})
    win.analysis_form.set_values({"run_rotation": False, "run_open_circuit": False})
    win.on_analysis_changed()
    assert abs(tfm.params()["theta_el"] - 60.0) < 0.1  # (the rotor angle field rounds to 0.001° mech.)
    win.run_femm()
    assert tfm.wait(600), tfm.results_view.status.text()
    r = tfm.results[("static", "fem3d")]
    assert len(r.angles) == 1 and r.torque[0] > 10 and len(r.fields3d) == 1
    assert tfm.done_studies()["static"]
    win.femm_form.set_values({"rotor_angle": 0.0})  # another rotor position: not done any more
    assert not tfm.done_studies()["static"]
    tfm.static_form.set_values({"run_static": False})


def test_hide_components_in_the_3d_views(win, tfm):
    """The Components button of the 3D Model view (as for the AFM): hidden components leave the model, are kept in
    the project settings."""
    tfm.load_template("is_ui", True)
    win.main_tabs.setCurrentWidget(tfm.view3d)
    tfm.refresh()
    menu = tfm.view3d.components
    assert {c.key for c in menu.components} >= {"u_cores", "i_cores", "coil", "magnets_pz", "magnets_mz",
                                                 "rotor_iron"}
    view = tfm.view3d.view3d
    menu._on_component("coil", False)
    assert "1 component(s) hidden" in view.info.text()
    assert tfm.settings()["view"]["hidden"] == ["coil"]
    menu._on_kind("magnets", False)
    assert menu.shown_hidden() == {"coil", "magnets_pz", "magnets_mz"}
    menu._on_show_all()
    assert not menu.shown_hidden()


def test_positions_per_180_and_no_nonlinear_row(win, tfm):
    """TFM: the rotations are given in positions per 180° el. (the TorqueForge value per 60° el. × 3); the
    radial- and axial-flux classes keep the TorqueForge rows per 60° el. The model card has no 'nonlinear' row (always the B–H curves)."""
    assert "nonlinear" not in tfm.solver_form._rows and tfm.params()["nonlinear"] is True
    win.analysis_form.set_values({"run_rotation": True, "steps_per_60": 4})
    win.on_analysis_changed()
    sub, spin = win.extension._positions_180["steps_per_60"]
    assert not sub._layout.isRowVisible(sub._rows["steps_per_60"])
    assert spin.value() == 12 and tfm.params()["positions"] == 12
    spin.setValue(10)  # not a multiple of 3: the nearest one
    assert win.analysis_form.values()["steps_per_60"] == 3 and spin.value() == 9
    assert tfm.params()["positions"] == 9
    win.extension.set_machine_class("radial")
    assert sub._layout.isRowVisible(sub._rows["steps_per_60"])
    row = spin
    while row.parentWidget() is not sub:
        row = row.parentWidget()
    assert not sub._layout.isRowVisible(row)
    win.extension.set_machine_class("axial")
    win.analysis_form.set_values({"run_rotation": True})
    win.on_analysis_changed()
    assert sub._layout.isRowVisible(sub._rows["steps_per_60"]) and not sub._layout.isRowVisible(row)
    win.extension.set_machine_class("transverse")
    win.analysis_form.set_values({"run_rotation": False, "steps_per_60": 4})
    win.on_analysis_changed()


def test_catalogue_and_profile_inputs(win, tfm):
    """The Z-core topology, the flux-concentrating rotor and the new profile inputs: visible where they apply, drawn in
    the Cross-Section view (θ–r section of the side wall / leg), the stepped note for a too steep chamfer."""
    tfm.topology_page.select(("z", "outer"))
    tfm.refresh()
    p = tfm.params()
    assert p["core"] == "z" and tfm.model is not None and tfm.model.u0 < 0 < tfm.model.u1
    assert "W" in tfm.section_view.axes
    form = tfm.stator_form
    visible = lambda f, k: f._layout.isRowVisible(f._rows[k])
    assert visible(form, "b_tip") and not visible(form, "cut_shape") and not visible(form, "L_I_top")
    tfm.topology_page.rotor_buttons["fc"].click()
    tfm.refresh()
    assert tfm.params()["rotor_type"] == "fc" and visible(tfm.rotor_form, "alpha_fc")
    assert not visible(tfm.rotor_form, "h_ry") and not visible(tfm.rotor_form, "alpha_m")
    tfm.topology_page.select_rotor("sm")
    tfm.topology_page.select(("cp", "inner"))
    form.set_values({"cut_shape": "arch", "h_cut": 3.0})
    tfm._on_changed("cut_shape")
    tfm.refresh()
    assert visible(form, "h_cut") and not visible(form, "alpha_cut_top")
    assert tfm.model is not None and any(t.zone == "W+" for t in tfm.model.tracks)
    win.main_tabs.setCurrentWidget(tfm.section_view)
    win._set_dimension(hover="h_cut")
    assert tfm.section_view._dim_artists
    tfm.load_template("is_ui", False)
    assert "stepped" in tfm.section_view.info.text()


def test_toothed_discs_in_the_gui(win, tfm):
    """The toothed-disc topology: its button, inputs (the trapezoid bottom width only for the trapezoid), the
    designation, the dimension overlay of the slot bottom and the 3D components."""
    tfm.topology_page.select(("td", "outer"))
    tfm.refresh()
    p = tfm.params()
    assert p["core"] == "td" and tfm.topology_page.core_buttons["td"].isChecked() and p["l_m"] == p["L_ph"]
    assert "TD" in tfm.topology_page.designation.text() and tfm.model is not None
    form = tfm.stator_form
    visible = lambda f, k: f._layout.isRowVisible(f._rows[k])
    assert visible(form, "t_disc") and visible(form, "slot_shape") and not visible(form, "alpha_slot")
    assert not visible(form, "h_claw") and not visible(form, "cut_shape") and not visible(form, "b_leg")
    form.set_values({"slot_shape": "trapezoid"})
    tfm._on_changed("slot_shape")
    tfm.refresh()
    assert visible(form, "alpha_slot") and any(t.zone == "W+" for t in tfm.model.tracks)
    win.main_tabs.setCurrentWidget(tfm.section_view)
    win._set_dimension(hover="h_slot")
    assert tfm.section_view._dim_artists
    from torqueforge3d.tfm.components import components

    labels = {c.label for c in components(tfm.model)}
    assert "Stator – toothed disc +z" in labels and "Stator – toothed disc −z" in labels


def test_tfm_reads_the_drive_limit():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    try:
        w.extension.set_machine_class("transverse")
        w.limits_form.set_values({"current_max": 77.0})
        assert w.extension.tfm.params()["current_max"] == 77.0
        w.extension.tfm.set_params({"current_max": 88.0})
        assert w.limits_form.values()["current_max"] == 88.0
    finally:
        w.close()


def test_tfm_current_angle_relative_to_phase_a_follows_the_rotor_position():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    try:
        w.extension.set_machine_class("transverse")
        p = w.extension.tfm.params()["p"]
        w.excitation_form.set_values({"angle_ref": "phase_a", "phase_angle": 90.0})
        w.femm_form.set_values({"rotor_angle": 30.0 / p})  # θ = 30° el.
        assert w.extension.tfm.params()["gamma"] == pytest.approx(-30.0)  # i_a = −Î·sin(θ + γ) = Î·cos φ
    finally:
        w.close()


def test_stale_further_analyses_follow_the_drive_limit(win, tfm):
    """The flux maps belong to Î_max (not to the operating point); a changed Î_max or magnet
    temperature makes them stale – named in the status line, left out of the results – and back they are current."""
    from torqueforge.core import STALE_PREFIX

    win.main_tabs.setCurrentIndex(0)  # (the results view is not redrawn with the placeholder below)
    tfm.load_template("is_ui", True)
    win.analysis_form.set_values({"run_fluxmap": True, "run_rotation": False, "run_open_circuit": False})
    p = tfm.params()
    tfm.results = {}
    tfm.extras = {"fluxmap": (tfm.part_keys(p)["fluxmap"], "FM")}
    try:
        assert tfm.stale_names() == [] and tfm.current_extras(p)[0].fluxmap == "FM"
        i_max = win.limits_form.values()["current_max"]
        win.limits_form.set_values({"current_max": 1.6 * i_max})
        assert tfm.stale_names() == ["flux maps"] and tfm.current_extras(tfm.params())[0] is None
        tfm._show_stale()
        assert tfm.results_view.status.text().startswith(STALE_PREFIX)
        win.limits_form.set_values({"current_max": i_max})
        tfm._show_stale()
        assert tfm.stale_names() == [] and not tfm.results_view.status.text().startswith(STALE_PREFIX)
        i_op = win.excitation_form.values()["current_peak"]
        win.excitation_form.set_values({"current_peak": 0.5 * i_op})  # the operating point: not their input
        assert tfm.stale_names() == []
        win.excitation_form.set_values({"current_peak": i_op})
        t_m = win.temp_form.values()["magnet_temp"]
        win.temp_form.set_values({"magnet_temp": t_m + 60.0})
        assert tfm.stale_names() == ["flux maps"]
        win.temp_form.set_values({"magnet_temp": t_m})
    finally:
        tfm.extras = {}
        win.analysis_form.set_values({"run_fluxmap": False})


def test_demagnetisation_check_on_the_3d_model(win, tfm):
    """The TFM shows its demagnetisation check as the AFM: an entry per load case in the Field tab, the magnets of the
    3D model coloured by the utilisation H_d/H_k of the case (each prism by its nearest sample point), the other bodies
    grey, no case menu."""
    from torqueforge.femm.demag import DemagCase, DemagResult, evaluate_demag
    from torqueforge.femm.settings import magnet_demag_data
    from torqueforge3d.afm.field3d import components
    from torqueforge3d.tfm.points import TfmBackend

    p = tfm.params()
    ms = TfmBackend(p).magnet_samples()
    n = len(ms.volumes)
    h0 = -200e3 - 1e3 * (ms.element_centroids[:, 2] - ms.element_centroids[:, 2].min())  # H_∥ [A/m] along z
    case = lambda name, i_d, h: DemagCase(name=name, i_d=i_d, i_q=0.0, hpar=h[None, :], psi_d=0.0, psi_q=0.0,
                                          torque=0.0)
    cases = {"noload": case("noload", 0.0, h0), "overcurrent": case("overcurrent", -100.0, h0 - 600e3)}
    res = DemagResult(base=ms, elements=np.arange(n), areas=np.asarray(ms.volumes), piece=np.asarray(ms.piece),
                      rotor_angles=np.array([0.0]), temp=20.0, mu_r=1.05, hc=900e3, i_rated=50.0, current_unit="A",
                      cases=cases, checks=("overcurrent",))
    ev = evaluate_demag(res, magnet_demag_data(win.material_values()), 0.01)
    rv = tfm.results_view
    rv.show_demag(res, ev, params=p)
    i = rv.study_combo.findData("demag:overcurrent")
    assert i >= 0 and rv.study_combo.itemText(i) == "Demagnetisation – Overcurrent (−i_d)"
    rv.study_combo.setCurrentIndex(i)
    v = rv.field3d_view
    assert rv.field_stack.currentWidget() is v and v._demag is not None
    assert v.quantity.currentData() == "demag_ratio" and not v.case_combo.isVisibleTo(v)
    v.cut_check.setChecked(False)  # (the cuts of an earlier test clip the surface)
    tri, b = v.surface()
    vals = components(b, tri)["bz"].ravel()
    expect = (ev.hk - next(c for c in ev.cases if c.name == "overcurrent").margin) / ev.hk
    fin = vals[np.isfinite(vals)]
    assert len(fin) and np.isnan(vals).any()  # the magnets coloured, the other bodies without a value
    assert fin.min() >= expect.min() - 1e-6 and fin.max() <= expect.max() + 1e-6
    rv.show_demag(None, None, params=p)
    assert not any(str(rv.study_combo.itemData(k)).startswith("demag:") for k in range(rv.study_combo.count()))


@pytest.mark.parametrize("cls, key", [("transverse", "h_win"), ("axial", "h_s")])
def test_current_and_density_follow_an_edit_of_the_slot(win, cls, key):
    """The conductor cross-section changes with the slot: the density shown – or, with the density driving, the current
    that is solved – follows at once (it kept the value of the earlier slot)."""
    win.extension.set_machine_class(cls)
    ws, exc = win.extension.ws, win.excitation_form
    ws.stator_form.set_values({key: ws.stator_form.values()[key] * 1.0})
    ws.refresh()
    before = win.excitation_values()
    ws.stator_form.set_values({key: ws.stator_form.values()[key] * 1.2})
    ws.refresh()
    after = win.excitation_values()
    assert after["current_peak"] == before["current_peak"] and after["J_cu"] < 0.95 * before["J_cu"]
    exc.set_values({"current_drive": "density"})
    try:
        ws.stator_form.set_values({key: ws.stator_form.values()[key] / 1.2})
        ws.refresh()
        driven = win.excitation_values()
        assert driven["J_cu"] == pytest.approx(after["J_cu"], rel=1e-3)
        assert driven["current_peak"] < 0.95 * after["current_peak"]
        assert ws.params()["current"] == pytest.approx(driven["current_peak"], rel=1e-6)
    finally:
        exc.set_values({"current_drive": "current", "current_peak": before["current_peak"]})
        ws.refresh()
        win.extension.set_machine_class("radial")
