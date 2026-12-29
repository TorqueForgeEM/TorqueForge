"""Result names, tables and plots: the maps and sweeps named at Î_max, skew / double-rotor / outer-rotor / HESM
labels, the FEMM solution count, η colour scale, cos φ without current, window bins of a non-periodic rotor field,
breakdown and operating-plane layout, the R_s note of the torque–speed estimate and no export during a run.
No FEMM run."""

from __future__ import annotations

import inspect
import os
import warnings
from dataclasses import replace
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib.figure import Figure

from torqueforge.femm import plots
from torqueforge.femm.efficiency import efficiency_maps
from torqueforge.femm.fluxmap import CurrentAngleSweep, torque_speed

from .test_integration_wiring import _bare_study
from .test_load_profile import KW, _lossmap


def _sweep(i_rated: float = 100.0) -> CurrentAngleSweep:
    """A current angle sweep of an ideal IPM (ψ_d = ψ_PM + L_d·i_d, ψ_q = L_q·i_q) at Î_max = ``i_rated``."""
    g = np.linspace(0.0, 90.0, 10)
    i_d, i_q = -i_rated * np.sin(np.radians(g)), i_rated * np.cos(np.radians(g))
    psd, psq = 0.1 + 2e-3 * i_d, 5e-3 * i_q
    model = SimpleNamespace(pole_pairs=4)
    return CurrentAngleSweep(model=model, rotor_angle_mech=0.0, current_unit="A", gammas=g, psi_d=psd, psi_q=psq,
                             torque=1.5 * 4 * (psd * i_q - psq * i_d), psi_abc=np.zeros((10, 3)), psi_d0=0.1,
                             psi_q0=0.0, torque0=0.0, flux_linkage_per_turn=False, solve_seconds=2.0, i_rated=i_rated)


# ------------------------------------------------------------------------------------------------ Î_max
def test_sweep_and_limits_are_named_at_i_max():
    """The current angle sweep, the MTPA torque constant and the torque–speed method say Î_max (the drive
    limit they are computed at), not Î of the operating point; the FEMM time is the analysis' share."""
    from torqueforge.femm.report import FEMM_TIME, summary_rows

    study = _bare_study()
    study.angle_sweep = _sweep()
    rows = summary_rows(study)
    sections = {r[0] for r in rows}
    assert "Current angle sweep at Î_max (torque–speed, fast)" in sections
    assert not any(" at Î (" in s or s.endswith(" at Î") for s in sections)
    sweep = [r for r in rows if r[0].startswith("Current angle sweep")]
    assert any(r[1].startswith("Î_max = 100 A: MTPA angle") for r in sweep)
    assert any(r[1] == FEMM_TIME for r in sweep) and "share" in FEMM_TIME
    assert any("MTPA at Î_max" in r[1] for r in rows if r[1].startswith("Torque constant"))
    ts = torque_speed(_sweep(), 400.0, r_phase=0.05, n_max=6000.0, n_points=31)
    assert "current angle sweep at Î_max" in ts.method
    fig = Figure()
    plots.plot_angle_sweep(fig, _sweep())
    assert "Î_max = 100 A" in fig.axes[0].get_title()


def test_demag_messages_point_to_the_drive_limit():
    """The demagnetisation check needs Î_max > 0 – the message names the Drive Limits."""
    from torqueforge.femm import runner

    src = inspect.getsource(runner._run_demag) + inspect.getsource(runner._sc_basis)
    assert "in the Operating Point tab" not in src and "Drive Limits" in src
    assert "current angle sweep at Î_max" in src


# ------------------------------------------------------------------------------------------------ torque–speed note
def test_torque_speed_note_names_the_resistance_drop():
    """With R_s > 0 the note says the R_s·I drop is in the voltage (iron/magnet losses neglected)."""
    with_r = torque_speed(_sweep(), 400.0, r_phase=0.05, n_max=6000.0, n_points=31).notes
    no_r = torque_speed(_sweep(), 400.0, r_phase=0.0, n_max=6000.0, n_points=31).notes
    assert any("R_s·I drop included, iron and magnet losses neglected" in n for n in with_r)
    assert not any(n.endswith("voltage = fundamental only, losses neglected.") for n in with_r)
    assert any(n.endswith("voltage = fundamental only, losses neglected.") for n in no_r)


# ------------------------------------------------------------------------------------------------ step skew
def test_model_section_names_the_step_skew():
    """N_sk and θ_sk in the Model section (θ_sk from the slice angles), and that results are slice means."""
    from torqueforge.femm.report import summary_rows
    from torqueforge.geometry.catalog import skew_offsets

    study = _bare_study()
    study.model.skew_offsets = skew_offsets({"skew_steps": 4, "skew_angle": 7.5})
    rows = summary_rows(study)
    row = next(r for r in rows if r[1] == "Rotor step skew N_sk / θ_sk")
    assert row[2] == "4 / 7.50" and row[0] == "Model"
    note = next(r[2] for r in rows if r[1] == "Note" and "Rotor step skew" in r[2])
    assert "mean over the 4 slices" in note and "+0.938° mech." in note  # the middle slice of 4: +θ/(2N)
    study.model.skew_offsets = ()
    assert not any("skew" in r[1].lower() for r in summary_rows(study))


def test_ineffective_skew_is_warned_in_the_table():
    """A step skew that does not act (12 slots / 10 poles, N_sk = 5 over one slot pitch: the slices one
    cogging period apart) is warned in the results table, not only next to the GUI input."""
    from torqueforge.femm.report import summary_rows
    from torqueforge.geometry.catalog import skew_offsets

    study = _bare_study()
    study.model.slots, study.model.pole_pairs = 12, 5
    study.model.skew_offsets = skew_offsets({"skew_steps": 5, "skew_angle": 30.0})
    warn = [r[2] for r in summary_rows(study) if r[0] == "Model" and r[1] == "Caution"]
    assert any("cogging" in w for w in warn), warn
    study.model.skew_offsets = skew_offsets({"skew_steps": 3, "skew_angle": 30.0})  # acts: no warning
    assert not any("cogging" in r[2] for r in summary_rows(study) if r[0] == "Model" and r[1] == "Caution")


def test_demag_positions_are_counted_per_slice():
    """With a 3-step skew the 18 rotor angles are 6 positions × 3 slices."""
    from torqueforge.femm.report import summary_rows

    res = SimpleNamespace(i_rated=100.0, short_circuit=None, cases=[], current_unit="A", temp=20.0, notes=[],
                          sc_basis="", rotor_angles=np.arange(18.0), skew_slices=3)
    data = SimpleNamespace(label="N42", tw_max=150.0, hcj20=1e6, hcj=lambda _t: 1e6, knee=0.9)
    ev = SimpleNamespace(data=data, hk=9e5, cases=[], imax_above_critical=None, i_max=100.0, notes=[], map_share=None,
                         sc_share=None)
    study = _bare_study()
    study.demag = res
    rows = {r[1]: r[2] for r in summary_rows(study, demag=ev) if r[0] == "Demagnetisation check"}
    assert rows["Rotor positions (over one slot pitch) × skew slices"] == "6 × 3"
    res.skew_slices = 1
    res.rotor_angles = np.arange(6.0)
    rows = {r[1]: r[2] for r in summary_rows(study, demag=ev) if r[0] == "Demagnetisation check"}
    assert rows["Rotor positions (over one slot pitch)"] == "6"


def test_skew_note_in_the_rotation_plots():
    """Torque and flux linkage of a skewed rotation say they are the mean of the slices."""
    assert plots.skew_note(SimpleNamespace(skew_slices=[1, 2, 3])) == " – mean of 3 skew slices"
    assert plots.skew_note(SimpleNamespace()) == ""


# ------------------------------------------------------------------------------------------------ open circuit, ψ_f
def _oc(field: dict | None):
    ang = np.linspace(0, 360, 36, endpoint=False)
    e = np.column_stack([np.sin(np.radians(ang - k * 120)) for k in range(3)])
    return SimpleNamespace(torque=np.zeros(36), span_el=360.0, base=SimpleNamespace(flux_linkage_per_turn=False),
                           field_flux_linkage=np.zeros(36) if field else None,
                           model=SimpleNamespace(field_excitation=field), speed_rpm=1000.0, connection="star",
                           flux_linkage_full_period=lambda: (ang, e / 10.0), back_emf=lambda: (ang, e),
                           line_emf=lambda: (ang, e - np.roll(e, -1, axis=1), e.mean(axis=1)))


def test_open_circuit_excitation_of_a_hybrid_rotor():
    """A rotor with magnets and field winding: "magnets and field current", not "field current only"."""
    from torqueforge.femm.report import summary_rows

    study = _bare_study()
    study.open_circuit = _oc({"value": 0.0, "unit": "A"})
    exc = lambda st: next(r[2] for r in summary_rows(st) if r[1] == "Excitation")
    assert exc(study) == "magnets and field current I_f = 0 A (stator currents zero)"  # (no sketch: magnets)
    study.model.sketch = SimpleNamespace(labels=[])  # no magnet regions: an EESM
    assert exc(study) == "field current only, I_f = 0 A (stator currents zero)"
    study.open_circuit = _oc(None)
    assert exc(study).startswith("none: no magnets")


def test_field_flux_linkage_names_the_open_circuit_field_current():
    """ψ_f from the open circuit without a tagged field current: the field current of the model (operating point)."""
    from torqueforge.femm.report import machine_rows

    study = _bare_study()
    study.model.field_excitation = {"value": 5.0, "unit": "A", "limit": 10.0, "J": 1.0}
    study.open_circuit = _oc(study.model.field_excitation)
    study.open_circuit.model = study.model
    rows = [r[1] for r in machine_rows(study, {"masses": {}})]
    assert any("Field flux linkage ψ_f (at I_f = 5 A)" in n for n in rows)
    assert not any("the field current of the source" in n for n in rows)


# ------------------------------------------------------------------------------------------ mechanics of a double rotor
def _mech(label: str, outer: bool):
    mr = SimpleNamespace(label=label, outer=outer, sector_deg=36.0, tri=np.zeros((10, 3)), h=1.0,
                         shaft_joint="bonded", mass_kg_per_m=10.0, mass_by_region={}, warnings=[], notes=[],
                         interference=0.0)
    ev = {"speed_rpm": 12000.0, "alerts": [], "regions": {"iron": {"max": 2e8, "radius": 40.0}}, "yield": 3.5e8,
          "safety": 1.75, "yield_speed": 15000.0, "growth_max": 0.02, "growth_mean": 0.015, "growth_gap_pct": 3.0}
    return mr, ev


def test_double_rotor_mechanics_name_the_rotor():
    """The section and the plots say which rotor was computed; an outer rotor's growth widens the gap."""
    from torqueforge.femm.report import summary_rows

    study = _bare_study()
    study.mechanics, ev = _mech("outer rotor", True)
    rows = summary_rows(study, mech=ev)
    assert any(r[0] == "Mechanics – centrifugal load (outer rotor)" for r in rows)
    assert any("outer rotor: growth widens the gap" in r[1] for r in rows)
    study.mechanics, ev = _mech("", False)
    rows = summary_rows(study, mech=ev)
    assert any(r[0] == "Mechanics – centrifugal load" for r in rows)
    assert not any("widens" in r[1] for r in rows)
    assert plots.mech_rotor(SimpleNamespace(label="inner rotor")) == " of the inner rotor"
    assert plots.gap_growth_note(SimpleNamespace(outer=True)).startswith(" (outer rotor")


# ------------------------------------------------------------------------------------------------ torque per air gap
def test_double_rotor_torque_split_and_inner_gap_title():
    """The torque through each air gap (single position and the mean of a rotation, skew slices averaged);
    the air-gap plot of a double rotor names the inner gap it samples."""
    from torqueforge.femm.report import gap_torque_split, summary_rows

    static = SimpleNamespace(torque_nm=149.0, info={"gap_torques": [81.0, 68.0]})
    assert gap_torque_split(static) == (81.0, 68.0)
    assert gap_torque_split(SimpleNamespace(torque_nm=1.0, info={})) is None
    sw = SimpleNamespace(gap_torques=np.array([[80.0, 70.0], [82.0, 66.0]]))
    assert gap_torque_split(sw) == pytest.approx((81.0, 68.0))
    sk = SimpleNamespace(skew_slices=[SimpleNamespace(gap_torques=np.array([[80.0, 70.0]])),
                                      SimpleNamespace(gap_torques=np.array([[82.0, 66.0]]))])
    assert gap_torque_split(sk) == pytest.approx((81.0, 68.0))
    fig = Figure()
    ax = fig.add_subplot()
    res = SimpleNamespace(gap_angle_deg=np.linspace(0, 30, 5), gap_br=np.zeros(5), gap_bt=np.zeros(5),
                          model=SimpleNamespace(ages=[{}, {}]))
    plots.plot_gap(ax, res)
    assert "inner air gap" in ax.get_title()
    res.model.ages = [{}]
    plots.plot_gap(ax, res)
    assert "inner" not in ax.get_title()
    study = _bare_study()
    study.static = SimpleNamespace(torque_nm=149.0, info={"gap_torques": [81.0, 68.0]}, flux_linkage=[0.0, 0.0, 0.0],
                                   gap_br=np.zeros(3), n_elements=10)
    study.model.ages = [{}, {}]
    rows = {r[1]: r[2] for r in summary_rows(study) if r[0] == "Single position"}
    assert rows["  of which through the inner / outer air gap (double rotor)"] == "81.0 / 68.0"
    assert "Air-gap B_r (max) – inner air gap" in rows


def test_runner_keeps_the_torque_of_every_air_gap():
    """The runner splits the air-gap torque per gap (the sum stays the torque)."""
    from torqueforge.femm import runner

    f = SimpleNamespace(mo_gapintegral=lambda name, _k: {"in": 81.0, "out": -68.0}[name])
    model = SimpleNamespace(ages=[{"name": "in", "rotor_inside": True}, {"name": "out", "rotor_inside": False}])
    assert runner._gap_torques(f, model) == [81.0, 68.0]


# ------------------------------------------------------------------------------------------------ solution count
def test_loss_map_counts_the_solved_positions():
    """A half-wave symmetric loss map solves half the positions – the count does not include the mirror."""
    from torqueforge.femm.report import summary_rows

    lm = _lossmap()
    lm = replace(lm, positions=12, torque_steps=np.zeros(lm.torque.shape + (6,)))
    study = _bare_study()
    study.lossmap = lm
    rows = {r[1]: r[2] for r in summary_rows(study) if r[0] == "Loss maps (efficiency map basis)"}
    key = next(k for k in rows if k.startswith("FEMM solutions"))
    assert rows[key] == str(lm.points * 6) and "6 of 12 positions" in key
    lm = replace(lm, torque_steps=np.zeros(lm.torque.shape + (12,)))
    study.lossmap = lm
    rows = {r[1]: r[2] for r in summary_rows(study) if r[0] == "Loss maps (efficiency map basis)"}
    assert rows["FEMM solutions"] == str(lm.points * 12)
    assert any(k.startswith("Mean torque at Î_max, γ = 0") for k in rows)


# ----------------------------------------------------------------------------------------- power factor, η colour scale
def test_power_factor_without_current_is_undefined_and_no_runtime_warning():
    """cos φ where the stator current is 0 (T = 0 below field weakening) is NaN, not a number from rounding
    noise; the map is computed without RuntimeWarnings (inf − inf of empty field levels)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        em = efficiency_maps(_lossmap(), **KW)["me"]
    pf, cur = em.data["power_factor"], em.data["current"]
    zero = np.isfinite(cur) & (cur <= 1e-6 * 300.0)
    assert zero.any() and np.all(np.isnan(pf[zero]))
    loaded = np.isfinite(cur) & (cur > 1.0)
    assert np.all(np.isfinite(pf[loaded]))


def test_efficiency_colour_scale_in_half_percent_steps():
    """The η levels are whole 0.5 % steps (automatic or the user's range), the ticks on whole steps."""
    em = efficiency_maps(_lossmap(), **KW)["me"]
    for rng in (None, (85.0, 96.0)):
        fig = Figure()
        plots.plot_efficiency_map(fig, em, "eta", eta_range=rng)
        levels = np.asarray(fig.axes[0].collections[0].levels if hasattr(fig.axes[0].collections[0], "levels")
                            else next(c.levels for c in fig.axes[0].collections if hasattr(c, "levels")))
        assert np.allclose(np.diff(levels), 0.5) and np.allclose(levels * 2, np.round(levels * 2))
        if rng is not None:
            assert levels[0] == 85.0 and levels[-1] == 96.0
        ticks = fig.axes[1].get_yticks()
        assert np.allclose(ticks * 2, np.round(ticks * 2))


# ------------------------------------------------------------------------------------------------ window bins
def _pm_result(period: int):
    from torqueforge.femm.magnet_losses import MagnetLossResult

    data = SimpleNamespace(nc=1, segments_axial=1, conductivity_ms_m=0.6, label="NdFeB")
    return MagnetLossResult(speed_rpm=3000.0, frequency_hz=250.0, total=560.8, total_2d=600.0,
                            per_magnet=np.array([10.0, 12.0]), width_mm=np.array([10.0, 10.0]),
                            k_axial=np.array([0.9, 0.9]), harmonic_orders=np.arange(4),
                            harmonic_losses=np.array([7.8, 0.0, 300.0, 253.0]), density=np.zeros(3), volume_m3=1e-5,
                            magnets=10, data=data, segment_length_mm=50.0, dominant_order=2.4, rotor_period=period)


def test_magnet_loss_spectrum_of_a_non_periodic_rotor_field_shows_bins():
    """Q/p not whole – the bars are window bins (bin 0 "< 1": content below ½·f₁), the title names
    the dominant line 2.4·f₁; a periodic rotor field keeps the harmonic orders."""
    fig = Figure()
    plots.plot_magnet_losses(fig, _pm_result(5))
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels[0] == "< 1" and "frequency bin" in ax.get_title() and "2.4·f₁" in ax.get_title()
    assert "repeats every 5 periods" in ax.get_xlabel()
    fig = Figure()
    plots.plot_magnet_losses(fig, _pm_result(1))
    assert fig.axes[0].get_title() == "Magnet losses by harmonic"
    assert fig.axes[0].get_xticklabels()[0].get_text() == "0"


# ------------------------------------------------------------------------------------------- breakdown and plane layout
def test_breakdown_stacks_the_donut_in_a_narrow_figure():
    """A portrait figure puts the donut below the bars (full width) instead of a tiny one beside them."""
    parts = {"Stator Copper": 536.0, "Iron: Stator Teeth": 127.0, "Iron: Rotor": 3.0}
    for size, stacked in (((5.0, 6.3), True), ((9.0, 5.0), False)):
        fig = Figure(figsize=size, layout="constrained")
        plots.plot_breakdown(fig, parts, {}, "W", "Total", groups=plots.loss_groups(parts))
        fig.canvas.draw()
        b1, b2 = fig.axes[0].get_position(), fig.axes[1].get_position()
        assert (b2.y1 <= b1.y0 + 1e-6) == stacked and (b2.x0 >= b1.x1 - 1e-6) == (not stacked)


def test_operating_plane_colour_bar_below_a_wide_plane():
    """A plane wider than high (motor and generator angles) in a narrow figure: the colour bar below it."""
    src = inspect.getsource(plots.plot_operating_plane)
    assert '"location": "bottom"' in src and "current limit Î_max" in src


def test_loss_breakdown_names_in_title_case_and_stress_outlines():
    """The region / mechanism bars in Title Case like the total breakdown; the stress outlines are not
    hard black on the dark low-stress colours."""
    lo = SimpleNamespace(regions={"Stator teeth": 1.0, "Stator yoke": 2.0, "Rotor": 0.5},
                         components={"Hysteresis": 2.0, "Eddy current": 1.5}, total=3.5, magnets=None, sleeve=None,
                         wedges=None, speed_rpm=3000.0, frequency_hz=200.0)
    fig = Figure()
    plots.plot_loss_breakdown(fig, lo)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["Stator\nTeeth", "Stator\nYoke", "Rotor"]
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ["Hysteresis", "Eddy\nCurrent"]  # (two lines)
    assert 'colors="black"' not in inspect.getsource(plots.plot_mech_stress)


# ------------------------------------------------------------------------------------------------ export during a run
def test_no_export_while_an_analysis_runs(monkeypatch):
    """Stability: the exports are refused (a short message) while an analysis runs – no old results written, the
    progress line stays."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui import results_panel as rp

    panel = rp.ResultsPanel()
    shown, dialogs = [], []
    monkeypatch.setattr(rp.QMessageBox, "information", lambda *a, **k: shown.append(a[1]))
    monkeypatch.setattr(rp.QFileDialog, "getExistingDirectory", lambda *a, **k: dialogs.append(a) or "")
    monkeypatch.setattr(rp.QFileDialog, "getSaveFileName", lambda *a, **k: dialogs.append(a) or ("", ""))
    panel.study = SimpleNamespace()  # (results shown)
    panel.set_running(True)
    for export in (panel._export, panel._export_xlsx, panel._export_all, panel._export_figure):
        export()
    assert shown == ["Export CSV", "Export Excel", "Export All Plots", "Export Figure"] and not dialogs
    panel.set_running(False)
    monkeypatch.setattr(panel, "_export_tables", lambda _title: {})  # (a stand-in study: no tables)
    monkeypatch.setattr(panel, "_choose_tables", lambda _title, tables: tables)
    panel._export()
    assert len(shown) == 4 and len(dialogs) == 1  # (asks for the folder again)
    panel.deleteLater()


def test_eta_range_is_shared_by_the_map_views(monkeypatch):
    """The η range set in one efficiency-map view applies to every map (comparable) and to Export All."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui import results_panel as rp

    calls = []
    memory = {}
    draw = lambda fig, key, y, **kw: calls.append(kw.get("eta_range"))
    a, b = rp._MapView("A", memory, draw), rp._MapView("B", memory, draw)
    for v in (a, b):
        v.show()  # (a map view out of sight is drawn when it is shown)
        v.set_quantities({"eta": ("Efficiency η", "%")})
    a.eta_lo.setValue(85.0)
    a.eta_hi.setValue(96.5)
    a.eta_fixed.setChecked(True)
    assert memory["__eta_range"] == (85.0, 96.5) and calls[-1] == (85.0, 96.5)
    b.redraw()
    assert calls[-1] == (85.0, 96.5) and b.eta_fixed.isChecked()
    a.eta_fixed.setChecked(False)
    assert calls[-1] is None and "__eta_range" not in memory
    for v in (a, b):
        v.deleteLater()


def test_a_map_view_out_of_sight_is_drawn_when_it_is_shown():
    """A new result or setting does not plot the efficiency maps nobody sees (≈ 0.2 s in the window thread after a
    run): a hidden view is drawn – the same call – the next time it is shown."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui import results_panel as rp

    calls = []
    v = rp._MapView("A", {}, lambda fig, key, y, **kw: calls.append(key))
    v.set_quantities({"eta": ("Efficiency η", "%"), "p_loss": ("Losses", "W")})
    v.redraw()
    assert calls == []  # hidden: nothing plotted
    v.show()
    QtWidgets.QApplication.processEvents()
    assert calls == ["eta"]  # shown: drawn once
    v.redraw()
    assert calls == ["eta", "eta"]
    v.deleteLater()


def test_mtpa_angle_tooltip_and_limit_tooltip_name_i_max():
    """The GUI texts of the sweep and the electrical limit say Î_max."""
    from torqueforge.gui import results_panel as rp

    src = inspect.getsource(rp)
    assert "(at Î_max)" in src and "torque at Î_max up to the" in src
    assert "Current angle sweep at Î (" not in src and 'name = "Current angle sweep at Î_max (' in src


def test_snapshot_torques_without_rounding_noise():
    """The torque of a kept field is given to the resolution of the largest one – a no-load torque of
    −0.0047 Nm next to 250 Nm reads 0, not "-0.004715"."""
    from .test_field_snapshots import _keep

    fs = _keep([(0.0, 0.0, -0.004715), (0.0, 5.0, 249.87)])
    by = {s.label.split(":")[0]: s.label for s in fs.snapshots}
    assert by["No load"] == "No load: T = 0 Nm"
    assert any(t.endswith("T = 249.9 Nm") for t in by.values())
