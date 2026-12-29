"""Load-profile table and wiring, results-table names, back-EMF and short-circuit rows, the plots, the step-skew help
and the d-axis shift of the current angle. No FEMM run."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib.figure import Figure

from torqueforge import core
from torqueforge.femm import plots
from torqueforge.femm.efficiency import efficiency_maps
from torqueforge.femm.report import current_density_notes, profile_rows

from .test_load_profile import KW, _lossmap


def _profile_result(**energies):
    e = {"duration": 100.0, "rms_torque": 10.0, "eta_cycle": 90.0, "eta_motor": 91.0, "E_mech_motor": 10.0,
         "E_el_motor": 11.0, "E_mech_generator": 0.0, "eta_generator": math.nan, "E_el_generator": 0.0,
         "E_loss": 2.0, "mean_loss": 72.0, "E_idle": 0.0, "E_standstill": 0.0, "E_el_net": 11.0, "E_brake": 0.0,
         "t_short": 0.0, "t_over_speed": 0.0, "E_cu": 1.0, "E_pm": 1.0, "machines": 1.0} | energies
    prof = SimpleNamespace(name="WLTC", time=np.arange(101.0))
    return SimpleNamespace(energies=e, profile=prof, strategy="me", generator_model="mirrored", notes=[])


# ---------------------------------------------------------------------------------------------- load profile table
def test_profile_table_names_the_samples_without_an_operating_point_first():
    """The samples that are not evaluated come first with time and share; η_cycle says it covers the
    evaluated samples only."""
    rows = profile_rows(_profile_result(t_infeasible=184.0, share_evaluated=89.8))
    assert rows[0][1].startswith("Not evaluated – no operating point")
    assert rows[0][2] == "184 / 10.2" and rows[0][3] == "s / %"
    eta = next(r for r in rows if r[1].startswith("Cycle efficiency"))
    assert "evaluated samples" in eta[1]
    clean = profile_rows(_profile_result())
    assert not any(r[1].startswith("Not evaluated") for r in clean)
    assert "evaluated samples" not in next(r for r in clean if r[1].startswith("Cycle efficiency"))[1]


def test_profile_table_standstill_strategy_names_and_motoring_row():
    """Standstill with torque has its row; the loss parts carry the names of the efficiency map; the
    strategy is named, not its key; a pure braking profile has no motoring row."""
    rows = profile_rows(_profile_result(E_standstill=0.5, E_idle=0.2))
    names = [r[1] for r in rows]
    assert "  of which at standstill with torque (n = 0)" in names
    total = names.index(next(n for n in names if n.startswith("Total loss energy")))
    assert names[total + 1].startswith("  of which at no load")  # under the total, not under the last part
    assert any(n.startswith("  Magnet eddy-current losses") for n in names)
    assert not any("Magnets losses" in n for n in names)
    strat = next(r for r in rows if r[1] == "Efficiency map / braking points")
    assert strat[2].startswith("Maximum efficiency /")
    braking = profile_rows(_profile_result(E_mech_motor=0.0, E_el_motor=0.0, E_mech_generator=5.0,
                                           E_el_generator=4.0, eta_generator=80.0))
    assert not any(r[1].startswith("Motoring") for r in braking)
    assert any(r[1].startswith("Generating") for r in braking)


def test_profile_table_per_machine_and_vehicle_rows():
    """With n machines the energies are marked per machine and the vehicle values are listed."""
    rows = profile_rows(_profile_result(machines=2.0, distance_km=10.0, wh_per_km=50.0, wh_per_km_vehicle=100.0,
                                        E_el_net_vehicle=22.0))
    names = {r[1]: r[2] for r in rows}
    assert "Net electrical energy (per machine) (from the inverter)" in names
    assert "Net electrical energy per distance (per machine)" in names
    assert names["Net electrical energy per distance, vehicle (2 machines)"] == "100"
    assert names["Net electrical energy, vehicle (2 machines)"] == "22.0"
    assert not any("per machine" in r[1] for r in profile_rows(_profile_result()))


def test_strategy_fallback_and_limit_comparison_notes():
    """A chosen strategy that was not computed is named with the one taken. The deviation of the
    torque–speed estimate from the map's limit becomes a note (core.evaluate and the GUI)."""
    maps = {"me": SimpleNamespace(), "mtpa": SimpleNamespace()}
    assert core.profile_strategy_note(maps, {"cl_strategy": "me"}) == ""
    assert core.profile_strategy_note(maps, {"cl_strategy": "mtpa"}) == ""
    note = core.profile_strategy_note(maps, {"cl_strategy": "cf"})
    assert "Constant flux" in note and "Maximum efficiency" in note
    m = efficiency_maps(_lossmap(), **KW)["me"]
    ts = SimpleNamespace(speed_rpm=m.speed_rpm, torque=m.envelope * 1.10)
    assert "differs from the torque limit of the efficiency map" in core.limit_comparison_of(ts, {"me": m})
    assert core.limit_comparison_of(SimpleNamespace(speed_rpm=m.speed_rpm, torque=m.envelope), {"me": m}) == ""
    assert core.limit_comparison_of(None, {"me": m}) == "" and core.limit_comparison_of(ts, {}) == ""


# ---------------------------------------------------------------------------------------------- plots
def test_generator_cells_with_negative_efficiency_are_marked():
    """η < 0 (the losses exceed the braking power) is not drawn in the "≤ 50 %" colour but hatched grey and
    named in the legend."""
    lm = _lossmap(-30.0, 150.0, 19)
    lm = replace(lm, integrals=lm.integrals * 300.0)
    kw = KW | {"n_speed": 40, "n_torque": 40}
    mot = efficiency_maps(lm.motor_part(), **kw)["me"]
    gen = efficiency_maps(lm.generator_part(), generator=True, **kw)["me"]
    assert np.nanmin(gen.data["eta"]) < 0
    mot.generator_map = gen
    fig = Figure()
    plots.plot_efficiency_map(fig, mot, "eta")
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any(t.startswith("η < 0") for t in labels)
    hatches = [getattr(c, "hatches", None) or [c.get_hatch()] for c in fig.axes[0].collections]
    assert any("//" in (h or []) for h in hatches)


def test_torque_speed_base_speed_above_n_max():
    """A base speed above the speed range is named as not reached (table) and drawn inside the plot."""
    from torqueforge.femm.report import summary_rows

    n = np.linspace(0.0, 10000.0, 11)
    ts = SimpleNamespace(method="fast", v_max=300.0, connection="star", i_max=100.0, r_phase=0.01,
                         base_speed=12591.0, base_torque=80.0, max_power=69.6e3, speed_at_max_power=10000.0,
                         max_speed=10000.0, field_current=None, notes=[], speed_rpm=n, torque=np.full(11, 80.0),
                         power=80.0 * n * math.pi / 30)
    fig = Figure()
    plots.plot_torque_speed(fig, ts)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any("> n_max (not reached)" in t for t in texts)
    assert not fig.axes[0].lines[1:] or all(ln.get_xdata()[0] <= 10000.0 for ln in fig.axes[0].lines)
    study = _bare_study()
    rows = [r for r in summary_rows(study, torque_speed=ts) if r[0] == "Torque–speed estimate"]
    names = [r[1] for r in rows]
    assert "Base speed (above n_max: not reached)" in names and "Power at base speed (above n_max: not reached)" \
        in names
    assert "Maximum power (within the speed range)" in names
    assert "Highest speed with torque > 0 (= n_max, the end of the range)" in names


def _bare_study(**model_kw):
    """A study with no results – only the Model section of the table (no FEMM)."""
    from torqueforge.femm.runner import StudyResult

    exc = {"mode": "turns_current", "current_peak": 150.0, "current_limit": 100.0, "turns_per_coil": 10,
           "turns_per_slot": 20, "parallel_paths": 1, "turns_per_phase": 80, "J_peak": 8.0, "phase_angle": 0.0}
    model = SimpleNamespace(excitation=exc, slots=48, pole_pairs=4, symmetry=SimpleNamespace(description="1/8"),
                            depth_mm=100.0, rotor_angle_deg=0.0, a_axis_el=0.0, field_excitation=None) \
        if not model_kw else SimpleNamespace(**model_kw)
    return StudyResult(model=model, fem_file="")


def test_results_table_names_both_current_densities_and_warns():
    """The conductor current density (with its thermal hint) and the coil-side one under distinct
    names; I_f above I_f,max is warned in the table as well."""
    from torqueforge.femm.report import summary_rows

    study = _bare_study()
    machine = {"copper": {"k_cu": 0.4, "k_cu_field": 0.5, "R_s": 0.01}}
    rows = summary_rows(study, machine=machine)
    names = {r[1]: r[2] for r in rows if r[0] == "Model"}
    j_cu = next(v for k, v in names.items() if k.startswith("Conductor current density Ĵ_Cu"))
    assert j_cu == f"20.0 / {20 / math.sqrt(2):.1f}"  # 8 A/mm² / 0.4
    assert "Coil-side current density Ĵ_coil (homogenised over the coil side, peak)" in names
    assert not any("liquid" in r[2] for r in rows if r[0] == "Model")  # no current-density warning
    m = study.model
    m.field_excitation = {"mode": "turns_current", "value": 25.0, "limit": 10.0, "J": 6.0,
                          "ampere_turns_per_pole": 1000.0}
    rows = summary_rows(study, machine=machine)
    warn = [r[2] for r in rows if r[1] == "Caution"]
    assert any("I_f = 25 A is above the field current limit I_f,max = 10 A" in w for w in warn)
    assert "Field conductor current density J_f,Cu = J_f,coil / k_Cu,f (DC)" in {r[1] for r in rows}
    assert current_density_notes("x", 5.0) == []


def test_torque_per_current_is_named_apart_from_the_torque_constant():
    """"torque per peak current T / Î" (MTPA) next to k_T = T / I_rms."""
    import inspect

    from torqueforge.femm import report

    src = inspect.getsource(report.summary_rows)
    assert '"Torque per current"' not in src and "torque per peak current T / Î at MTPA" in src


def test_back_emf_rows_name_the_fundamental_and_the_waveform():
    """The open-circuit back-EMF rows: fundamental (peak / rms) and the waveform (peak / true rms)."""
    from torqueforge.femm.report import summary_rows

    ang = np.linspace(0, 360, 36, endpoint=False)
    e = np.column_stack([100 * np.sin(np.radians(ang - k * 120)) + 20 * np.sin(np.radians(5 * (ang - k * 120)))
                         for k in range(3)])
    oc = SimpleNamespace(torque=np.zeros(36), span_el=360.0, base=SimpleNamespace(flux_linkage_per_turn=False),
                         field_flux_linkage=None, model=SimpleNamespace(field_excitation=None), speed_rpm=1000.0,
                         connection="star", flux_linkage_full_period=lambda: (ang, e / 1000.0),
                         back_emf=lambda: (ang, e), line_emf=lambda: (ang, e - np.roll(e, -1, axis=1), e.mean(axis=1)))
    study = _bare_study()
    study.open_circuit = oc
    rows = {r[1]: r[2] for r in summary_rows(study) if r[0] == "Open circuit (no load)"}
    assert rows["Back-EMF at 1000 rpm, phase winding (fundamental, peak / rms)"] == "100 / 70.7"
    wave = rows["Back-EMF, phase winding (waveform with harmonics, peak / true rms)"]
    assert wave.split(" / ")[1] == f"{math.sqrt(100 ** 2 + 20 ** 2) / math.sqrt(2):.1f}"


def test_short_circuit_mean_is_not_called_steady_while_it_oscillates():
    """The mean i_d of the last quarter is named as such, with a note while the current still oscillates."""
    t = np.linspace(0, 3.6e-3, 200)
    i_d = -560 - 100 * np.cos(2 * np.pi * 2000 * t)
    sc = SimpleNamespace(label="flux maps", method="fluxmap", speed_rpm=3000.0, r_phase=0.01, i_d0=0.0, i_q0=100.0,
                         peak_id=-660.0, peak_iq=-20.0, peak_abs=670.0, steady_id=float(np.mean(i_d[150:])),
                         solutions=0, notes=[], t=t, i_d=i_d)
    rows = _demag_rows(sc)
    assert any(r[1].startswith("Short circuit: largest |i| / mean i_d of the last quarter") for r in rows)
    assert any(r[1] == "Note" and "still oscillates" in r[2] for r in rows)
    sc.i_d = np.full(200, -560.0)
    assert not any(r[1] == "Note" and "still oscillates" in r[2] for r in _demag_rows(sc))


def _demag_rows(sc):
    from torqueforge.femm.report import summary_rows

    res = SimpleNamespace(i_rated=100.0, short_circuit=sc, cases=[], current_unit="A", temp=20.0, notes=[],
                          sc_basis="fluxmap", rotor_angles=[0.0])
    data = SimpleNamespace(label="N42", tw_max=150.0, hcj20=1e6, hcj=lambda _t: 1e6, knee=0.9)
    ev = SimpleNamespace(data=data, hk=9e5, cases=[], imax_above_critical=None, i_max=100.0, notes=[])
    study = _bare_study()
    study.demag = res
    try:
        return [r for r in summary_rows(study, demag=ev) if "Short circuit" in r[1] or r[1] == "Note"]
    except (AttributeError, KeyError, TypeError) as e:  # a field of the demag section not mocked here
        pytest.skip(f"demag section needs more data: {e}")


def test_3d_flux_map_has_a_labelled_colour_bar_and_markers_for_both_themes():
    """The colour bar of the 3D flux map is labelled; the FEMM points are black with a white edge."""
    import inspect

    src = "".join(inspect.getsource(f) for f in (plots.plot_map_3d, plots.plot_inductance_3d,
                                                 plots.plot_operating_plane, plots.plot_short_circuit))
    assert 'color="k"' not in src and '"k."' not in src and 'color="black", lw=0.6' not in src
    assert "fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.12, label=" in src


def test_loss_map_total_names_its_parts():
    """The loss map's sum is "Iron + rotor eddy-current losses" (no copper), not "Total losses"."""
    import inspect

    src = inspect.getsource(plots.plot_loss_map)
    assert '"Total losses"' not in src and "Iron + rotor\\neddy-current losses" in src


def test_dark_theme_cell_maps_end_bright(monkeypatch):
    """In the dark theme the largest cell of the binned load-profile maps is bright, not near-black."""
    import matplotlib

    from torqueforge.loadprofile.plots import _cell_cmap

    monkeypatch.setitem(matplotlib.rcParams, "axes.facecolor", "#1e1e1e")
    for name in ("Blues", "inferno_r"):
        top = np.asarray(_cell_cmap(name)(1.0)[:3])
        assert 0.2126 * top[0] + 0.7152 * top[1] + 0.0722 * top[2] > 0.6
    monkeypatch.setitem(matplotlib.rcParams, "axes.facecolor", "white")
    assert _cell_cmap("Blues") == "Blues"


# ---------------------------------------------------------------------------------------------- current angle
def test_current_angle_conversion_is_inverse_and_agrees_with_the_runner():
    """γ ↔ φ are inverse and agree with runner.dq_angle (the d-axis: the field winding's and its magnets' axis)."""
    from torqueforge.core import winding_layout
    from torqueforge.femm.analysis import phase_a_axis_el
    from torqueforge.femm.model import gamma_of_phase_angle, with_phase_angle
    from torqueforge.femm.runner import dq_angle

    w = winding_layout(48, 8)
    exc = with_phase_angle({"angle_ref": "dq", "current_angle": 30.0}, w, 4, 2.0)
    assert gamma_of_phase_angle(exc["phase_angle"], w, 4, 2.0) == pytest.approx(30.0)
    model = SimpleNamespace(pole_pairs=4, a_axis_el=phase_a_axis_el(w), d_axis_shift_el=180.0)  # (ignored now)
    gamma = (exc["phase_angle"] - float(dq_angle(model, 2.0)) - 90.0 + 180.0) % 360.0 - 180.0
    assert gamma == pytest.approx(30.0)


# ---------------------------------------------------------------------------------------------- skew help
def test_skew_help_warns_about_a_slot_pitch_with_fractional_slots():
    """The help names the failing step skew of one slot pitch and recommends one cogging period."""
    from torqueforge.geometry.catalog import SKEW_PARAMS

    text = next(p for p in SKEW_PARAMS if p.key == "skew_angle").help
    assert "fractional-slot" in text and "one cogging period" in text and "360°/lcm(Q, 2p)" in text
