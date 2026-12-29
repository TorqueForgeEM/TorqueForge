"""Load profiles (drive cycles with the longitudinal vehicle model, duty types, import / export), the generator
operation of the efficiency map and the losses along a profile."""

import math
import os
import warnings
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from torqueforge import loadprofile as L
from torqueforge.api import Model
from torqueforge.femm.efficiency import efficiency_maps
from torqueforge.femm.settings import analysis_plan, default_values

from .test_efficiency import CORE, _linear_lossmap

VEHICLE = default_values(L.LOAD_PROFILE_PARAMS) | {"lp_on": True}


# ------------------------------------------------------------------------------------------------ drive cycles
@pytest.mark.parametrize("key,km,duration,source", [
    ("udds", 11.99, 1369, "epa.gov"), ("ftp75", 17.77, 1874, "epa.gov"), ("hwfet", 16.51, 765, "epa.gov"),
    ("us06", 12.89, 600, "epa.gov"), ("nedc", 10.93, 1180, "epa.gov"),
    # WLTP (GTR No. 15: 23.27 / 23.19 / 22.65 / 11.43 km) and Artemis CADC (4.87 / 17.27 / 28.74 / 29.55 km)
    ("wltc3b", 23.27, 1800, "GTR No. 15"), ("wltc3a", 23.19, 1800, "GTR No. 15"), ("wltc2", 22.65, 1800, "GTR No. 15"),
    ("wltc1", 11.43, 1611, "GTR No. 15"), ("artemis_urban", 4.87, 993, "ARTEMIS"),
    ("artemis_rural", 17.27, 1082, "ARTEMIS"), ("artemis_mw130", 28.74, 1068, "ARTEMIS"),
    ("artemis_mw150", 29.55, 1068, "ARTEMIS")])
def test_standard_cycles(key, km, duration, source):
    c = L.read_cycle(key)
    assert c.duration == duration and c.distance_km == pytest.approx(km, abs=0.01)
    assert np.all(np.diff(c.time) > 0) and c.speed_kmh.min() >= 0 and source in c.source
    assert set(L.CYCLES) == {os.path.splitext(f)[0] for f in os.listdir(L.CYCLE_DIR) if f.endswith(".csv")}


def test_cycle_import_export_and_units(tmp_path):
    c = L.read_cycle("nedc")
    p = tmp_path / "c.csv"
    L.write_cycle(str(p), c)
    back = L.read_cycle(str(p))
    assert back.name == c.name and np.allclose(back.speed_kmh, c.speed_kmh, atol=1e-3)
    (tmp_path / "mph.txt").write_text("t\tspeed mph\n0\t0\n10\t10\n20\t0\n")
    assert L.read_cycle(str(tmp_path / "mph.txt")).speed_kmh.max() == pytest.approx(16.09344)
    r = c.resampled(0.5, repeat=2)
    assert r.time[-1] == pytest.approx(2 * c.duration) and np.diff(r.time).max() == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ vehicle model
def test_vehicle_model_forces_and_machine_torque():
    t = np.arange(0.0, 41.0)
    v = np.r_[np.linspace(0, 72, 21), np.full(20, 72.0)]  # 0 → 72 km/h in 20 s (1 m/s²), then constant
    cyc = L.DriveCycle("test", t, v)
    vals = VEHICLE | {"lp_mass": 1000.0, "lp_lambda": 0.05, "lp_ratio": 10.0, "lp_wheel": 0.3, "lp_eta_gear": 0.95}
    prof = L.vehicle_profile(cyc, vals, inertia=0.0)
    f_road = 1000 * 9.81 * vals["lp_cr"] + 0.5 * vals["lp_rho"] * vals["lp_cw"] * vals["lp_area"] * 20.0**2
    assert prof.torque[-1] == pytest.approx(f_road * 0.3 / (10 * 0.95))  # constant speed: road load
    assert prof.speed_rpm[-1] == pytest.approx(20.0 / 0.3 * 10 * 30 / math.pi)
    k = 10  # accelerating: m(1 + λ)a on top
    f = prof.forces["inertia"][k] + prof.forces["rolling"][k] + prof.forces["aerodynamic"][k]
    assert prof.forces["inertia"][k] == pytest.approx(1000 * 1.05 * 1.0)
    assert prof.torque[k] == pytest.approx(f * 0.3 / (10 * 0.95))
    # the machine rotor in λ: n·J·i²/(m·r²)
    assert L.rotating_mass_factor(vals, 0.05) == pytest.approx(0.05 + 0.05 * 100 / (1000 * 0.09))


def test_braking_torque_and_two_machines():
    t = np.arange(0.0, 11.0)
    cyc = L.DriveCycle("brake", t, np.linspace(50, 0, 11))
    one = L.vehicle_profile(cyc, VEHICLE)
    two = L.vehicle_profile(cyc, VEHICLE | {"lp_machines": 2})
    assert one.torque[3] < 0 and two.torque[3] == pytest.approx(one.torque[3] / 2)
    assert one.forces["rolling"][-1] == 0.0  # at rest: no rolling resistance


@pytest.mark.parametrize("kind", ["S1", "S2", "S3", "S6"])
def test_duty_types(kind):
    vals = VEHICLE | {"lp_source": "duty", "lp_duty": kind, "lp_speed": 2000.0, "lp_torque": 50.0,
                      "lp_duration": 100.0, "lp_on_time": 60.0, "lp_rest": 40.0, "lp_period": 100.0,
                      "lp_ratio_on": 25.0, "lp_periods": 2}
    p = L.duty_profile(vals)
    loaded = p.torque > 0
    share = {"S1": 1.0, "S2": 0.6, "S3": 0.25, "S6": 0.25}[kind]
    assert float(np.sum(p.dt[loaded])) / p.duration == pytest.approx(share, rel=1e-12)  # exact
    idle_speed = p.speed_rpm[~loaded]
    if kind == "S6":  # running without load in between
        assert np.all(idle_speed == 2000.0)
    elif kind in ("S2", "S3"):  # at rest
        assert np.all(idle_speed == 0.0)


@pytest.mark.parametrize("dt", [1.0, 7.0, 60.0])
def test_duty_types_are_exact_whatever_the_time_step(dt):
    """The segment boundaries are the samples – the durations entered, and a long duty is a few points."""
    vals = VEHICLE | {"lp_source": "duty", "lp_speed": 1500.0, "lp_torque": 40.0, "lp_dt": dt}
    s3 = L.duty_profile(vals | {"lp_duty": "S3", "lp_period": 10.0, "lp_ratio_on": 25.0, "lp_periods": 3})
    assert s3.duration == pytest.approx(30.0) and float(np.sum(s3.dt[s3.torque > 0])) == pytest.approx(7.5)
    s1 = L.duty_profile(vals | {"lp_duty": "S1", "lp_duration": 30.0})
    assert s1.duration == 30.0 and len(s1.time) == 2
    long = L.duty_profile(vals | {"lp_duty": "S1", "lp_duration": 1e7})
    assert len(long.time) == 2 and long.duration == 1e7
    s6 = L.duty_profile(vals | {"lp_duty": "S6", "lp_period": 1e6, "lp_periods": 1000})
    assert len(s6.time) == 4000 and s6.duration == pytest.approx(1e9)


def test_profile_import_export(tmp_path):
    p = L.duty_profile(VEHICLE | {"lp_duty": "S3", "lp_periods": 1})
    path = str(tmp_path / "p.csv")
    L.write_profile(path, p)
    back = L.read_profile(path)  # the steps (two samples at one time) come back as they were
    assert np.array_equal(back.time, p.time) and np.array_equal(back.torque, p.torque)
    assert np.array_equal(back.speed_rpm, p.speed_rpm)
    assert len(L.resample_profile(back, 2.0).time) == int(p.duration / 2) + 1


# ------------------------------------------------------------------------------------------------ generator map
def _lossmap(g_min=-30.0, g_max=90.0, ng=13, i_max=300.0):
    lm = _linear_lossmap(s_iron=(1e-3, 1e-6, 0.0), i_max=i_max, ng=ng)
    psi_pm, ld, lq, p = 0.1, 2e-3, 5e-3, 4
    gam = np.linspace(g_min, g_max, ng)
    ii, gg = np.meshgrid(lm.currents, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psd, psq = psi_pm + ld * dd, lq * qq
    integ = np.zeros((1, len(lm.currents), ng, 3, 3))
    integ[..., 0, :] = (1e-3, 1e-6, 0.0)
    return replace(lm, gammas=gam, torque=(1.5 * p * (psd * qq - psq * dd))[None], psi_d=psd[None], psi_q=psq[None],
                   torque_ripple=np.zeros((1, len(lm.currents), ng)), integrals=integ)


KW = {"u_dc": 400.0, "r_phase": 0.05, "field_coefficient": 0.0, "core": CORE, "n_max": 12000, "strategies": ("me",),
      "n_speed": 30, "n_torque": 30}


def test_generator_part_is_the_mirror_of_a_symmetric_machine():
    full, motor = _lossmap(-30, 210, 25), _lossmap(-30, 90, 13)
    assert full.has_generator and not motor.has_generator
    gen = full.generator_part()
    assert np.allclose(gen.gammas, motor.gammas)
    assert np.allclose(gen.torque, motor.torque) and np.allclose(gen.psi_q, motor.psi_q)
    assert np.allclose(full.motor_part().torque, motor.torque)
    assert motor.generator_part() is motor  # no generator points: the motor operation mirrored


def test_generator_efficiency_map():
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    assert g.generator and np.all(g.envelope >= m.envelope - 1e-6)  # R lowers the terminal voltage
    assert g.envelope[-1] > m.envelope[-1]
    t, j = next(zip(*np.nonzero(np.isfinite(g.data["eta"]) & (g.data["p_mech"] < -1.0)), strict=False))
    loss, pm = g.data["p_loss"][t, j], -g.data["p_mech"][t, j] * 1e3
    assert g.data["eta"][t, j] == pytest.approx(100 * (pm - loss) / pm)  # η = P_el / P_mech
    assert g.data["i_q"][t, j] < 0 and g.data["gamma"][t, j] > 90 and g.data["p_in"][t, j] < 0


# ------------------------------------------------------------------------------------------------ losses along it
def test_profile_losses_energy_balance():
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    r = L.evaluate(prof, m, g, "mirror")
    e = r.energies
    assert e["E_el_net"] == pytest.approx(float(np.sum(prof.dt * r.p_mech)) / 3600 + e["E_loss"], rel=1e-9)
    assert e["E_loss"] == pytest.approx(sum(e[f"E_{k[2:]}"] for k in L.LOSS_KEYS if k != "p_loss"), rel=1e-9)
    assert 80 < e["eta_cycle"] < 100 and e["distance_km"] == pytest.approx(11.99, abs=0.01)
    assert np.all(r.losses["p_loss"] >= 0) and np.all(r.p_brake >= 0)


def test_braking_beyond_the_generator_limit_goes_to_the_brake():
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    big = float(g.envelope[0]) * 2
    prof = L.LoadProfile("hard brake", np.arange(5.0), np.full(5, 1000.0), np.full(5, -big))
    r = L.evaluate(prof, m, g)
    assert np.all(r.torque < 0) and np.all(r.p_brake > 0) and r.energies["E_brake"] > 0
    prof2 = replace(prof, torque=np.full(5, big))
    r2 = L.evaluate(prof2, m, g)
    assert r2.short.all() and r2.energies["t_short"] > 0


# ------------------------------------------------------------------------------------------------ inputs, API
def test_api_and_script(tmp_path):
    m = Model("ipmsm_v").set_load_profile(load_profile=True, drive_cycle="hwfet", gear_ratio=7.5)
    prof = m.load_profile()
    assert prof.name.startswith("HWFET") and prof.distance_km == pytest.approx(16.51, abs=0.01)
    path = str(tmp_path / "lp.csv")
    m.export_load_profile(path)
    m.import_load_profile(path)
    assert m.inputs["load_profile"]["lp_source"] == "import" and len(m.load_profile().time) == len(prof.time)
    from torqueforge.scripting import python_script

    script = python_script(m.inputs)
    assert "set_load_profile(" in script and "import_load_profile(" in script
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = Model.from_inputs(m.inputs)
    assert back.inputs["load_data"]["profile"]["torque"] == m.inputs["load_data"]["profile"]["torque"]


def test_plan_generator_points_and_preset_angle_step():
    fast = analysis_plan({"run_effmap": True})
    assert fast["em_gammas"][0] == -30.0 and np.allclose(np.diff(fast["em_gammas"]), 15.0)  # the preset step
    gen = analysis_plan({"run_effmap": True, "em_operation": "both"})
    assert gen["em_gammas"][-1] == 210.0 and gen["em_points"] == 5 * 17 + 1 and fast["em_points"] == 5 * 9 + 1


def test_show_load_profile_and_drive_cycle_plots():
    from matplotlib.figure import Figure

    from torqueforge.loadprofile.plots import plot_drive_cycle, plot_profile_map

    prof = L.profile_of(VEHICLE | {"lp_cycle": "us06"}, None, inertia=0.0)
    fig = Figure()
    n_max = 0.8 * float(prof.speed_rpm.max())
    plot_profile_map(fig, prof, n_max, (np.linspace(0, n_max, 5), np.full(5, 150.0)))
    ax = fig.axes[0]
    assert any("exceeded" in t.get_text() for t in ax.get_legend().get_texts())  # n_max below the profile
    fig = Figure()
    plot_drive_cycle(fig, prof)
    assert "12.89 km" in fig.axes[0].get_title() and len(fig.axes) == 2


def test_electrical_limit_of_the_profile():
    """The electrical limit as in the torque–speed graph: torque at Î, then S = 3/2·Û·Î over ω – motoring and
    braking alike; the samples beyond it and the time spent there."""
    prof = L.LoadProfile("p", np.arange(4.0), np.array([0.0, 1000.0, 3000.0, 3000.0]),
                         np.array([120.0, 80.0, 40.0, -40.0]))
    s_max = 10e3  # 10 kW: 95.5 Nm at 1000 rpm, 31.8 Nm at 3000 rpm
    lim = L.electrical_limit_torque(prof.speed_rpm, s_max, 100.0)
    assert lim[0] == 100.0 and lim[2] == pytest.approx(s_max / (3000 * math.pi / 30))
    chk = L.electrical_check(prof, s_max, 100.0)
    assert chk["mask"].tolist() == [True, False, True, True]  # 120 Nm > T(Î); 40 Nm > 31.8 Nm (also braking)
    assert chk["time"] == pytest.approx(0.5 + 1.0 + 0.5) and chk["p_peak"] == pytest.approx(40 * 3000 * math.pi / 30)
    assert L.electrical_check(prof, s_max)["mask"].tolist() == [False, False, True, True]  # without T(Î): power only


def test_drive_cycle_losses_take_the_chosen_map():
    from types import SimpleNamespace

    from torqueforge import core

    maps = {"mtpa": SimpleNamespace(generator_map="gen mtpa"), "me": SimpleNamespace(generator_map="gen me")}
    for want, got in (("mtpa", "mtpa"), ("me", "me"), ("cf", "me")):  # cf not computed: ME
        motor, gen, _ = core.profile_maps(maps, None, {"cl_strategy": want}, {}, {}, "star")
        assert motor is maps[got] and gen == f"gen {got}"


def test_any_map_quantity_along_the_profile_in_stacked_plots():
    from matplotlib.figure import Figure

    from torqueforge.loadprofile.plots import default_stack, plot_profile_stack

    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    res = L.evaluate(prof, m, g, "mirror")
    qs = L.series_quantities(prof, res)
    assert {"vehicle_speed", "speed", "torque", "eta", "p_loss", "i_d", "voltage", "power_factor"} <= set(qs)
    assert "eta" not in L.series_quantities(prof)  # without the losses: the profile itself only
    i_d = L.profile_series(prof, res, "i_d")
    moving = np.abs(res.torque) > 1.0
    assert np.isfinite(i_d[moving]).all() and np.allclose(L.profile_series(prof, res, "p_loss"), res.losses["p_loss"])
    assert np.allclose(L.profile_series(prof, res, "p_in"), res.p_el / 1e3)
    eta = L.profile_series(prof, res, "eta")
    assert np.all(eta[np.isfinite(eta)] >= 0)  # light braking (losses above the braking power): no efficiency
    fig = Figure()
    plot_profile_stack(fig, prof, res, [["speed"], ["torque", "current"], ["eta", "p_loss", "p_cu"]])
    assert len([ax for ax in fig.axes if ax.get_xlabel() or ax.get_title() or ax.get_ylabel()]) >= 3
    assert len(fig.axes) == 5  # three plots, two of them with a right axis (second unit)
    assert default_stack(prof) == [["speed"], ["torque"]]


def test_export_of_every_plotted_quantity_and_a_choice_of_them(tmp_path):
    import csv

    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    res = L.evaluate(prof, m, g, "mirror")
    qs = L.export_quantities(prof, res)
    assert set(L.series_quantities(prof, res)) <= set(qs)  # everything the stacked plots offer …
    assert {"acceleration", "e_loss", "evaluated"} <= set(qs)  # … and the drive-cycle and loss-energy plots
    assert set(L.export_quantities(prof)) == {"vehicle_speed", "acceleration", "f_inertia", "f_rolling",
                                              "f_aerodynamic", "f_gradient", "f_wheel", "p_wheel", "t_wheel", "speed",
                                              "torque", "p_shaft"}
    # the driving resistances add up to the wheel force; wheel torque / machines / ratio / η: the machine torque
    f = L.export_series(prof, None, "f_wheel")
    assert np.allclose(f, sum(prof.forces.values()))
    t_w = L.export_series(prof, None, "t_wheel")
    i, eta = 8.0, float(VEHICLE.get("lp_eta_gear", 0.97))
    assert np.allclose(np.where(t_w >= 0, t_w / (i * eta), t_w * eta / i) / prof.machines, prof.torque)
    assert L.vehicle_rows(L.duty_profile({"lp_duty": "S1", "lp_speed": 1000, "lp_torque": 10,
                                          "lp_duration": 60})) == []
    path = str(tmp_path / "all.csv")
    L.write_profile(path, prof, res, list(qs))
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(line for line in fh if not line.startswith("#")))
    assert len(rows[0]) == len(qs) + 1 and rows[0][:2] == ["time_s", "vehicle_speed_km_h"]
    assert len(rows) == len(prof.time) + 1 and len(set(rows[0])) == len(rows[0])
    col = rows[0].index("p_loss_W")
    got = np.array([float(r[col]) if r[col] else np.nan for r in rows[1:]])
    assert np.allclose(got, res.losses["p_loss"], equal_nan=True)
    acc = np.array([float(r[rows[0].index("acceleration_m_s2")]) for r in rows[1:]])
    assert np.allclose(acc, np.gradient(prof.vehicle_speed_kmh / 3.6, prof.time))
    # a choice: speed and torque only – read back as a load profile
    path = str(tmp_path / "two.csv")
    L.write_profile(path, prof, res, ["speed", "torque_demand"])
    back = L.read_profile(path)
    assert np.allclose(back.speed_rpm, prof.speed_rpm) and np.allclose(back.torque, prof.torque)
    with pytest.raises(KeyError):
        L.write_profile(path, prof, None, ["eta"])


def test_results_export_holds_every_load_profile_quantity_and_a_choice_by_analysis():
    from torqueforge.femm.report import (
        Table,
        export_groups,
        load_profile_table,
        select_tables,
        table_group,
    )

    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    res = L.evaluate(prof, m, g, "mirror")
    t = load_profile_table(res)
    assert len(t.header) == len(L.export_quantities(prof, res)) + 1 and len(t.rows) == len(prof.time)
    assert {"time_s", "vehicle_speed_km_h", "acceleration_m_s2", "f_rolling_N", "f_wheel_N", "t_wheel_Nm",
            "eta_pct", "p_loss_W", "e_loss_Wh", "power_factor"} <= set(t.header)
    vehicle = {n: v for n, v, _u in L.vehicle_rows(prof)}
    assert vehicle["Gear ratio i (machine / wheel speed)"] == 8.0 and vehicle["Drive cycle"] == prof.name
    assert table_group("load_profile_vehicle") == "load_profile"
    names = ["summary", "rotation", "rotation_period", "flux_density_period_open_circuit", "flux_map", "mtpa",
             "torque_speed", "loss_map_coefficients", "efficiency_map_me_generator_limit", "load_profile",
             "short_circuit_map", "demagnetisation_temperature", "magnet_losses"]
    assert [table_group(n) for n in names] == ["summary", "rotation", "rotation", "open_circuit", "fluxmap",
                                               "fluxmap", "torque_speed", "effmap", "effmap", "load_profile", "demag",
                                               "demag", "losses"]
    tables = [Table(n, ["x"], [[1.0]]) for n in names[:-4]] + [t]
    assert [k for k, _, _ in export_groups(tables)] == ["summary", "rotation", "open_circuit", "fluxmap",
                                                        "torque_speed", "effmap", "load_profile"]
    got = select_tables(tables, ["rotation", "load_profile"], res, ["speed", "eta"])
    assert [x.name for x in got] == ["rotation", "rotation_period", "load_profile"]
    assert got[-1].header == ["time_s", "speed_rpm", "eta_pct"]
    assert select_tables(tables) == tables
    with pytest.raises(ValueError):
        select_tables(tables, ["nonsense"])
    # more quantities along the profile from another analysis (e.g. temperatures): last, choosable as the others
    extra = {"T_winding": ("Winding temperature", "°C", np.linspace(40.0, 90.0, len(prof.time))),
             "short": ("Wrong length", "-", np.zeros(3))}
    t = load_profile_table(res, extra=extra)
    assert t.header[-1] == "T_winding_degC" and "short" not in t.header and t.rows[-1][-1] == 90.0
    got = select_tables([t], ["load_profile"], res, ["speed", "T_winding"], extra)
    assert got[0].header == ["time_s", "speed_rpm", "T_winding_degC"]


def test_results_export_dialog_ticks_analyses_and_profile_quantities():
    from PySide6 import QtCore, QtWidgets

    from torqueforge.gui.results_export_dialog import ResultsExportDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    qs = L.export_quantities(prof)
    groups = [("summary", "Summary table", ["summary"]), ("load_profile", "Drive-Cycle Losses", ["load_profile"])]
    dlg = ResultsExportDialog("Export CSV", groups, qs, ["load_profile"], ["torque", "speed"])
    assert dlg.selected() == ["load_profile"] and dlg.selected_quantities() == ["speed", "torque"]
    dlg._set(["load_profile"], False)
    assert not dlg.q_box.isEnabled()  # the quantities only with the load profile
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled()  # nothing to export
    dlg._set(["summary"], True)
    dlg._set_q(list(qs), True)
    assert dlg.selected() == ["summary"] and dlg.selected_quantities() == list(qs)
    plain = ResultsExportDialog("Export CSV", groups[:1])
    assert plain.selected_quantities() is None
    for d in (dlg, plain):  # (a dialog without a parent left to the end of Python outlives Qt: a crash at the exit)
        d.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_profile_overlay_marks_the_maximum_speed():
    from matplotlib.figure import Figure

    from torqueforge.loadprofile.plots import overlay_profile

    prof = L.LoadProfile("p", np.arange(3.0), np.array([1000.0, 5000.0, 9000.0]), np.array([10.0, 20.0, 5.0]))
    for n_max, red in ((8000.0, True), (10000.0, False)):
        ax = Figure().add_subplot()
        overlay_profile(ax, prof, n_max=n_max)
        line = next(ln for ln in ax.get_lines() if ln.get_label().startswith("n_max"))
        assert line.get_xdata()[0] == n_max and ("exceeded" in line.get_label()) == red
        assert ax.get_xlim()[1] >= max(n_max, 9000.0)


def test_import_of_decimal_commas_kmph_and_reverse_speed(tmp_path):
    """German Excel (semicolons, decimal commas), a km/h column named "kmph" and the reverse direction."""
    (tmp_path / "de.csv").write_text("Zeit;Drehzahl;Moment\n0;0;0\n0,5;1000,5;3,5\n1;2000;-2,25\n")
    p = L.read_profile(str(tmp_path / "de.csv"))
    assert np.allclose(p.time, [0, 0.5, 1]) and np.allclose(p.speed_rpm, [0, 1000.5, 2000])
    assert np.allclose(p.torque, [0, 3.5, -2.25])
    (tmp_path / "kmph.csv").write_text("t,speed_kmph\n0,0\n10,50\n")
    assert L.read_cycle(str(tmp_path / "kmph.csv")).speed_kmh.max() == pytest.approx(50.0)
    (tmp_path / "rev.csv").write_text("t,n,T\n0,-1000,10\n1,-1000,-10\n")
    p = L.read_profile(str(tmp_path / "rev.csv"))  # reverse: driving torque −10 Nm at −1000 rpm is motoring
    assert np.allclose(p.speed_rpm, 1000) and np.allclose(p.torque, [-10, 10]) and np.allclose(p.power, [-p.power[1], p.power[1]])


def test_above_the_maximum_speed_not_evaluated():
    """Above n_max the machine has no operating point: not evaluated (NaN, never 0 W), reported."""
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    n_top = float(m.speed_rpm[-1])
    prof = L.LoadProfile("over", np.array([0.0, 1.0, 2.0]), np.full(3, 1.5 * n_top), np.full(3, 1.0), "import")
    r = L.evaluate(prof, m)
    assert r.over_speed.all() and r.infeasible.all()
    assert np.isnan(r.losses["p_loss"]).all() and np.isnan(r.p_mech).all() and np.isnan(r.torque).all()
    assert np.isnan(L.profile_series(prof, r, "p_shaft")).all()  # no shaft power at another speed than the losses
    e = r.energies
    assert e["t_infeasible"] == e["t_over_speed"] == 2.0 and e["share_evaluated"] == 0.0 and e["E_loss"] == 0.0
    assert math.isnan(e["eta_cycle"]) and r.notes[0].startswith("No operating point") and "n_max" in r.notes[0]


def _short_range_maps():
    """An IPM whose characteristic current lies above Î_max: at 200 V its operating range ends near 6900 rpm, below
    n_max = 12000 rpm."""
    lm = _lossmap(i_max=30.0)
    kw = KW | {"u_dc": 200.0}
    return efficiency_maps(lm, **kw)["me"], efficiency_maps(lm, generator=True, **kw)["me"]


def test_points_beyond_the_operating_range_are_not_counted_as_zero():
    """A profile faster than the map reaches (but below n_max) – those samples are infeasible: NaN, reported
    first with their time share and the energy demanded there; the energies and η_cycle are those of the rest."""
    m, g = _short_range_maps()
    reach = float(m.speed_rpm[np.isfinite(m.data["p_loss"]).any(axis=0)].max())
    assert reach < 0.8 * m.speed_rpm[-1]
    t = np.arange(0.0, 41.0)
    n = np.r_[np.linspace(500.0, 0.7 * reach, 20), np.full(10, 1.2 * reach), np.linspace(0.7 * reach, 500.0, 11)]
    tq = np.r_[np.full(20, 5.0), np.full(5, 3.0), np.full(5, -3.0), np.full(11, -2.0)]
    prof = L.LoadProfile("fast", t, n, tq, "import")
    r = L.evaluate(prof, m, g, "mirror")
    beyond = n > reach
    assert np.array_equal(r.infeasible, beyond) and not r.over_speed.any()
    for k in L.LOSS_KEYS:
        assert np.isnan(r.losses[k][beyond]).all() and np.isfinite(r.losses[k][~beyond]).all()
    assert np.isnan(r.p_brake[beyond]).all() and not r.short[beyond].any()
    e = r.energies
    w = prof.dt / 3600.0
    assert e["t_infeasible"] == pytest.approx(float(prof.dt[beyond].sum()))
    assert e["share_evaluated"] == pytest.approx(100 * float(prof.dt[~beyond].sum()) / prof.duration)
    omega = n * math.pi / 30
    assert e["E_mech_motor_infeasible"] == pytest.approx(float(np.sum((w * tq * omega)[beyond & (tq > 0)])))
    assert e["E_mech_generator_infeasible"] == pytest.approx(float(np.sum((-w * tq * omega)[beyond & (tq < 0)])))
    assert e["E_loss"] == pytest.approx(float(np.sum((w * r.losses["p_loss"])[~beyond])), rel=1e-12)
    assert e["E_el_net"] == pytest.approx(float(np.sum((w * r.p_el)[~beyond])), rel=1e-12)
    assert np.isfinite(e["eta_cycle"]) and 0 < e["eta_cycle"] < 100
    assert r.notes[0].startswith("No operating point") and "operating range of the efficiency map" in r.notes[0]
    assert f"{100 - e['share_evaluated']:.1f} %" in r.notes[0]


def test_standstill_with_torque_and_low_speed_iron_losses():
    """At n = 0 with torque only copper losses (no iron, no magnets), booked as standstill, not as no load;
    below the first map speed the operating point of the first column with its iron losses scaled exactly
    (hysteresis ∝ n, eddy currents ∝ n²) and its voltage from the flux linkage."""
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    n1, t = float(m.speed_rpm[0]), float(m.torque[3])  # (a grid torque: no interpolation between rows)
    prof = L.LoadProfile("hold", np.arange(4.0), np.zeros(4), np.full(4, t), "import")
    r = L.evaluate(prof, m)
    assert np.all(r.losses["p_fe"] == 0) and np.all(r.losses["p_cu"] > 0)
    assert np.allclose(r.losses["p_loss"], r.losses["p_cu"])
    e = r.energies
    assert e["E_idle"] == 0.0 and e["E_standstill"] == pytest.approx(e["E_loss"]) and e["t_standstill"] == 3.0
    assert any(note.startswith("At standstill with torque") for note in r.notes)
    mi = L._MapInterp(m)
    at = lambda key, n: float(mi(key, np.array([n]), np.array([t]))[0])
    h, ed, ex = (at(k, n1) for k in ("p_hyst", "p_eddy", "p_excess"))
    x = 0.37
    assert at("p_fe", x * n1) == pytest.approx(h * x + ed * x**2 + ex * x**1.5, rel=1e-12)
    assert at("p_hyst", x * n1) == pytest.approx(h * x, rel=1e-12) and h > 0 and ed > 0
    assert at("p_loss", x * n1) == pytest.approx(at("p_cu", n1) + h * x + ed * x**2 + ex * x**1.5, rel=1e-12)
    assert at("p_stator", 0.0) == pytest.approx(at("p_cu", n1), rel=1e-12)  # no iron at standstill
    assert at("p_stator", x * n1) + at("p_rotor", x * n1) == pytest.approx(at("p_loss", x * n1), rel=1e-12)
    assert at("voltage", 0.0) == pytest.approx(KW["r_phase"] * at("current", n1), rel=1e-6)  # v = R·i at rest
    assert at("voltage", n1 * (1 - 1e-12)) == pytest.approx(at("voltage", n1), rel=1e-9)  # continuous at n_1
    assert at("power_factor", n1 * (1 - 1e-12)) == pytest.approx(at("power_factor", n1), rel=1e-9)


def test_power_factor_without_stator_current_is_undefined_below_the_first_map_speed():
    """cos φ has no value without stator current – also below the first map speed, where the
    operating point is computed from the first column (not a noise value from atan2(0, 0))."""
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    assert m.torque[0] == 0.0
    mi = L._MapInterp(m)
    n1 = float(m.speed_rpm[0])
    at = lambda key, n: float(mi(key, np.array([n]), np.array([0.0]))[0])
    if at("current", n1) <= 1e-6 * m.i_max:  # no current at no load (PM machine below the base speed)
        assert math.isnan(at("power_factor", n1)) and math.isnan(at("power_factor", 0.4 * n1))
    t = float(m.torque[3])
    assert np.isfinite(float(mi("power_factor", np.array([0.4 * n1]), np.array([t]))[0]))


def test_map_interpolation_columns_are_reused_and_unchanged():
    """The vectorised interpolation (every column once) gives exactly the values of the column-by-column
    interpolation of every sample, above the first map speed."""
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    rng = np.random.default_rng(1)
    n = rng.uniform(m.speed_rpm[0], m.speed_rpm[-1], 500)
    tq = rng.uniform(0.0, float(m.envelope.max()), 500)
    mi = L._MapInterp(m)
    for key in ("p_loss", "p_cu", "current", "voltage"):
        z, edge = m.data[key], m.edge[key]
        cols = np.full((len(m.speed_rpm), len(n)), np.nan)
        for j in range(len(m.speed_rpm)):  # the former algorithm
            ok = np.isfinite(z[:, j])
            tt, zz = m.torque[ok], z[ok, j]
            if np.isfinite(edge[j]) and (not len(tt) or m.envelope[j] > tt[-1] + 1e-12):
                tt, zz = np.r_[tt, m.envelope[j]], np.r_[zz, edge[j]]
            if len(tt):
                cols[j] = np.interp(tq, tt, zz)
        j1 = np.clip(np.searchsorted(m.speed_rpm, n), 1, len(m.speed_rpm) - 1)
        w = (n - m.speed_rpm[j1 - 1]) / (m.speed_rpm[j1] - m.speed_rpm[j1 - 1])
        ref = (1 - w) * cols[j1 - 1, np.arange(len(n))] + w * cols[j1, np.arange(len(n))]
        assert np.array_equal(mi(key, n, tq), ref, equal_nan=True)


def test_two_machines_energies_per_machine_and_vehicle():
    """The energies are those of one machine – marked, with the vehicle values."""
    lm = _lossmap()
    m = efficiency_maps(lm, **KW)["me"]
    g = efficiency_maps(lm, generator=True, **KW)["me"]
    base = VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}
    one = L.evaluate(L.profile_of(base, None, inertia=0.03), m, g)
    two = L.evaluate(L.profile_of(base | {"lp_machines": 2}, None, inertia=0.03), m, g)
    e = two.energies
    assert e["machines"] == 2.0 and one.energies["machines"] == 1.0 and "wh_per_km_vehicle" not in one.energies
    assert e["wh_per_km_vehicle"] == pytest.approx(2 * e["wh_per_km"])
    assert e["E_el_net_vehicle"] == pytest.approx(2 * e["E_el_net"])
    assert any(n.startswith("Per machine") and f"{e['wh_per_km_vehicle']:.1f} Wh/km" in n for n in two.notes)


def test_imported_profile_is_evaluated_at_its_own_samples(tmp_path):
    """A profile sampled finer than the time step keeps its samples – no aliasing, no ramps."""
    t = np.arange(0.0, 600.5, 0.5)
    tq = np.where(np.arange(len(t)) % 2 == 0, 100.0, -100.0)
    path = tmp_path / "alias.csv"
    path.write_text("time_s,speed_rpm,torque_Nm\n" + "".join(f"{a},{3000},{b}\n" for a, b in zip(t, tq, strict=True)))
    prof = L.read_profile(str(path))
    for dt in (1.0, 0.1):
        p = L.profile_of(VEHICLE | {"lp_source": "import", "lp_dt": dt}, {"profile": prof.to_dict()})
        assert np.array_equal(p.time, t) and np.array_equal(p.torque, tq)
        assert p.rms_torque() == pytest.approx(100.0)
    pos = float(np.sum(p.dt * np.maximum(p.power, 0)))
    neg = float(np.sum(p.dt * np.maximum(-p.power, 0)))
    assert pos == pytest.approx(neg, rel=2e-3)  # motoring and braking energy cancel


@pytest.mark.parametrize("text,match", [
    ("time;speed;torque\n0;1.500,0;10\n1;3.000,0;10\n", None),  # thousands separators (German Excel)
    ("t,n,T\n0,1000,10\n1,n/a,10\n2,1000,10\n", "line 3"),
    ("t,n,T\n0,1000,10\n1,nan,10\n", "not a finite number"),
    ("t,n,T\n0,1000,10\n1,,10\n", "empty field in column 2"),
    ("t,n,T\n0,1000\n", "3 columns needed"),
    ("time;speed;torque\n0;1,5;10;\n1;2,5;10;;\n", None),  # separators at the end of the line
    ("time;speed;torque\n0;1,5;10\n1;2.25;10\n", "decimal point in a table of decimal commas"),
])
def test_import_reports_rows_it_cannot_read(tmp_path, text, match):
    """No row is skipped silently; thousands separators are read."""
    path = tmp_path / "p.csv"
    path.write_text(text)
    if match is None:
        p = L.read_profile(str(path))
        assert len(p.time) == 2 and p.speed_rpm[1] in (3000.0, 2.5) and p.speed_rpm[0] in (1500.0, 1.5)
    else:
        with pytest.raises(ValueError, match=match):
            L.read_profile(str(path))


def test_cycle_import_needs_two_times_and_reads_columns_in_place(tmp_path):
    """Two rows at the same time are no cycle; an empty speed is an error, not the next column."""
    (tmp_path / "same.csv").write_text("t,v\n0,10\n0,20\n")
    with pytest.raises(ValueError, match="different times"):
        L.read_cycle(str(tmp_path / "same.csv"))
    (tmp_path / "gap.csv").write_text("t,v,x\n0,0,1\n10,,2\n20,0,3\n")
    with pytest.raises(ValueError, match="line 3: empty field in column 2"):
        L.read_cycle(str(tmp_path / "gap.csv"))


def test_cycle_time_step_keeps_the_duration_and_warns_when_coarse():
    """A time step that does not divide the duration ends with a shorter step; a step coarser than the
    cycle data is noted. A profile beyond the point limit is refused with the reason."""
    p = L.profile_of(VEHICLE | {"lp_cycle": "nycc", "lp_dt": 7.0}, None)
    assert p.duration == 600.0 and any(n.startswith("Time step 7 s is coarser") for n in p.notes)
    assert not any("coarser" in n for n in L.profile_of(VEHICLE | {"lp_cycle": "nycc"}, None).notes)
    with pytest.raises(ValueError, match="more than 1,000,000"):
        L.profile_of(VEHICLE | {"lp_cycle": "wltc3b", "lp_dt": 0.01, "lp_repeat": 100}, None)


def test_identical_efficiency_maps_are_reused(monkeypatch):
    """The same loss map and inputs give the maps of the earlier call (a copy) without computing them again."""
    from torqueforge.femm import efficiency as eff

    calls = []
    real = eff._efficiency_maps
    monkeypatch.setattr(eff, "_efficiency_maps", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(eff, "_MAPS_CACHE", type(eff._MAPS_CACHE)())
    lm = _lossmap()
    a = efficiency_maps(lm, generator=True, **KW)["me"]
    a.notes.append("changed by the caller")
    b = efficiency_maps(replace(lm), generator=True, **KW)["me"]  # equal content, another object (as motor_part)
    assert len(calls) == 1 and b is not a and "changed by the caller" not in b.notes
    for k in a.data:
        assert np.array_equal(a.data[k], b.data[k], equal_nan=True)
    assert np.array_equal(a.envelope, b.envelope)
    efficiency_maps(lm, generator=True, **(KW | {"u_dc": 390.0}))
    lm.torque = lm.torque * 1.01  # (content changed in place)
    efficiency_maps(lm, generator=True, **KW)
    assert len(calls) == 3


def test_map_labels_name_their_components_and_the_limit_reference():
    """"Total losses" of the efficiency map names the copper; the rotor losses only what the machine has.
    The map's limit is named as the reference; a torque–speed curve that differs is reported."""
    m = efficiency_maps(_lossmap(), **KW)["me"]
    q = m.quantities()
    assert q["p_loss"][0] == "Total losses (copper + iron)" and q["p_rotor"][0] == "Rotor losses (iron)"
    assert eff_note() in m.notes
    from torqueforge.femm.efficiency import limit_comparison_note

    assert limit_comparison_note(m, m.speed_rpm, m.envelope) == ""
    note = limit_comparison_note(m, m.speed_rpm, m.envelope * 1.10)
    assert "+10.0 %" in note and "efficiency map is the reference" in note


def eff_note():
    from torqueforge.femm.efficiency import LIMIT_NOTE

    return LIMIT_NOTE


def test_profile_plots_mark_the_samples_without_an_operating_point():
    """The plots draw the infeasible spans (not as 0 W), the overlay marks them and the braking beyond
    the generator limit."""
    from matplotlib.figure import Figure

    from torqueforge.loadprofile import plots as P

    m, g = _short_range_maps()
    reach = float(m.speed_rpm[np.isfinite(m.data["p_loss"]).any(axis=0)].max())
    t = np.arange(0.0, 31.0)
    n = np.r_[np.full(10, 0.5 * reach), np.full(10, 1.2 * reach), np.full(11, 0.5 * reach)]
    tq = np.r_[np.full(10, 2.0), np.full(10, 1.0), np.full(11, -5 * float(g.envelope.max()))]
    prof = L.LoadProfile("p", t, n, tq, "import")
    r = L.evaluate(prof, m, g, "mirror")
    for draw in (P.plot_profile_losses, P.plot_profile_energy, P.plot_profile_breakdown):
        fig = Figure()
        draw(fig, r)
        labels = [lab for ax in fig.axes for lab in ax.get_legend_handles_labels()[1]]
        title = " ".join(ax.get_title() for ax in fig.axes) + (fig._suptitle.get_text() if fig._suptitle else "")
        assert "not evaluated" in title or any("not evaluated" in lab for lab in labels), draw.__name__
    fig = Figure()
    P.plot_profile_loss_density(fig, r, m)
    fig = Figure()
    P.plot_profile_stack(fig, prof, r, [["speed"], ["p_loss"]])
    assert any("no operating point" in lab for lab in fig.axes[0].get_legend_handles_labels()[1])
    ax = Figure().add_subplot()
    P.overlay_profile(ax, prof, "torque", r)
    labels = ax.get_legend_handles_labels()[1]
    assert any("no operating point" in lab for lab in labels)
    assert any("beyond the torque limit" in lab for lab in labels)  # the braking beyond the generator limit
    assert any(lab.startswith("generator limit of the braking points") for lab in labels)


def test_stacked_plots_keep_quantities_that_are_not_offered_now(monkeypatch):
    """Drive-cycle losses unticked: the loss quantities leave the menus but stay chosen for when they return."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.results_panel import ResultsPanel

    rp = ResultsPanel()
    monkeypatch.setattr(rp, "_draw_graph", lambda *_a: None)
    rp._stack_rows = [["speed"], ["eta", "p_loss"]]
    rp.stack_editor.set_state({"speed": ("Speed", "rpm"), "torque": ("Torque", "Nm")}, rp._stack_rows)
    rp.stack_editor._toggle(0, "torque", True)  # an edit without the losses on offer
    assert rp._stack_rows == [["speed", "torque"], ["eta", "p_loss"]]


def test_plus_plot_adds_an_empty_plot_with_its_controls_on_the_figure():
    """+ Plot: an empty plot below the others (no menu opens); its "Signals" button sits above it on the figure."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from matplotlib.figure import Figure

    from torqueforge.gui.results_panel import ResultsPanel
    from torqueforge.loadprofile.plots import plot_profile_stack

    prof = L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03)
    axes = plot_profile_stack(Figure(), prof, None, [["speed"], []], controls=True)
    assert len(axes) == 2 and not axes[1].get_lines()  # the empty plot kept
    rp = ResultsPanel()
    rp.resize(900, 700)
    rp.profile = prof
    rp._graphs = rp._profile_graphs()  # (without a study: the graph of the profile alone)
    rp._graph_opts = {rp._graphs[0][0]: {"stack"}}
    rp.graph_list.currentRow = lambda: 0
    rp.show()
    rp._draw_graph(0)
    se = rp.stack_editor
    rp.graph_canvas.draw()
    assert se.isVisible() and len(se.axes) == 2 and not any(b.isHidden() for b in se._bands)
    se.add_btn.click()
    rp.graph_canvas.draw()
    assert se.rows == [["speed"], ["torque"], []] and len(se.axes) == 3
    assert not any(b.menu().isVisible() for b in se._buttons)
    se._toggle(2, "speed", True)
    rp.graph_canvas.draw()
    assert rp._stack_rows[2] == ["speed"] and se.axes[2].get_lines()
    rp.close()
