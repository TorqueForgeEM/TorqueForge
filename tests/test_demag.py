"""Demagnetisation check: magnet grade data, short-circuit current, margins and critical currents."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.demag import DemagCase, DemagData, DemagResult, _direction_deg, evaluate_demag, h_parallel
from torqueforge.femm.materials import MU0, magnet_grades, magnet_properties
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values, magnet_demag_data
from torqueforge.femm.short_circuit import linear_peak, short_circuit

from .test_fluxmap import _linear_machine, _linear_polar


# ---------------------------------------------------------------------------------------------- grade data
def test_magnet_grades_from_the_catalogue():
    g = magnet_grades()
    assert len(g) == 97  # 72 NdFeB (N grades) + 25 ferrite Y grades
    n42, sh = g["N42"], g["N42SH"]
    assert (n42["br"], n42["hcj"], n42["alpha_hcj"], n42["tw_max"]) == (1.33, 955e3, -0.62, 80)
    assert (sh["hcj"], sh["alpha_hcj"], sh["tw_max"]) == (1592e3, -0.55, 150)
    for name, d in g.items():  # μr from the linear line through B_r with (BH)max: typical sintered NdFeB
        assert 1.0 <= d["mu_r"] <= (1.1 if name.startswith("N") else 1.2)
    assert d["br"] ** 2 / (4 * MU0 * d["mu_r"]) == pytest.approx(d["bhmax"], rel=1e-4) or d["mu_r"] in (1.0, 1.2)


def test_database_grade_brings_its_own_remanence_and_coefficients():
    v = {"magnet": "n42sh", "magnet_temp": 120.0, "magnet_alpha_br": -0.5, "magnet_hcj": 1.0}
    m = magnet_properties(v)
    a_br = magnet_grades()["N42SH"]["alpha_br"]  # catalogue value, not the α_Br input
    assert m["br_20"] == pytest.approx(1.33) and m["br"] == pytest.approx(1.33 * (1 + a_br / 100 * 100))
    d = magnet_demag_data(v)
    assert d.hcj20 == 1592e3 and d.alpha_hcj == -0.55 and d.tw_max == 150
    assert d.hk() == pytest.approx(0.9 * 1592e3 * (1 - 0.55))


def test_demag_data_of_other_grades():
    d = magnet_demag_data({"magnet": "custom", "magnet_hcj": 1353.0, "magnet_alpha_hcj": -0.57, "magnet_knee": 0.95,
                           "magnet_temp": 60.0})
    assert d.hcj20 == 1353e3 and d.knee == 0.95 and math.isnan(d.tw_max)
    assert d.hk(20.0) == pytest.approx(0.95 * 1353e3)
    assert d.hk() == pytest.approx(0.95 * 1353e3 * (1 - 0.57 * 0.4))


# ---------------------------------------------------------------------------------------------- field
def test_magnetisation_directions_and_h_parallel():
    x, y = np.array([1.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])
    assert np.allclose(_direction_deg(30.0, x, y), 30.0)
    assert np.allclose(_direction_deg("theta+180", x, y), [180.0, 270.0, 360.0])
    m = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, -0.2]])
    mu_r, hc = 1.05, 900e3
    np.testing.assert_allclose(h_parallel(b, m, mu_r, hc), [1.0 / (MU0 * mu_r) - hc, -0.2 / (MU0 * mu_r) - hc])


def _result(h_noload, h_case, temp=100.0, areas=None):
    """A check with given H_∥ (positions × elements) at no load and in one overcurrent case of 100 A."""
    h0, h1 = np.atleast_2d(h_noload).astype(float), np.atleast_2d(h_case).astype(float)
    m = h0.shape[1]
    base = SimpleNamespace(element_centroids=np.zeros((m, 2)), n_elements=m)
    cases = {"noload": DemagCase("noload", 0.0, 0.0, h0), "overcurrent": DemagCase("overcurrent", -100.0, 0.0, h1)}
    return DemagResult(base=base, elements=np.arange(m), areas=np.ones(m) if areas is None else np.asarray(areas),
                       piece=np.zeros(m, dtype=int), rotor_angles=np.zeros(len(h0)), temp=temp, mu_r=1.05, hc=900e3,
                       i_rated=50.0, current_unit="A", cases=cases, checks=("overcurrent",))


def test_margin_share_and_critical_current():
    data = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, knee=1.0, temp=100.0)
    hk = data.hk(100.0)  # 600 kA/m
    # 4 elements, H_∥ falls linearly with the current: −100 … −400 kA/m at no load, 200 kA/m more at 100 A
    h0 = np.array([-100e3, -200e3, -300e3, -400e3])
    res = _result(h0, h0 - 200e3)
    ev = evaluate_demag(res, data, tolerance=0.0)
    (c,) = ev.cases
    assert ev.hk == pytest.approx(hk)
    np.testing.assert_allclose(c.margin, h0 - 200e3 + hk)
    assert c.demag_share == 0.0 and c.safe
    # the worst element reaches −600 kA/m at s = (600 − 400)/200 = 1.0 → 100 A
    assert c.crit_factor == pytest.approx(1.0) and c.crit_current == pytest.approx(100.0)
    # tolerating 25 % of the volume: the second element decides, s = (600 − 300)/200 = 1.5
    assert evaluate_demag(res, data, tolerance=0.25).cases[0].crit_factor == pytest.approx(1.5)
    # 3.25 times the field change: three elements past the knee
    c3 = evaluate_demag(_result(h0, h0 - 450e3), data, tolerance=0.01).cases[0]
    assert c3.demag_share == pytest.approx(0.75) and not c3.safe


def test_cold_end_for_rising_coercivity():
    """Ferrite (α(H_cJ) > 0): the critical-current curve starts cold and rises with the temperature."""
    data = DemagData(hcj20=300e3, alpha_hcj=0.27, alpha_br=-0.2, knee=0.9, temp=20.0, label="Y30")
    ev = evaluate_demag(_result([-50e3], [-150e3], temp=20.0), data, tolerance=0.0)
    (c,) = ev.cases
    assert c.temps[0] == pytest.approx(-40.0) and np.all(np.diff(c.crit_curve) > 0)
    assert any("most at risk when cold" in n for n in ev.notes)
    nd = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, temp=20.0)
    assert evaluate_demag(_result([-50e3], [-150e3], temp=20.0), nd).cases[0].temps[0] == 20.0


def test_critical_current_over_the_temperature():
    """No-load field ∝ B_r(T), knee ∝ H_cJ(T): the curve follows from the two solutions."""
    data = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, knee=1.0, temp=100.0)
    res = _result([-300e3], [-500e3])
    c = evaluate_demag(res, data, tolerance=0.0, temps=np.array([20.0, 100.0, 140.0])).cases[0]
    for t, i_crit in zip(c.temps, c.crit_curve, strict=True):
        h0 = -300e3 * data.br_factor(t) / data.br_factor(100.0)
        assert i_crit == pytest.approx((-data.hk(t) - h0) / -200e3 * 100.0)


def test_positions_take_the_worst():
    data = DemagData(hcj20=1000e3, alpha_hcj=0.0, alpha_br=0.0, knee=1.0, temp=20.0)
    res = _result([[-100e3], [-200e3]], [[-500e3], [-900e3]])  # second position worse
    c = evaluate_demag(res, data, tolerance=0.0).cases[0]
    assert c.margin[0] == pytest.approx(-900e3 + 1000e3)
    assert c.crit_factor == pytest.approx((1000e3 - 200e3) / 700e3)


# ---------------------------------------------------------------------------------------------- short circuit
@pytest.mark.parametrize("i0", [(0.0, 0.0), (-20.0, 45.0)])
def test_linear_short_circuit_matches_the_closed_form(i0):
    psi, ld, lq = 0.1, 2e-3, 5e-3
    r = short_circuit("linear", speed_rpm=6000, pole_pairs=4, r_phase=0.0, i_rated=50.0, prefault=i0,
                      linear=(psi, ld, lq))
    assert r.peak_id == pytest.approx(linear_peak(psi, ld, lq, *i0), rel=1e-3)
    if i0 == (0.0, 0.0):
        assert r.peak_id == pytest.approx(-2 * psi / ld, rel=1e-3)


def test_short_circuit_resistance_damps_to_the_steady_current():
    psi, ld, lq, r_s, n = 0.1, 2e-3, 5e-3, 0.2, 600.0
    w = n / 60 * 2 * math.pi * 4
    r = short_circuit("linear", speed_rpm=n, pole_pairs=4, r_phase=r_s, i_rated=50.0, linear=(psi, ld, lq))
    assert abs(r.peak_id) < 2 * psi / ld  # damped
    assert r.steady_id == pytest.approx(-psi * w**2 * lq / (r_s**2 + w**2 * ld * lq), rel=0.02)


@pytest.mark.parametrize("kind", ["dq", "polar"])
def test_flux_map_short_circuit_beyond_the_map(kind):
    """Linear flux maps up to Î, continued beyond their edge and to negative i_q: the linear result."""
    psi, ld, lq = 0.1, 2e-3, 5e-3
    fm = _linear_polar(psi, ld, lq, ng=10) if kind == "polar" else _linear_machine(psi, ld, lq)
    kw = {"speed_rpm": 6000, "pole_pairs": 4, "r_phase": 0.05, "i_rated": 50.0, "prefault": (-10.0, 40.0)}
    r_map = short_circuit("maps", maps=fm, **kw)
    r_lin = short_circuit("linear", linear=(psi, ld, lq), **kw)
    assert r_map.peak_id == pytest.approx(r_lin.peak_id, rel=0.01)
    assert any("leaves the flux maps" in n for n in r_map.notes)


def _offset_map(psi, ld, lq, c0, c1, i_max=250.0, n=7):
    """dq flux map (i_q ≥ 0) of a machine whose fluxes have a part odd in the rotor position: co-energy
    W_sym + i_q·g(i_d) with g = c0 + c1·i_d, i.e. ψ_q(i_d, 0) = g ≠ 0 (a single rotor position) and the reciprocal
    cross coupling ∂ψ_d/∂i_q = g′. ``exact(i_d, i_q)``: its fluxes for both signs of i_q."""
    from torqueforge.femm.fluxmap import FluxMapResult

    exact = lambda d, q: (psi + ld * d + c1 * q, lq * q + c0 + c1 * d)
    i_d, i_q = np.linspace(-i_max, i_max, 2 * n - 1), np.linspace(0.0, i_max, n)
    dd, qq = np.meshgrid(i_d, i_q, indexing="ij")
    psi_d, psi_q = exact(dd, qq)
    fm = FluxMapResult(model=SimpleNamespace(pole_pairs=4), rotor_angle_mech=0.0, current_unit="A", i_d=i_d, i_q=i_q,
                       psi_d=psi_d, psi_q=psi_q, torque=1.5 * 4 * (psi_d * qq - psi_q * dd),
                       psi_abc=np.zeros((*dd.shape, 3)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=50.0)
    return fm, exact


def test_flux_map_mirror_is_continuous_at_zero_iq():
    """ψ_q(i_d, 0) ≠ 0 (one rotor position) – the fluxes for i_q < 0 by the mirror of the rotor continue
    those of the map without a jump (the plain odd mirror jumped by 2·ψ_q(i_d, 0)), and the transient has no step in
    i_q where it crosses zero."""
    from torqueforge.femm.short_circuit import maps_flux, simulate

    fm, exact = _offset_map(0.1, 2e-3, 5e-3, c0=2e-3, c1=5e-4)
    flux, _ = maps_flux(fm)
    for d in (-120.0, -60.0, -5.0):
        for q in (-80.0, -20.0, -1e-6, 0.0, 1e-6, 30.0):
            np.testing.assert_allclose(flux(d, q), exact(d, q), atol=1e-9)
    w = 6000 / 60 * 2 * math.pi * 4
    _, i_d, i_q = simulate(flux, (-10.0, 40.0), w, 0.05, 50.0)
    _, i_d_ref, i_q_ref = simulate(exact, (-10.0, 40.0), w, 0.05, 50.0)
    assert (i_q < 0).any() and (i_q > 0).any()  # it crosses i_q = 0
    np.testing.assert_allclose(i_q, i_q_ref, atol=1e-6)
    np.testing.assert_allclose(i_d, i_d_ref, atol=1e-6)
    step = np.abs(np.diff(i_q))
    assert step.max() < 3 * np.median(step)


def test_symmetric_flux_map_keeps_the_plain_mirror():
    """ψ_q(i_d, 0) = 0: ψ_d even and ψ_q odd in i_q, as before."""
    from torqueforge.femm.short_circuit import maps_flux

    flux, _ = maps_flux(_linear_machine(0.1, 2e-3, 5e-3))
    for d, q in ((-30.0, 20.0), (-45.0, 7.0), (-80.0, 60.0)):
        pd, pq = flux(d, q)
        md, mq = flux(d, -q)
        assert md == pytest.approx(pd, abs=1e-12) and mq == pytest.approx(-pq, abs=1e-12)


def test_polar_map_continued_beyond_its_angle_range():
    """The loss maps cover γ = −30 … 90° only; a short circuit at low speed runs into i_d > 0 at i_q ≈ 0, beyond that
    range. The fluxes there continue the map linearly from its nearest point with the slopes inside it: for a linear
    machine exactly its fluxes. (The continuation from the point of the same amplitude with slopes across the edge
    is not invertible: the current jumps by tens of amperes – a single wild point in the short-circuit map.)"""
    from torqueforge.femm.fluxmap import PolarFluxMap
    from torqueforge.femm.short_circuit import linear_flux, maps_flux, simulate

    psi_pm, ld, lq, i_max, p = 0.1, 2e-3, 5e-3, 50.0, 3
    cur, gam = np.linspace(0.0, i_max, 6), np.linspace(-30.0, 90.0, 13)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psi_d, psi_q = psi_pm + ld * dd, lq * qq
    fm = PolarFluxMap(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur,
                      gammas=gam, psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * qq - psi_q * dd),
                      psi_abc=np.zeros((*dd.shape, 3)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i_max)
    flux, inside = maps_flux(fm)
    exact = linear_flux(psi_pm, ld, lq)
    for d, q in ((20.0, 2.0), (30.0, 0.0), (10.0, -3.0), (2.0, 0.5), (60.0, 10.0), (-80.0, 10.0), (-30.0, -70.0)):
        np.testing.assert_allclose(flux(d, q), exact(d, q), atol=2e-5)
    assert not inside(20.0, 2.0) and inside(-10.0, 20.0)
    w = 125 / 60 * 2 * math.pi * p  # low speed: the resistance pulls the current to i_d > 0
    _, i_d, i_q = simulate(flux, (-12.9, 26.8), w, 0.17, i_max)
    _, i_d_ref, i_q_ref = simulate(exact, (-12.9, 26.8), w, 0.17, i_max)
    assert i_d.max() > 1.0  # it does leave the angle range
    np.testing.assert_allclose(i_d, i_d_ref, atol=0.05)
    np.testing.assert_allclose(i_q, i_q_ref, atol=0.05)


def test_manual_short_circuit():
    r = short_circuit("manual", speed_rpm=0, pole_pairs=4, r_phase=0.0, i_rated=50.0, k_manual=2.5)
    assert (r.peak_id, r.peak_iq) == (-125.0, 0.0) and r.t is None


# ---------------------------------------------------------------------------------------------- plan
def test_demag_plan_counts():
    v = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"type_id": "spmsm", "run_static": False, "run_demag": True,
                                           "demag_positions": 4}
    plan = analysis_plan(v)
    # the check: no load, overcurrent, q-axis, the short circuit; estimated: its saturated characteristics (2 q-axis
    # solutions, the operating point before the fault and 2 peak solutions over the positions) – no re-solve
    cases = 2 * 4 + 1 + 4 + (2 + 2 * 4)
    assert plan["demag"] and not plan["demag_crit"] and plan["counts"]["demag"] == cases
    assert plan["counts"]["demag_crit"] == 0
    assert plan["demag_settings"]["method"] == "auto" and plan["demag_settings"]["k_oc"] == 2.0
    assert plan["demag_settings"]["tol"] == 0.01  # the critical current is re-solved at the tolerance of the run
    assert analysis_plan(v | {"demag_sc": False})["counts"]["demag"] == 2 * 4 + 1
    # the critical current: about 9 re-solved solutions per case on the check's solutions
    both = analysis_plan(v | {"run_demag_crit": True})
    assert both["counts"]["demag"] == cases and both["counts"]["demag_crit"] == 9 * 4 * 2
    # an option of the check's card: with the card unticked nothing of it runs (the tick kept, hidden)
    alone = analysis_plan(v | {"run_demag": False, "run_demag_crit": True, "demag_own": True})
    assert not alone["demag"] and not alone["demag_crit"] and not alone["demag_map"] and not alone["demag_scmap"]
    assert alone["counts"]["demag"] == 0 and alone["counts"]["demag_crit"] == 0
    # the own current point: one more case over the positions (and its direction for the critical current)
    own = analysis_plan(v | {"run_demag_crit": True, "demag_own": True, "demag_own_current": 80.0,
                             "demag_own_gamma": 60.0})
    assert own["counts"]["demag"] == cases + 4 and own["counts"]["demag_crit"] == 9 * 4 * 3
    assert own["demag_settings"]["own_current"] == 80.0 and own["demag_settings"]["own_gamma"] == 60.0
    assert "own" not in plan["demag_settings"]  # (unticked: the settings of earlier versions)
    assert not analysis_plan(v | {"type_id": "synrm"})["demag"]  # no magnets


# ---------------------------------------------------------------------------------------------- maps
def test_demagnetised_share_and_critical_current_of_the_map():
    from torqueforge.femm.demag import DemagMap, demagnetised_share, map_critical_current

    # 2 elements (areas 1 and 3); H_∥ falls with the current along γ = 90°, nothing happens at γ = 0
    currents, gammas = np.array([0.0, 50.0, 100.0]), np.array([0.0, 90.0])
    h = np.zeros((3, 2, 2))
    h[:, 0] = -100e3
    h[:, 1, 0] = [-100e3, -500e3, -900e3]
    h[:, 1, 1] = [-100e3, -300e3, -500e3]
    dm = DemagMap(currents=currents, gammas=gammas, hpar_min=h, i_rated=50.0, current_unit="A", temp=20.0)
    share = demagnetised_share(dm.hpar_min, np.array([1.0, 3.0]), 600e3)
    np.testing.assert_allclose(share, [[0, 0], [0, 0], [0, 0.25]])
    crit = map_critical_current(dm, share, 0.10)
    assert math.isinf(crit[0]) and crit[1] == pytest.approx(50 + (0.10 - 0) / 0.25 * 50)
    np.testing.assert_allclose(dm.i_d[2], [0.0, -100.0], atol=1e-9)


def test_short_circuit_points_follow_the_efficiency_map():
    from torqueforge.femm.short_circuit import short_circuit_points

    speeds, torques = np.linspace(100, 1000, 10), np.linspace(0, 20, 21)
    i_d = np.where(torques[:, None] <= 20 - speeds[None, :] / 100, -torques[:, None], np.nan) * np.ones((21, 10))
    em = SimpleNamespace(speed_rpm=speeds, torque=torques, envelope=20 - speeds / 100,
                         data={"i_d": i_d, "i_q": np.where(np.isnan(i_d), np.nan, 1.0)})
    pts = short_circuit_points(em, 3, 3)
    assert {p[0] for p in pts} == {100.0, 500.0, 1000.0}  # first, middle (index 4 of 0 … 9) and last speed
    for n, t, d, q in pts:
        assert 0 <= t <= 20 - n / 100 + 1e-9 and d == -t and q == 1.0
    assert len([p for p in pts if p[0] == 100.0]) == 3


def test_demag_map_plan_counts_and_forced_loss_maps():
    v = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"type_id": "ipmsm_v", "run_static": False, "run_demag": True,
                                           "demag_positions": 2, "demag_map": True, "demag_map_ni": 5,
                                           "demag_map_ng": 7, "demag_scmap": True, "demag_scmap_ns": 4,
                                           "demag_scmap_nt": 3}
    plan = analysis_plan(v)
    assert plan["counts"]["demag_map"] == (4 * 7 + 1) * 2 and plan["counts"]["demag_scmap"] == 4 * 3 * 2
    assert plan["effmap"] and plan["counts"]["effmap"] > 0  # the operating points come from the efficiency map
    np.testing.assert_allclose(plan["demag_map_fractions"], np.linspace(0, 3, 5))


def test_temperature_plot_without_load_cases_has_no_empty_legend():
    import warnings

    from matplotlib.figure import Figure

    from torqueforge.femm import plots
    from torqueforge.femm.demag import DemagEvaluation

    ev = DemagEvaluation(data=DemagData(hcj20=1e6, alpha_hcj=-0.5, alpha_br=-0.1), temp=100.0, hk=5e5, cases=[])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "No artists with labels found to put in legend"
        plots.plot_demag_temperature(Figure(), ev, SimpleNamespace(temp=100.0, current_unit="A"))


def test_short_circuit_map_contours_fill_up_to_the_envelope():
    from matplotlib.figure import Figure

    from torqueforge.femm import plots
    from torqueforge.femm.demag import DemagEvaluation, ShortCircuitMap

    env_n = np.linspace(100, 10000, 50)
    env = np.minimum(50.0, 50.0 * 3000 / env_n)  # constant torque, then constant power
    pts = [(n, f * float(np.interp(n, env_n, env))) for n in np.linspace(100, 10000, 8) for f in np.linspace(0, 1, 5)]
    n, t = np.array(pts).T
    k = len(n)
    scm = ShortCircuitMap(speed=n, torque=t, i_d0=np.zeros(k), i_q0=np.zeros(k), peak_id=-n / 100, peak_iq=np.zeros(k),
                          hpar_min=np.zeros((k, 1)), strategy="me", method="linear", env_speed=env_n, envelope=env,
                          temp=100.0)
    xx, yy, zz = plots.sc_map_grid(scm, t / 50)  # a quantity linear in the torque fraction × envelope
    np.testing.assert_allclose(yy[:, -1], np.interp(xx[:, -1], env_n, env))  # the top row is the envelope itself
    assert np.isfinite(zz).all() and xx.min() == 0.0
    inside = xx[:, 0] >= 100
    # linear between the 8 computed speeds along the curved envelope: a few % between them
    np.testing.assert_allclose(zz[inside, -1], np.interp(xx[inside, -1], env_n, env) / 50, rtol=0.05)
    ev = DemagEvaluation(data=DemagData(hcj20=1e6, alpha_hcj=-0.5, alpha_br=-0.1), temp=100.0, hk=5e5, cases=[],
                         sc_share=t / 2500)
    for q in ("share", "current"):
        info = plots.plot_demag_sc_map(Figure(), scm, ev, q)
        lo, hi = info["auto"]
        assert info["data"][0] <= lo < hi <= info["data"][1] and info["unit"] in ("%", "A")
        # a user colour range: the levels follow it, values outside take the end colours
        fig = Figure()
        plots.plot_demag_sc_map(fig, scm, ev, q, limits=(lo + 0.25 * (hi - lo), lo + 0.5 * (hi - lo)))
        cf = next(c for c in fig.axes[0].collections if hasattr(c, "levels"))
        assert cf.levels[0] == pytest.approx(lo + 0.25 * (hi - lo)) and cf.levels[-1] == pytest.approx(lo + 0.5 * (hi - lo))


def test_short_circuit_points_include_the_corner_and_the_envelope():
    from torqueforge.femm.short_circuit import corner_index, short_circuit_points

    speeds = np.linspace(100, 10000, 80)
    env = np.minimum(50.0, 50.0 * 2345 / speeds)
    torques = np.linspace(0, 50, 81)
    i_d = np.where(torques[:, None] < env[None, :], -torques[:, None], np.nan)
    em = SimpleNamespace(speed_rpm=speeds, torque=torques, envelope=env,
                         data={"i_d": i_d, "i_q": np.where(np.isnan(i_d), np.nan, 1.0)},
                         edge={"i_d": -env, "i_q": np.full(80, 2.0)})
    j = corner_index(env)
    assert abs(speeds[j] - 2345) < 0.01 * 2345  # the last speed within 0.5 % of the maximum torque
    pts = short_circuit_points(em, 5, 4)
    assert any(p[0] == speeds[j] and p[1] == env[j] for p in pts)  # the corner point
    for n in {p[0] for p in pts}:  # every speed reaches the envelope with its edge operating point
        top = max((p for p in pts if p[0] == n), key=lambda p: p[1])
        jj = int(np.flatnonzero(speeds == n)[0])
        assert top[1] == env[jj] and top[3] == 2.0


def test_base_speed_of_the_short_circuit_matches_the_torque_speed_curve():
    """MTPA at Î reaches the voltage limit at the base speed of the torque–speed estimate."""
    from torqueforge.femm.fluxmap import torque_speed
    from torqueforge.femm.short_circuit import base_speed, flux_at, prefault_point
    from torqueforge.winding import phase_voltage_limit

    fm = _linear_machine(0.1, 2e-3, 5e-3)
    r_s, u_dc = 0.05, 400.0
    ts = torque_speed(fm, u_dc=u_dc, r_phase=r_s, n_max=20000)
    i = prefault_point("mtpa", fm, fm.i_rated)
    n_b = base_speed(flux_at(fm, None, *i), i, r_s, phase_voltage_limit(u_dc), 4)
    assert n_b == pytest.approx(ts.base_speed, rel=0.01)
    # linear model: the same with ψ from (ψ_PM, L_d, L_q)
    assert base_speed(flux_at(None, (0.1, 2e-3, 5e-3), *i), i, r_s, phase_voltage_limit(u_dc), 4) \
        == pytest.approx(n_b, rel=1e-3)
    assert base_speed((0.0, 0.0), i, r_s, 1e-6, 4) == 0.0  # R·Î alone above the limit


def test_hybrid_excitation_has_no_short_circuit():
    """HESM: the field current oscillates with a short circuit – no short-circuit case and no short-circuit map (also
    when ticked in older inputs); the overcurrent case and the d-q map stay."""
    v = default_values(ANALYSIS_PARAMS) | {"run_rotation": False, "run_static": False, "run_demag": True,
                                           "demag_positions": 4, "demag_map": True, "demag_scmap": True}
    pm, hesm = analysis_plan(v | {"type_id": "spmsm"}), analysis_plan(v | {"type_id": "hesm_v"})
    assert pm["demag_settings"]["short_circuit"] and pm["demag_scmap"]
    assert hesm["demag"] and hesm["demag_map"] and not hesm["demag_scmap"]  # (+ both field ends)
    # the check: no load, overcurrent, q-axis and both field ends screened (no load and overcurrent) – no re-solve;
    # the critical current: about 9 re-solved solutions per case on top
    assert not hesm["demag_settings"]["short_circuit"] and hesm["counts"]["demag"] == 2 * 4 + 1 + 2 * 4
    assert analysis_plan(v | {"type_id": "hesm_v", "run_demag_crit": True})["counts"]["demag_crit"] == 9 * 4
    shown = {p.key: p.visible(v | {"type_id": "hesm_v"}) for p in ANALYSIS_PARAMS
             if p.key in ("demag_oc", "demag_sc", "demag_map", "demag_scmap")}
    assert shown == {"demag_oc": True, "demag_sc": False, "demag_map": True, "demag_scmap": False}


def test_a_sample_point_without_a_value_does_not_hide_the_worst():
    """3D sample points can lack a value (NaN) at a position: the others decide."""
    data = DemagData(hcj20=1000e3, alpha_hcj=0.0, alpha_br=0.0, knee=1.0, temp=20.0)
    res = _result([[-100e3, np.nan], [-200e3, -50e3]], [[-500e3, np.nan], [-900e3, -1200e3]])
    c = evaluate_demag(res, data, tolerance=0.0).cases[0]
    assert c.min_margin == pytest.approx(-1200e3 + 1000e3) and c.demag_share > 0


def test_short_circuit_beyond_a_coarse_map_ends_soon():
    """A map whose edge inductances are negative (coarse grid, strong saturation): far beyond it the continued fluxes fit
    no current. The transient ends there (it went on for minutes), and "Automatic" stops as soon as it leaves the map."""
    from torqueforge.femm.fluxmap import PolarFluxMap

    gammas = np.array([-90.0, -45.0, 0.0, 45.0, 90.0])
    psi_d = np.array([[0.3179] * 5, [0.5409, 0.4247, 0.2375, 0.0379, -0.0754], [0.5992, 0.4459, 0.1767, -0.1348, -0.3606]])
    psi_q = np.array([[-5e-4] * 5, [6.7e-3, 0.3383, 0.4848, 0.4709, -5e-4], [8.9e-3, 0.4015, 0.5716, 0.5342, 2.24e-2]])
    fm = PolarFluxMap(model=SimpleNamespace(pole_pairs=3), rotor_angle_mech=0.0, current_unit="A",
                      currents=np.array([0.0, 100.0, 200.0]), gammas=gammas, psi_d=psi_d, psi_q=psi_q,
                      torque=np.zeros((3, 5)), psi_abc=np.zeros((3, 5, 3)), flux_linkage_per_turn=False,
                      solve_seconds=0.0, i_rated=200.0)
    kw = {"speed_rpm": 1228.9, "pole_pairs": 3, "r_phase": 0.1729, "i_rated": 200.0, "prefault": (-144.5, 138.3),
          "maps": fm}
    assert short_circuit("maps", within=True, **kw) is None
    from torqueforge.femm.short_circuit import maps_flux

    flux, _inside = maps_flux(fm)
    r = short_circuit("maps", **kw)
    assert 10 < len(r.t) < 721 and np.isfinite(r.peak_id) and np.isnan(r.steady_id)
    w = 1228.9 / 60 * 2 * np.pi * 3
    psi = np.array([flux(d, q) for d, q in zip(r.i_d, r.i_q, strict=True)])
    # the currents fit the equations up to the end: dψ_d/dt = −R·i_d + ω·ψ_q
    lhs = np.diff(psi[:, 0]) / np.diff(r.t)
    rhs = -0.1729 * r.i_d + w * psi[:, 1]
    assert np.allclose(lhs, 0.5 * (rhs[1:] + rhs[:-1]), atol=3e-3 * w * 0.6)
    assert any("fit no current" in n for n in r.notes) and any("leaves the flux maps" in n for n in r.notes)


@pytest.mark.parametrize("stop", [None, lambda d, q, psi: d < -120.0])
def test_browser_version_of_the_short_circuit_is_the_same(stop):
    """The browser version integrates curves with plain numbers (webversion/web/speed.py): same call, same result."""
    import importlib.util
    from pathlib import Path

    from torqueforge.femm.short_circuit import linear_flux, simulate

    path = Path(__file__).resolve().parents[1] / "webversion" / "web" / "speed.py"
    spec = importlib.util.spec_from_file_location("speed_of_the_browser", path)
    speed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(speed)
    args = linear_flux(0.25, 1e-3, 2e-3), (-50.0, 100.0), 942.0, 0.03, 200.0
    ours, web = simulate(*args, stop=stop), speed.simulate(*args, stop=stop)
    assert len(ours[0]) == len(web[0]) and (stop is None) == (len(ours[0]) == 721)
    for x, y in zip(ours, web, strict=True):
        assert np.allclose(x, y, rtol=1e-9, atol=1e-6)
