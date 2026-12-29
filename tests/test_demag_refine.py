"""Demagnetisation: the critical current re-solved at the estimate, the short circuit with the saturated FEMM
characteristics, the temperature range of the coercivity and the d-axis of a hybrid rotor – without FEMM: the
"solutions" come from analytic fields."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.demag import (
    CURVE_RATIO,
    MAX_CURVE_REFINE,
    MAX_REFINE,
    DemagCase,
    DemagData,
    DemagResult,
    curve_temperatures,
    element_currents,
    evaluate_demag,
    refinement_current,
    solved_ladder,
)
from torqueforge.femm.short_circuit import (
    Q_FRACTIONS,
    characteristic_flux,
    linear_flux,
    saturated_short_circuit,
    short_circuit,
    simulate,
)

DATA = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, knee=1.0, temp=100.0, label="test grade")
HK = DATA.hk(100.0)  # 600 kA/m


def _h_of(i, h0, scale):
    """A saturating machine: H_∥ per element falls with the current, steeply at first, then flattening (buried
    magnets: bridges and rotor iron saturate) – a secant from no load to a large current is too flat."""
    i = np.asarray(i, dtype=float)
    return h0 - scale * 120e3 * np.tanh(i / 80.0)[..., None] - scale * 40e3 * (i / 100.0)[..., None]


H0 = np.array([-100e3, -200e3, -250e3, -300e3, -350e3, -400e3])
SCALE = np.array([1.0, 1.2, 0.9, 1.0, 1.1, 1.3])


def _check(i_case=400.0, extra=(), temp=100.0, i_rated=200.0):
    """A check along −i_d with the solutions at no load, at ``i_case`` and at ``extra`` (one position)."""
    m = len(H0)
    case = lambda i: DemagCase("overcurrent", -i, 0.0, _h_of(i, H0, SCALE)[None, :] if np.ndim(i) == 0 else None)
    res = DemagResult(base=SimpleNamespace(element_centroids=np.zeros((m, 2))), elements=np.arange(m), areas=np.ones(m),
                      piece=np.zeros(m, dtype=int), rotor_angles=np.zeros(1), temp=temp, mu_r=1.05, hc=900e3,
                      i_rated=i_rated, current_unit="A",
                      cases={"noload": DemagCase("noload", 0.0, 0.0, H0[None, :].copy()), "overcurrent": case(i_case)},
                      checks=("overcurrent",))
    res.ladders["overcurrent"] = [case(i) for i in extra]
    return res, case


def _exact(tol, hk=HK, h_shift=None):
    """Critical current of the analytic machine (bisection on the share)."""
    def share(i):
        h = _h_of(i, H0, SCALE) + (0 if h_shift is None else h_shift)
        return np.mean(h <= -hk)
    lo, hi = 0.0, 5000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if share(mid) <= tol else (lo, mid)
    return hi


def _refine(res, case, data=DATA, tol=0.01, curve=False):
    cap = 4 * max(res.cases["overcurrent"].current, res.i_rated)
    temps = curve_temperatures(res, data) if curve else None
    for _ in range((MAX_CURVE_REFINE if curve else MAX_REFINE) + 1):  # the last pass only checks
        cur, h = solved_ladder(res, "overcurrent")
        i = refinement_current(cur, h, res.areas, data, res.temp, tol, cap, temps, low=0.25 * res.i_rated)
        if i is None:
            return True
        res.ladders["overcurrent"].append(case(i))
    return False


# ---------------------------------------------------------------------------------------------- critical current
def test_two_solutions_reproduce_the_linear_estimate():
    """With no load and the case only, H_∥ is linear between them: the former estimate (factor on the case current)."""
    h0, h1 = np.array([[-100e3, -400e3]]), np.array([[-300e3, -500e3]])
    s = element_currents(np.array([0.0, 100.0]), np.stack([h0, h1]), 600e3)
    np.testing.assert_allclose(s, [(600e3 - 100e3) / 200e3 * 100, (600e3 - 400e3) / 100e3 * 100])
    # beyond the last solution along its last segment; rising field: never
    s = element_currents(np.array([0.0, 50.0, 100.0]), np.stack([h0, h1, h1 - 100e3]), 600e3)
    assert s[0] == pytest.approx(100 + (600e3 - 400e3) / 100e3 * 50) and s[1] == pytest.approx(100.0)
    assert math.isinf(element_currents(np.array([0.0, 100.0]), np.stack([h0, h0 + 1e3]), 600e3)[0])


def test_critical_current_is_re_solved_until_confirmed():
    """The case far above the critical current – the linear estimate is on the unsafe side; re-solved at the
    estimate it converges on the critical current of the machine and is confirmed by a solution within 1 %."""
    exact = _exact(0.2)
    res, case = _check(i_case=4 * exact)
    first = evaluate_demag(res, DATA, tolerance=0.2).cases[0]
    assert first.crit_current > 1.1 * exact and not first.crit_confirmed  # linear: well above (unsafe)
    assert any("not confirmed by a FEMM solution" in n for n in evaluate_demag(res, DATA, tolerance=0.2).notes)
    assert _refine(res, case, tol=0.2)
    c = evaluate_demag(res, DATA, tolerance=0.2).cases[0]
    assert c.crit_current == pytest.approx(exact, rel=0.01) and c.crit_confirmed
    assert len(res.ladders["overcurrent"]) <= MAX_REFINE  # (FEMM machines: 2 … 4; this tanh field is extreme)
    lo, hi = c.crit_bracket
    assert lo <= c.crit_current <= hi
    # a case below the critical current: re-solved above it
    res2, case2 = _check(i_case=0.4 * exact)
    assert _refine(res2, case2, tol=0.2)
    assert evaluate_demag(res2, DATA, tolerance=0.2).cases[0].crit_current == pytest.approx(exact, rel=0.01)


def test_temperature_curve_is_bracketed_by_solutions():
    """The critical current over the magnet temperature: re-solved until solutions bracket every point (within the
    current range refined) within ×1.5; dashed (unconfirmed) parts are reported."""
    exact = _exact(0.2)
    res, case = _check(i_case=4 * exact, i_rated=exact)
    assert _refine(res, case, tol=0.2)
    before = evaluate_demag(res, DATA, tolerance=0.2).cases[0]
    assert not before.curve_confirmed[np.isfinite(before.crit_curve)].all()
    assert _refine(res, case, tol=0.2, curve=True)
    c = evaluate_demag(res, DATA, tolerance=0.2).cases[0]
    inside = (c.crit_curve >= 0.25 * res.i_rated) & (c.crit_curve <= 4 * c.current)
    assert c.curve_confirmed[inside].all() and np.all(np.asarray(c.curve_ratio)[inside] <= CURVE_RATIO + 1e-9)
    # every point against the exact curve of the model (no-load field ∝ B_r(T), knee ∝ H_cJ(T))
    for t, i in zip(c.temps[inside], c.crit_curve[inside], strict=True):
        shift = H0 * (DATA.br_factor(t) / DATA.br_factor(100.0) - 1)
        assert i == pytest.approx(_exact(0.2, DATA.hk(t), shift), rel=0.03)


def test_imax_above_the_critical_current_is_reported():
    """Î_max above the critical current (−i_d) – a note, the flag for the warnings and the line in the plot."""
    from matplotlib.figure import Figure

    from torqueforge.femm import plots

    exact = _exact(0.2)
    res, case = _check(i_case=2 * exact, i_rated=1.5 * exact)
    _refine(res, case, tol=0.2)
    ev = evaluate_demag(res, DATA, tolerance=0.2)
    assert ev.imax_above_critical is ev.cases[0] and ev.i_max == pytest.approx(1.5 * exact)
    assert any("lies above the critical current" in n for n in ev.notes)
    fig = Figure()
    plots.plot_demag_temperature(fig, ev, res)
    assert any("Î_max" in t.get_text() for t in fig.axes[0].get_legend().get_texts())
    res.i_rated = 0.5 * exact
    assert evaluate_demag(res, DATA, tolerance=0.2).imax_above_critical is None


# ---------------------------------------------------------------------------------------------- temperature range
def test_the_solved_temperature_is_a_point_of_the_curve():
    """NdFeB solved below 20 °C – the curve starts there and contains the solved point."""
    res, _ = _check(temp=-20.0)
    data = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, knee=1.0, temp=-20.0)
    c = evaluate_demag(res, data, tolerance=0.2).cases[0]
    assert c.temps[0] == -20.0
    assert c.crit_curve[0] == pytest.approx(c.crit_current)


def test_coercivity_beyond_its_temperature_range_is_named():
    """H_cJ(T) of the linear coefficient reaches zero – a clear note instead of an extrapolation factor 0, and
    the curve ends there."""
    data = DemagData(hcj20=1000e3, alpha_hcj=-0.6, alpha_br=-0.1, knee=1.0, temp=100.0, tw_max=160.0, label="N")
    assert data.hcj_zero_temp == pytest.approx(20 + 100 / 0.6)
    res, _ = _check()
    ev = evaluate_demag(res, data, tolerance=0.2)
    c = ev.cases[0]
    assert np.isnan(c.crit_curve[c.temps > data.hcj_zero_temp]).all()
    assert any("reaches zero at 187 °C" in n and "ends there" in n for n in ev.notes)
    hot = DemagData(hcj20=1000e3, alpha_hcj=-0.6, alpha_br=-0.1, temp=200.0, label="N")
    res_hot, _ = _check(temp=200.0)
    notes = evaluate_demag(res_hot, hot, tolerance=0.2).notes
    assert any("outside its range of validity" in n for n in notes)
    assert not any("factor 0.00" in n for n in notes)


# ---------------------------------------------------------------------------------------------- short circuit
PSI, L0, IS = 0.32, 4.4e-3, 180.0


def _sat_flux(i_d, i_q):
    """A buried-magnet machine with d-axis saturation towards negative i_d, a saturating q-axis and cross coupling."""
    psi_d = PSI + L0 * IS * math.tanh(i_d / IS) if i_d < 0 else PSI + L0 * i_d
    psi_d -= 0.12e-3 * abs(i_q) * min(1.0, abs(i_d) / 100.0)
    psi_q = 9e-3 * 60.0 * math.tanh(i_q / 60.0) * (1 - 0.15 * min(1.0, abs(i_d) / 200.0))
    return psi_d, psi_q


@pytest.mark.parametrize("speed, pre", [(1500.0, (-90.0, 75.0)), (10000.0, (-90.0, 75.0)), (1500.0, (0.0, 0.0)),
                                        (400.0, (-90.0, 75.0))])
def test_saturated_characteristics_match_the_saturated_transient(speed, pre):
    """The peak of the saturated FEMM characteristics (re-solved at the peak) agrees with the transient of the
    saturated machine itself within 2 %; the linear model with L_d at −Î stays well below (not conservative)."""
    i_rated, p, r = 120.0, 3, 0.17
    w = speed / 60 * 2 * math.pi * p
    ref = float(np.min(simulate(_sat_flux, pre, w, r, i_rated)[1]))
    calls = []

    def solve(i_d, i_q):
        calls.append((i_d, i_q))
        return _sat_flux(i_d, i_q)

    sc = saturated_short_circuit(solve, speed_rpm=speed, pole_pairs=p, r_phase=r, i_rated=i_rated, prefault=pre,
                                 psi_prefault=_sat_flux(*pre),
                                 d_points=[(-2 * i_rated, _sat_flux(-2 * i_rated, 0)[0]), (0.0, PSI)],
                                 q_points={f * i_rated: _sat_flux(0, f * i_rated)[1] for f in Q_FRACTIONS},
                                 r_cold=0.75 * r)
    assert sc.method == "fem" and sc.peak_id == pytest.approx(ref, rel=0.02)
    assert (sc.peak_id, sc.peak_iq) == calls[-1] and sc.solutions == len(calls) <= 5
    assert sc.cold_id < sc.peak_id  # a cold winding damps less
    l_d = (_sat_flux(-i_rated, 0)[0] - PSI) / -i_rated
    lin = short_circuit("linear", speed_rpm=speed, pole_pairs=p, r_phase=r, i_rated=i_rated, prefault=pre,
                        linear=(PSI, l_d, _sat_flux(0, i_rated)[1] / i_rated))
    assert lin.peak_id > 1.08 * ref  # less negative: underestimated
    assert any("not conservative" in n for n in lin.notes)


def test_characteristics_reproduce_their_solutions():
    """The model through the solved points: exact there (ψ_d at the d-axis points and before the fault, ψ_q there)."""
    pre = (-60.0, 80.0)
    d_pts = [(-200.0, _sat_flux(-200.0, 0)[0]), (0.0, PSI)]
    q_pts = {f * 120.0: _sat_flux(0, f * 120.0)[1] for f in Q_FRACTIONS}
    flux = characteristic_flux(d_pts, q_pts, pre, _sat_flux(*pre), 120.0)
    assert flux(*pre) == pytest.approx(_sat_flux(*pre))
    assert flux(-200.0, 0.0)[0] == pytest.approx(d_pts[0][1]) and flux(0.0, 0.0)[0] == pytest.approx(PSI)
    # beyond the points: continued linearly (no cubic overshoot)
    a, b, c = (flux(x, 0.0)[0] for x in (-300.0, -400.0, -500.0))
    assert a - b == pytest.approx(b - c)


def test_linear_model_is_labelled_not_conservative():
    r = short_circuit("linear", speed_rpm=3000, pole_pairs=4, r_phase=0.0, i_rated=50.0, linear=(0.1, 2e-3, 5e-3))
    assert any("not conservative" in n for n in r.notes)


def test_manual_short_circuit_plot_has_no_transient():
    """The manual factor has no transient (and no speed, resistance or operating point)."""
    from matplotlib.figure import Figure

    from torqueforge.femm import plots

    sc = short_circuit("manual", speed_rpm=math.nan, pole_pairs=4, r_phase=math.nan, i_rated=50.0, k_manual=2.0)
    fig = Figure()
    plots.plot_short_circuit(fig, sc)
    assert "set by hand" in fig.axes[0].texts[0].get_text()


# ---------------------------------------------------------------------------------------------- hybrid rotor
def test_d_axis_is_the_field_winding_axis():
    """The magnets of a hybrid rotor always aid the field winding (opposing ones are the same machine at a
    negative field current): the d-axis is the field winding's axis – no 180° shift (an attribute of an old model is
    ignored)."""
    from torqueforge.femm.runner import dq_angle

    m = SimpleNamespace(pole_pairs=4, a_axis_el=30.0)
    base = float(dq_angle(m, 10.0))
    assert base == pytest.approx(4 * 10 + 90 - 30)
    m.d_axis_shift_el = 180.0
    assert float(dq_angle(m, 10.0)) == pytest.approx(base)


def test_linear_flux_helper_unchanged():
    assert linear_flux(0.1, 2e-3, 5e-3)(-10.0, 4.0) == pytest.approx((0.08, 0.02))
