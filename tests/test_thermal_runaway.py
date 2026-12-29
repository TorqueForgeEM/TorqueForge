"""Steady temperatures where the cooling is weak: converged, and none at all for a thermal runaway (a 12/10 machine at
15 A/mm² with natural cooling once showed −800 °C)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from torqueforge.api import Model
from torqueforge.thermal import evaluate, plots
from torqueforge.thermal.analysis import T_CEILING, Solver, initial_state, transient
from torqueforge.thermal.section_analytic import analytic_section
from torqueforge.thermal.setup import thermal_setup

LOSSES = {"p_cu": 1400.0, "p_field": 0.0, "p_fe_teeth": 250.0, "p_fe_yoke": 180.0, "p_fe_rot": 80.0, "p_pm": 1200.0,
          "p_sleeve": 0.0, "p_wedge": 0.0}


@pytest.fixture(scope="module")
def solver() -> Solver:
    inp = Model("ipmsm_v")._inp
    inp["cooling"] |= {"th_jacket": False, "th_oil": False, "th_shaft_cool": False, "th_air": "natural"}
    ts = thermal_setup(inp)
    return Solver(ts, *analytic_section(ts))


def scaled(f: float) -> dict:
    return {k: f * v for k, v in LOSSES.items()}


def by_small_steps(solver, losses, h=300.0):
    """Reference: the machine heated up in equal small steps; None beyond the ceiling."""
    t = initial_state(solver, solver.network(3000.0, losses)[0], 40.0)
    for _ in range(3000):
        net, _ = solver.network(3000.0, losses, t)
        new = net.step(t, h)
        change = max(abs(new[k] - t[k]) for k in net.names)
        t = new
        if max(t.values()) > T_CEILING:
            return None
        if change < 1e-4:
            return t
    raise AssertionError("not settled")


def test_steady_state_equals_the_heating_up_in_small_steps(solver):
    settled = 0
    for f in (0.05, 0.15, 0.25, 0.35, 0.5, 1.5):
        ref = by_small_steps(solver, scaled(f))
        net, t, _ = solver.steady(3000.0, scaled(f))
        if ref is None:
            assert solver.runaway(t)
            continue
        settled += 1
        assert max(abs(t[k] - ref[k]) for k in net.names) < 0.1
        # the start does not matter, nor does an unusable one
        for start in ({k: v + 60.0 for k, v in t.items()}, dict.fromkeys(t, -600.0), dict.fromkeys(t, float("nan"))):
            again = solver.steady(3000.0, scaled(f), start)[1]
            assert max(abs(t[k] - again[k]) for k in net.names) < 0.1
    assert 3 <= settled <= 5  # both kinds occur


def test_runaway_gives_a_reason_and_no_temperatures(solver, monkeypatch):
    monkeypatch.setattr(evaluate, "setup_of", lambda inp: solver.ts)
    monkeypatch.setattr(evaluate, "losses_of_point", lambda *a: scaled(1.5))
    th, _ = evaluate.thermal_of({}, None, {"losses": SimpleNamespace()}, {"speed_rpm": 3000.0})
    assert th.point is None and "keeps heating up" in th.runaway and "after" in th.runaway
    assert any(th.runaway in n for n in th.notes)
    rows = plots.summary_rows(th)
    assert any("no steady temperatures" in r[2] for r in rows) and not any(r[3] == "°C" for r in rows)
    for draw in (plots.plot_point_temperatures, lambda f, r: plots.plot_network(f, r, r.solver),
                 lambda f, r: plots.plot_section_detail(f, r, r.solver), plots.plot_section_temperatures):
        fig = Figure()
        draw(fig, th)
        assert "No steady temperatures" in fig.axes[0].texts[0].get_text()


def test_time_to_the_limit_is_that_of_the_transient(solver):
    t, part = solver.time_to_limit(3000.0, scaled(1.5))
    times = np.linspace(0.0, 1.2 * t, 400)
    tr = transient(solver, times, np.full(400, 3000.0), [scaled(1.5)] * 400, 40.0)
    at = lambda i: min(solver.margins({k: v[i] for k, v in tr["temps"].items()}, tr["groups"]).values())
    first = next(i for i in range(400) if at(i) <= 0)
    assert times[first] == pytest.approx(t, rel=0.02)
    assert part in solver.limits
    assert solver.time_to_limit(3000.0, scaled(0.02)) == (float("inf"), "")


def test_transient_beyond_the_ceiling_ends_without_values(solver):
    times = np.linspace(0.0, 2e5, 200)
    tr = transient(solver, times, np.full(200, 3000.0), [scaled(3.0)] * 200, 40.0)
    v = tr["temps"]["winding.0"]
    assert len(v) == 200 and np.isfinite(v[1]) and np.isnan(v[-1]) and np.nanmax(v) <= T_CEILING
