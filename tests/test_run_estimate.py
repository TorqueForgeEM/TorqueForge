"""The progress rings between the solver's reports: estimated from the time (drawing, solutions on the FEMM
instances), so that they turn on instead of jumping in large steps. Only display; no FEMM run."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from torqueforge.gui.analysis_cards import RunEstimate


def _shares(est, key, parts, times, expected=0):
    return [est.share(key, parts, t, expected) for t in times]


def test_the_ring_turns_while_the_model_is_drawn():
    est = RunEstimate(instances=2, sec_per_solution=1.0, draw_seconds=2.0, now=0.0)
    s = _shares(est, "static", ["static"], [0.2, 0.6, 1.0, 1.5, 3.0, 6.0], expected=1)
    assert s == sorted(s) and s[0] > 0.0 and s[-1] > s[0]
    assert s[-1] < 2.0 / 3.0  # (drawing: 2 s of an expected 2 + 1 s – never beyond it)


def test_one_solution_is_not_a_single_step():
    est = RunEstimate(instances=4, sec_per_solution=1.0, draw_seconds=1.0, now=0.0)
    est.report("static", 0, 1, 1.0)
    s = _shares(est, "static", ["static"], [1.1, 1.3, 1.5, 1.8, 2.5], expected=1)
    assert s == sorted(s) and len(set(s)) == len(s)  # it goes on all the time …
    assert 0.5 <= s[0] and s[-1] < 0.99  # … from the drawn model, below the end until the solver reports it


def test_never_ahead_of_the_next_report_and_never_back():
    est = RunEstimate(instances=2, sec_per_solution=1.0, draw_seconds=1.0, now=0.0)
    est.report("rotation", 0, 36, 1.0)
    t_solve = 1.0 * 36 / 2
    shown = []
    for k, t in enumerate([1.0 + 0.5 * i for i in range(1, 20)]):
        if k % 2 == 1:
            est.report("rotation", k + 1, 36, t)
        s = est.share("rotation", ["rotation"], t + 0.4)
        done = est.parts["rotation"][0]
        assert s <= (1.0 + (done + 2) / 36 * t_solve) / (1.0 + t_solve) + 1e-9  # (2 solutions in flight at most)
        shown.append(s)
    assert shown == sorted(shown)


def test_an_analysis_waiting_behind_others_does_not_run_ahead():
    est = RunEstimate(instances=2, sec_per_solution=1.0, draw_seconds=1.0, now=0.0)
    est.report("fluxmap", 0, 50, 1.0)  # counted first: the two instances work on it
    est.report("static", 0, 1, 1.0)
    before = est.share("static", ["static"], 1.0)
    assert est.share("static", ["static"], 20.0) == pytest.approx(before)  # (no free instance for it yet)
    assert est.share("fluxmap", ["fluxmap"], 2.0) > est.share("fluxmap", ["fluxmap"], 1.0) - 1e-12


def test_the_time_per_solution_is_learnt_after_the_first_ones():
    est = RunEstimate(instances=1, sec_per_solution=5.0, draw_seconds=1.0, now=0.0)
    est.report("rotation", 0, 10, 1.0)
    est.report("rotation", 1, 10, 4.0)  # (the first one: meshing – not counted)
    est.report("rotation", 2, 10, 4.5)
    est.report("rotation", 3, 10, 5.0)
    assert est._tau(5.0) == pytest.approx(0.5)
    assert est.drawn_seconds() == pytest.approx(1.0)
