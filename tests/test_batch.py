"""Batch runs (``torqueforge.batch``): cases in worker processes, errors per case, cancelling, real FEMM results."""

from __future__ import annotations

import pytest

from torqueforge.batch import run_batch
from torqueforge.engine import CancelToken, Session


def test_a_bad_case_gives_an_error_and_the_others_go_on():
    seen = []
    cases = [{"no_such_input": 1}, {"stator_outer_radius": -5.0}]
    res = run_batch(Session("ipmsm_v"), cases, ["static"], workers=2, on_result=seen.append)
    assert [r.index for r in res] == [0, 1] and len(seen) == 2
    assert not any(r.ok for r in res)
    assert "no_such_input" in res[0].error and "stator_outer_radius" in res[1].error


def test_cancelled_before_the_start_solves_nothing():
    token = CancelToken()
    token.cancel()
    assert run_batch(Session("ipmsm_v"), [{}, {}], ["static"], workers=1, cancel=token) == []


def test_no_analysis_is_refused():
    with pytest.raises(ValueError, match="at least one analysis"):
        run_batch(Session("ipmsm_v"), [{}], [])


@pytest.mark.femm
def test_parallel_cases_equal_single_runs():
    base = Session("ipmsm_v")
    cases = [{"air_gap": 0.8}, {"air_gap": 1.2}]
    res = run_batch(base, cases, ["static"], workers=2, femm_processes=2)
    assert all(r.ok for r in res), [r.error for r in res]
    for case, r in zip(cases, res, strict=True):
        s = base.copy()
        s.update(case)
        s.run("static")
        assert r.metrics["static_torque"] == pytest.approx(s.metrics()["static_torque"], rel=1e-9)
    assert res[0].metrics["static_torque"] != res[1].metrics["static_torque"]
