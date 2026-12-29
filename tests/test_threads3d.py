"""The threads of the 3D solutions stay within the share a run gets from the process budget; the results do not depend on
it beyond the round-off of the solver."""

from __future__ import annotations

import multiprocessing
import os
import time

import numpy as np
import pytest

from torqueforge.engine import new_session, set_femm_budget
from torqueforge3d.afm import parallel

KINDS = ("axial", "transverse")
SMALL = {"axial": {"slots": 12, "pole_pairs": 5, "model": "fem3d", "mesh_3d_quality": "coarse"},
         "transverse": {"mesh_3d_quality": "coarse"}}


def test_the_share_is_split_between_the_worker_processes(monkeypatch):
    pytest.importorskip("ngsolve")
    from torqueforge3d.fem import pardiso

    monkeypatch.setattr(os, "cpu_count", lambda: 28)
    monkeypatch.setattr(parallel, "memory_gb", lambda: (1e3, 1e3))
    assert [parallel.threads(w) for w in (1, 2, 3)] == [21, 10, 7] and parallel.workers(12, 1000) == 3
    before = pardiso.max_threads()
    for share in (1, 4, 7, 13):
        with parallel.thread_share(share):
            if before:
                assert pardiso.max_threads() <= share
            for requested in (0, 1, 2, 5):
                w = parallel.workers(12, 1000, requested)
                assert w * parallel.threads(w) <= share
    assert parallel.threads(1) == 21 and pardiso.max_threads() == before
    with parallel.thread_share(0):
        assert parallel.threads(1) == 21


@pytest.mark.parametrize("kind", KINDS)
def test_every_job_of_a_limited_run_carries_its_share(kind):
    """In the calling process and in the child process alike; without a budget there is no limit."""
    s = new_session(kind)
    s.update(SMALL[kind])
    s.select_analyses("static")
    seen = []

    class Stop(Exception):
        pass

    def run_job(job, *_):
        seen.append(job.get("threads"))
        raise Stop

    s._run_job = run_job
    for budget in (3, None):
        set_femm_budget(budget)
        try:
            with pytest.raises(Stop):
                s.run()
        finally:
            set_femm_budget(None)
    assert seen == [3, None]


def _cores_used(job: dict, kind: str, conn) -> None:
    """The CPU time per second a job uses in a process of its own (its threads that work at once)."""
    if kind == "axial":
        from torqueforge3d.afm.worker import run_job
    else:
        from torqueforge3d.tfm.worker import run_job
    run_job(job)  # (imports, the thread pools)
    wall, cpu = time.perf_counter(), time.process_time()
    run_job(job)
    conn.send((time.process_time() - cpu) / (time.perf_counter() - wall))


@pytest.mark.parametrize("kind", KINDS)
def test_a_share_of_one_thread_keeps_one_core_busy(kind):
    pytest.importorskip("ngsolve")
    s = new_session(kind)
    s.update(SMALL[kind] | {"processes_3d": 1})
    p = s.params()
    job = s.job("static", "fem3d", None, p) | {"threads": 1}
    ctx = multiprocessing.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=_cores_used, args=(job, kind, child))
    proc.start()
    child.close()
    assert conn.poll(300)
    used = conn.recv()
    proc.join(30)
    assert used < 1.3


@pytest.mark.parametrize("kind", KINDS)
def test_the_results_do_not_depend_on_the_share(kind):
    pytest.importorskip("ngsolve")
    out = []
    for budget, processes in ((None, 1), (1, 1), (12, 2)):
        s = new_session(kind)
        s.update(SMALL[kind] | {"processes_3d": processes, "steps_per_60": 2})
        set_femm_budget(budget)
        try:
            s.run("rotation")
        finally:
            set_femm_budget(None)
        out.append(s.results.rotation["fem3d"])
    ref = out[0]
    for r in out[1:]:
        np.testing.assert_allclose(r.torque, ref.torque, rtol=1e-6, atol=1e-6 * np.abs(ref.torque).max())
        np.testing.assert_allclose(r.psi, ref.psi, rtol=0, atol=1e-6 * np.abs(ref.psi).max())


def test_a_batch_shares_the_threads_out():
    pytest.importorskip("ngsolve")
    from torqueforge.batch import run_batch

    base = new_session("transverse")
    base.update(SMALL["transverse"])
    cases = [{"phase_current": 5.0}, {"phase_current": 15.0}]
    res = run_batch(base, cases, ["static"], workers=2, femm_processes=4)
    assert all(r.ok for r in res), [r.error for r in res]
    for case, r in zip(cases, res, strict=True):
        s = base.copy()
        s.update(case)
        s.run("static")
        assert r.metrics["static_torque"] == pytest.approx(s.metrics()["static_torque"], rel=1e-6)
