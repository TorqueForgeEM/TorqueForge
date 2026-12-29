"""FEMM run robustness without FEMM: a FEMM process that ends during a run, the FEMM time of the analyses of a
batch, FEMM that starts but does not answer, the work folder (taken by a file, missing)."""

import os
import sys
import threading
import time
import types

import pytest

from torqueforge.femm import runner
from torqueforge.femm.runner import FemmLostError, FemmStudy, _Instance, _Job, instance_lost


class _Session:
    def __init__(self, log):
        self.log = log

    def close(self):
        self.log.append("closed")


class _FakeInstance(_Instance):
    """An instance whose 'FEMM' solves a job to (rotor, phase) – the same whichever instance solves it – and whose
    process ends (ConnectionResetError, as WinError 10054) when ``crash(self, job)`` says so."""

    def __init__(self, study, index, crash=None, start_ok=lambda inst: True, delay=0.0):
        super().__init__(study, index, None)
        self.crash, self.start_ok, self.delay = crash, start_ok, delay
        self.starts, self.solved, self.log = 0, [], []

    def start(self):
        if self.f is None:
            self.starts += 1
            if not self.start_ok(self):
                raise RuntimeError("FEMM launched but TCP connection failed")
            self.f = _Session(self.log)

    def solve(self, job):
        if self.delay:
            time.sleep(self.delay * (job.scale or 1.0))
        if self.crash is not None and self.crash(self, job):
            raise ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
        self.solved.append(job.rotor)
        return (job.rotor, job.phase)


def _study(n, **kw):
    study = object.__new__(FemmStudy)
    study.fem = "unused.fem"
    study.uid = 0
    study.say = lambda _msg: None
    study.should_stop = lambda: False
    study._local = threading.local()
    study.headless = True
    study.instances = [_FakeInstance(study, i, **kw) for i in range(n)]
    return study


def _jobs(n, **kw):
    return [_Job(float(k), 10.0 * k, text=f"job {k}", **kw) for k in range(n)]


def test_lost_connection_is_recognised():
    assert instance_lost(ConnectionResetError(10054, "reset")) and instance_lost(BrokenPipeError())
    assert instance_lost(ConnectionAbortedError(10053, "aborted")) and instance_lost(RuntimeError("Connection to FEMM lost"))
    e = OSError("x")
    e.winerror = 10054
    assert instance_lost(e)
    assert not instance_lost(RuntimeError("FEMM returns:\nbad")) and not instance_lost(ValueError("x"))


def test_an_ended_helper_hands_its_job_to_the_others():
    """Helper 1 ends at its second solution and cannot be restarted – the run completes on the others, every
    result exact (the lost job solved again from scratch)."""
    def crash(inst, job):
        return inst.index == 1 and len(inst.solved) == 1

    study = _study(3, crash=crash, start_ok=lambda inst: inst.starts == 1, delay=0.002)
    jobs = _jobs(40)
    out = study._run(jobs)
    assert out == [(j.rotor, j.phase) for j in jobs]
    dead = study.instances[1]
    assert dead.dead and dead.restarts == 1 and dead.f is None
    assert sorted(r for inst in study.instances for r in inst.solved) == [j.rotor for j in jobs]  # each solved once
    # the next analysis of the study runs on the remaining instances
    assert study._run(_jobs(5)) == [(float(k), 10.0 * k) for k in range(5)] and len(dead.solved) == 1


def test_a_single_instance_is_restarted_once():
    hits = []

    def crash(inst, job):
        if job.rotor == 3.0 and not hits:
            hits.append(1)
            return True
        return False

    study = _study(1, crash=crash)
    jobs = _jobs(6)
    assert study._run(jobs) == [(j.rotor, j.phase) for j in jobs]
    inst = study.instances[0]
    assert inst.restarts == 1 and inst.starts == 2 and not inst.dead and inst.log == ["closed"]


def test_every_instance_ended(monkeypatch):
    monkeypatch.setattr(runner, "MAX_JOB_CRASHES", 10)  # (no job fails twice before every instance has ended)
    study = _study(2, crash=lambda inst, job: True, start_ok=lambda inst: inst.starts == 1)
    with pytest.raises(FemmLostError, match="Every FEMM process of this run ended"):
        study._run(_jobs(8))
    with pytest.raises(FemmLostError):  # nothing left to run on
        study._run(_jobs(2))


def test_a_solution_that_crashes_femm_stops_the_run():
    study = _study(3, crash=lambda inst, job: job.rotor == 4.0)
    with pytest.raises(FemmLostError, match=f"{runner.MAX_JOB_CRASHES} times while solving 'job 4'"):
        study._run(_jobs(10))


def test_no_restart_after_cancel():
    """Stop pressed and the hung FEMM ended for it: the lost connection is the cancel, not a crash to recover from."""
    flag = []

    def crash(inst, job):
        if job.rotor == 3.0:
            flag.append(1)
            return True
        return False

    study = _study(2, crash=crash)
    study.should_stop = lambda: bool(flag)
    with pytest.raises(RuntimeError, match="Cancelled"):
        study._run(_jobs(10))
    assert not any(inst.restarts for inst in study.instances)


def test_other_errors_stop_the_run_at_once():
    def crash(inst, job):
        if job.rotor == 2.0:
            raise ValueError("bad model")
        return False

    study = _study(2, crash=crash)
    with pytest.raises(ValueError, match="bad model"):
        study._run(_jobs(10))
    assert not any(inst.dead or inst.restarts for inst in study.instances)


def test_groups_reduce_over_a_retried_job():
    hits = []

    def crash(inst, job):
        if job.rotor == 5.0 and not hits:
            hits.append(1)
            return True
        return False

    study = _study(3, crash=crash, delay=0.001)
    red = lambda r: sum(x[0] for x in r)
    jobs = [_Job(float(k), 0.0, reduce=red) for k in range(8)]
    out = study._run(jobs)
    assert out[0] == sum(range(8)) and all(x is None for x in out[1:])


def test_femm_time_of_the_parts_of_a_batch():
    """Each analysis of a batch gets its share of the wall-clock time by the FEMM time of its own
    solutions (here 3 : 1); together the whole time, one analysis alone all of it."""
    study = _study(2, delay=0.02)
    got = []
    asm = lambda r, s: got.append(s) or len(r)
    t0 = time.perf_counter()
    assert study.execute([(_jobs(6, scale=3.0), asm), (_jobs(6, scale=1.0), asm)]) == [6, 6]
    wall = time.perf_counter() - t0
    assert sum(got) <= wall and sum(got) > 0.8 * wall
    assert got[0] / got[1] == pytest.approx(3.0, rel=0.35)
    got.clear()
    t0 = time.perf_counter()
    study.execute([(_jobs(4), asm)])
    assert got[0] == pytest.approx(time.perf_counter() - t0, abs=0.02)


def test_femm_not_answering_says_where_and_why(monkeypatch, tmp_path):
    """FEMM starts but does not answer – the folder, the port and the usual causes, not pyfemm's bare text."""
    def session(port, headless, text="FEMM launched but TCP connection failed"):
        raise RuntimeError(text)

    monkeypatch.setitem(sys.modules, "femm", types.SimpleNamespace(FemmSession=session))
    monkeypatch.setattr("torqueforge.femm.locate.find_femm_dir", lambda: str(tmp_path))
    with pytest.raises(RuntimeError) as e:
        runner.open_session(True, "femm")
    msg = str(e.value)
    assert str(tmp_path) in msg and "port" in msg and "firewall" in msg and "by hand" in msg
    monkeypatch.setitem(sys.modules, "femm", types.SimpleNamespace(
        FemmSession=lambda port, headless: session(port, headless, "Cannot find femm_headlessw executable.")))
    with pytest.raises(RuntimeError, match="^Cannot find femm_headlessw"):  # FEMM missing: pyfemm's own message
        runner.open_session(True, "femm")


def test_work_folder_taken_by_a_file_or_missing(monkeypatch, tmp_path):
    (tmp_path / "torqueforge").write_text("not a folder")
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    d = runner.default_workdir()
    assert os.path.isdir(d) and d == str(tmp_path / "torqueforge_files")
    missing = tmp_path / "a" / "b"
    assert runner.work_folder(str(missing)) == str(missing) and missing.is_dir()
    with pytest.raises(RuntimeError, match="work folder for the FEMM files cannot be created"):
        runner.work_folder(str(tmp_path / "torqueforge"))
