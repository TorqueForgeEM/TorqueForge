"""How the axial- and transverse-flux machines solve a run: one version for the sessions (:mod:`torqueforge3d.session3d`)
and the window (:mod:`torqueforge3d.workspace3d`); no Qt here.

:class:`Runs3d` is part of :class:`torqueforge3d.evaluation3d.Evaluation3d`, which knows the jobs. A run is
:meth:`Runs3d.start_jobs` (in the thread that owns the inputs) and :meth:`Runs3d.solve_jobs` (in any thread).
"""

from __future__ import annotations

import os
import time

from torqueforge.engine.execution import Cancelled, CancelToken, PartProgress, Progress, femm_budget, total_budget

from .report3d import SOLVER_LABEL

PART_OF_STUDY = {"no_load": "open_circuit"}  # study -> its name in events, results and pending()
THREADS_3D = 6  # logical processors per 3D position solved at once (automatic number, see .afm.parallel)


class Runs3d:
    """See the module docstring."""

    _threads = 0  # threads of the 3D solutions of the run in progress together (0: no limit)

    @staticmethod
    def _part_names(jobs: list[tuple]) -> tuple[str, ...]:
        out = []
        for study, _solver, n in jobs:
            out += n if study == "extras" else [PART_OF_STUDY.get(study, study)]
        return tuple(dict.fromkeys(out))

    def start_jobs(self, p: dict, jobs: list[tuple]) -> list[tuple]:
        """The jobs ``(study, field model, positions, job)`` of a run with the inputs ``p`` (of :meth:`start_run`):
        everything :meth:`solve_jobs` needs, so inputs may change while it solves."""
        return [(study, solver, n, self.job(study, solver, n, p)) for study, solver, n in jobs]

    def solve_jobs(self, work: list[tuple], p: dict, client, emit, token: CancelToken, store, started=None) -> None:
        """Solve ``work`` one after the other. ``client``: the child process of the 3D solutions (None: they run in the
        calling process); ``emit``: the events; ``store(study, field model, result)``: called with every result;
        ``started(k)``: before job ``k``. Raises :class:`Cancelled` when ``token`` is cancelled."""
        jobs = [(study, solver, n) for study, solver, n, _job in work]
        with femm_budget(self._requested(jobs, p), token) as free:
            self._limit_processes(p, free)  # (every job refers to p)
            self._threads = free if total_budget() is not None else 0
            for k, (study, solver, n, job) in enumerate(work):
                if token.cancelled:
                    raise Cancelled("The run was stopped.")
                if started is not None:
                    started(k)
                self._solve_job(study, solver, n, job, p, client, emit, token, store)

    @staticmethod
    def _requested(jobs: list[tuple], p: dict) -> int:
        """The processes a run asks the budget of this process for (0: all that are free): its FEMM processes, or
        :data:`THREADS_3D` per 3D position solved at once."""
        femm = int(p.get("instances", 0)) if any(solver != "fem3d" for _s, solver, _n in jobs) else None
        fem3d = (THREADS_3D * int(p.get("processes3d", 0) or 0)
                 if any(solver != "slices" for _s, solver, _n in jobs) else None)
        asked = [n for n in (femm, fem3d) if n is not None]
        return 0 if min(asked) <= 0 else max(asked)

    @staticmethod
    def _limit_processes(p: dict, free: int) -> None:
        """The processes of a run within what the budget leaves free (:func:`torqueforge.engine.femm_budget`; 0: no
        budget): FEMM processes, and 3D positions at once (their threads: :meth:`_solve_3d`)."""
        if free <= 0:
            return
        if "instances" in p:  # (only a class with a FEMM model has them: p is the key of the results)
            p["instances"] = min(int(p["instances"]) or free, free)
        if free < (os.cpu_count() or 1):
            most = max(1, free // THREADS_3D)
            p["processes3d"] = min(int(p.get("processes3d", 0) or 0) or most, most)

    @staticmethod
    def _femm_processes(jobs: list[tuple], p: dict) -> int:
        """The FEMM processes of a run (0: 3D only)."""
        from torqueforge.femm.runner import AUTO_MAX_INSTANCES, femm_instances

        if all(solver == "fem3d" for _s, solver, _n in jobs):
            return 0
        return femm_instances(int(p.get("instances", 0)), max(AUTO_MAX_INSTANCES, int(p.get("instances", 0))))

    def new_client(self):
        """A child process for 3D solutions (started with its first job)."""
        raise NotImplementedError

    def _run_job(self, job: dict, say, should_stop):
        """A job in the calling process."""
        raise NotImplementedError

    def _job_title(self, study: str, solver: str) -> str:
        """What the progress texts of a job begin with."""
        return "" if study == "extras" else f"{PART_OF_STUDY.get(study, study).replace('_', ' ')}, {SOLVER_LABEL[solver]}: "

    def _solve_job(self, study, solver, n, job, p, client, emit, token, store) -> None:
        """Solve one job and hand its result to ``store``."""
        part = "" if study == "extras" else PART_OF_STUDY.get(study, study)
        title = self._job_title(study, solver)

        def say(text: str) -> None:
            emit(Progress(title + str(text)))
            total, of = getattr(text, "total", 0), getattr(text, "part", "") or part
            if total and of:
                emit(PartProgress(of, text.done, total))

        result = self._solve(study, solver, n, job, p, client, say, token, store)
        if token.cancelled or result is None:
            raise Cancelled("The run was stopped.")
        store(study, solver, result if study == "extras" else self.wrap_result(study, result))

    def store_result(self, study: str, solver: str, result, p: dict) -> None:
        """Keep a result of the run with the inputs ``p``."""
        if study == "extras":
            self.store_extras(result, p)
        else:
            self.results_by_study[(study, solver)] = result

    def _solve(self, study, solver, n, job, p, client, say, token, store):
        return self._solve_3d(job, client, say, token)

    def _solve_3d(self, job: dict, client, say, token):
        """A job in the child process (a cancel ends it at once), or in the calling process without one; its solutions
        share the threads the run got from the budget."""
        if self._threads:
            job = job | {"threads": self._threads}
        if client is None:
            return self._run_job(job, say, lambda: token.cancelled)
        say("starting the 3D process …")
        client.run(job)
        while True:
            for msg in client.messages():
                if msg[0] == "progress":
                    say(self._progress_text(msg[1]))
                elif msg[0] == "done":
                    return msg[1]
                elif msg[0] == "error":
                    raise RuntimeError(f"3D (NGSolve): {msg[1]}")
            if token.cancelled:
                client.stop()
                return None
            time.sleep(0.05)

    @staticmethod
    def _progress_text(message):
        return message
