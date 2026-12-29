"""How a run is executed: events, cancellation, executors and the FEMM process budget.

A :class:`~torqueforge.engine.session.Session` prepares a run (:class:`RunSpec`) and hands it to an executor:

* :class:`SyncExecutor` – in the calling thread (scripts, batch workers, tests);
* :class:`ThreadExecutor` – in a background thread; the caller gets a :class:`Job` (the Qt window wraps its events
  into Qt signals, a web server into WebSocket messages).

Progress is reported as event objects (:class:`Progress`, :class:`PartProgress`, :class:`Finished`,
:class:`Failed`) to one ``on_event`` callable – no Qt, no text parsing. A run is stopped through its
:class:`CancelToken`; FEMM stops after the solution in progress.

The FEMM budget (:func:`femm_budget`) decides how many FEMM processes one run gets, so that several sessions running
side by side (batch, optimiser) do not start ``workers × cores`` FEMM processes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import threading
from collections.abc import Callable
from typing import Any


# ---------------------------------------------------------------------------------------------- events
@dataclasses.dataclass(frozen=True)
class Event:
    """Base class of the run events."""


@dataclasses.dataclass(frozen=True)
class Progress(Event):
    """A status text of the run (what it does now)."""

    text: str


@dataclasses.dataclass(frozen=True)
class PartProgress(Event):
    """Solutions of one analysis part (``core.PARTS`` key): ``done`` of ``total`` (the total may grow)."""

    part: str
    done: int
    total: int


@dataclasses.dataclass(frozen=True)
class Finished(Event):
    """The run has ended; its results are merged into the session. ``elapsed`` [s], ``instances``: FEMM processes."""

    parts: tuple[str, ...]
    elapsed: float
    instances: int


@dataclasses.dataclass(frozen=True)
class Failed(Event):
    """The run failed (``message``) or was cancelled (``cancelled``)."""

    message: str
    cancelled: bool = False


EventHandler = Callable[[Event], None]


class CancelToken:
    """Set by whoever stops a run; read by the run between FEMM solutions."""

    def __init__(self) -> None:
        self._flag = threading.Event()

    def cancel(self) -> None:
        self._flag.set()

    @property
    def cancelled(self) -> bool:
        return self._flag.is_set()


class Cancelled(RuntimeError):
    """A run that was stopped through its :class:`CancelToken` before it had results."""


# ---------------------------------------------------------------------------------------------- FEMM budget
_BUDGET = threading.Condition()
_BUDGET_ENV = "TORQUEFORGE_FEMM_BUDGET"
_in_use = 0  # FEMM processes of the runs in progress in this process


def set_femm_budget(total: int | None) -> None:
    """The FEMM processes all runs of this process may use together (None: no limit beyond each run's setting); a 3D
    run counts the threads of its solutions.
    Batch workers set it to their share of the computer (see :mod:`torqueforge.batch`)."""
    with _BUDGET:
        if total is None:
            os.environ.pop(_BUDGET_ENV, None)
        else:
            os.environ[_BUDGET_ENV] = str(max(1, int(total)))  # (also for the processes started from here)
        _BUDGET.notify_all()


def total_budget() -> int | None:
    """The budget of this process (:func:`set_femm_budget`; None: no limit)."""
    env = os.environ.get(_BUDGET_ENV, "")
    return max(1, int(env)) if env.isdigit() else None


@contextlib.contextmanager
def femm_budget(requested: int, cancel: CancelToken | None = None):
    """The FEMM processes a run may start, reserved while it runs: ``requested`` (0 = automatic) within the budget of
    this process (:func:`set_femm_budget`) that other runs leave free. Waits while they use all of it; raises
    :class:`Cancelled` if ``cancel`` is set meanwhile."""
    global _in_use
    with _BUDGET:
        while (total := total_budget()) is not None and _in_use >= total:
            if cancel is not None and cancel.cancelled:
                raise Cancelled("The run was stopped.")
            _BUDGET.wait(0.2)
        n = int(requested)
        if total is not None:
            free = total - _in_use
            n = free if n <= 0 else min(n, free)
        taken = n if total is not None else 0
        _in_use += taken
    try:
        yield n
    finally:
        with _BUDGET:
            _in_use -= taken
            _BUDGET.notify_all()


# ---------------------------------------------------------------------------------------------- run spec
@dataclasses.dataclass
class RunSpec:
    """Everything one FEMM run needs, prepared by ``Session.prepare_run`` (pure data plus the FEMM model)."""

    model: Any  # femm.FemmModel
    plan: dict
    run_parts: dict[str, str]  # part -> settings fingerprint it is solved with
    signature: str  # core.signature_of(inputs) at preparation
    currents: dict[str, str]  # core.current_signatures(...) at preparation
    kept: Any  # the stored StudyResult of the same inputs (merged with the new one), or None
    kept_done: dict
    inputs: dict  # snapshot of the inputs the run solves
    headless: bool = True
    instances: int = 0
    workdir: str | None = None


def execute(spec: RunSpec, on_event: EventHandler | None = None, cancel: CancelToken | None = None):
    """Solve ``spec`` in the calling thread: ``(StudyResult, FEMM session or None)``. Raises :class:`Cancelled` if
    the run was stopped before it had results, else the FEMM error."""
    from ..femm.runner import run_study

    emit = on_event or (lambda _e: None)
    token = cancel or CancelToken()
    with femm_budget(spec.instances, token) as instances:
        result, session = run_study(
            spec.model, spec.plan, headless=spec.headless, workdir=spec.workdir,
            progress=lambda text: emit(Progress(text)), should_stop=lambda: token.cancelled, instances=instances,
            part_progress=lambda part, done, total: emit(PartProgress(part, int(done), int(total))))
    if spec.headless and session is not None:
        session.close()
        session = None
    if token.cancelled and result is None:
        raise Cancelled("The run was stopped.")
    return result, session


# ---------------------------------------------------------------------------------------------- executors
class Job:
    """A run in progress (:class:`ThreadExecutor`): ``cancel()``, ``done``, ``wait()``, ``result()``."""

    def __init__(self) -> None:
        self.cancel_token = CancelToken()
        self._done = threading.Event()
        self._value = None
        self._error: BaseException | None = None

    def cancel(self) -> None:
        self.cancel_token.cancel()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def result(self, timeout: float | None = None):
        """The value of the job (the session's :class:`~torqueforge.engine.results.Results`); raises its error."""
        if not self._done.wait(timeout):
            raise TimeoutError("The run has not finished yet.")
        if self._error is not None:
            raise self._error
        return self._value

    def _finish(self, value=None, error: BaseException | None = None) -> None:
        self._value, self._error = value, error
        self._done.set()


class SyncExecutor:
    """Runs a job in the calling thread and returns its value."""

    def submit(self, work: Callable[[CancelToken], Any], cancel: CancelToken | None = None):
        return work(cancel or CancelToken())


class ThreadExecutor:
    """Runs a job in a daemon thread and returns a :class:`Job` at once."""

    def __init__(self, name: str = "torqueforge run"):
        self.name = name

    def submit(self, work: Callable[[CancelToken], Any], cancel: CancelToken | None = None) -> Job:
        job = Job()
        if cancel is not None:
            job.cancel_token = cancel

        def target():
            try:
                job._finish(work(job.cancel_token))
            except BaseException as e:  # noqa: BLE001 – handed to the caller through Job.result
                job._finish(error=e)

        threading.Thread(target=target, name=self.name, daemon=True).start()
        return job
