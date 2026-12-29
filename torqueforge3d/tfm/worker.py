"""3D (NGSolve) analyses of a transverse-flux machine for the GUI, in a separate process (no Qt here).

Same pattern as :mod:`torqueforge3d.afm.worker`: a 3D solve cannot be interrupted inside NGSolve, so it runs in a child
process (``spawn``); the GUI stays responsive and *Stop* terminates the process.

Protocol (``multiprocessing`` pipe, :class:`Tfm3dClient` on the GUI side, :func:`serve` in the child)::

    -> ("run", job)    <- ("progress", (done, total, text)) …, then ("done", result) or ("error", text)
    -> ("quit",)

A job is a dict with ``kind`` and ``params`` (the TFM parameters):

* ``"rotation"`` – :func:`torqueforge3d.tfm.study.run_rotation` (one phase along the current trajectory, the
  three-phase machine by superposition); ``"no_load"`` – the same without current; ``positions`` over half a period,
  ``field``: keep the flux density of every position; the result is the
  :class:`~torqueforge3d.tfm.study.TfmStudyResult`.
* ``"static"`` – :func:`torqueforge3d.tfm.study.run_static`: the three-phase machine at the rotor position
  ``theta_el`` [° el.] (default: the parameters'); the result is a dict (torque, ψ_abc, currents, the air-gap field,
  with ``field`` the 3D field of phase A).
* ``"extras"`` – flux maps, current angle sweep and demagnetisation check (:func:`torqueforge3d.analyses3d.run_extras`
  with ``plan``, ``parts``, ``current``, ``live``, ``basis``); the result is the
  :class:`~torqueforge3d.analyses3d.Extras3d`.

``threads`` (any job): the threads its 3D solutions may use together
(:func:`torqueforge3d.afm.parallel.thread_share`; missing or 0: no limit).
"""

from __future__ import annotations

import contextlib
import faulthandler
import multiprocessing
import traceback

from torqueforge3d.afm.worker import Afm3dClient


def run_job(job: dict, progress=lambda done, total, text: None, should_stop=None):
    """Run a job (module docstring); ``should_stop()``: asked between the solutions (not of a single position)."""
    from torqueforge3d.afm.parallel import thread_share

    with thread_share(job.get("threads")):
        return _run_job(job, progress, should_stop)


def _run_job(job: dict, progress, should_stop):
    p = job["params"]
    if job["kind"] in ("rotation", "no_load"):  # no load: the rotation without current (cogging, back EMF)
        from .study import run_rotation

        load = job["kind"] == "rotation"
        return run_rotation(p, current=None if load else 0.0, positions=job.get("positions"), progress=progress,
                            psi_pm=load, field=bool(job.get("field", False)), should_stop=should_stop)
    if job["kind"] == "static":  # the three-phase machine at one rotor position (three solutions)
        from .study import run_static

        return run_static(p, theta_el=job.get("theta_el"), progress=progress, field=bool(job.get("field", False)))
    if job["kind"] == "extras":  # flux maps, current angle sweep, demagnetisation check (analyses3d)
        from ..analyses3d import run_extras
        from .points import TfmBackend

        return run_extras(TfmBackend(p), job["plan"], job["parts"], current=job["current"], live=job["live"],
                          basis=job.get("basis"), progress=lambda text: progress(0, 0, text),
                          should_stop=should_stop)
    raise ValueError(f"unknown job {job['kind']!r}")


def serve(conn) -> None:
    """Main loop of the 3D process."""
    faulthandler.enable()  # a crash inside NGSolve leaves at least a trace on stderr
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] == "quit":
            return
        if msg[0] == "run":
            try:
                result = run_job(msg[1], lambda done, total, text: conn.send(("progress", (done, total, text))))
                conn.send(("done", result))
            except Exception as e:  # noqa: BLE001 – reported to the GUI
                traceback.print_exc()
                conn.send(("error", f"{type(e).__name__}: {e}"))


class Tfm3dClient(Afm3dClient):
    """GUI side of the TFM process (start, non-blocking messages, stop: as the AFM client)."""

    def _ensure(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        # not a daemon: it starts the worker processes of the parallel positions; stop ends the whole tree
        self._proc = ctx.Process(target=serve, args=(child,), daemon=False, name="torqueforge3d-tfm-fem")
        self._proc.start()
        child.close()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            super().close()
