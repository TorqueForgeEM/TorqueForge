"""3D (NGSolve) analyses of an axial-flux machine for the GUI, in a separate process (no Qt here).

A 3D solve cannot be interrupted inside NGSolve and needs a lot of memory, so it runs in a child process (``spawn``):
the GUI stays responsive and *Stop* terminates the process. Same pattern as :mod:`torqueforge3d.viewer_fem`.

Protocol (``multiprocessing`` pipe, :class:`Afm3dClient` on the GUI side, :func:`serve` in the child)::

    -> ("run", job)    <- ("progress", text) …, then ("done", AfmStudyResult) or ("error", text)
    -> ("quit",)

A job is a dict: ``params`` (the AFM parameters), ``study``, ``positions``, ``gap_points``, ``mesh3d`` [mm], ``field``
(keep B per prism for the 3D field view); ``angles`` [deg mech.] instead of ``positions``: only these rotor positions
(the 3D reference positions of the hybrid model). A job with ``kind`` "extras" runs the flux maps, the current angle
sweep and the demagnetisation check (:func:`torqueforge3d.analyses3d.run_extras`; ``solver``, ``plan``, ``parts``,
``current``, ``live``, ``basis``) and returns the :class:`~torqueforge3d.analyses3d.Extras3d`. ``threads`` (any job):
the threads its 3D solutions may use together (:func:`.parallel.thread_share`; missing or 0: no limit).
"""

from __future__ import annotations

import contextlib
import faulthandler
import multiprocessing
import traceback


def run_job(job: dict, progress=lambda text: None, should_stop=None):
    """Run a 3D study (:func:`torqueforge3d.afm.study.run_study` with the solver ``fem3d``) – or, with ``angles``,
    the 3D solutions at these rotor positions only (the reference positions of the hybrid model). ``should_stop()``:
    asked between the solutions."""
    from .parallel import thread_share

    with thread_share(0 if job.get("solver") == "slices" else job.get("threads")):  # (slices: FEMM only)
        return _run_job(job, progress, should_stop)


def _run_job(job: dict, progress, should_stop):
    from .study import reference_3d, run_study

    if job.get("kind") == "extras":
        from ..analyses3d import run_extras
        from .points import AfmBackend

        return run_extras(AfmBackend(job["params"], job["solver"]), job["plan"], job["parts"], current=job["current"],
                          live=job["live"], basis=job.get("basis"), progress=progress, should_stop=should_stop)
    if job.get("angles") is not None:
        return reference_3d(job["params"], job["study"], job["angles"], progress=progress, should_stop=should_stop,
                            mesh3d=job.get("mesh3d"), field=bool(job.get("field", False)))
    return run_study(job["params"], "fem3d", job["study"], positions=job.get("positions"), progress=progress,
                     gap_points=int(job.get("gap_points", 0)), mesh3d=job.get("mesh3d"),
                     field=bool(job.get("field", False)), should_stop=should_stop)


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
                result = run_job(msg[1], lambda text: conn.send(("progress", text)))
                conn.send(("done", result))
            except Exception as e:  # noqa: BLE001 – reported to the GUI
                traceback.print_exc()
                conn.send(("error", f"{type(e).__name__}: {e}"))


class Afm3dClient:
    """GUI side of the 3D process: start a run, read its messages (non-blocking), stop (terminate)."""

    def __init__(self):
        self._proc = None
        self._conn = None
        self.busy = False

    def _ensure(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        # not a daemon: it starts the worker processes of the parallel positions (:mod:`.parallel`); :meth:`stop`
        # ends the whole process tree
        self._proc = ctx.Process(target=serve, args=(child,), daemon=False, name="torqueforge3d-afm-fem")
        self._proc.start()
        child.close()

    def run(self, job: dict) -> None:
        self._ensure()
        self.busy = True
        self._conn.send(("run", job))

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def messages(self) -> list[tuple]:
        """Messages that have arrived (does not block). A process that died while solving yields an error."""
        out = []
        if self._conn is None:
            return out
        try:
            while self._conn.poll():
                msg = self._conn.recv()
                if msg[0] in ("done", "error"):
                    self.busy = False
                out.append(msg)
        except (EOFError, OSError):
            pass
        if self.busy and not self.alive:
            self.busy = False
            text = f"The 3D process ended unexpectedly (exit code {self._proc.exitcode}; out of memory?)."
            out.append(("error", text))
        return out

    def stop(self) -> None:
        """Terminate the process and its worker processes (a running solve is lost)."""
        if self._proc is not None and self._proc.is_alive():
            _kill_tree(self._proc)
            self._proc.join(5)
        self._proc, self._conn, self.busy = None, None, False

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            with contextlib.suppress(Exception):
                self._conn.send(("quit",))
            self._proc.join(2)
        self.stop()


def _kill_tree(proc) -> None:
    """Terminate ``proc`` with its child processes (the workers of the parallel 3D positions)."""
    import subprocess
    import sys

    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], check=False, capture_output=True,
                           timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        with contextlib.suppress(Exception):
            import os
            import signal

            for child in _children(proc.pid):
                os.kill(child, signal.SIGTERM)
    if proc.is_alive():
        proc.terminate()


def _children(pid: int) -> list[int]:
    """Child process ids (Linux /proc)."""
    import pathlib

    out = []
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            if int((d / "stat").read_text().split()[3]) == pid:
                out.append(int(d.name))
        except (OSError, ValueError, IndexError):
            continue
    return out
