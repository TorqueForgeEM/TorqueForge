"""3D magnetostatic FEM runs for the GUI, in a separate process (no Qt here).

The solve (:mod:`torqueforge3d.fem`) cannot be interrupted inside NGSolve and needs up to a few GB, so it runs in a
child process: the GUI stays responsive, *Stop* terminates the process (and frees its memory), and the process keeps
the last solution to evaluate |B| for the field colours of the 3D view.

Protocol (``multiprocessing`` pipe, :class:`FemClient` on the GUI side, :func:`serve` in the child)::

    -> ("solve", job)            <- ("progress", text) …, then ("done", result) or ("error", text)
    -> ("field", rid, points)    <- ("field", rid, |B| per point [T], NaN outside the mesh)
    -> ("quit",)

A job is a dict: ``fm`` (the 2D :class:`~torqueforge.femm.FemmModel`), the lengths ``stator_length``,
``rotor_length``, ``rotor_offset``, ``end_space`` [mm], ``half``, ``mesh_scale``, ``dz_end`` [mm], ``anisotropic``,
``nonlinear``. Without end space and overhang the run is 2.5D (one layer, the 2D model). Otherwise a 2.5D reference
(rotor = stator, no end region, same mesh size and materials) is solved first, so the effect of the ends shows as the
ratio 3D / 2.5D.
"""

from __future__ import annotations

import contextlib
import faulthandler
import math
import multiprocessing
import sys
import traceback

import numpy as np

PHASES = "ABC"


def psi_dq(psi) -> float:
    """Amplitude of the flux-linkage space vector (amplitude-invariant Park transform): √(2/3 · Σ ψ²)."""
    return math.sqrt(2.0 / 3.0 * float(np.sum(np.square(psi))))


def is_2d(job: dict) -> bool:
    """No end region and the rotor as long as the stator, centred: the 3D model is the extruded 2D model."""
    return (job["end_space"] <= 0 and abs(job["rotor_length"] - job["stator_length"]) < 1e-9
            and abs(job["rotor_offset"]) < 1e-9)


class _NewtonLines:
    """stdout of the child: the Newton lines of the solver (``verbose=True``) go to the GUI as progress."""

    def __init__(self, progress, label: str, out):
        self.progress, self.label, self.out, self.buf = progress, label, out, ""

    def write(self, text: str) -> int:
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.startswith("Newton"):
                self.progress(f"{self.label}: {line}")
            elif line.strip():
                self.out.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        self.out.flush()


def _summary(sol, pm) -> dict:
    psi = sol.flux_linkage()
    out = {"torque": float(sol.torque()), "psi": [float(v) for v in psi], "psi_dq": psi_dq(psi),
           "field_psi": sol.field_flux_linkage(), "ndof": int(sol.ndof), "seconds": float(sol.seconds),
           "newton_steps": int(sol.newton_steps), "prisms": int(pm.n_prisms), "layers": len(pm.levels_mm) - 1}
    return out


def run_job(job: dict, progress=lambda text: None):
    """Solve a job: (solution of the 3D run, result dict ``{"main": …, "reference": … or None, "two_d": bool}``)."""
    from torqueforge3d import build_model3d
    from torqueforge3d.fem.mesh import build_prism_mesh
    from torqueforge3d.fem.solver import solve

    fm = job["fm"]
    ls, lr, off = job["stator_length"], job["rotor_length"], job["rotor_offset"]
    two_d = is_2d(job)

    def one(label: str, m3, **kw):
        progress(f"{label}: meshing …")
        pm = build_prism_mesh(m3, mesh_scale=job["mesh_scale"], **kw)
        progress(f"{label}: solving ({pm.n_prisms:,} prisms) …")
        with contextlib.redirect_stdout(_NewtonLines(progress, label, sys.__stdout__ or sys.stderr)):
            sol = solve(m3, pm, nonlinear=job["nonlinear"], anisotropic=job["anisotropic"], verbose=True)
        return sol, _summary(sol, pm)

    reference = None
    if not two_d:
        m2 = build_model3d(fm, stator_length=ls, rotor_length=ls, rotor_offset=0.0, end_space=0.0)
        _sol, reference = one("2.5D reference", m2, dz_max=ls)
        del _sol
    half = bool(job["half"]) and abs(off) < 1e-9 and not two_d
    m3 = build_model3d(fm, stator_length=ls, rotor_length=lr, rotor_offset=off, end_space=job["end_space"],
                       half=half)
    kw = {"dz_max": ls} if two_d else {"dz_end": job["dz_end"]}
    sol, main = one("2.5D" if two_d else "3D", m3, **kw)
    main["half"] = half
    return sol, {"main": main, "reference": reference, "two_d": two_d}


def field_magnitude(sol, points_mm: np.ndarray) -> np.ndarray:
    """|B| [T] of a solution at points of the whole machine [mm] (mapped into the modelled sector and, for an
    axially half model, to z ≥ 0 – |B| repeats there); NaN outside the mesh."""
    from torqueforge3d.fem.mesh import MM

    p = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    x, y, z = p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy()
    m3 = sol.model3d
    sym = m3.model2d.symmetry
    if sym.kind != "full":
        th = math.radians(sym.angle_deg)
        phi = np.arctan2(y, x)
        turn = -np.floor(phi / th) * th
        c, s = np.cos(turn), np.sin(turn)
        x, y = c * x - s * y, s * x + c * y
    if m3.axial.half:
        z = np.abs(z)
    out = np.full(len(p), np.nan)
    if not len(p):
        return out
    mp = sol.mesh(x * MM, y * MM, z * MM)
    ok = mp["nr"] >= 0
    if ok.any():
        inside = sol.mesh(x[ok] * MM, y[ok] * MM, z[ok] * MM)
        out[ok] = np.linalg.norm(np.asarray(sol.B(inside)).reshape(-1, 3), axis=1)
    return out


def serve(conn) -> None:
    """Main loop of the FEM child process."""
    faulthandler.enable()  # a crash inside NGSolve leaves at least a trace on stderr
    sol = None
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        kind = msg[0]
        if kind == "quit":
            return
        if kind == "solve":
            sol = None
            try:
                sol, result = run_job(msg[1], lambda text: conn.send(("progress", text)))
                conn.send(("done", result))
            except Exception as e:  # noqa: BLE001 – reported to the GUI
                traceback.print_exc()
                conn.send(("error", f"{type(e).__name__}: {e}"))
        elif kind == "field":
            rid, points = msg[1], msg[2]
            try:
                vals = field_magnitude(sol, points) if sol is not None else None
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                vals = f"{type(e).__name__}: {e}"
            conn.send(("field", rid, vals))


class FemClient:
    """GUI side of the FEM process: start a solve, read its messages (non-blocking), ask for |B|, stop."""

    def __init__(self):
        self._proc = None
        self._conn = None
        self.busy = False  # a solve is running
        self.field_pending = False  # a |B| request is unanswered (one at a time: the pipe is not written both ways
        # at once – large messages in both directions at the same time break it on Windows)

    def _ensure(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=serve, args=(child,), daemon=True, name="torqueforge3d-fem")
        self._proc.start()
        child.close()

    def solve(self, job: dict) -> None:
        self._ensure()
        if self.field_pending:  # wait for (and drop) the answer of a |B| request first
            with contextlib.suppress(EOFError, OSError):
                if self._conn.poll(60):
                    self._conn.recv()
            self.field_pending = False
        self.busy = True
        self._conn.send(("solve", job))

    def request_field(self, rid: int, points: np.ndarray) -> bool:
        """Ask for |B| at ``points`` [mm] (answered as ``("field", rid, values)``); False without a process, while
        it solves or while an earlier request is unanswered."""
        if self._proc is None or not self._proc.is_alive() or self.busy or self.field_pending:
            return False
        self.field_pending = True
        self._conn.send(("field", rid, np.asarray(points, dtype=np.float64)))
        return True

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
                elif msg[0] == "field":
                    self.field_pending = False
                out.append(msg)
        except (EOFError, OSError):
            pass
        if (self.busy or self.field_pending) and not self.alive:
            self.busy = self.field_pending = False
            text = f"The FEM process ended unexpectedly (exit code {self._proc.exitcode}; out of memory?)."
            out.append(("error", text))
        return out

    def stop(self) -> None:
        """Terminate the process (a running solve is lost, and so is the stored solution)."""
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(5)
        self._proc, self._conn, self.busy, self.field_pending = None, None, False, False

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            with contextlib.suppress(Exception):
                self._conn.send(("quit",))
            self._proc.join(2)
        self.stop()
