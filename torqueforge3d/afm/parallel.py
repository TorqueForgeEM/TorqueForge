"""3D rotor positions in parallel processes.

Two thirds of the time of a 3D position are factorisations, multi-threaded but limited by the memory bandwidth, the rest
mostly single-threaded steps (OCC / Netgen meshing, the setup of the spaces). Several positions at once, the threads split
between them, raise the throughput a little (default machine: two processes 1.25×, three 1.4×, less the start of the
processes; the results are the same, every position is an independent solution).

Several currents at one rotor position (maps) share mesh and set-up (:func:`groups`): a further current takes about a
fifth of the time of a position.

:func:`workers` chooses the number of processes from the free memory (working set ≈ 0.5 GB + 12 kB per prism and
committed memory ≈ 4 GB + 45 kB per prism per process – MKL and the thread pools reserve a lot), at most
:data:`MAX_WORKERS`; parameter ``processes3d`` (0: automatic, 1: one position at a time).

:func:`thread_share` limits the solutions of a job to a number of threads together (batch runs: the share of the
computer a run got), whether they run in this process or in worker processes.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from contextvars import ContextVar

MAX_WORKERS = 3
_SHARE: ContextVar[int] = ContextVar("threads of the 3D solutions", default=0)  # (0: no limit)


def memory_gb() -> tuple[float, float]:
    """(available physical memory, available commit) [GB]; (inf, inf) where unknown."""
    if sys.platform == "win32":

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = Status()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullAvailPhys / 2**30, st.ullAvailPageFile / 2**30
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        return pages, float("inf")
    except (ValueError, OSError, AttributeError):
        return float("inf"), float("inf")


# time of one position with w processes at once, relative to one alone (measured, default machine), and the start of
# the worker processes (imports) in the same unit
RELATIVE_TIME = {1: 1.0, 2: 1.6, 3: 2.15}
START = 0.7


FURTHER = 0.22  # a further current at a rotor position already set up, relative to a position
GROUP = 8  # tasks of one group with several processes (progress and stopping: per group)


def groups(keys: list, w: int = 1) -> list[list[int]]:
    """The tasks (numbers) in groups with the same key (rotor position), solved one after the other on one mesh; with
    ``w`` > 1 processes in parts of at most :data:`GROUP` tasks."""
    by: dict = {}
    for i, k in enumerate(keys):
        by.setdefault(k, []).append(i)
    if w <= 1:
        return list(by.values())
    size = min(GROUP, -(-len(keys) // w))
    out = []
    for g in by.values():
        n = -(-len(g) // size)
        out += [g[len(g) * i // n:len(g) * (i + 1) // n] for i in range(n)]
    return out


def _time(sizes: list[int], w: int) -> float:
    """Time of groups of these sizes with ``w`` processes, in positions alone."""
    busy = [0.0] * w
    for n in sizes:
        busy[busy.index(min(busy))] += 1 + FURTHER * (n - 1)
    return max(busy) * RELATIVE_TIME[w] + (START if w > 1 else 0.0)


def workers(n_positions: int, prisms: int, requested: int = 0, keys: list | None = None) -> int:
    """Processes for ``n_positions`` 3D positions of ``prisms`` prisms each (``requested`` > 0: that many, at most
    one per position): the fastest of 1 … :data:`MAX_WORKERS` that fits into the free memory. ``keys``: the rotor
    position of every task, if several share one (:func:`groups`)."""
    if n_positions <= 1:
        return 1
    share = _SHARE.get()
    if requested > 0:
        return max(1, min(int(requested), n_positions, share or n_positions))
    phys, commit = memory_gb()
    ws = 0.5 + 12e-6 * prisms
    cm = 4.0 + 45e-6 * prisms
    limit = max(1, min(MAX_WORKERS, n_positions, int(min(phys / (1.3 * ws), commit / cm)),
                       max(1, (share or os.cpu_count() or 4) // 6)))
    keys = keys or list(range(n_positions))
    cost = {w: _time([len(g) for g in groups(keys, w)], w) for w in range(1, limit + 1)}
    return min(cost, key=lambda w: (cost[w], w))


def threads(n_workers: int) -> int:
    """Threads of each of ``n_workers`` processes (three quarters of the logical processors, split; at most the
    :func:`thread_share` together)."""
    n = max(1, round(0.75 * (os.cpu_count() or 4) / max(n_workers, 1)))
    share = _SHARE.get()
    return min(n, max(1, share // max(n_workers, 1))) if share else n


@contextlib.contextmanager
def thread_share(n: int | None):
    """The 3D solutions inside use at most ``n`` threads together (None, 0: no limit): NGSolve and MKL of this process
    now, the worker processes through :func:`threads`. NGSolve has one number of threads per process: of several
    limited runs at once in one process, each sets it for all."""
    if not n:
        yield
        return
    import ngsolve as ngs

    from torqueforge3d.fem import pardiso

    n = max(1, min(int(n), os.cpu_count() or int(n)))
    before = pardiso.max_threads()
    token = _SHARE.set(n)
    ngs.SetNumThreads(n)
    pardiso.set_threads(n)
    try:
        yield
    finally:
        _SHARE.reset(token)
        env = os.environ.get("NGS_NUM_THREADS", "")
        ngs.SetNumThreads(int(env) if env.isdigit() and int(env) else os.cpu_count() or 1)
        pardiso.set_threads(before)


def init_worker(n_threads: int) -> None:
    """Initializer of a worker process: its share of the threads (NGSolve task manager, MKL)."""
    import ngsolve as ngs

    from torqueforge3d.fem import pardiso

    ngs.SetNumThreads(int(n_threads))
    pardiso.set_threads(int(n_threads))


def solve_one(p: dict, angle: float, current, mesh3d, field: bool, gap_points: int) -> dict:
    """One 3D position (in a worker process): torque, ψ, the element field and the air-gap field (``gap_points``)."""
    import numpy as np

    from .fem3d import build_mesh, solve3d
    from .geometry import build_afm, operating_currents

    m = build_afm(p, rotor_angle=float(angle))
    m.currents = operating_currents(m, current)
    mesh = build_mesh(m, h=mesh3d)
    sol = solve3d(m, mesh)
    out = {"torque": sol.torque(), "psi": sol.flux_linkage(), "field": sol.element_field() if field else None,
           "ndof": sol.ndof, "prisms": mesh.n_prisms, "inverse": sol.info.get("inverse"),
           "newton_steps": sol.newton_steps, "gap": {}}
    if gap_points:
        gs = [sol.gap_field(gap_points, gap=i) for i in range(len(m.gap_layers()))]
        out["gap"] = {"x_mm": gs[0]["x_mm"] if gs else np.zeros(0), "b_z": [g["b_z"] for g in gs],
                      "b_theta": [g["b_theta"] for g in gs]}
    return out


def _group(place, place_args: tuple, task, args: list) -> list:
    placed = place(*place_args, keep=len(args) > 1)
    return [task(*a, placed=placed) for a in args]


def run(w: int, keys: list, place, place_args: list, task, args: list, *, done, should_stop=None) -> bool:
    """``task(*args[i], placed=…)`` for every i with ``w`` processes; ``place(*place_args[i], keep=…)`` builds model and
    mesh once per group of tasks with the same key. ``done(i, result)`` after every task; False if stopped."""
    stop = should_stop or (lambda: False)
    if w <= 1:
        for g in groups(keys):
            if stop():
                return False
            placed = place(*place_args[g[0]], keep=len(g) > 1)
            for i in g:
                if stop():
                    return False
                done(i, task(*args[i], placed=placed))
        return True
    import concurrent.futures as cf
    import multiprocessing

    with cf.ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn"),
                                initializer=init_worker, initargs=(threads(w),)) as ex:
        futs = {ex.submit(_group, place, place_args[g[0]], task, [args[i] for i in g]): g for g in groups(keys, w)}
        for fu in cf.as_completed(futs):
            if stop():
                for f in futs:
                    f.cancel()
                return False
            for i, res in zip(futs[fu], fu.result(), strict=True):
                done(i, res)
    return True
