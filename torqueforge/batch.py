"""Many variants of a machine side by side, without UI: the interface for parameter studies and optimisers.

    from torqueforge.batch import run_batch
    from torqueforge.engine import Session

    if __name__ == "__main__":
        base = Session("ipmsm_v")
        cases = [{"air_gap": g} for g in (0.6, 0.8, 1.0)]
        for r in run_batch(base, cases, ["rotation"], workers=3):
            print(r.values, r.metrics.get("torque_mean"), r.error)

Every case is solved by a session of its own (of the machine class of ``base``: radial, axial or transverse flux) in a
worker process, with its own work folder. The FEMM processes – for 3D solutions the threads of the solver – are shared
out: ``femm_processes`` in total, ``femm_processes // workers`` per worker
(:func:`torqueforge.engine.set_femm_budget`). A case that fails gives a result with ``error`` – the others go on.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from .engine import CancelToken, MachineSession, open_session, set_femm_budget
from .engine.session import workdir_for


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """One solved case: its changed inputs, the key figures (``Session.metrics``) or the ``error``."""

    index: int
    values: dict
    metrics: dict[str, float]
    error: str = ""
    elapsed: float = 0.0
    path: str | None = None  # project file with the full results (``save_dir``)

    @property
    def ok(self) -> bool:
        return not self.error


def solve_case(index: int, inputs: dict, values: dict, analyses: Sequence[str], save_dir: str | None = None) -> CaseResult:
    """Solve one case in this process: the ``inputs`` with ``values`` set, exactly the ``analyses``."""
    start = time.perf_counter()
    workdir = path = None
    try:
        s = open_session(inputs)
        if values:
            s.update(values)
        workdir = workdir_for(f"case{index}")
        s.run(*analyses, femm_window=False, workdir=workdir)
        metrics = s.metrics()
        if save_dir is not None:
            path = s.save(os.path.join(save_dir, f"case_{index:04d}"))
        return CaseResult(index, dict(values), metrics, elapsed=time.perf_counter() - start, path=path)
    except Exception as e:  # noqa: BLE001 – the other cases go on
        return CaseResult(index, dict(values), {}, f"{type(e).__name__}: {e}", time.perf_counter() - start)
    finally:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)


def run_batch(base: MachineSession | dict, cases: Iterable[dict], analyses: Sequence[str], *, workers: int | None = None,
              femm_processes: int | None = None, save_dir: str | None = None,
              on_result: Callable[[CaseResult], None] | None = None, cancel: CancelToken | None = None) -> list[CaseResult]:
    """Solve every case (``{input name: value}`` on top of ``base``) and return the results in the order of the cases.

    ``workers``: cases side by side (default: a quarter of the logical cores, at most the number of cases);
    ``femm_processes``: FEMM processes, or threads of the 3D solver, of all workers together (default: the logical
    cores); ``save_dir``: a project
    file per case; ``on_result``: called with every result as it arrives; ``cancel``: no further cases are started
    (those running are finished), the results so far are returned."""
    if not analyses:
        raise ValueError("run_batch: name at least one analysis.")
    inputs = dict(base) if isinstance(base, dict) else base.to_dict()
    inputs["done"] = {}
    todo = list(enumerate(dict(c) for c in cases))
    if not todo:
        return []
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    cores = os.cpu_count() or 1
    n = min(len(todo), max(1, workers if workers is not None else cores // 4))
    share = max(1, (femm_processes or cores) // n)
    token, out = cancel or CancelToken(), []
    # (spawn: the workers start clean – no state of a front end is copied into them)
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=set_femm_budget,
                             initargs=(share,)) as pool:
        running, queue = set(), iter(todo)
        while True:
            while len(running) < n and not token.cancelled and (item := next(queue, None)) is not None:
                running.add(pool.submit(solve_case, item[0], inputs, item[1], tuple(analyses), save_dir))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                result = f.result()
                out.append(result)
                if on_result is not None:
                    on_result(result)
    return sorted(out, key=lambda r: r.index)
