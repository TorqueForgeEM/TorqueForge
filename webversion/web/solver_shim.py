"""Several solutions at the same time in the browser: Python has no threads here, the solver runs in workers of the page
(``own_shim.py``). :func:`install_parallel` replaces the thread pool of ``FemmStudy._run`` by one loop over the workers,
:func:`own_only` leaves the built-in field solver as the only one. TorqueForge's files are unchanged."""
import collections
import time

import js

_free = collections.deque(range(int(js.workerCount)))  # workers without a session


def own_only():
    """The page has the built-in field solver only: no choice of another one, and a project saved with another one is
    solved with the built-in one."""
    from torqueforge import project
    from torqueforge.femm import runner
    from torqueforge.femm.settings import FEMM_PARAMS
    from torqueforge3d.afm.params import ANALYSIS_PARAMS

    for p in (*FEMM_PARAMS, *ANALYSIS_PARAMS):
        if p.key == "field_solver":
            object.__setattr__(p, "choices", tuple(c for c in p.choices if c[0] == "own"))
            object.__setattr__(p, "visible", lambda _p: False)
    read = project._inputs_of

    def inputs_of(raw):
        inputs = read(raw)
        todo = [inputs]
        while todo:
            d = todo.pop()
            if d.get("field_solver", "own") != "own":
                d["field_solver"] = "own"
            todo += [v for v in d.values() if isinstance(v, dict)]
        return inputs

    project._inputs_of = inputs_of
    open_session = runner.open_session
    runner.open_session = lambda headless=True, solver="own": open_session(headless, "own")


def install_parallel():
    from torqueforge.femm import runner

    single = runner.FemmStudy._run

    def begin(inst, job):  # the first half of _Instance.solve: everything up to the solution
        s, f, m = inst.study, inst.f, inst.study.model
        for age in m.ages:
            f.mi_modifyboundprop(age["name"], 10 if age["rotor_inside"] else 11, job.rotor)
        for name, j in s.current_densities(job.phase, job.scale, job.field, job.wave).items():
            f.mi_modifymaterial(name, 4, j)
        f.mi_saveas(inst.fem)
        f.mi_analyze(1)
        f.mi_loadsolution()
        f._sock.kick()

    def finish(inst, job):  # the second half: read the results
        f, m = inst.f, inst.study.model
        if job.extract == "full":
            f.write_file()  # (the model file)
            return runner._extract(f, m, inst.fem, 0.0)
        r = inst._solve_parts(job, f, m)
        return r + (runner._field_psi(f, m),) if job.field_psi else r

    def _run(self, jobs, label="Solving", times=None, owners=None):
        insts = [i for i in self.instances if not i.dead][:len(jobs)]
        if len(insts) < 2:
            return single(self, jobs, label, times, owners)
        owners = owners if owners is not None else [getattr(self, "part", None)] * len(jobs)
        self._count_parts(owners)
        results, members = [None] * len(jobs), {}
        for i, j in enumerate(jobs):
            if j.reduce is not None:
                members.setdefault(j.reduce, []).append(i)
        remaining = {g: len(ix) for g, ix in members.items()}
        todo, busy, t0, done = collections.deque(range(len(jobs))), collections.deque(), time.perf_counter(), 0
        for inst in insts:
            inst.start()
            i = todo.popleft()
            begin(inst, jobs[i])
            busy.append((inst, i, time.perf_counter()))
        while busy:
            inst, i, t1 = busy.popleft()
            self._local.inst = inst
            results[i] = finish(inst, jobs[i])
            if todo and not self.should_stop():
                k = todo.popleft()
                begin(inst, jobs[k])
                busy.append((inst, k, time.perf_counter()))
            g = jobs[i].reduce
            if g is not None:
                remaining[g] -= 1
                if remaining[g] == 0:
                    ix = members[g]
                    results[ix[0]] = g([results[k] for k in ix])
                    for k in ix[1:]:
                        results[k] = None
            if times is not None:
                times[i] = (time.perf_counter() - t1) / len(insts)
            done += 1
            self._part_done(owners[i])
            left = (time.perf_counter() - t0) / done * (len(jobs) - done)
            self.say(f"{label}: {done}/{len(jobs)} solutions on {len(insts)} threads (≈ {left:.0f} s left)")
        if todo:
            raise RuntimeError("Cancelled.")
        return results

    runner.FemmStudy._run = _run


def read_file(path):
    """The model file of a solution, None if there is none."""
    import os

    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        return fh.read()


class _Solved:
    """The session of a slice that is already written and under solution: these three commands are done."""

    def __init__(self, f):
        self._f = f

    def __getattr__(self, name):
        return getattr(self._f, name)

    def _done(self, *a, **k):
        return None

    mi_saveas = mi_analyze = mi_loadsolution = _done


def install_slices():
    """The same for the 2.5D slices of the axial-flux machines (``slices.FemmPool.run``, threads there): every slice is
    written and started, then read when its turn comes. Same commands in the same order per slice."""
    import os

    from torqueforge.femm import runner
    from torqueforge3d.afm import slices
    write = slices.write_slice
    slices.write_slice = lambda f, sm: None if isinstance(f, _Solved) else write(f, sm)

    def run(self, jobs, progress=None, should_stop=None):
        todo, busy, free, results, total = collections.deque(jobs), collections.deque(), [], {}, len(jobs)
        stop = lambda: bool(should_stop and should_stop())
        fems = [os.path.join(self.workdir, f"afm_{os.getpid()}_{id(self)}_{k}.fem").replace("\\", "/")
                for k in range(max(1, min(self.n, total, len(_free))))]

        def begin(f, fem):
            key, fn = todo.popleft()
            write(f, fn.__defaults__[0])
            f.mi_saveas(fem)
            f.mi_analyze(1)
            f.mi_loadsolution()
            f._sock.kick()
            busy.append((f, fem, key, fn))

        try:
            for fem in fems:
                if todo and not stop():
                    free.append(runner.open_session(self.headless, self.solver))
                    begin(free[-1], fem)
            while busy:
                f, fem, key, fn = busy.popleft()
                results[key] = fn(_Solved(f), fem)
                if progress:
                    progress(slices.StepText(f"Field solver: {len(results)}/{total} slices solved", len(results), total))
                if todo and not stop():
                    begin(f, fem)
        finally:
            for f in free:
                try:
                    f.close()
                except Exception:  # noqa: BLE001
                    pass
            for fem in fems:
                for ext in (".fem", ".ans"):
                    try:
                        os.remove(fem[:-4] + ext)
                    except OSError:
                        pass
        return results

    slices.FemmPool.run = run


def fix_spline_shape():
    """``ev`` of SciPy's bivariate splines returns length 1 for a single point (scalar arguments) here, on the desktop
    a scalar: give the result the shape of its arguments. The values are untouched."""
    import numpy as np
    from scipy.interpolate import BivariateSpline

    ev = BivariateSpline.ev

    def shaped(self, xi, yi, *a, **k):
        return np.reshape(ev(self, xi, yi, *a, **k), np.broadcast_shapes(np.shape(xi), np.shape(yi)))

    BivariateSpline.ev = shaped
