"""Inverse flux maps i(ψ) of the simulation model (Analyses tab › Simulation model, inverse-flux models).

The flux maps give ψ(i) on the regular current grid; the inverse-flux models need i(ψ) on a regular flux grid. Each
grid point ψ* is inverted exactly – Newton's method on the splines of the maps (the interpolation TorqueForge and the
differential-inductance models use), the Jacobian ∂ψ/∂i being the differential inductance matrix:

    i_(k+1) = i_k + α·L(i_k)⁻¹·(ψ* − ψ(i_k)),   α ≤ 1 halved until |ψ* − ψ| decreases,   i kept in the current range.

Flux points the current range does not reach (the corners of the rectangular flux grid, beyond the saturated edge
of the maps) are inverted on the map continued beyond its range with the differential inductance of its edge,

    ψ(i) = ψ(i_e) + L(i_e)·(i − i_e),   i_e = i clipped to the current range,

(continuous, monotone where L is positive definite: the machine beyond the map behaves as at its edge). Inside the
range this is the map itself, so the reached points stay exact. Points where Newton still fails get the values
minimising the second differences along every flux axis with the others held fixed. No smoothing of the table.

Rotated flux grid (EESM, ``rotated``): the rectangular (ψ_d, ψ_q, ψ_f) grid lies mostly outside the maps (ψ_d and ψ_f
are strongly coupled through the mutual inductance). The grid is then laid in the principal axes of the (ψ_d, ψ_f)
values of the maps (PCA, ψ_q unchanged): z = Vᵀ·(ψ − c) with V orthogonal – an exact change of coordinates, the
model transforms its flux state the same way before the lookup.

Two currents (i_d, i_q; per position and per field level): ψ = (ψ_d, ψ_q), the splines over (i_d, i_q). Three
(EESM with the field voltage equation): ψ = (ψ_d, ψ_q, ψ_f), the splines over (i_d, i_q) per field level and the
monotone cubic (PCHIP) through the levels (as :func:`torqueforge.simmodel._field_derivatives`: a cubic spline
overshoots between strongly saturating levels – ∂ψ_f/∂i_f < 0, a non-monotone map).

Parallel: every flux point is inverted on its own (nothing in the Newton iteration of one point depends on the
others), so large inversions are split over worker processes – the points of one table in chunks, the rotor positions
of the spatial-harmonics tables one per task, the smooth fill of the unreached points one current per task. The
result is that of one process to within the Newton tolerance (the vectorised arithmetic rounds a little differently
on other array sizes).
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

from .femm.fluxmap import _spline


class Forward:
    """ψ(i) and ∂ψ/∂i of one map slice: ``axes`` the current axes (i_d, i_q[, i_f]), ``fluxes`` the flux arrays over
    them (as many as axes). ``extend``: beyond the current range the map continued with the differential inductance
    of its edge (first order), the Newton bounds ten ranges wide; else the bounds are the range."""

    def __init__(self, axes, fluxes, extend: bool = False):
        self.axes = [np.asarray(a, float) for a in axes]
        self.n = len(self.axes)
        if self.n not in (2, 3) or len(fluxes) != self.n:
            raise ValueError("Two or three currents and as many fluxes.")
        i_d, i_q = self.axes[:2]
        if self.n == 2:
            self.splines = [[_spline(i_d, i_q, np.asarray(f, float))] for f in fluxes]
        else:
            nf = len(self.axes[2])
            self.splines = [[_spline(i_d, i_q, np.asarray(f, float)[..., k]) for k in range(nf)] for f in fluxes]
        self.lo = np.array([a[0] for a in self.axes])
        self.hi = np.array([a[-1] for a in self.axes])
        self.extend = extend
        w = self.hi - self.lo
        self.box_lo, self.box_hi = (self.lo - 10 * w, self.hi + 10 * w) if extend else (self.lo, self.hi)

    def __call__(self, x: np.ndarray, jacobian: bool = True):
        """ψ (N, n) and ∂ψ/∂i (N, n, n) at the currents ``x`` (N, n)."""
        x = np.asarray(x, float)
        if self.extend:
            xc = np.clip(x, self.lo, self.hi)
            psi, jac = self._at(xc, True)
            return psi + np.einsum("nij,nj->ni", jac, x - xc), jac
        return self._at(x, jacobian)

    def _at(self, x: np.ndarray, jacobian: bool):
        psi = np.empty_like(x)
        jac = np.empty(x.shape + (self.n,)) if jacobian else None
        if self.n == 2:
            for a, (s,) in enumerate(self.splines):
                psi[:, a] = s.ev(x[:, 0], x[:, 1])
                if jacobian:
                    jac[:, a, 0], jac[:, a, 1] = s.ev(x[:, 0], x[:, 1], dx=1), s.ev(x[:, 0], x[:, 1], dy=1)
            return psi, jac
        lev = self.axes[2]
        for a, row in enumerate(self.splines):  # the level values at (i_d, i_q), PCHIP through them along i_f
            v = np.stack([s.ev(x[:, 0], x[:, 1]) for s in row], axis=1)
            psi[:, a], dpsi = pchip_rows(lev, v, x[:, 2])
            if jacobian:  # ∂/∂i_d = Σ_k ∂PCHIP/∂v_k · ∂v_k/∂i_d (∂PCHIP/∂v_k by central differences in v)
                g = np.empty_like(v)
                for k in range(v.shape[1]):
                    h = 1e-6 * (np.abs(v[:, k]) + np.abs(v).max(axis=1) + 1e-30)  # (per point: independent
                    # of the other points evaluated with it)
                    vp, vm = v.copy(), v.copy()
                    vp[:, k] += h
                    vm[:, k] -= h
                    g[:, k] = (pchip_rows(lev, vp, x[:, 2])[0] - pchip_rows(lev, vm, x[:, 2])[0]) / (2 * h)
                jac[:, a, 0] = np.sum(g * np.stack([s.ev(x[:, 0], x[:, 1], dx=1) for s in row], axis=1), axis=1)
                jac[:, a, 1] = np.sum(g * np.stack([s.ev(x[:, 0], x[:, 1], dy=1) for s in row], axis=1), axis=1)
                jac[:, a, 2] = dpsi
        return psi, jac


def _pchip_edge(h0, h1, m0, m1):
    """End slope of PCHIP (the three-point formula, limited as scipy's PchipInterpolator)."""
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    d = np.where(np.sign(d) != np.sign(m0), 0.0, d)
    return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3 * np.abs(m0)), 3 * m0, d)


def pchip_rows(x: np.ndarray, y: np.ndarray, xq: np.ndarray):
    """Monotone cubic Hermite interpolation (PCHIP, as scipy's PchipInterpolator) of every row of ``y`` (N, n) over
    the nodes ``x`` (n), at ``xq`` (N, one point per row): the values and the derivatives d/dx."""
    x = np.asarray(x, float)
    h = np.diff(x)
    d = np.diff(y, axis=1) / h
    m = np.empty_like(y)
    if len(x) == 2:
        m[:] = d[:, :1]
    else:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        d0, d1 = d[:, :-1], d[:, 1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            mid = (w1 + w2) / (w1 / d0 + w2 / d1)
        m[:, 1:-1] = np.where(np.sign(d0) * np.sign(d1) > 0, mid, 0.0)
        m[:, 0] = _pchip_edge(h[0], h[1], d[:, 0], d[:, 1])
        m[:, -1] = _pchip_edge(h[-1], h[-2], d[:, -1], d[:, -2])
    k = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    r = np.arange(len(xq))
    hk = h[k]
    t = (xq - x[k]) / hk
    y0, y1, m0, m1 = y[r, k], y[r, k + 1], m[r, k] * hk, m[r, k + 1] * hk
    val = (2 * t**3 - 3 * t**2 + 1) * y0 + (t**3 - 2 * t**2 + t) * m0 + (-2 * t**3 + 3 * t**2) * y1 + (t**3 - t**2) * m1
    der = ((6 * t**2 - 6 * t) * y0 + (3 * t**2 - 4 * t + 1) * m0 + (-6 * t**2 + 6 * t) * y1
           + (3 * t**2 - 2 * t) * m1) / hk
    return val, der


def _solve(jac: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Batched J·s = rhs (least squares where J is singular)."""
    out = np.empty_like(rhs)
    ok = np.abs(np.linalg.det(jac)) > 1e-300
    if ok.any():
        out[ok] = np.linalg.solve(jac[ok], rhs[ok][..., None])[..., 0]
    for k in np.flatnonzero(~ok):
        out[k] = np.linalg.lstsq(jac[k], rhs[k], rcond=None)[0]
    return out


def newton(fwd: Forward, targets: np.ndarray, start: np.ndarray, tol: np.ndarray, iters: int = 60):
    """Projected, damped Newton for ψ(i) = ``targets`` (N, n) from ``start``: the currents and a mask of the points
    that converged (|ψ − ψ*| < ``tol`` per axis) inside the current range."""
    x = np.clip(np.asarray(start, float).copy(), fwd.box_lo, fwd.box_hi)
    psi, jac = fwd(x)
    res = psi - targets
    norm = lambda r: np.max(np.abs(r) / tol, axis=1)
    err = norm(res)
    active = err >= 1.0
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        step = _solve(jac[idx], -res[idx])
        alpha = np.ones(idx.size)
        moved = np.zeros(idx.size, bool)
        # a step the current range clips to nothing (pinned at its edge, ψ* beyond it): no further try
        free = np.any(np.abs(np.clip(x[idx] + step, fwd.box_lo, fwd.box_hi) - x[idx]) > 1e-12 * (fwd.hi - fwd.lo),
                      axis=1)
        todo = np.flatnonzero(free)
        for _ in range(12):  # halve the step until the residual decreases
            k = idx[todo]
            xn = np.clip(x[k] + alpha[todo, None] * step[todo], fwd.box_lo, fwd.box_hi)
            pn, jn = fwd(xn)
            rn = pn - targets[k]
            en = norm(rn)
            better = en < err[k]
            if better.any():
                kb = k[better]
                x[kb], jac[kb], res[kb], err[kb] = xn[better], jn[better], rn[better], en[better]
                moved[todo[better]] = True
            todo = todo[~better]
            if todo.size == 0:
                break
            alpha[todo] *= 0.5
        active[idx[~moved]] = False  # no decrease: converged as far as it goes (or stuck at the range's edge)
        active &= err >= 1.0
    return x, err < 1.0


def _second_differences(shape: tuple) -> object:
    """Sparse operator of the second differences along every axis (of length ≥ 3) of an array of ``shape``."""
    import scipy.sparse as sp

    blocks = []
    for a, n in enumerate(shape):
        if n < 3:
            continue
        d2 = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
        op = None
        for b, m in enumerate(shape):
            f = d2 if b == a else sp.identity(m)
            op = f if op is None else sp.kron(op, f)
        blocks.append(op)
    return sp.vstack(blocks).tocsr() if blocks else sp.csr_matrix((0, int(np.prod(shape))))


def _cg(args):
    from scipy.sparse.linalg import cg

    a, b = args
    x, info = cg(a, b, rtol=1e-12, atol=0.0, maxiter=20 * a.shape[0])
    return x if info == 0 else None


def _spd_solve(a, rhs: list[np.ndarray], pool=None) -> list[np.ndarray]:
    """Solutions of the symmetric positive definite sparse system ``a``·x = b for every b of ``rhs``: conjugate
    gradients for large systems (fast for these smoothness operators; one right-hand side per worker of ``pool``),
    else – or where CG does not converge – a sparse LU factorised once."""
    from scipy.sparse.linalg import splu

    n = a.shape[0]
    out: list = [None] * len(rhs)
    if n > 4000:
        out = list((pool.map if pool is not None else map)(_cg, [(a, b) for b in rhs]))
    left = [j for j, x in enumerate(out) if x is None]
    if left:
        lu = splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        for j in left:
            out[j] = lu.solve(rhs[j])
    return out


def smooth_fill(values, known: np.ndarray, pool=None):
    """``values`` (an array, or a list of arrays of one shape) where ``known``, the rest continued with the least
    second differences along every axis (the known values fixed)."""
    import scipy.sparse as sp

    single = isinstance(values, np.ndarray)
    arrays = [np.asarray(v, float) for v in ([values] if single else values)]
    shape = arrays[0].shape
    k = np.asarray(known, bool).ravel()
    if not k.any():
        raise ValueError("No flux point of the grid is reached by the maps.")
    if k.all():
        out = [v.copy() for v in arrays]
        return out[0] if single else out
    d = _second_differences(shape)
    u = ~k
    du, dk = d[:, u], d[:, k]
    a = (du.T @ du).tocsr()
    eps = 1e-12 * max(1.0, float(a.diagonal().max()) if a.nnz else 1.0)
    a = a + eps * sp.identity(int(u.sum()))
    sol = _spd_solve(a, [-(du.T @ (dk @ v.ravel()[k])) for v in arrays], pool)
    out = []
    for v, x in zip(arrays, sol):
        f = v.ravel().copy()
        f[u] = x
        out.append(f.reshape(shape))
    return out[0] if single else out


def _newton_task(args):
    axes, fluxes, targets, start, tol = args
    return newton(Forward(axes, fluxes, extend=True), targets, start, tol)


def _newton_all(fwd, axes, fluxes, targets, start, tol, pool, progress=None):
    """:func:`newton` for all ``targets``; with a ``pool`` in chunks over its workers (each point on its own).
    ``progress(share)`` after every chunk."""
    if pool is None or len(targets) < PARALLEL_MIN_POINTS:
        out = newton(fwd, targets, start, tol)
        if progress is not None:
            progress(1.0)
        return out
    chunks = np.array_split(np.arange(len(targets)), 4 * pool._processes)
    x, ok = np.empty_like(np.asarray(start, float)), np.empty(len(targets), bool)
    tasks = [(axes, fluxes, targets[c], start[c], tol) for c in chunks]
    for j, (xc, okc) in enumerate(pool.imap(_newton_task, tasks)):
        x[chunks[j]], ok[chunks[j]] = xc, okc
        if progress is not None:
            progress((j + 1) / len(chunks))
    return x, ok


def invert(axes, fluxes, grids, rot=None, tol_rel: float = 1e-9, pool=None, progress=None):
    """i(ψ) on the flux grid ``grids`` (ψ_d, ψ_q[, ψ_f] axes) of the maps ``fluxes`` over the current ``axes``;
    ``rot`` = (V, c): the grid axes are z = Vᵀ·(ψ − c) (:func:`principal_axes`), the grid points ψ = c + V·z.

    Returns ``(currents, reached)``: one array per current over the flux grid, and the mask of the grid points the
    current range reaches (inverted exactly; the others on the map continued with its edge inductance).
    ``pool`` (:func:`process_pool`): the points split over its workers; ``progress(share)`` while inverting."""
    from scipy.spatial import cKDTree

    fwd = Forward(axes, fluxes, extend=True)
    n = fwd.n
    grids = [np.asarray(g, float) for g in grids]
    shape = tuple(len(g) for g in grids)
    targets = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=1)
    if rot is not None:
        targets = rot[1][None, :] + targets @ np.asarray(rot[0], float).T
    span = np.maximum(np.ptp(targets, axis=0), 1e-30)
    tol = tol_rel * span
    nodes = np.stack([a.ravel() for a in np.meshgrid(*fwd.axes, indexing="ij")], axis=1)
    node_psi = np.stack([np.asarray(f, float).ravel() for f in fluxes], axis=1)
    near = cKDTree(node_psi / span).query(targets / span)[1]
    part = (lambda a, b: None) if progress is None else (lambda a, b: lambda f: progress(a + (b - a) * f))
    x, ok = _newton_all(fwd, axes, fluxes, targets, nodes[near], tol, pool, part(0.0, 0.5))
    if ok.any() and not ok.all():  # second start from the nearest inverted flux point
        bad = np.flatnonzero(~ok)
        good = np.flatnonzero(ok)
        j = good[cKDTree(targets[good] / span).query(targets[bad] / span)[1]]
        x2, ok2 = _newton_all(fwd, axes, fluxes, targets[bad], x[j], tol, pool, part(0.5, 0.95))
        x[bad[ok2]], ok[bad[ok2]] = x2[ok2], True
    edge = 1e-9 * (fwd.hi - fwd.lo)
    reached = ok & np.all((x >= fwd.lo - edge) & (x <= fwd.hi + edge), axis=1)
    cur = [x[:, a].reshape(shape) for a in range(n)]
    if not ok.all():  # (Newton failed: smooth continuation from the others)
        cur = smooth_fill(cur, ok.reshape(shape), pool)
    if progress is not None:
        progress(1.0)
    return cur, reached.reshape(shape)


def evaluate(axes, table, currents) -> np.ndarray:
    """``table`` (over the current ``axes``, as the fluxes of :class:`Forward`) at the inverted ``currents`` (beyond
    the current range continued with its edge slope, as the inversion)."""
    fwd = Forward(axes, [table] * len(axes), extend=True)
    pts = np.stack([c.ravel() for c in currents], axis=1)
    return fwd(pts, jacobian=False)[0][:, 0].reshape(currents[0].shape)


def principal_axes(arrays, keys) -> tuple[np.ndarray, np.ndarray]:
    """(V, c) of the rotated flux grid of a field-wound machine: the principal axes (PCA) of the (ψ_d, ψ_f) values of
    the maps, ψ_q unchanged (as the PCA d–e grid of the inverse-flux model build in MATLAB). ``keys``: per flux the keys
    of its arrays (as :func:`flux_grid`). V orthogonal, its columns ordered and signed so that z_1 ≈ ψ_d, z_3 ≈ ψ_f."""
    pts = np.stack([np.concatenate([np.asarray(arrays[k], float).ravel() for k in group if k in arrays])
                    for group in keys], axis=1)
    c = pts.mean(axis=0)
    v = np.eye(pts.shape[1])
    if pts.shape[1] == 3:
        de = pts[:, [0, 2]] - c[[0, 2]]
        _, vec = np.linalg.eigh(de.T @ de)
        if abs(vec[0, 0]) < abs(vec[0, 1]):  # the column closest to ψ_d first
            vec = vec[:, ::-1]
        vec = vec * np.sign(np.diag(vec))
        v[np.ix_([0, 2], [0, 2])] = vec
    return v, c


def flux_grid(arrays, n: int, keys, rot=None) -> list[np.ndarray]:
    """Flux axes over the range of the maps: ``n`` points each from the smallest to the largest value of ``keys``
    (``rot`` = (V, c): of the rotated coordinates z = Vᵀ·(ψ − c))."""
    pts = np.stack([np.concatenate([np.asarray(arrays[k], float).ravel() for k in group if k in arrays])
                    for group in keys], axis=1)
    if rot is not None:
        pts = (pts - rot[1][None, :]) @ np.asarray(rot[0], float)
    return [np.linspace(float(np.nanmin(col)), float(np.nanmax(col)), int(n)) for col in pts.T]


def _slice_task(args):
    axes, fluxes, grids, rot, torque = args
    cur, ok = invert(axes, fluxes, grids, rot)
    return cur, ok, (evaluate(axes, torque, cur) if torque is not None else None)


def _invert_slices(axes, src, grids, rot=None, torque=None, pool=None, progress=None):
    """Invert every slice of the axes after the current axes (θ) of the flux tables
    ``src``; ``torque`` (same shape) is evaluated at the inverted currents. Returns the arrays over the flux grid
    (plus those axes) and the reached share of every slice. ``pool``: several slices one per worker, a single slice
    split over the workers; ``progress(share)``."""
    lead, shape = len(axes), tuple(len(g) for g in grids)
    rest = src[0].shape[lead:]
    cur_out = [np.empty(shape + rest) for _ in axes]
    te_out = np.empty(shape + rest) if torque is not None else None
    shares = []
    idxs = list(np.ndindex(*rest))
    tasks = [(axes, [s[(slice(None),) * lead + idx] for s in src], grids, rot,
              torque[(slice(None),) * lead + idx] if torque is not None else None) for idx in idxs]
    if pool is not None and len(tasks) > 1:
        results = pool.imap(_slice_task, tasks)
    else:
        def one(j, t):
            step = None if progress is None else (lambda f: progress((j + f) / len(tasks)))
            cur, ok = invert(*t[:4], pool=pool, progress=step)
            return cur, ok, (evaluate(axes, t[4], cur) if t[4] is not None else None)
        results = (one(j, t) for j, t in enumerate(tasks))
    for j, (idx, (cur, ok, te)) in enumerate(zip(idxs, results)):
        dst = (slice(None),) * len(grids) + idx
        shares.append(ok.mean())
        for c, arr in zip(cur_out, cur):
            c[dst] = arr
        if te is not None:
            te_out[dst] = te
        if progress is not None:
            progress((j + 1) / len(tasks))
    return cur_out, te_out, shares


PARALLEL_MIN_POINTS = 20000  # fewer flux points: one process (starting the workers takes a second or two)
_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def default_workers() -> int:
    """Worker processes of a parallel inversion: the logical cores less one (at most 16)."""
    return max(1, min(16, (os.cpu_count() or 2) - 1))


@contextlib.contextmanager
def process_pool(workers: int):
    """A pool of ``workers`` processes ("spawn") for the inversion, or ``None`` (one worker, or the pool cannot be
    started). The workers import only this package: the main script is hidden from them while they start (a script
    without ``if __name__ == "__main__":`` would run again in every worker), one BLAS thread each."""
    pool = None
    if workers > 1:
        import multiprocessing

        main = sys.modules.get("__main__")
        saved = {k: getattr(main, k) for k in ("__file__", "__spec__") if hasattr(main, k)}
        env = {k: os.environ.get(k) for k in _THREAD_ENV}
        try:
            if main is not None:
                main.__spec__ = None
                if "__file__" in saved:
                    del main.__file__
            os.environ.update(dict.fromkeys(_THREAD_ENV, "1"))
            pool = multiprocessing.get_context("spawn").Pool(workers)  # (all workers start here)
        except Exception:  # noqa: BLE001 – no worker processes: one process
            pool = None
        finally:
            for k, v in saved.items():
                setattr(main, k, v)
            if main is not None and "__spec__" not in saved:
                with contextlib.suppress(AttributeError):
                    del main.__spec__
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    try:
        yield pool
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


def inverse_tables(tables: dict, harmonics: bool, n_psi: int = 40, theta0_el: float = 0.0,
                   rotated: bool = False, workers: int | None = None, progress=None) -> dict:
    """The tables of the inverse-flux models from the simulation model's ``tables`` (``simmodel.sim_tables``).

    Flux axes ``psid_ax``, ``psiq_ax`` [Wb] (and ``psif_ax`` with the field voltage equation), ``n_psi`` points over
    the range of the maps. Fundamental: ``inv_id``, ``inv_iq`` (``inv_if``) over (ψ_d, ψ_q[, ψ_f]). Spatial harmonics
    (``harmonics``): the same per position ``inv_id_th`` … over (ψ_d, ψ_q[, ψ_f], θ) plus ``inv_Te_th`` (the FEMM
    torque at those currents). ``psi0`` / ``psi0_th``: the flux at zero current (the integrators' start; at
    θ = ``theta0_el``). ``inv_reached``: the share of the flux grid reached by the maps. A field-wound machine needs the
    field voltage equation (``field_model`` "voltage"). ``rotated`` (field-wound machines): the flux grid in the
    principal axes (:func:`principal_axes`) – axes ``z1_ax``, ``z2_ax``, ``z3_ax`` instead of ``psid_ax`` …, plus
    ``inv_V`` (3×3) and ``inv_c`` (3×1): z = inv_V'·(ψ − inv_c).

    ``workers``: processes of a large inversion (default :func:`default_workers`; 1: none);
    ``progress(share)``: 0 … 1 while inverting."""
    volt = tables.get("field_model", "") == "voltage"
    axes = [tables["id"], tables["iq"]] + ([tables["i_f"]] if volt else [])
    names = ["psid", "psiq"] + (["psif"] if volt else [])
    currents = ["id", "iq", "if"][:len(axes)]
    th = harmonics and "psid_th" in tables
    keys = [[n, n + "_th"] if th else [n] for n in names]
    rot = principal_axes(tables, keys) if rotated and volt else None
    grids = flux_grid(tables, n_psi, keys, rot)
    if rot is None:
        out = {n + "_ax": g for n, g in zip(names, grids)}
    else:
        out = {f"z{j + 1}_ax": g for j, g in enumerate(grids)} | {"inv_V": rot[0], "inv_c": rot[1][:, None]}
    n_th = len(tables["theta_el"]) - 1 if th else 0
    points = int(np.prod([len(g) for g in grids]))
    stages = 1 + n_th  # (the fundamental table, then every position: one share each)

    def report(first):
        if progress is None:
            return None
        return lambda f: progress((first + f * (1 if first == 0 else n_th)) / stages)

    n_proc = (default_workers() if workers is None else int(workers)) if points * stages >= PARALLEL_MIN_POINTS else 1
    with process_pool(n_proc) as pool:
        out |= _inverse_parts(tables, axes, names, currents, grids, rot, th, n_th, volt, pool, report)
    out |= _start_flux(tables, th, theta0_el)
    return out


def _inverse_parts(tables, axes, names, currents, grids, rot, th, n_th, volt, pool, report) -> dict:
    out = {}
    cur, _, shares = _invert_slices(axes, [np.asarray(tables[n], float) for n in names], grids, rot, pool=pool,
                                    progress=report(0))
    out |= {f"inv_{c}": a for c, a in zip(currents, cur)}
    if th:  # the period without its wrap point (θ_0 + period = θ_0), appended again after the inversion

        def per(key):  # (i_d, i_q, θ[, i_f]): θ after the currents (the field level one of them with u_f)
            a = np.take(np.asarray(tables[key], float), range(n_th), axis=2)
            return np.moveaxis(a, 2, -1) if volt else a

        cur, te, sh = _invert_slices(axes, [per(n + "_th") for n in names], grids, rot, per("Te_th"), pool,
                                     report(1))
        shares += sh
        wrap = lambda a: np.concatenate([a, np.take(a, [0], axis=len(grids))], axis=len(grids))
        out |= {f"inv_{c}_th": wrap(a) for c, a in zip(currents, cur)} | {"inv_Te_th": wrap(te)}
        out["inv_theta_el"] = np.asarray(tables["theta_el"], float)  # (the forward tables may be on finer positions)
    out["inv_reached"] = float(np.mean(shares))
    return out


def _start_flux(tables: dict, harmonics: bool, theta0_el: float) -> dict:
    """ψ at zero stator current (and the lowest non-negative field current with the field voltage equation): the
    start of the inverse-flux models' integrators (column vectors)."""
    volt = tables.get("field_model") == "voltage"
    names = ["psid", "psiq"] + (["psif"] if volt else [])
    axes = [tables["id"], tables["iq"]] + ([tables["i_f"]] if volt else [])
    x0 = np.array([[0.0, 0.0] + ([min(max(0.0, tables["i_f"][0]), tables["i_f"][-1])] if volt else [])])
    x0 = np.clip(x0, [a[0] for a in axes], [a[-1] for a in axes])

    def at(sfx, sl):
        return Forward(axes, [np.asarray(tables[n + sfx], float)[sl] for n in names])(x0, jacobian=False)[0][0]

    lead = (slice(None),) * len(axes)
    pos = lambda j: (slice(None), slice(None), j) + ((slice(None),) if volt else ())  # θ the third axis
    out = {"psi0": at("", lead)[:, None]}
    if harmonics and "psid_th" in tables:
        th = np.asarray(tables["theta_el"], float)
        t = (theta0_el - th[0]) % float(tables["theta_period_el"]) + th[0]
        j = min(int(np.searchsorted(th, t, side="right")) - 1, len(th) - 2)
        f = (t - th[j]) / (th[j + 1] - th[j])
        a, b = at("_th", pos(j))[:, None], at("_th", pos(j + 1))[:, None]
        out["psi0_th"] = (1 - f) * a + f * b  # linear over θ, as the lookups of the model
    return out
