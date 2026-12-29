"""Newton iteration of the lowest-order 3D magnetostatic problems on arrays (instead of NGSolve forms).

The discrete problem is NGSolve's, to round-off: the matrix of the linear regions (air, magnets, coils) is assembled by
NGSolve once, and curl of the shape functions at NGSolve's integration points is extracted once for the iron prisms. The
iteration then needs NGSolve no more: ``native/iron3d.cpp`` evaluates energy, gradient and Hessian of the iron.

Further currents on the same mesh (``keep`` of :class:`Problem`) reuse the set-up and start from the nearest
solution, with a tighter stopping criterion. (Tried without gain: conjugate gradients with an older factorisation instead of factorising in every
step, and a first step with the reluctivities of the neighbouring rotor position.)

Without the native library or MKL, and for other elements, NGSolve's forms are iterated (:func:`solve_forms`).
"""

from __future__ import annotations

import ctypes as ct
import functools
from dataclasses import dataclass

import ngsolve as ngs
import numpy as np

from . import pardiso
from .gauge import bitarray, free_mask, tree_dofs
from .materials import NU0

EPS = 1e-14  # [T²] in |B| = √(ε + B²): w has a derivative at B = 0 (as in native/iron3d.cpp)


class NotSupportedError(RuntimeError):
    """The mesh or space is not one of the array iteration: solve with NGSolve's forms."""


@dataclass
class IronPart:
    """Iron of one B–H curve (linear between its points): energy density w(|B|), or of |(B_x, B_y)| (``in_plane``)."""

    region: object  # ngsolve Region
    b: np.ndarray
    h: np.ndarray
    in_plane: bool = False

    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        """The points of the curve, continued with the slope ν0."""
        b, h = np.asarray(self.b, float), np.asarray(self.h, float)
        keep = np.r_[True, np.diff(b) > 1e-9]
        b, h = b[keep], h[keep]
        ext = np.array([0.5, 1.0, 2.0, 5.0, 20.0])
        return np.r_[b, b[-1] + ext], np.r_[h, h[-1] + NU0 * ext]

    def energy(self, b):
        """w as an NGSolve function of the field ``b``."""
        x, y = self.curve()
        w = ngs.BSpline(2, [0.0, *x.tolist()], y.tolist()).Integrate()
        return w(ngs.sqrt(EPS + (b[0] ** 2 + b[1] ** 2 if self.in_plane else b * b)))


@functools.cache
def _lib() -> ct.CDLL:
    from torqueforge.femm.own import native

    d = native.lib()
    p, i = ct.c_void_p, ct.c_int
    for name, res, args in (("ti_create", p, [i, p, p, p, p, i, i, i, p, p, p, p, i, p, p, p, i]), ("ti_free", None, [p]),
                            ("ti_nnz", ct.c_int64, [p]), ("ti_pattern", None, [p, p, p]), ("ti_linear", None, [p, p, p]),
                            ("ti_iron", ct.c_double, [p, p, p, p])):
        f = getattr(d, name)
        f.restype, f.argtypes = res, args
    return d


def available() -> bool:
    from torqueforge.femm.own import native

    if not (pardiso.available() and native.available()):
        return False
    try:
        _lib()
    except AttributeError:
        return False
    return True


def _p(a: np.ndarray):
    return a.ctypes.data_as(ct.c_void_p)


def _curl_at_points(fes, part: IronPart) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """curl of the shape functions (elements, points, 3, 9), the weights × |J| (elements, points) and the unknowns
    (elements, 9) of the prisms of ``part``, at the integration points NGSolve takes for the energy (order 2)."""
    from ngsolve.comp import IntegrationRuleSpace

    msh = fes.mesh
    scalar = IntegrationRuleSpace(msh, order=1, definedon=part.region)
    rules = scalar.GetIntegrationRules()
    nq = len(rules[ngs.PRISM])
    if nq != len(ngs.IntegrationRule(ngs.PRISM, 2)):
        raise NotSupportedError("other integration points than NGSolve's energy")
    space = scalar**3
    u, v, s = fes.TrialFunction(), space.TestFunction(), scalar.TestFunction()
    dx = ngs.dx(definedon=part.region, intrules=rules)
    mix = ngs.BilinearForm(trialspace=fes, testspace=space)
    mix += ngs.InnerProduct(ngs.curl(u), v) * dx
    mix.Assemble()
    one = ngs.LinearForm(scalar)
    one += s * dx
    one.Assemble()
    vals, cols, ptr = (np.asarray(x) for x in mix.mat.CSR())
    ptr = ptr.astype(np.int64)
    w = np.asarray(one.vec.FV().NumPy())
    used = np.flatnonzero(w)
    n = len(w)
    ne = len(used) // nq
    if len(used) % nq or np.any(np.diff(ptr)[np.r_[used, used + n, used + 2 * n]] != 9):
        raise NotSupportedError("iron elements that are not lowest-order prisms")
    first = ptr[used[:, None] + n * np.arange(3)]  # (points, 3)
    at = (first[:, :, None] + np.arange(9)).reshape(ne, nq, 3, 9)
    dof = cols[at]
    if np.any(dof != dof[:, :1, :1, :]):
        raise NotSupportedError("the points of an element are not numbered in a row")
    wq = w[used].reshape(ne, nq)
    g = vals[at] / wq[:, :, None, None]
    if part.in_plane:
        g[:, :, 2] = 0.0
    return g, wq, dof[:, 0, 0].astype(np.int32)


class NewtonSystem:
    """The array form of the problem on one mesh: ``linear`` NGSolve's assembled matrix of the quadratic energy,
    ``parts`` the iron, ``iron`` its :func:`_curl_at_points`, ``free`` the mask of the unknowns."""

    def __init__(self, linear, parts: list[IronPart], iron: list, free: np.ndarray, threads: int | None = None):
        self._h = None
        got = iron
        ptr, cols, n = pardiso.csr_pattern(linear)
        vals = np.ascontiguousarray(linear.CSR()[0], float)
        self.free = np.flatnonzero(free)
        self.n, self.n_full = len(self.free), n
        fresh = np.full(n, -1, np.int32)
        fresh[self.free] = np.arange(self.n)
        g = np.concatenate([q[0] for q in got]) if got else np.zeros((0, 6, 3, 9))
        w = np.concatenate([q[1] for q in got]) if got else np.zeros((0, 6))
        dof = np.concatenate([q[2] for q in got]) if got else np.zeros((0, 9), np.int32)
        curve = np.repeat(np.arange(len(got), dtype=np.int32), [len(q[0]) for q in got])
        curves = [q.curve() for q in parts]
        cb = np.concatenate([q[0] for q in curves]) if parts else np.zeros(1)
        ch = np.concatenate([q[1] for q in curves]) if parts else np.zeros(1)
        start = np.r_[0, np.cumsum([len(q[0]) for q in curves])].astype(np.int32)
        threads = threads or min(8, max(1, pardiso.max_threads()))
        g, w, dof = np.ascontiguousarray(g, float), np.ascontiguousarray(w, float), np.ascontiguousarray(dof)
        self.nonlinear = bool(len(g))
        self._free = _lib().ti_free
        self._h = _lib().ti_create(n, _p(ptr), _p(cols), _p(vals), _p(fresh), self.n, len(g), g.shape[1], _p(g), _p(w),
                                   _p(dof), _p(curve), len(parts), _p(start), _p(cb), _p(ch), threads)
        nnz = _lib().ti_nnz(self._h)
        ia, ja = np.zeros(self.n + 1, np.int32), np.zeros(nnz, np.int32)
        _lib().ti_pattern(self._h, _p(ia), _p(ja))
        self.values = np.zeros(nnz)
        self.direct = pardiso.SpdSolver.from_upper(ia, ja)

    def __del__(self):
        if getattr(self, "_h", None):
            self._free(self._h)
            self._h = None

    def _iron(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy of the iron and its gradient; the matrix K + Hessian goes to ``values``."""
        r = np.zeros(self.n)
        return _lib().ti_iron(self._h, _p(x), _p(r), _p(self.values)), r

    def _linear(self, x: np.ndarray) -> np.ndarray:
        y = np.empty(self.n)
        _lib().ti_linear(self._h, _p(x), _p(y))
        return y

    def solve(self, source: np.ndarray, *, tol: float, maxit: int, e0: float | None = None, start: np.ndarray | None = None,
              verbose: bool = False, first=None) -> tuple[np.ndarray, int, float]:
        """Minimise ``source``·A + ½ A·K A + iron energy (``source``: the gradient at A = 0; vectors of the free unknowns)
        with the damped Newton iteration; stops when the energy error of a step is ``tol`` times ``e0``, by default that of
        the first step from A = 0. ``first``: called after the first factorisation. Returns A, the steps and ``e0``."""
        if start is not None and e0 is None:
            raise ValueError("a start needs the reference e0 of the stopping criterion")
        x = np.zeros(self.n) if start is None else np.array(start, float)
        kx = self._linear(x)
        e_iron, r_iron = self._iron(x)
        energy = float(source @ x) + 0.5 * float(kx @ x) + e_iron
        steps = 0
        for steps in range(1, maxit + 1):
            res = source + kx + r_iron
            self.direct.factor(self.values)
            if first is not None and steps == 1:
                first()
            du = self.direct.solve(res)
            err = abs(float(du @ res))
            e0 = e0 or err or 1.0
            kdu, tau = self._linear(du), 1.0
            while True:
                y, ky = x - tau * du, kx - tau * kdu
                e_iron, r_iron = self._iron(y)
                e_new = float(source @ y) + 0.5 * float(ky @ y) + e_iron
                if e_new <= energy + 1e-12 * abs(energy) or tau <= 1e-3:  # damped if the energy does not decrease
                    break
                tau /= 2
            x, kx, energy = y, ky, e_new
            if verbose:
                print(f"Newton {steps}: {err:.3e} (rel {err / e0:.2e}) step {tau:g}")
            if err <= tol * e0 or err < 1e-20 or not self.nonlinear:
                break
        return x, steps, e0


class Problem:
    """A 3D magnetostatic problem on one mesh for one or several currents.

    ``a``: the quadratic energy (air, magnets with their sources, linear iron) as an NGSolve form; ``parts``: the nonlinear
    iron; ``coils``: the linear forms of the coil sources at unit current; ``base``: the space without its periodic
    identification (default ``fes``). ``keep``: more currents will follow."""

    STARTS = 6  # solutions kept as starts
    TIGHTER = 1e-2  # factor on the stopping criterion of a solution started from another one

    def __init__(self, fes, a, parts: list[IronPart], coils: list, dirichlet: str, *, base=None, tree: bool = True,
                 keep: bool = False, inverse: str = "pardiso"):
        self.fes, self.a, self.parts, self.coils, self.keep, self.inverse = fes, a, parts, coils, keep, inverse
        self.free = free_mask(fes)
        self.tree_edges = 0
        if tree:
            fixed = tree_dofs(fes.mesh, fes, dirichlet, base)
            self.free[fixed] = False
            self.tree_edges = len(fixed)
        self.ndof = fes.ndof - self.tree_edges
        self.system: NewtonSystem | None = None
        self._gram: np.ndarray | None = None
        self._done: list = []  # (currents, solution)
        if inverse != "pardiso" or fes.globalorder > 0 or not available():
            return
        with ngs.TaskManager():
            try:
                iron = [_curl_at_points(fes, q) for q in parts]
            except NotSupportedError:
                return
            gfu = ngs.GridFunction(fes)
            zero, r0 = gfu.vec.CreateVector(), gfu.vec.CreateVector()
            zero[:] = 0.0
            a.AssembleLinearization(zero)
            a.Apply(zero, r0)
            for q in coils:
                q.Assemble()
            self.system = NewtonSystem(a.mat, parts, iron, self.free)
        self.sources = np.array([r0.FV().NumPy(), *(q.vec.FV().NumPy() for q in coils)])[:, self.system.free]

    @property
    def reusable(self) -> bool:
        """Further currents can be solved with it (NGSolve's forms: set up anew)."""
        return self.system is not None

    def _reference(self) -> None:
        """The matrix of e0 = c·G c for the currents c (e0: the energy error of the first step from A = 0)."""
        s = self.sources
        self._gram = s @ np.array([self.system.direct.solve(q) for q in s]).T

    def solve(self, currents, gfu, *, tol: float, maxit: int, verbose: bool = False) -> tuple[int, float]:
        """The solution for the ``currents`` of the coil forms, written to ``gfu``; returns the Newton steps and e0."""
        currents = np.atleast_1d(np.asarray(currents, float))
        if self.system is None:
            return solve_forms(self.fes, self.a, self.parts, list(zip(self.coils, currents, strict=True)), gfu, self.free,
                               inverse=self.inverse, tol=tol, maxit=maxit, verbose=verbose)
        c = np.r_[1.0, currents]
        out = gfu.vec.FV().NumPy()
        start = e0 = None
        if self._done:
            start = min(self._done, key=lambda q: float(np.sum((q[0] - c) ** 2)))[1]
            e0 = abs(float(c @ self._gram @ c)) or None
            start = start if e0 else None
            tol *= self.TIGHTER if e0 else 1.0  # (its few steps converge less far beyond the criterion)
        x, steps, e0 = self.system.solve(c @ self.sources, tol=tol, maxit=maxit, verbose=verbose, start=start, e0=e0,
                                         first=self._reference if self.keep and self._gram is None else None)
        out[:] = 0.0
        out[self.system.free] = x
        if self.keep:
            self._done = [*self._done[-(self.STARTS - 1):], (c, x)]
        else:
            self.system.direct.release()
        return steps, e0


def solve_forms(fes, a, parts: list[IronPart], source, gfu, free: np.ndarray, *, inverse: str, tol: float, maxit: int,
                verbose: bool = False) -> tuple[int, float]:
    """The same iteration with NGSolve's forms: ``a`` (not assembled yet; the iron is added to it), ``source``: linear
    forms with their factors [(form, factor)]. ``inverse``: "pardiso", another direct solver of NGSolve or "bddc"
    (conjugate gradients). Returns the Newton steps and e0."""
    b = ngs.curl(fes.TrialFunction())
    for q in parts:
        a += ngs.Variation(q.energy(b) * ngs.dx(definedon=q.region))
    pre = ngs.Preconditioner(a, "bddc") if inverse == "bddc" else None  # registered before the first assembly
    vec = gfu.vec
    vec[:] = 0.0
    res, du, src = (vec.CreateVector() for _ in range(3))
    src[:] = 0.0
    for form, factor in source:
        form.Assemble()
        src.data += float(factor) * form.vec
    mask = None if inverse in ("bddc", "pardiso") else bitarray(free)
    direct = None

    def energy() -> float:
        return a.Energy(vec) + ngs.InnerProduct(src, vec)

    steps, e0, e_old = 0, None, None
    with ngs.TaskManager():
        for steps in range(1, maxit + 1):
            a.AssembleLinearization(vec)
            a.Apply(vec, res)
            res.data += src
            if inverse == "pardiso":
                direct = direct or pardiso.SpdSolver(a.mat, free)
                direct.factor()
                direct.solve_vec(res, du)
            elif pre is not None:
                pre.Update()
                du.data = ngs.solvers.CGSolver(a.mat, pre.mat, tol=1e-10, maxiter=5000) * res
            else:
                du.data = a.mat.Inverse(mask, inverse=inverse) * res
            err = abs(ngs.InnerProduct(du, res))
            e0 = e0 or err or 1.0
            e_old = energy() if e_old is None else e_old  # (the energy after the last step)
            tau = 1.0
            vec.data -= tau * du
            e_new = energy()
            while e_new > e_old + 1e-12 * abs(e_old) and tau > 1e-3:  # damped if the energy does not decrease
                tau /= 2
                vec.data += tau * du
                e_new = energy()
            e_old = e_new
            if verbose:
                print(f"Newton {steps}: {err:.3e} (rel {err / e0:.2e}) step {tau:g}")
            if err <= tol * e0 or err < 1e-20:
                break
    return steps, e0
