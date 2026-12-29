"""Generic 2D finite elements of the transient solver: linear triangles in A_z (the element type of FEMM).

Unknowns and units
------------------
* Nodal vector potential A_z [Wb/m] on first-order triangles; coordinates in metres. B = (∂A/∂y, −∂A/∂x) is
  constant per element (as in FEMM), |B| = |∇A|.
* Per insulated conductor k (magnet segment, wedge, sleeve, shaft, …) one extra unknown v_k (see below).

Incremental energy of one time step (minimised with a damped Newton method, as the magnetostatic solvers of
``torqueforge3d``)::

    E(A, v) = Σ_e ∫ w(|B|) dA − ∫ H_c·B dA − ∫ J_s A dA + c/2 · Σ_k ∫_k σ (A − Â − s_e v_k)² dA (+ circuit terms)

* w(b) = ½ ν b² (linear) or ∫₀ᵇ H(b') db' with the piecewise linear H(b) of the B–H curve, continued with the slope
  ν0 beyond the last point – the same material law as ``torqueforge3d.fem.solver._energy_spline``;
* the eddy-current term is the backward-Euler (c = 1/Δt, Â = A_{n−1}) or BDF2 (c = 3/(2Δt),
  Â = (4A_{n−1} − A_{n−2})/3) discretisation of J = −σ (∂A/∂t − C_k): its gradient is σ c (A − Â − s v_k), i.e.
  σ ∂A/∂t minus a constant per conductor. The minimum over v_k makes the net current of conductor k zero – the
  insulated conductor of the 2D model whose currents return over its ends (C_k = ∂V/∂z). ``s_e`` = ±1: the half of a
  conductor cut by an antiperiodic sector edge enters with the opposite sign. Conductors without a constraint (a ring
  in an antiperiodic sector, whose net current vanishes by symmetry) have no v_k.

The energy is convex in (A, v) – the Newton matrices are symmetric positive definite and the step is damped by the
energy (no heuristics). Element integrals are exact for P1 (mass matrix A_e/12·(1 + δ_ij)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

MU0 = 4e-7 * math.pi
NU0 = 1.0 / MU0
_TINY_B = 1e-12


# ---------------------------------------------------------------------------------------------- geometry
@dataclass
class Geometry:
    """Element geometry of a triangle mesh (metres)."""

    nodes: np.ndarray  # (N, 2) [m]
    tri: np.ndarray  # (M, 3)
    area: np.ndarray = field(init=False)  # (M,) [m²]
    grad: np.ndarray = field(init=False)  # (M, 3, 2) gradients of the barycentric functions [1/m]
    centroid: np.ndarray = field(init=False)  # (M, 2) [m]

    def __post_init__(self):
        p = self.nodes[self.tri]  # (M, 3, 2)
        x, y = p[..., 0], p[..., 1]
        det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        if np.any(det <= 0):
            raise ValueError(f"{int(np.sum(det <= 0))} triangles are degenerate or clockwise.")
        self.area = 0.5 * det
        # ∇λ_i = (y_j − y_k, x_k − x_j) / det  (i, j, k cyclic)
        g = np.empty((len(self.tri), 3, 2))
        for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
            g[:, i, 0] = (y[:, j] - y[:, k]) / det
            g[:, i, 1] = (x[:, k] - x[:, j]) / det
        self.grad = g
        self.centroid = p.mean(axis=1)

    def b_vectors(self, a_el: np.ndarray, elements: np.ndarray | None = None) -> np.ndarray:
        """(B_x, B_y) per element [T] for the nodal values ``a_el`` (M, 3) [Wb/m] (of ``elements``, default all)."""
        grad = self.grad if elements is None else self.grad[elements]
        g = np.einsum("mi,mid->md", a_el, grad)
        return np.stack([g[:, 1], -g[:, 0]], axis=1)


MASS_REF = (np.ones((3, 3)) + np.eye(3)) / 12.0  # ∫ λ_i λ_j dA / A_e


# ---------------------------------------------------------------------------------------------- materials
class Curve:
    """Piecewise linear H(b) of a B–H curve with its energy density w(b) = ∫₀ᵇ H db [J/m³]; beyond the last point
    continued with the slope ν0 (as ``torqueforge3d.fem.solver._energy_spline``)."""

    def __init__(self, b: np.ndarray, h: np.ndarray):
        b, h = np.asarray(b, float), np.asarray(h, float)
        if b[0] > 0 or h[0] > 0:
            b, h = np.r_[0.0, b], np.r_[0.0, h]
        keep = np.r_[True, np.diff(b) > 1e-9]
        b, h = b[keep], h[keep]
        ext = np.array([0.5, 1.0, 2.0, 5.0, 20.0])
        self.b = np.r_[b, b[-1] + ext]
        self.h = np.r_[h, h[-1] + NU0 * ext]
        self.slope = np.diff(self.h) / np.diff(self.b)
        seg = np.diff(self.b)
        self.w = np.r_[0.0, np.cumsum(self.h[:-1] * seg + 0.5 * self.slope * seg**2)]
        self.nu_initial = float(self.slope[0])

    def __call__(self, bm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(w, H, dH/db) at the flux densities ``bm``."""
        i = np.clip(np.searchsorted(self.b, bm, side="right") - 1, 0, len(self.slope) - 1)
        db = bm - self.b[i]
        k = self.slope[i]
        return self.w[i] + self.h[i] * db + 0.5 * k * db**2, self.h[i] + k * db, k


@dataclass
class ElementMaterials:
    """Magnetic material of every element: linear ν or a :class:`Curve`, and the coercivity vector of magnets."""

    nu: np.ndarray  # (M,) linear reluctivity (initial value for curve elements) [m/H]
    curve: np.ndarray  # (M,) index into ``curves``, −1 linear
    curves: list[Curve]
    hc: np.ndarray  # (M, 2) coercivity vector H_c [A/m] (0 outside magnets)

    def law(self, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(w, ν_s = H/b, dH/db) per element at |B| = ``b``."""
        w = 0.5 * self.nu * b**2
        nus = self.nu.copy()
        dh = self.nu.copy()
        for k, cv in enumerate(self.curves):
            sel = self.curve == k
            if not sel.any():
                continue
            bk = b[sel]
            wk, hk, dk = cv(bk)
            w[sel] = wk
            small = bk < _TINY_B
            nus[sel] = np.where(small, cv.nu_initial, hk / np.where(small, 1.0, bk))
            dh[sel] = dk
        return w, nus, dh

    def h_vectors(self, bvec: np.ndarray) -> np.ndarray:
        """H per element [A/m] for B per element: ν_s(b)·B − H_c."""
        b = np.hypot(bvec[:, 0], bvec[:, 1])
        _, nus, _ = self.law(b)
        return bvec * nus[:, None] - self.hc

    @property
    def nonlinear(self) -> bool:
        return bool(np.any(self.curve >= 0))


# ---------------------------------------------------------------------------------------------- identification
class Identifier:
    """Union–find with signs: ``A_a = s·A_b`` relations between nodes (periodic sides, sliding band, images)."""

    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.sign = np.ones(n)

    def find(self, i: int) -> tuple[int, float]:
        s = 1.0
        path = []
        while self.parent[i] != i:
            path.append(i)
            s *= self.sign[i]
            i = self.parent[i]
        root = i
        # path compression: every node on the path points to the root with its accumulated sign
        acc = s
        for j in path:
            sj = acc
            acc /= self.sign[j]
            self.parent[j] = root
            self.sign[j] = sj
        return root, s

    def union(self, a: int, b: int, s: float) -> None:
        ra, sa = self.find(a)
        rb, sb = self.find(b)
        rel = sa * s * sb  # A_ra = rel·A_rb
        if ra == rb:
            if rel != 1.0:
                raise ValueError(f"Contradicting identification of node {a} and {b} (sign {s:+g}).")
            return
        self.parent[ra] = rb
        self.sign[ra] = rel

    def resolve(self) -> tuple[np.ndarray, np.ndarray]:
        """(root, sign) of every node: A_i = sign_i · A_root_i."""
        n = len(self.parent)
        root = np.empty(n, dtype=np.int64)
        sign = np.empty(n)
        for i in range(n):
            root[i], sign[i] = self.find(i)
        return root, sign


@dataclass
class DofMap:
    """Nodes → reduced unknowns: A_i = sign_i·x[dof_i] (dof −1: Dirichlet node, A_i = its prescribed value)."""

    dof: np.ndarray  # (N,)
    sign: np.ndarray  # (N,)
    n: int  # nodal unknowns

    def expand(self, x: np.ndarray, dirichlet: np.ndarray | None = None) -> np.ndarray:
        """Full nodal vector from the reduced unknowns (``dirichlet``: values of the Dirichlet nodes, else 0)."""
        free = self.dof >= 0
        out = np.zeros(len(self.dof)) if dirichlet is None else np.asarray(dirichlet, float).copy()
        out[free] = self.sign[free] * x[self.dof[free]]
        return out

    def restrict(self, a_full: np.ndarray) -> np.ndarray:
        """Reduced unknowns of a full nodal vector (one node per unknown; consistent vectors only)."""
        x = np.zeros(self.n)
        free = np.flatnonzero(self.dof >= 0)
        x[self.dof[free]] = self.sign[free] * a_full[free]
        return x


def dof_map(root: np.ndarray, sign: np.ndarray, dirichlet: np.ndarray) -> DofMap:
    """Number the classes of ``root`` that contain no Dirichlet node."""
    n = len(root)
    bad = np.zeros(n, bool)
    bad[root[dirichlet]] = True
    roots = np.unique(root)
    roots = roots[~bad[roots]]
    num = np.full(n, -1, dtype=np.int64)
    num[roots] = np.arange(len(roots))
    return DofMap(num[root], sign.copy(), len(roots))


# ---------------------------------------------------------------------------------------------- conductors
@dataclass
class Conductors:
    """Eddy-current regions: per element σ [S/m], the conductor unknown it is coupled to (−1: none, a ring whose net
    current vanishes by symmetry) and its sign."""

    elements: np.ndarray  # (K,) element indices
    sigma: np.ndarray  # (K,)
    unknown: np.ndarray  # (K,) index of the conductor unknown v (−1: unconstrained)
    sign: np.ndarray  # (K,) ±1
    n_unknowns: int
    kind: np.ndarray  # (K,) class index into ``kinds`` (magnets, sleeve, …) for the loss bookkeeping
    kinds: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> Conductors:
        z = np.zeros(0, dtype=np.int64)
        return cls(z, np.zeros(0), z, np.zeros(0), 0, z, ())

    def __len__(self) -> int:
        return len(self.elements)


# ---------------------------------------------------------------------------------------------- assembly
class Assembler:
    """Energy, gradient and Hessian of the incremental energy in the reduced unknowns [x (nodal), v (conductors)]."""

    def __init__(self, geo: Geometry, mats: ElementMaterials, cond: Conductors):
        self.geo, self.mats, self.cond = geo, mats, cond
        # constant parts per element
        self.mass = geo.area[:, None, None] * MASS_REF[None]  # (M, 3, 3)
        g = geo.grad
        self.gg = np.einsum("mid,mjd->mij", g, g)  # ∇λ_i·∇λ_j
        hc = mats.hc
        # −∫ H_c·B dA with B = (∂A/∂y, −∂A/∂x): linear in A, f_i = A_e (H_cx ∂λ_i/∂y − H_cy ∂λ_i/∂x)
        self.f_magnet = geo.area[:, None] * (hc[:, 0, None] * g[:, :, 1] - hc[:, 1, None] * g[:, :, 0])

    def element_values(self, dm: DofMap, x: np.ndarray, a_dir: np.ndarray | None) -> np.ndarray:
        return dm.expand(x, a_dir)[self.geo.tri]

    def evaluate(self, dm: DofMap, x: np.ndarray, v: np.ndarray, *, a_dir: np.ndarray | None, f_source: np.ndarray,
                 c: float, a_hat: np.ndarray | None, hessian: bool = True):
        """``(E, gradient, Hessian (CSR) or None)`` in the unknowns [x, v]. ``f_source``: nodal load of the source
        currents (full node space, ∫ J λ_i dA). ``c``: time-step factor (0: magnetostatic, no conductor unknowns)."""
        geo, mats, cond = self.geo, self.mats, self.cond
        a_full = dm.expand(x, a_dir)
        a_el = a_full[geo.tri]
        g = np.einsum("mi,mid->md", a_el, geo.grad)
        b = np.hypot(g[:, 0], g[:, 1])
        w, nus, dh = mats.law(b)
        energy = float(np.sum(geo.area * w)) - float(np.sum(self.f_magnet * a_el)) - float(f_source @ a_full)
        gvec = np.einsum("mid,md->mi", geo.grad, g)  # ∇λ_i·∇A
        grad_el = (geo.area * nus)[:, None] * gvec - self.f_magnet  # (M, 3)
        grad_full = np.bincount(geo.tri.ravel(), weights=grad_el.ravel(), minlength=len(a_full)) - f_source
        n_x = dm.n
        n_v = cond.n_unknowns if c > 0 else 0
        rows, cols, vals = [], [], []
        if hessian:
            with np.errstate(divide="ignore", invalid="ignore"):
                extra = np.where(b > _TINY_B, (dh - nus) / np.where(b > _TINY_B, b, 1.0) ** 2, 0.0)
            h_el = (geo.area * nus)[:, None, None] * self.gg + (geo.area * extra)[:, None, None] * \
                np.einsum("mi,mj->mij", gvec, gvec)
            self._scatter(dm, geo.tri, h_el, rows, cols, vals)
        grad_v = np.zeros(n_v)
        if c > 0 and len(cond):
            e = cond.elements
            tri_c = geo.tri[e]
            sig = cond.sigma * c
            d = a_full[tri_c] - a_hat[tri_c]  # (K, 3)
            con = cond.unknown >= 0
            sv = np.where(con, cond.sign * v[np.maximum(cond.unknown, 0)], 0.0) if n_v else np.zeros(len(e))
            u = d - sv[:, None]
            mu = np.einsum("kij,kj->ki", self.mass[e], u)  # M_e u
            energy += 0.5 * float(np.sum(sig * np.einsum("ki,ki->k", u, mu)))
            grad_full += np.bincount(tri_c.ravel(), weights=(sig[:, None] * mu).ravel(), minlength=len(a_full))
            if n_v:
                ge = -sig * cond.sign * mu.sum(axis=1)  # ∂/∂v_k
                grad_v = np.bincount(cond.unknown[con], weights=ge[con], minlength=n_v)
            if hessian:
                self._scatter(dm, tri_c, sig[:, None, None] * self.mass[e], rows, cols, vals)
                if n_v:
                    kk = np.flatnonzero(con)
                    nodes = tri_c[kk]  # (Kc, 3)
                    dofs, sg = dm.dof[nodes], dm.sign[nodes]
                    coup = (-sig[kk] * cond.sign[kk] * geo.area[e[kk]] / 3.0)[:, None] * sg  # (Kc, 3)
                    vi = n_x + cond.unknown[kk]
                    ok = dofs >= 0
                    r = dofs[ok]
                    cc = np.broadcast_to(vi[:, None], dofs.shape)[ok]
                    rows += [r, cc]
                    cols += [cc, r]
                    vals += [coup[ok], coup[ok]]
                    rows.append(vi)
                    cols.append(vi)
                    vals.append(sig[kk] * geo.area[e[kk]])
        grad_x = np.zeros(n_x)
        free = dm.dof >= 0
        np.add.at(grad_x, dm.dof[free], dm.sign[free] * grad_full[free])
        grad = np.concatenate([grad_x, grad_v])
        hmat = None
        if hessian:
            n = n_x + n_v
            hmat = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(n, n)).tocsr()
            hmat.sum_duplicates()
            hmat.sort_indices()
        return energy, grad, hmat

    @staticmethod
    def _scatter(dm: DofMap, tri: np.ndarray, h_el: np.ndarray, rows: list, cols: list, vals: list) -> None:
        dofs, sg = dm.dof[tri], dm.sign[tri]  # (M, 3)
        r = np.repeat(dofs[:, :, None], 3, axis=2)
        cc = np.repeat(dofs[:, None, :], 3, axis=1)
        val = h_el * sg[:, :, None] * sg[:, None, :]
        ok = (r >= 0) & (cc >= 0)
        rows.append(r[ok])
        cols.append(cc[ok])
        vals.append(val[ok])

    def conductor_fields(self, a_full: np.ndarray, a_hat: np.ndarray, v: np.ndarray, c: float):
        """Eddy currents of a solved step: (J per conductor element (mean over the element) [A/m²], dissipated
        power per conductor element per metre of stack ∫ J²/σ dA [W/m])."""
        cond, geo = self.cond, self.geo
        if not len(cond) or c <= 0:
            return np.zeros(len(cond)), np.zeros(len(cond))
        e = cond.elements
        tri_c = geo.tri[e]
        d = a_full[tri_c] - a_hat[tri_c]
        con = cond.unknown >= 0
        sv = np.where(con, cond.sign * v[np.maximum(cond.unknown, 0)], 0.0) if len(v) else np.zeros(len(e))
        u = d - sv[:, None]
        j = -cond.sigma * c * u.mean(axis=1)
        p = cond.sigma * c**2 * np.einsum("ki,kij,kj->k", u, self.mass[e], u)
        return j, p


# ---------------------------------------------------------------------------------------------- linear solver
class SymmetricSolver:
    """Direct solver of the symmetric (positive definite) Newton systems: MKL Pardiso if available (the wrapper of
    ``torqueforge3d.fem.pardiso``), else SciPy's SuperLU. One factorisation serves several right-hand sides."""

    def __init__(self, mat: sp.csr_matrix, prefer_pardiso: bool = True):
        self.n = mat.shape[0]
        self._pardiso = None
        self._lu = None
        self._prefer = prefer_pardiso
        self._pattern = (mat.indptr.copy(), mat.indices.copy())
        if prefer_pardiso:
            try:
                from torqueforge3d.fem import pardiso

                if pardiso.available():
                    s = pardiso.SpdSolver(None, np.ones(self.n, bool),
                                          pattern=(mat.indptr.astype(np.int64), mat.indices.astype(np.int64), self.n))
                    s.factor(np.asarray(mat.data, float))
                    self._pardiso = s
            except Exception:  # noqa: BLE001
                self._pardiso = None
        if self._pardiso is None:
            from scipy.sparse.linalg import splu

            self._lu = splu(mat.tocsc(), permc_spec="MMD_AT_PLUS_A")

    def refactor(self, mat: sp.csr_matrix) -> None:
        """New values on the same sparsity pattern (Pardiso keeps its analysis)."""
        if self._pardiso is not None and self._same(mat):
            self._pardiso.factor(np.asarray(mat.data, float))
            return
        self.release()
        self.__init__(mat, self._prefer)

    def _same(self, mat) -> bool:
        return (self._pattern is not None and mat.indptr.shape == self._pattern[0].shape
                and mat.indices.shape == self._pattern[1].shape and np.array_equal(mat.indptr, self._pattern[0])
                and np.array_equal(mat.indices, self._pattern[1]))

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rhs = np.asarray(rhs, float)
        if rhs.ndim == 2:
            return np.stack([self.solve(rhs[:, k]) for k in range(rhs.shape[1])], axis=1)
        if self._pardiso is not None:
            return self._pardiso.solve(rhs)
        return self._lu.solve(rhs)

    def release(self) -> None:
        if self._pardiso is not None:
            self._pardiso.release()
            self._pardiso = None
