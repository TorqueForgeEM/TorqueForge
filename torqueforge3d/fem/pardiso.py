"""Direct solver for the symmetric positive definite matrices of the 3D FEM: Intel MKL Pardiso (``mkl`` package).

The Newton iterations of the magnetostatic problems factor one matrix per step; its sparsity pattern stays the same
for all steps of a rotor position. :class:`SpdSolver` analyses the pattern once (fill-reducing ordering, symbolic
factorisation – Pardiso phase 11) and then only refactors the values (phase 22) and solves (phase 33). Pardiso runs
in parallel: about six times faster than NGSolve's ``sparsecholesky`` on a 3·10⁵-unknown H(curl) system (0.6 s instead
of 8.5 s per factorisation). The solution is the same direct solution (differences at round-off level).

Without the ``mkl`` package :func:`available` is False and the callers keep NGSolve's own direct solver.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.metadata
import os
from pathlib import Path

import numpy as np

_LIB: object = None  # the loaded mkl_rt (False: not available)


def _find_library() -> str | None:
    try:
        dist = importlib.metadata.distribution("mkl")
    except importlib.metadata.PackageNotFoundError:
        return None
    for f in dist.files or []:
        name = str(dist.locate_file(f))
        base = os.path.basename(name).lower()
        if base.startswith(("mkl_rt", "libmkl_rt")) and (base.endswith(".dll") or ".so" in base):
            return name
    return None


def _load():
    global _LIB
    if _LIB is None:
        _LIB = False
        name = _find_library()
        if name:
            with contextlib.suppress(OSError, AttributeError):
                if hasattr(os, "add_dll_directory"):  # mkl_rt loads its siblings (mkl_core, threading) from there
                    os.add_dll_directory(str(Path(name).parent))
                lib = ctypes.CDLL(name)
                lib.pardiso.restype = None
                lib.pardisoinit.restype = None
                _LIB = lib
    return _LIB or None


def available() -> bool:
    """MKL Pardiso can be used (the ``mkl`` package is installed and loads)."""
    return _load() is not None


def set_threads(n: int) -> None:
    """Threads of MKL in this process (e.g. one share of the cores when several processes solve at once)."""
    lib = _load()
    if lib is not None and n > 0:
        with contextlib.suppress(AttributeError):
            lib.MKL_Set_Num_Threads(ctypes.c_int(int(n)))


def max_threads() -> int:
    """The threads MKL uses at most in this process (0: no MKL)."""
    lib = _load()
    if lib is not None:
        with contextlib.suppress(AttributeError):
            return int(lib.MKL_Get_Max_Threads())
    return 0


_INT = ctypes.c_int32
_ERRORS = {-1: "input inconsistent", -2: "not enough memory", -3: "reordering problem",
           -4: "zero pivot (matrix not positive definite?)", -5: "unclassified (internal) error",
           -6: "reordering failed", -7: "diagonal matrix is singular", -8: "32-bit integer overflow",
           -9: "not enough memory for OOC", -10: "error opening OOC files", -11: "read/write error with OOC files"}


class PardisoError(RuntimeError):
    pass


def csr_pattern(mat) -> tuple[np.ndarray, np.ndarray, int]:
    """(row pointers, column indices, size) of an NGSolve ``SparseMatrix``."""
    _vals, cols, ptr = (np.asarray(x) for x in mat.CSR())
    return ptr.astype(np.int64), cols.astype(np.int64), int(mat.height)


class SpdSolver:
    """Pardiso for the free unknowns of an NGSolve ``SparseMatrix`` (both triangles stored) with a fixed pattern.

    ``factor()`` reads the current values of the matrix (after ``AssembleLinearization``) and factors them; ``solve``
    returns the solution for a right-hand side. ``mtype`` 2: real symmetric positive definite (Cholesky), −2:
    symmetric indefinite (Bunch–Kaufman) – used automatically if the Cholesky factorisation fails. Instead of a matrix
    a ``pattern`` (row pointers, column indices, size) can be given; ``factor(values)`` then takes the values in its
    order."""

    def __init__(self, mat, freedofs, mtype: int = 2, pattern: tuple | None = None):
        lib = _load()
        if lib is None:
            raise PardisoError("MKL Pardiso is not available (install the 'mkl' package).")
        self._lib = lib
        self.mat = mat
        ptr, cols, n = pattern if pattern is not None else csr_pattern(mat)
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
        free = np.fromiter(freedofs, dtype=bool, count=n) if not isinstance(freedofs, np.ndarray) else freedofs
        self.free = np.flatnonzero(free)
        new = np.full(n, -1, dtype=np.int64)
        new[self.free] = np.arange(len(self.free))
        r, c = new[rows], new[cols]
        upper = (r >= 0) & (c >= 0) & (c >= r)
        if not np.any(upper & (c > r)) and np.any((r >= 0) & (c >= 0) & (c < r)):  # lower triangle stored only
            upper = (r >= 0) & (c >= 0) & (c <= r)
            r, c = c, r
        sel = np.flatnonzero(upper)
        rs, cs = r[sel], c[sel]
        if np.all((np.diff(rs) > 0) | ((np.diff(rs) == 0) & (np.diff(cs) > 0))):
            self._take = sel  # already in row order with sorted columns (NGSolve's CSR)
        else:
            self._take = sel[np.lexsort((cs, rs))]  # entries of the stored matrix, in the order of the CSR below
        rr, cc = r[self._take], c[self._take]
        self.n = len(self.free)
        self._ia = np.zeros(self.n + 1, dtype=np.int32)
        np.cumsum(np.bincount(rr, minlength=self.n), out=self._ia[1:])
        self._ja = cc.astype(np.int32)
        self._start(mtype)

    @classmethod
    def from_upper(cls, ia: np.ndarray, ja: np.ndarray, mtype: int = 2) -> SpdSolver:
        """The solver for a matrix given by its upper triangle (int32 row pointers and sorted columns, zero-based);
        ``factor(values)`` takes the values in this order."""
        lib = _load()
        if lib is None:
            raise PardisoError("MKL Pardiso is not available (install the 'mkl' package).")
        self = cls.__new__(cls)
        self._lib, self.mat, self._take = lib, None, None
        self.n, self._ia, self._ja = len(ia) - 1, ia, ja
        self.free = np.arange(self.n)
        self._start(mtype)
        return self

    def _start(self, mtype: int) -> None:
        self._a = np.zeros(len(self._ja))
        self._b = np.zeros(self.n)
        self._x = np.zeros(self.n)
        self.mtype = mtype
        self._pt = (ctypes.c_void_p * 64)()
        self._iparm = (_INT * 64)()
        self._analysed = False
        self._init()

    # ------------------------------------------------------------------------------------------------ pardiso calls
    def _init(self) -> None:
        for i in range(64):
            self._pt[i] = None
        mt = _INT(self.mtype)
        self._lib.pardisoinit(self._pt, ctypes.byref(mt), self._iparm)
        self._iparm[0] = 1  # own settings
        self._iparm[1] = 3  # parallel nested dissection (METIS)
        self._iparm[7] = 0  # no iterative refinement (the Newton iteration corrects its steps anyway)
        self._iparm[9] = 8 if self.mtype in (-2, 2) else 13  # pivot perturbation 1e-8
        self._iparm[17] = 0  # no statistics
        self._iparm[18] = 0
        self._iparm[26] = 0  # no matrix check (built here)
        self._iparm[34] = 1  # zero-based indices

    def _call(self, phase: int) -> None:
        err = _INT(0)
        args = (self._pt, ctypes.byref(_INT(1)), ctypes.byref(_INT(1)), ctypes.byref(_INT(self.mtype)),
                ctypes.byref(_INT(phase)), ctypes.byref(_INT(self.n)),
                self._a.ctypes.data_as(ctypes.c_void_p), self._ia.ctypes.data_as(ctypes.c_void_p),
                self._ja.ctypes.data_as(ctypes.c_void_p), None, ctypes.byref(_INT(1)), self._iparm,
                ctypes.byref(_INT(0)), self._b.ctypes.data_as(ctypes.c_void_p),
                self._x.ctypes.data_as(ctypes.c_void_p), ctypes.byref(err))
        self._lib.pardiso(*args)
        if err.value != 0:
            raise PardisoError(f"MKL Pardiso error {err.value} in phase {phase}: {_ERRORS.get(err.value, '?')}")

    # ------------------------------------------------------------------------------------------------ public
    def factor(self, values: np.ndarray | None = None) -> None:
        """Factor the current values of the matrix – or ``values`` in the order of the pattern (the pattern is
        analysed at the first call)."""
        vals = np.asarray(self.mat.CSR()[0]) if values is None else values
        if self._take is None:
            self._a[:] = vals
        else:
            np.take(vals, self._take, out=self._a)
        try:
            self._call(22 if self._analysed else 12)
        except PardisoError:
            if self.mtype != 2:
                raise
            self.release()  # not positive definite after all: symmetric indefinite
            self.mtype = -2
            self._init()
            self._analysed = False
            self._call(12)
        self._analysed = True

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solution for the right-hand side on the free unknowns (array of length ``n``)."""
        self._b[:] = rhs
        self._call(33)
        return self._x.copy()

    def solve_vec(self, res, out) -> None:
        """``out`` = A⁻¹ ``res`` for NGSolve vectors of the full space (not free unknowns of ``out`` set to 0)."""
        r = res.FV().NumPy()
        o = out.FV().NumPy()
        self._b[:] = r[self.free]
        self._call(33)
        o[:] = 0.0
        o[self.free] = self._x

    def release(self) -> None:
        if self._analysed or any(self._pt[i] for i in range(64)):
            with contextlib.suppress(PardisoError):
                self._call(-1)
        self._analysed = False

    def __del__(self):
        with contextlib.suppress(Exception):
            self.release()
