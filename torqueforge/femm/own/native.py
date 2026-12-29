"""Binding of the compiled library ``tfcore.dll`` (sources and build script: ``native/`` in the repository)."""

from __future__ import annotations

import collections
import ctypes as ct
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MU0 = 4e-7 * math.pi
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tfcore.dll")
MESH_ERRORS = {1: "bad call", 2: "the geometry file could not be opened", 3: "the geometry could not be read",
               4: "a line of the geometry could not be meshed", 5: "unsupported option"}


@lru_cache(maxsize=1)
def lib() -> ct.CDLL:
    d = ct.CDLL(PATH)
    p, i, r = ct.c_void_p, ct.c_int, ct.c_double
    for name, res, args in (
            ("tf_mesh", p, [ct.c_char_p, p]), ("tf_mesh_free", None, [p]), ("tf_mesh_size", None, [p, p]),
            ("tf_mesh_get", None, [p] * 7), ("tf_mesh_ages", None, [p] * 5),
            ("tf_create", p, [i, p, i, p, p, p, p, i, p, i, p, p, p, i, p, p, i, p, p, p]), ("tf_free", None, [p]),
            ("tf_solve", i, [p, p, p, p, r, i, p]), ("tf_gap", None, [p, i, r, r, p, r, r, r, p, p])):
        f = getattr(d, name)
        f.restype, f.argtypes = res, args
    return d


def available() -> bool:
    """The compiled library is there and runs on this computer (it needs a processor with AVX2, i.e. from about 2013)."""
    try:
        if not ct.windll.kernel32.IsProcessorFeaturePresent(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
            return False
        lib()
    except (OSError, AttributeError):
        return False
    return True


def _p(a: np.ndarray):
    return a.ctypes.data_as(ct.c_void_p)


@dataclass
class Gap:
    """Sliding-band air-gap element between two rings of nodes (inner, outer), ordered by angle."""

    name: str
    anti: bool
    r_in: float
    r_out: float
    arc_deg: float  # modelled sector
    n: int
    inner: np.ndarray
    outer: np.ndarray


@dataclass
class Mesh:
    nodes: np.ndarray  # (N, 2)
    tri: np.ndarray  # (M, 3)
    label: np.ndarray  # (M,) index of the block label
    periodic: np.ndarray  # (K, 3) node, node, type (1: opposite sign)
    lines: np.ndarray  # (L, 3) node, node, boundary index (-1: none)
    gaps: list


def make_mesh(path: str) -> Mesh:
    """Mesh of a FEMM geometry file (.fem, .feh)."""
    d, status = lib(), ct.c_int()
    h = d.tf_mesh(os.fspath(path).encode("utf-8"), ct.byref(status))
    if not h:
        raise RuntimeError("The mesh could not be made: "
                           + MESH_ERRORS.get(status.value, f"error {status.value}") + ".")
    try:
        n = np.zeros(6, np.int32)
        d.tf_mesh_size(h, _p(n))
        xy, mark = np.empty((n[0], 2)), np.empty(n[0], np.int32)
        tri, attr = np.empty((n[1], 3), np.int32), np.empty(n[1])
        per, seg = np.empty((n[2], 3), np.int32), np.empty((n[5], 3), np.int32)
        d.tf_mesh_get(h, _p(xy), _p(mark), _p(tri), _p(attr), _p(per), _p(seg))
        names, par = ct.create_string_buffer(64 * max(int(n[3]), 1)), np.empty((n[3], 9))
        cnt, ring = np.empty((n[3], 2), np.int32), np.empty(n[4], np.int32)
        d.tf_mesh_ages(h, names, _p(par), _p(cnt), _p(ring))
    finally:
        d.tf_mesh_free(h)
    gaps, k = [], 0
    for g in range(n[3]):
        a, b = int(cnt[g, 0]), int(cnt[g, 1])
        name = names.raw[64 * g:64 * g + 64].split(b"\0")[0].decode("utf-8", "replace")
        if a != b or a != int(par[g, 8]):
            raise RuntimeError(f"Air gap '{name}': the two rings have a different number of nodes ({a}, {b}).")
        gaps.append(Gap(name, par[g, 0] == 1, par[g, 3], par[g, 4], par[g, 5], a, ring[k:k + a].copy(),
                        ring[k + a:k + a + b].copy()))
        k += a + b
        for nodes, r in ((gaps[-1].inner, gaps[-1].r_in), (gaps[-1].outer, gaps[-1].r_out)):
            off = np.abs(np.hypot(*(xy[nodes] - par[g, 6:8]).T) - r) if nodes.min() >= 0 else np.array([np.inf])
            if off.max() > 1e-4 * r:  # wrong nodes would couple rotor and stator wrongly: a wrong field without a word
                raise RuntimeError(f"Air gap '{name}': {int((off > 1e-4 * r).sum())} nodes of a ring are not on its circle.")
    seg[:, 2] = np.where(seg[:, 2] < -1, -seg[:, 2] - 2, -1)
    return Mesh(xy, tri, np.rint(attr).astype(np.int32) - 1, per, seg, gaps)


def unknowns(n: int, periodic: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Node -> unknown (−1: fixed to zero) and sign, with periodic (+) and antiperiodic (−) node pairs merged."""
    root, sign = list(range(n)), [1] * n

    def find(a: int) -> tuple[int, int]:
        s = 1
        while root[a] != a:
            s *= sign[a]
            a = root[a]
        return a, s

    zero = {int(a) for a in np.flatnonzero(fixed)}
    for a, b, t in periodic.tolist():
        (ra, sa), (rb, sb) = find(a), find(b)
        s = sa * sb * (-1 if t == 1 else 1)
        if ra == rb:
            if s < 0:  # A = −A
                zero.add(ra)
        else:
            root[rb], sign[rb] = ra, s
    pairs = np.unique(periodic[:, :2]) if len(periodic) else np.zeros(0, int)
    top, sg = np.arange(n), np.ones(n)
    for a in pairs.tolist():
        top[a], sg[a] = find(a)
    dead = np.zeros(n, bool)
    for a in zero:
        dead[find(a)[0]] = True
    keep = (top == np.arange(n)) & ~dead
    number = np.full(n, -1, np.int32)
    number[keep] = np.arange(int(keep.sum()), dtype=np.int32)
    return number[top], sg, int(keep.sum())


def curve_slopes(b: np.ndarray, h: np.ndarray, fill: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic B–H interpolation as FEMM makes it: spline slopes dH/dB; a curve that is not monotonic is smoothed (moving
    average over three points) until it is, then the lamination fill factor is worked into the curve."""
    b, h = np.array(b, float), np.array(h, float)
    n, filled = len(b), False
    if n < 2:
        raise ValueError("A B–H curve needs at least two points.")
    while True:
        d, dh = np.diff(b), np.diff(h)
        m, r = np.zeros((n, n)), np.zeros(n)
        m[0, :2], r[0] = (4 / d[0], 2 / d[0]), 6 * dh[0] / d[0] ** 2
        m[-1, -2:], r[-1] = (2 / d[-1], 4 / d[-1]), 6 * dh[-1] / d[-1] ** 2
        for i in range(1, n - 1):
            m[i, i - 1:i + 2] = 2 / d[i - 1], 4 / d[i - 1] + 4 / d[i], 2 / d[i]
            r[i] = 6 * dh[i - 1] / d[i - 1] ** 2 + 6 * dh[i] / d[i] ** 2
        s = np.linalg.solve(m, r)
        # H(B) monotonic: no zero of the slope c0 + c1·x + c2·x² inside a piece
        c0 = s[:-1]
        c1 = -2 * (2 * s[:-1] * d + s[1:] * d - 3 * dh) / d ** 2
        c2 = 3 * (s[:-1] * d + s[1:] * d - 2 * dh) / d ** 3
        disc = c1 ** 2 - 4 * c0 * c2
        with np.errstate(all="ignore"):
            root = np.sqrt(np.where(disc > 0, disc, np.nan))
            x = np.stack([np.where(c2 == 0, -c0 / c1, -(c1 + root) / (2 * c2)),
                          np.where(c2 == 0, np.nan, (root - c1) / (2 * c2))])
            bad = bool(((x >= 0) & (x <= d)).any())
        if bad:
            b[1:-1], h[1:-1] = (b[:-2] + b[1:-1] + b[2:]) / 3, (h[:-2] + h[1:-1] + h[2:]) / 3
        elif not filled and fill != 1.0:
            b[1:] = fill * b[1:] + (1 - fill) * MU0 * h[1:]
            filled = True
        else:
            return b, h, s


class System:
    """Discrete magnetostatic problem on one mesh: geometry, materials and magnets fixed; the currents and the rotor
    position change from solution to solution. Constant after its creation: threads may share one."""

    def __init__(self, mesh: Mesh, fixed: np.ndarray, element_material: np.ndarray, materials: list[dict],
                 hc: np.ndarray):
        """``materials``: ``{"mu"}`` (relative) or ``{"b", "h", "fill"}``; ``hc``: (M, 2) coercive field [A/m]."""
        self.mesh = mesh
        self.dof, self.sign, self.n = unknowns(len(mesh.nodes), mesh.periodic, fixed)
        # no A = 0 and no antiperiodic sides (a slice of an axial-flux machine): A is determined up to a constant, the
        # matrix is singular. One node at the end of the model is held at zero – B does not depend on it
        self.floating = bool((self.dof >= 0).all() and (self.sign > 0).all() and not any(g.anti for g in mesh.gaps))
        if self.floating:
            fixed = np.array(fixed, bool)
            fixed[int(np.argmax(mesh.nodes[:, 1]))] = True
            self.dof, self.sign, self.n = unknowns(len(mesh.nodes), mesh.periodic, fixed)
        table, cb, ch, cs, self.curves = [], [], [], [], []
        for m in materials:
            if "b" in m:
                b, h, s = curve_slopes(m["b"], m["h"], m.get("fill", 1.0))
                table.append((0.0, sum(map(len, cb)), len(b)))
                cb.append(b), ch.append(h), cs.append(s)
                self.curves.append((b, h, s))
            else:
                table.append((1.0 / (MU0 * m["mu"]), 0, 0))
                self.curves.append(None)
        cat = lambda v: np.concatenate(v) if v else np.zeros(1)
        cb, ch, cs, table = cat(cb), cat(ch), cat(cs), np.array(table, float)
        ages, rings = np.zeros((max(len(mesh.gaps), 1), 7)), [np.zeros(0, np.int32)]
        self.pitch = [math.radians(g.arc_deg / g.n) for g in mesh.gaps]
        for k, g in enumerate(mesh.gaps):
            angle = [math.atan2(*mesh.nodes[r[0]][::-1]) for r in (g.inner, g.outer)]
            ages[k] = g.n, g.anti, g.r_in, g.r_out, self.pitch[k], angle[0] / self.pitch[k], angle[1] / self.pitch[k]
            rings += [g.inner, g.outer]
        rings = np.concatenate(rings).astype(np.int32)
        info = np.zeros(4)
        em = np.ascontiguousarray(element_material, np.int32)
        hc = np.ascontiguousarray(hc, float)
        self._known: collections.deque = collections.deque(maxlen=48)
        self._free = lib().tf_free
        self._h = lib().tf_create(
            len(mesh.nodes), _p(mesh.nodes), len(mesh.tri), _p(mesh.tri), _p(em), _p(mesh.label), _p(hc), len(table),
            _p(table), len(cb), _p(cb), _p(ch), _p(cs), self.n, _p(self.dof), _p(self.sign), len(mesh.gaps), _p(ages),
            _p(rings), _p(info))
        self.info = {"storage": info[0], "flops": info[1], "fronts": info[2], "last_front": info[3]}
        p = mesh.nodes[mesh.tri]
        self.centroid = p.mean(axis=1)
        self.gb = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
        self.gc = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
        self.area2 = self.gb[:, 0] * self.gc[:, 1] - self.gb[:, 1] * self.gc[:, 0]

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            self._free(h)

    def turns(self, angles: list) -> np.ndarray:
        """(inner, outer) rotation [deg] per gap -> pitches of its elements."""
        return np.array([[math.radians(a) / p, math.radians(b) / p] for (a, b), p in
                         zip(angles, self.pitch, strict=True)], float).reshape(-1, 2)

    def solve(self, j: np.ndarray, turns: np.ndarray, start: np.ndarray | None = None, tol: float = 1e-6,
              max_iterations: int = 60) -> tuple[np.ndarray, dict]:
        """Nodal vector potential [Wb/m] for the current densities ``j`` [A/m²] per block label; ``tol``: relative size
        of the last Newton step (the error left is about its square)."""
        a = np.zeros(len(self.mesh.nodes)) if start is None else np.array(start, float)
        out, j, turns = np.zeros(4), np.ascontiguousarray(j, float), np.ascontiguousarray(turns, float)
        status = lib().tf_solve(self._h, _p(j), _p(turns), _p(a), tol, max_iterations, _p(out))
        if status and start is not None:  # a start that does not fit: again from zero
            return self.solve(j, turns, None, tol, max_iterations)
        if status:
            why = ("the solution did not converge" if status == 1 else "the system of equations is singular (is a "
                   "boundary with A = 0 missing?)")
            raise RuntimeError(f"Own field solver: {why} (step {out[2]:.1e} after {int(out[0])} iterations).")
        return a, {"iterations": int(out[0]), "residual": out[1], "step": out[2], "factorisations": int(out[3])}

    def check_currents(self, j: np.ndarray) -> None:
        """Without a boundary with A = 0 the currents have to add up to zero, or there is no solution."""
        if self.floating:
            i = j[self.mesh.label] * self.area2
            if abs(float(i.sum())) > 1e-6 * float(np.abs(i).sum()):
                raise RuntimeError("Own field solver: the currents of the model do not add up to zero, and it has no "
                                   "boundary with A = 0.")

    def remember(self, j: np.ndarray, turns: np.ndarray, a: np.ndarray) -> None:
        """Keep a solution as a possible start of later ones (:meth:`nearest`)."""
        self._known.append((j, turns, a.astype(np.float32)))

    def nearest(self, j: np.ndarray, turns: np.ndarray) -> np.ndarray | None:
        """The kept solution with the most similar currents and rotor position, as the start of the iteration (it only
        saves iterations: the solution does not depend on it)."""
        known = list(self._known)
        if not known:
            return None
        js, ts = np.stack([k[0] for k in known]), np.stack([k[1] for k in known])
        scale = max(float(np.abs(j).max()), float(np.abs(js).max()), 1e-30)
        n = np.array([g.n for g in self.mesh.gaps], float).reshape(1, -1, 1)
        d = (((js - j) / scale) ** 2).mean(axis=1) * 4
        if n.size:
            d = d + ((np.pi * (ts - turns) / n) ** 2).sum(axis=(1, 2))
        return known[int(d.argmin())][2]

    def b_field(self, a: np.ndarray) -> np.ndarray:
        """(B_x, B_y) per element [T]."""
        v = a[self.mesh.tri]
        return np.stack([np.einsum("ij,ij->i", v, self.gc), -np.einsum("ij,ij->i", v, self.gb)], 1) \
            / self.area2[:, None] * 1e3

    def gap_field(self, k: int, turns: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(B_r, B_t) at the centres of the elements of air gap ``k`` [T]."""
        g = self.mesh.gaps[k]
        br, bt = np.empty(g.n), np.empty(g.n)
        lib().tf_gap(self._h, k, float(turns[k, 0]), float(turns[k, 1]), _p(a), g.r_in, g.r_out, self.pitch[k], _p(br),
                     _p(bt))
        return br, bt


def curve_h(curve: tuple, b: np.ndarray) -> np.ndarray:
    """H(|B|) [A/m] of a prepared curve (:func:`curve_slopes`)."""
    bb, hh, s = curve
    i = np.clip(np.searchsorted(bb, b) - 1, 0, len(bb) - 2)
    d = bb[i + 1] - bb[i]
    z = (b - bb[i]) / d
    z2 = z * z
    h = ((1 - 3 * z2 + 2 * z2 * z) * hh[i] + z * (1 - 2 * z + z2) * d * s[i] + z2 * (3 - 2 * z) * hh[i + 1]
         + z2 * (z - 1) * d * s[i + 1])
    return np.where(b > bb[-1], hh[-1] + s[-1] * (b - bb[-1]), h)
