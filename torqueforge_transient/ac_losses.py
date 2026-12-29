"""AC losses of resolved stator conductors (skin and proximity effect, circulating currents of parallel paths).

Four methods, all on the same mesh with the conductors drawn (:mod:`.ac_winding`):

* **C – transient** (``"transient"``): the time stepping with eddy currents in every conductor and the circuit of
  the paths (:mod:`.circuit`). The reference; costs most (BDF2 needs many steps per period of the harmonics).
* **A – hybrid** (``"hybrid"``): a run without eddy currents in the conductors (each carries its current
  uniformly), then per conductor the resistance-limited eddy current J = −σ(∂A/∂t − mean over the conductor) of
  that field. Exact in the low-frequency limit (conductor ≪ skin depth); without the field reaction it
  overestimates when the conductor size approaches the skin depth. No circulating currents.
* **B – slot submodel** (``"submodel"``): the same run, then every slot (with its opening) alone in the frequency
  domain, solved exactly per harmonic of the period together with the circuit of the paths. The field of the run
  stays as it is (nonlinear iron and all); the submodel solves only the change δA the eddy currents and the
  redistribution of the currents cause, with H_t = 0 for δA on the iron walls (μ_Fe → ∞: the slot leakage flux
  closes through the iron) and δA = 0 at the bore. Its approximation: δA does not reach the iron and the air gap.
* **B+ – iterated submodel** (``"iterated"``): B, then the run is repeated with the conductor current densities
  of the submodels as sources, and so on until the losses change by less than the tolerance. At the fixed point
  the run already carries the eddy currents and δA vanishes – the coupled solution, with the conductor eddy
  currents exact in time (B+ converges to C without C's time-step error).

The submodel of a slot: A = A_g + δA with A_g the field of the run (sources F_g), unknowns δA in the free nodes
and w_j per conductor (its voltage per metre is jω·w_j), J = −jωσ(A − w_j) in conductor j:

    [K + jωσM      −jω m        ] [δA]   [−F_g − jωσM·A_g     ]
    [−jω mᵀ        jω diag(σA_j)] [w ] = [ I + jω mᵀ A_g       ],   m_j = σ ∫_j λ dA,

(K the air stiffness of the slot and its opening, natural boundary on the iron walls), complex symmetric, one
sparse LU per slot and harmonic (a few thousand unknowns).

Bundled strands in hand (:mod:`.ac_winding`): the strands of a bundle are in parallel – one w per bundle (the
columns m_j and σA_j of its strands added) and its current the sum of theirs; A uses the mean of ∂A/∂t over the
bundle instead of over the strand (the resistance-limited circulating currents). C couples the strands of a
bundle to one conductor unknown.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .fe2d import MASS_REF, NU0

METHODS = ("transient", "hybrid", "submodel", "iterated")
METHOD_NAMES = {"transient": "C – transient (reference)", "hybrid": "A – hybrid (low-frequency, no reaction)",
                "submodel": "B – slot submodel", "iterated": "B+ – iterated slot submodel"}


@dataclass
class AcResult:
    """AC losses of the resolved stator conductors (2D: active length, whole machine)."""

    method: str
    p_active: float  # [W] ∫J²/σ in the conductors, time average
    p_dc_active: float  # [W] the same currents shared equally, uniform (DC) – reference of k_AC
    per_conductor: np.ndarray  # (n,) [W] whole machine (all repeats)
    side: np.ndarray  # (n,) coil side 0 (top) / 1 (bottom)
    rank: np.ndarray  # (n,) radial position in the coil side (0 next to the opening)
    path: np.ndarray  # (n,)
    harmonics: dict = field(default_factory=dict)  # order -> [W] (frequency-domain methods)
    path_currents: np.ndarray | None = None  # (P,) rms [A]
    circulating_rms: float = 0.0  # [A] largest rms deviation of a path current from its equal share
    iterations: list = field(default_factory=list)  # B+: p_active per iteration
    p_end_dc: float = 0.0  # [W] end windings (DC, R_end of the phases)
    # [W] the part of the AC excess from unequal net conductor currents (circulating currents between the strands of
    # a bundle or between parallel paths); the rest of the excess is the eddy current inside the conductors (skin,
    # proximity). Exact: per conductor ∫|J|²/σ = |I|²/(σA) + ∫|J − I/A|²/σ. NaN: not split (C).
    p_circulating: float = math.nan
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def p_eddy(self) -> float:
        """[W] the AC excess inside the conductors (skin and proximity effect), NaN when not split."""
        return self.p_active - self.p_dc_active - self.p_circulating

    @property
    def k_ac(self) -> float:
        return self.p_active / self.p_dc_active if self.p_dc_active > 0 else math.nan

    @property
    def p_total(self) -> float:
        """Active part (AC) plus the end windings (DC)."""
        return self.p_active + self.p_end_dc

    def by_position(self) -> dict[int, float]:
        """Loss per radial position in the slot (0 next to the opening; both coil sides of a double-layer hairpin
        column counted along the column) [W]."""
        out: dict[int, float] = {}
        top = int(np.max(self.rank[self.side == 0]) + 1) if np.any(self.side == 0) else 0
        pos = np.where(self.side == 0, self.rank, self.rank + top)
        for k, p in zip(pos, self.per_conductor, strict=True):
            out[int(k)] = out.get(int(k), 0.0) + float(p)
        return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------- common
def _rd(mach) -> float:
    return mach.repeats * mach.depth_m


def dc_reference(mach, currents: np.ndarray) -> tuple[float, np.ndarray]:
    """DC loss of the active part [W] with the phase currents ``currents`` (S, 3) shared equally (whole machine),
    and per conductor."""
    w = mach.winding
    sig = w.detail.sigma
    share = 1.0 / (w.parallel_paths * w.strands)
    i2 = np.mean(np.asarray(currents, float) ** 2, axis=0)  # (3,)
    per = _rd(mach) * share**2 * i2[w.phase] / (sig * w.area)
    return float(per.sum()), per


def end_dc(mach, currents: np.ndarray) -> float:
    """DC loss of the end windings [W]: R_end per phase × mean i²."""
    i2 = np.mean(np.sum(np.asarray(currents, float) ** 2, axis=1))
    return float(mach.winding.detail.r_end_phase * i2)


def from_transient(mach, cond, cinfo: dict, period, seconds: float = 0.0) -> AcResult:
    """C: the AC losses of a transient run with eddy currents in the conductors (``period``: its last period)."""
    w = mach.winding
    rd = _rd(mach)
    recs = period.records
    p_el = period.p_cond / len(recs)  # mean ∫J²/σ dA per conductor element [W/m]
    kind = list(cond.kinds).index("copper")
    sel = np.flatnonzero(cond.kind == kind)
    per = rd * np.bincount(w.cond_of_element[cond.elements[sel]], weights=p_el[sel], minlength=w.n)
    currents = np.array([r.currents for r in recs])
    p_dc, _ = dc_reference(mach, currents)
    paths = np.array([r.paths for r in recs])
    res = AcResult("transient", float(per.sum()), p_dc, per, w.side, w.rank, w.path, seconds=seconds,
                   p_end_dc=end_dc(mach, currents))
    _path_stats(res, mach, paths, currents)
    return res


def _path_stats(res: AcResult, mach, paths: np.ndarray, currents: np.ndarray) -> None:
    w = mach.winding
    res.path_currents = np.sqrt(np.mean(np.abs(paths) ** 2, axis=0))
    if not w.lumped:
        share = currents[:, w.path_phase] / w.parallel_paths
        res.circulating_rms = float(np.max(np.sqrt(np.mean(np.abs(paths - share) ** 2, axis=0))))


# ---------------------------------------------------------------------------------------------- slot systems
@dataclass
class SlotSystem:
    """Matrices of one submodel (a slot with its opening; local node numbering)."""

    nodes: np.ndarray  # global node indices
    free: np.ndarray  # local indices of the unknown δA
    fixed: np.ndarray  # local indices with δA = 0
    bars: np.ndarray  # global conductor indices in this slot
    K: sp.csr_matrix  # ν0 stiffness
    Ms: sp.csr_matrix  # σ-weighted mass (conductor elements)
    m: np.ndarray  # (n_local, nb) σ∫λ over each bar
    s_area: np.ndarray  # (nb,) σ·A_j
    cu_el: np.ndarray  # conductor elements (global)
    cu_tri: np.ndarray  # their local node indices (k, 3)
    cu_bar: np.ndarray  # local bar index per conductor element
    cu_mass: np.ndarray  # (k, 3, 3) element mass ∫λλ dA
    group: np.ndarray | None = None  # (nb,) local bundle of every bar (bundled strands in parallel), None: own w each

    def incidence(self) -> np.ndarray:
        """(nb, n_groups) bar → its bundle (the identity without bundles)."""
        nb = len(self.bars)
        if self.group is None:
            return np.eye(nb)
        g = np.zeros((nb, int(self.group.max()) + 1))
        g[np.arange(nb), self.group] = 1.0
        return g


def make_slot_system(geo, tri_all: np.ndarray, el: np.ndarray, cond_of_element: np.ndarray, sigma: float,
                     fixed_node: np.ndarray, bar_area: np.ndarray, bar_bundle: np.ndarray | None = None) -> SlotSystem:
    """Matrices of the region ``el`` (elements of a triangle mesh with geometry ``geo``, all with ν0): conductors
    where ``cond_of_element`` ≥ 0 (global conductor index; ``bar_area`` per global index), δA = 0 on the nodes where
    ``fixed_node`` (global mask) is set; the rest of the boundary is natural (H_t = 0)."""
    tri = tri_all[el]
    nodes, loc = np.unique(tri, return_inverse=True)
    loc = loc.reshape(tri.shape)
    n = len(nodes)
    ke = NU0 * geo.area[el, None, None] * np.einsum("mid,mjd->mij", geo.grad[el], geo.grad[el])
    rows = np.repeat(loc[:, :, None], 3, axis=2).ravel()
    cols = np.repeat(loc[:, None, :], 3, axis=1).ravel()
    k_mat = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(n, n))
    cond = cond_of_element[el]
    cu = cond >= 0
    bars = np.unique(cond[cu])
    bar_loc = np.searchsorted(bars, cond[cu])
    mass = geo.area[el[cu], None, None] * MASS_REF[None]
    r2 = np.repeat(loc[cu][:, :, None], 3, axis=2).ravel()
    c2 = np.repeat(loc[cu][:, None, :], 3, axis=1).ravel()
    ms = sp.csr_matrix(((sigma * mass).ravel(), (r2, c2)), shape=(n, n))
    m = np.zeros((n, len(bars)))
    np.add.at(m, (loc[cu].ravel(), np.repeat(bar_loc, 3)), np.repeat(sigma * geo.area[el[cu]] / 3.0, 3))
    fixed = np.flatnonzero(fixed_node[nodes])
    free = np.flatnonzero(~fixed_node[nodes])
    group = None
    if bar_bundle is not None:
        b = np.asarray(bar_bundle)[bars]
        key = np.where(b >= 0, b, -1 - np.arange(len(bars)))  # a bar outside any bundle keeps its own w
        _u, group = np.unique(key, return_inverse=True)
    return SlotSystem(nodes, free, fixed, bars, k_mat, ms, m, sigma * np.asarray(bar_area)[bars], el[cu], loc[cu],
                      bar_loc, mass, group)


def sub_domains(mach) -> list[np.ndarray]:
    """Elements of every submodel: the slot (conductors, insulation) and the non-magnetic stator regions that
    touch it (slot opening, wedge)."""
    w = mach.winding
    m = mach.n_elements
    in_slot = np.zeros(m, bool)
    for el in w.slot_elements:
        in_slot[el] = True
    magnetic = (mach.mats.curve >= 0) | (mach.mats.nu < 0.5 * NU0)
    cand = (~mach.rotor_element) & (mach.region >= 0) & ~in_slot & ~magnetic & (mach.coils.phase < 0)
    node_cand = np.zeros(mach.n_nodes, bool)
    out = []
    for el in w.slot_elements:
        node_cand[:] = False
        node_cand[np.unique(mach.tri[el])] = True
        touch = cand & node_cand[mach.tri].any(axis=1)
        regions = np.unique(mach.region[touch])
        extra = np.flatnonzero(cand & np.isin(mach.region, regions))
        out.append(np.sort(np.concatenate([el, extra])))
    return out


def slot_systems(mach) -> list[SlotSystem]:
    """One :class:`SlotSystem` per slot of a machine with resolved conductors: δA free on the iron walls, zero on the
    nodes the submodel shares with non-magnetic regions outside it (the bore)."""
    w = mach.winding
    magnetic = (mach.mats.curve >= 0) | (mach.mats.nu < 0.5 * NU0)
    out = []
    for dom in sub_domains(mach):
        inside = np.zeros(mach.n_elements, bool)
        inside[dom] = True
        fixed = np.zeros(mach.n_nodes, bool)
        fixed[mach.tri[~inside & ~magnetic].ravel()] = True
        out.append(make_slot_system(mach.geo, mach.tri, dom, w.cond_of_element, w.detail.sigma, fixed, w.area,
                                    getattr(w, "bundle", None)))
    return out


def _harmonics(samples: np.ndarray, times: np.ndarray, omega: float, kmax: int) -> np.ndarray:
    """(kmax+1, …) complex amplitudes X_k with x(t) = X_0 + Re Σ X_k e^{jkωt} of one period of samples."""
    n = len(times)
    k = np.arange(kmax + 1)
    ph = np.exp(-1j * np.outer(k, omega * np.asarray(times)))  # (K, n)
    x = np.tensordot(ph, samples, axes=(1, 0)) * (2.0 / n)
    x[0] *= 0.5
    return x


class SlotSolver:
    """Frequency-domain solves of one submodel at one harmonic."""

    def __init__(self, s: SlotSystem, omega: float):
        from scipy.sparse.linalg import splu

        self.s, self.omega = s, omega
        jw = 1j * omega
        ff = s.free
        a_full = (s.K + jw * s.Ms).tocsr()
        nb = len(s.bars)
        self.G = s.incidence()  # the bars of a bundle share their w
        mg = s.m[ff] @ self.G
        top = sp.hstack([a_full[ff][:, ff], sp.csr_matrix(-jw * mg)])
        bot = sp.hstack([sp.csr_matrix(-jw * mg.T), sp.diags(jw * (self.G.T @ s.s_area))])
        # the system is complex symmetric (K, M_s and the bar coupling are): a symmetric fill-reducing order of A + Aᵀ
        # with diagonal pivots preferred – the same LU (partial pivoting kept), several times less fill and time than
        # the default COLAMD order (bundled strands: 3.5 s → 0.3 s per slot and harmonic)
        self.lu = splu(sp.vstack([top, bot]).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        self.n_f, self.nb = len(ff), nb

    def solve(self, a_g: np.ndarray, f_g: np.ndarray, currents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(A = A_g + δA on all local nodes, w per bar) for the field ``a_g`` of the run and its sources ``f_g``
        (local nodes, complex) and the bar currents ``currents``."""
        a, w = self.solve_many(np.asarray(a_g)[None, :], np.asarray(f_g)[None, :], np.asarray(currents)[None, :])
        return a[0], w[0]

    def solve_many(self, a_g: np.ndarray, f_g: np.ndarray, currents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`solve` for several right-hand sides: rows of ``a_g`` (P, n_local), ``f_g`` (P, n_local),
        ``currents`` (P, nb). Returns A = A_g + δA (P, n_local) and w (P, nb)."""
        s, jw = self.s, 1j * self.omega
        a_g = np.asarray(a_g, complex)
        ms_ag = (s.Ms @ a_g.T).T
        rhs = np.concatenate([-(f_g[:, s.free] + jw * ms_ag[:, s.free]),
                              (np.asarray(currents, complex) + jw * (a_g @ s.m)) @ self.G], axis=1)
        x = self.lu.solve(np.ascontiguousarray(rhs.T)).T
        a = a_g.copy()
        a[:, s.free] += x[:, :self.n_f]
        return a, x[:, self.n_f:] @ self.G.T

    def unit_responses(self) -> np.ndarray:
        """w per unit bar current (nb, nb) (no field of the run; once per solver, the harmonics that share it
        reuse it)."""
        if getattr(self, "_unit", None) is None:
            ng = self.G.shape[1]
            rhs = np.zeros((self.n_f + ng, self.nb), complex)
            rhs[self.n_f:] = self.G.T
            self._unit = self.G @ self.lu.solve(rhs)[self.n_f:]
        return self._unit


def _bar_losses(s: SlotSystem, a: np.ndarray, w: np.ndarray, omega: float, sigma: float) -> np.ndarray:
    """Time-average ∫|J|²/σ /2 per bar [W/m] of one harmonic: J = −jωσ(A − w)."""
    u = a[s.cu_tri] - w[s.cu_bar][:, None]
    p = 0.5 * sigma * omega**2 * np.real(np.einsum("ki,kij,kj->k", np.conj(u), s.cu_mass, u))
    return np.bincount(s.cu_bar, weights=p, minlength=len(s.bars))


def bar_net_losses(s: SlotSystem, a: np.ndarray, w: np.ndarray, omega: float) -> np.ndarray:
    """|I|²/(2σA) per bar [W/m] of one harmonic: the loss of its net current I = −jω(σ∫A − σA·w) spread
    uniformly (``a`` (…, n_local), ``w`` (…, nb)). The rest of :func:`_bar_losses` is the eddy current inside."""
    i = -1j * omega * (a @ s.m - s.s_area * w)
    return 0.5 * np.abs(i) ** 2 / s.s_area


def _bar_load(s: SlotSystem, a: np.ndarray, w: np.ndarray, omega: float, sigma: float, n_nodes: int) -> np.ndarray:
    """Nodal load ∫J λ dA (global numbering, complex) of the conductor current density of one harmonic."""
    u = a[s.cu_tri] - w[s.cu_bar][:, None]
    j_nodes = -1j * omega * sigma * u
    f_el = np.einsum("kij,kj->ki", s.cu_mass, j_nodes)
    out = np.zeros(n_nodes, complex)
    np.add.at(out, s.nodes[s.cu_tri].ravel(), f_el.ravel())
    return out


# ---------------------------------------------------------------------------------------------- A, B
@dataclass
class GlobalRun:
    """What a run without conductor eddy currents provides: A(t) at the slot nodes over one period."""

    times: np.ndarray  # (N,)
    a_nodes: np.ndarray  # (N, n_probe)
    probe: np.ndarray  # global node indices
    currents: np.ndarray  # (N, 3) phase currents
    omega: float  # electrical [rad/s]


def probe_nodes(mach) -> np.ndarray:
    """Nodes whose A(t) the methods A, B, B+ need: those of the submodels."""
    return np.unique(np.concatenate([np.unique(mach.tri[el]) for el in sub_domains(mach)]))


def global_from_period(mach, period, omega: float, probe: np.ndarray) -> GlobalRun:
    recs = period.records
    return GlobalRun(np.array([r.t for r in recs]), np.array(period.probe), probe,
                     np.array([r.currents for r in recs]), omega)


def hybrid(mach, run: GlobalRun, kmax: int | None = None) -> AcResult:
    """A: the resistance-limited eddy currents of the field of ``run`` in every conductor."""
    t0 = time.perf_counter()
    w = mach.winding
    sig = w.detail.sigma
    rd = _rd(mach)
    n = len(run.times)
    kmax = kmax or (n - 1) // 2
    spec = _harmonics(run.a_nodes, run.times, run.omega, kmax)  # (K, n_probe)
    pos = np.full(mach.n_nodes, -1)
    pos[run.probe] = np.arange(len(run.probe))
    p_dc, per_dc = dc_reference(mach, run.currents)
    per = per_dc.copy()
    harm: dict[int, float] = {}
    mass_el = mach.geo.area[:, None, None] * MASS_REF[None]
    means = conductor_means(mach, spec[1:], pos)  # (K-1, n): mean of A over the conductor (its bundle)
    own = conductor_means(mach, spec[1:], pos, bundles=False) if getattr(w, "bundle", None) is not None else means
    om_all = run.omega * np.arange(1, kmax + 1)
    # the net current of a strand −jωσ·A_j·(⟨A⟩_j − ⟨A⟩_bundle): its loss is the circulating part
    p_circ = float(rd * 0.5 * sig * np.sum(om_all[:, None] ** 2 * np.asarray(w.area, float)[None, :]
                                           * np.abs(own - means) ** 2))
    for j, el in enumerate(w.elements):
        loc = pos[mach.tri[el]]
        a_k = spec[1:, loc]  # (K-1, k, 3)
        u = a_k - means[:, j, None, None]
        q = np.real(np.einsum("hki,kij,hkj->h", np.conj(u), mass_el[el], u))
        om = run.omega * np.arange(1, kmax + 1)
        pk = rd * 0.5 * sig * om**2 * q
        per[j] += pk.sum()
        for k, v in enumerate(pk, start=1):
            harm[k] = harm.get(k, 0.0) + float(v)
    res = AcResult("hybrid", float(per.sum()), p_dc, per, w.side, w.rank, w.path,
                   harmonics={k: v for k, v in harm.items() if v > 1e-9 * max(per.sum(), 1e-30)},
                   p_end_dc=end_dc(mach, run.currents), p_circulating=p_circ, seconds=time.perf_counter() - t0)
    if not w.lumped:
        res.notes.append("A (hybrid) has no circulating currents between the parallel paths.")
    return res


def conductor_means(mach, spec: np.ndarray, pos: np.ndarray, bundles: bool = True) -> np.ndarray:
    """Mean of the harmonics ``spec`` (…, n_probe) of A over every conductor (…, n) – over its bundle when the
    strands in hand are bundled (in parallel they share the voltage: the circulating currents equalise the mean;
    ``bundles=False``: always over the conductor itself)."""
    w = mach.winding
    el_all = np.concatenate(w.elements)
    cond = np.repeat(np.arange(len(w.elements)), [len(e) for e in w.elements])
    integ = sp.csr_matrix((np.repeat(mach.geo.area[el_all] / 3.0, 3), (np.repeat(cond, 3), pos[mach.tri[el_all]].ravel())),
                          shape=(len(w.elements), spec.shape[-1]))  # ∫ A dS of every conductor from the nodal values
    flat = spec.reshape(-1, spec.shape[-1])
    sums = np.asarray(integ @ flat.T).T.reshape(*spec.shape[:-1], len(w.elements))  # (…, n) ∫A dS
    area = np.asarray(w.area, float)
    bundle = getattr(w, "bundle", None) if bundles else None
    if bundle is None:
        return sums / area
    key = np.where(bundle >= 0, bundle, -1 - np.arange(w.n))
    _u, grp = np.unique(key, return_inverse=True)
    g_sum = np.zeros((*sums.shape[:-1], grp.max() + 1), sums.dtype)
    np.add.at(g_sum, (..., grp), sums)
    g_area = np.bincount(grp, weights=area)
    return (g_sum / g_area)[..., grp]


def submodel(mach, run: GlobalRun, systems: list[SlotSystem] | None = None, kmax: int | None = None,
             want_load: bool = False, source: np.ndarray | None = None):
    """B: every slot in the frequency domain on the field of ``run``. ``source`` (kmax+1, N): the conductor loads
    the run had (default: its currents spread uniformly). Returns the :class:`AcResult` (and, with
    ``want_load``, the nodal loads per harmonic for the iterated method)."""
    t0 = time.perf_counter()
    w = mach.winding
    sig = w.detail.sigma
    rd = _rd(mach)
    systems = systems or slot_systems(mach)
    n = len(run.times)
    kmax = kmax or (n - 1) // 2
    spec = _harmonics(run.a_nodes, run.times, run.omega, kmax)
    cur = _harmonics(run.currents, run.times, run.omega, kmax)  # (K, 3) phase currents
    src = uniform_load(mach, run, kmax) if source is None else source
    pos = np.full(mach.n_nodes, -1)
    pos[run.probe] = np.arange(len(run.probe))
    per = np.zeros(w.n)
    p_net = 0.0  # loss of the net conductor currents (DC share + circulating)
    harm: dict[int, float] = {}
    loads: dict[int, np.ndarray] = {}
    path_amp = np.zeros((kmax + 1, w.n_paths), complex)
    e_phase = w.path_incidence()
    r_end, l_end = w.end_impedance()
    scale = max(float(np.max(np.abs(spec[1:]))), 1e-300)
    for k in range(1, kmax + 1):
        a_bk = spec[k]
        i_ph = cur[k]
        if np.max(np.abs(a_bk)) < 1e-9 * scale and np.max(np.abs(i_ph)) < 1e-9 * max(np.max(np.abs(cur)), 1e-300):
            continue
        om = k * run.omega
        solvers = [SlotSolver(s, om) for s in systems]
        if w.lumped:
            i_path = i_ph[w.path_phase]
        else:
            i_path = _path_currents(w, systems, solvers, a_bk, src[k], pos, om, rd, i_ph, e_phase, r_end, l_end)
        path_amp[k] = i_path
        i_bar = w.frac * i_path[w.path]
        pk = np.zeros(w.n)
        load = np.zeros(mach.n_nodes, complex) if want_load else None
        for s, sol in zip(systems, solvers, strict=True):
            a, wv = sol.solve(a_bk[pos[s.nodes]], src[k][s.nodes], i_bar[s.bars])
            pk[s.bars] += rd * _bar_losses(s, a, wv, om, sig)
            p_net += rd * float(bar_net_losses(s, a, wv, om).sum())
            if want_load:
                load += _bar_load(s, a, wv, om, sig, mach.n_nodes)
        per += pk
        harm[k] = float(pk.sum())
        if want_load:
            loads[k] = load
    # DC reference with the phase currents of the run
    p_dc, _ = dc_reference(mach, run.currents)
    res = AcResult("submodel", float(per.sum()), p_dc, per, w.side, w.rank, w.path,
                   harmonics={k: v for k, v in harm.items() if v > 1e-9 * max(per.sum(), 1e-30)},
                   p_end_dc=end_dc(mach, run.currents), p_circulating=max(p_net - p_dc, 0.0),
                   seconds=time.perf_counter() - t0)
    res.path_currents = np.sqrt(0.5 * np.sum(np.abs(path_amp[1:]) ** 2, axis=0))
    if not w.lumped:
        share = cur[:, w.path_phase] / w.parallel_paths
        res.circulating_rms = float(np.max(np.sqrt(0.5 * np.sum(np.abs(path_amp[1:] - share[1:]) ** 2, axis=0))))
    return (res, loads) if want_load else res


def _path_currents(w, systems, solvers, a_bk, f_k, pos, om, rd, i_ph, e_phase, r_end, l_end) -> np.ndarray:
    """Path currents of one harmonic (B, 'layers'): the path voltages of a phase are equal, the paths add up to
    the phase current. U_p = rd·jω·Σ_j f_j w_j + (R + jωL)_p·I_p, w = w0 + Z·I_bar per slot."""
    n_p = w.n_paths
    u0 = np.zeros(n_p, complex)
    zp = np.zeros((n_p, n_p), complex)
    for s, sol in zip(systems, solvers, strict=True):
        _, w0 = sol.solve(a_bk[pos[s.nodes]], f_k[s.nodes], np.zeros(len(s.bars)))
        zb = sol.unit_responses()  # (nb, nb): w per unit bar current
        f = np.zeros((len(s.bars), n_p))
        f[np.arange(len(s.bars)), w.path[s.bars]] = w.frac[s.bars]
        u0 += rd * 1j * om * (f.T @ w0)
        zp += rd * 1j * om * (f.T @ zb @ f)
    zp += np.diag(r_end + 1j * om * l_end)
    # [Z  −Eᵀ][I]   [−U0]
    # [E   0 ][U] = [ I_k]
    m = np.zeros((n_p + 3, n_p + 3), complex)
    m[:n_p, :n_p] = zp
    m[:n_p, n_p:] = -e_phase.T
    m[n_p:, :n_p] = e_phase
    rhs = np.concatenate([-u0, i_ph])
    return np.linalg.solve(m, rhs)[:n_p]


def uniform_load(mach, run: GlobalRun, kmax: int) -> np.ndarray:
    """(kmax+1, N) nodal loads of the conductor currents of ``run`` spread uniformly (what the run used)."""
    w = mach.winding
    cur = _harmonics(run.currents, run.times, run.omega, kmax)  # (K, 3)
    share = w.frac if w.lumped else w.frac / w.parallel_paths
    out = np.zeros((kmax + 1, mach.n_nodes), complex)
    for j, el in enumerate(w.elements):
        wgt = np.repeat(mach.geo.area[el] / 3.0 / w.area[j], 3)
        nodes = mach.tri[el].ravel()
        for k in range(1, kmax + 1):
            np.add.at(out[k], nodes, share[j] * cur[k, w.phase[j]] * wgt)
    return out


def iterated(mach, run_global: Callable, first: GlobalRun, *, tol: float = 1e-3, max_iter: int = 8,
             say: Callable[[str], None] | None = None) -> tuple[AcResult, object]:
    """B+: repeat the run with the conductor current densities of the submodels as sources until the loss changes
    by less than ``tol``. ``run_global(source)`` runs the machine with the nodal source ``source(t)`` and returns
    ``(GlobalRun, sweep)``.

    The update of the sources is relaxed with Aitken's dynamic factor (Irons–Tuck), as usual for a
    Dirichlet–Neumann coupling: L ← L + ω·r with the residual r = L_submodel − L and
    ω_k = −ω_{k−1}·⟨r_{k−1}, r_k − r_{k−1}⟩ / |r_k − r_{k−1}|² – it only changes the path to the fixed point, not
    the fixed point."""
    t0 = time.perf_counter()
    say = say or (lambda _m: None)
    systems = slot_systems(mach)
    n = len(first.times)
    kmax = (n - 1) // 2
    run, sweep = first, None
    used = uniform_load(mach, first, kmax)  # the sources of the first run
    history, residuals = [], []
    res = None
    r_prev, omega_relax = None, 1.0
    for it in range(max_iter):
        res, loads = submodel(mach, run, systems, kmax=kmax, want_load=True, source=used)
        history.append(res.p_active)
        new = np.zeros_like(used)
        for k, vec in loads.items():
            new[k] = vec
        r = new - used
        residuals.append(float(np.linalg.norm(r) / max(np.linalg.norm(new), 1e-300)))
        say(f"AC losses B+: iteration {it + 1}, P = {res.p_active:.6g} W, source change {100 * residuals[-1]:.3f} %")
        if len(history) >= 2 and abs(history[-1] - history[-2]) <= tol * abs(history[-1]):
            break
        if r_prev is not None:
            d = r - r_prev
            dd = float(np.real(np.vdot(d, d)))
            if dd > 0:
                omega_relax = -omega_relax * float(np.real(np.vdot(r_prev, d))) / dd
        used = used + omega_relax * r
        r_prev = r
        orders = np.arange(1, kmax + 1)
        vecs = used[1:].copy()
        omega = run.omega

        def source(t: float, orders=orders, vecs=vecs, omega=omega) -> np.ndarray:
            return np.real(np.exp(1j * orders * omega * t) @ vecs)

        run, sweep = run_global(source)
    res.method = "iterated"
    res.iterations = history
    res.seconds = time.perf_counter() - t0
    if len(history) < 2 or abs(history[-1] - history[-2]) > tol * abs(history[-1]):
        last = 100 * abs(history[-1] - history[-2]) / abs(history[-1]) if len(history) > 1 else math.nan
        res.notes.append(f"B+ not converged after {len(history)} iterations (last change {last:.2f} %).")
    return res, sweep
