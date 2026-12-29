"""Demagnetisation check of the permanent magnets (linear, magnetostatic).

A magnet is irreversibly demagnetised where the field against its magnetisation passes the knee of the intrinsic
J(H) curve:

    H_∥ = H·m̂  <  −H_k(T),        H_k(T) = k·H_cJ,20·(1 + α_HcJ·(T − 20 °C))

(m̂: magnetisation direction of the element, k: knee factor). FEMM's magnets are linear, B = μ0·μr·(H + H_c·m̂), so
H_∥ = B·m̂/(μ0·μr) − H_c follows from the flux density of every magnet element. The FEMM model stays linear: the check
finds the *onset* of irreversible demagnetisation; beyond it the field would be different.

**Load cases** (FEMM solutions over one slot pitch, current vector fixed in the rotor frame, magnets at the magnet
temperature of the Operating Point):

* no load (reference for the critical current);
* overcurrent: i_d = −k_OC·Î (deepest field weakening, inverter current limit);
* short circuit: the peak of a three-phase short circuit (:mod:`short_circuit`: flux maps, linear or manual);
* a q-axis solution (i_q = Î) for the linear short-circuit model when no flux data exist.

* a custom operating point (Î, γ) of the user.

Two analyses use these solutions: the **check** (the cases only) and the **critical current** (the cases re-solved along
their current direction, see below); with both, the critical current takes the check's solutions.

**Results** (evaluated live, H_cJ, α_HcJ, the knee factor and the tolerance can change without a new run): the
margin ΔH = H_∥ + H_k per element (minimum over the positions), the demagnetised volume share per magnet, and – with
the critical-current analysis – the critical current: the current (along the direction of a case) at which more than a
tolerated share of the magnet volume (default 1 %: single elements at sharp magnet corners carry a local field peak of
the FE model) passes the knee.

**Critical current from FEMM solutions** (saturation): H_∥ is piecewise linear in the current between the solutions
along the case direction – no load, the case and the refinement solutions (``DemagResult.ladders``). With the coercivity
data passed to the run, the case is re-solved at the estimate until a solution lies within 1 % of the critical current
(secant / regula falsi: a linear extrapolation from no load over a saturating machine is off by up to 80 %, on either
side). Over the magnet temperature the no-load part of the field scales with B_r(T) (the saturation of the solved
temperature kept) and the knee with H_cJ(T); the curve is re-solved in the current until solutions bracket every
point within a factor 1.5 (:data:`CURVE_RATIO`) – parts outside are marked as extrapolated.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .model import MAGNET_GROUP, MU0

COLD_TEMP = -40.0  # [°C] lowest temperature of the critical-current curve when H_cJ rises with the temperature
CRIT_RTOL = 0.01  # a critical current counts as confirmed with a FEMM solution within this share of it
CURVE_RATIO = 1.5  # the temperature curve counts as confirmed where solutions bracket it within this current ratio
MAX_REFINE = 8  # refinement solutions per case at the magnet temperature of the run
MAX_CURVE_REFINE = 8  # further refinement solutions per case for the temperature curve
CASE_LABELS = {"noload": "No load", "overcurrent": "Overcurrent (−i_d)", "short_circuit": "Short circuit (peak)",
               "q_axis": "q-axis current Î", "own": "Custom operating point"}
CHECK_CASES = ("overcurrent", "short_circuit", "own")  # the checked load cases (order of the results)


@dataclass(frozen=True)
class DemagData:
    """Coercivity data of the magnets (Materials tab)."""

    hcj20: float  # intrinsic coercivity at 20 °C [A/m]
    alpha_hcj: float  # [%/K]
    alpha_br: float  # [%/K]
    knee: float = 0.9  # H_k / H_cJ
    temp: float = 20.0  # magnet temperature [°C]
    tw_max: float = math.nan  # maximum working temperature of the grade [°C]
    mu_r: float = 1.05
    label: str = ""

    def hcj(self, temp: float | None = None) -> float:
        t = self.temp if temp is None else temp
        return self.hcj20 * max(1.0 + self.alpha_hcj / 100.0 * (t - 20.0), 0.0)

    def hk(self, temp: float | None = None) -> float:
        """Knee field [A/m] at ``temp`` (default: the magnet temperature)."""
        return self.knee * self.hcj(temp)

    def br_factor(self, temp: float) -> float:
        return max(1.0 + self.alpha_br / 100.0 * (temp - 20.0), 0.0)

    @property
    def hcj_zero_temp(self) -> float:
        """Temperature [°C] at which the linear H_cJ(T) reaches zero (∞ if it never does): the coefficient's range of
        validity ends well before it."""
        return 20.0 - 100.0 / self.alpha_hcj if self.alpha_hcj < 0 else math.inf


# ---------------------------------------------------------------------------------------------- magnetisation
def _direction_deg(magdir, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """FEMM magnetisation direction [deg] at the points: a number or an expression of ``theta`` (polar angle in
    degrees, as FEMM evaluates it per element), e.g. "theta+180" or the Halbach formula of the rotor builders."""
    if isinstance(magdir, int | float):
        return np.full(len(x), float(magdir))
    from .formula import evaluate

    names = {"theta": np.degrees(np.arctan2(y, x)), "x": x, "y": y, "r": np.hypot(x, y), "pi": math.pi}
    return np.broadcast_to(np.asarray(evaluate(magdir, names), dtype=float), x.shape)


def magnet_directions(model, groups: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(elements, unit vectors (M, 2), piece index (M,))`` of the magnet elements: the magnetisation of the magnet
    label of their region (magnet outlines of the model, one per label)."""
    import shapely
    from shapely.geometry import Polygon

    idx = np.flatnonzero(groups == MAGNET_GROUP)
    labels = [lb for lb in model.sketch.labels if lb.group == MAGNET_GROUP]
    x, y = centroids[idx, 0].astype(float), centroids[idx, 1].astype(float)
    if not labels:
        return idx, np.zeros((0, 2)), np.zeros(0, dtype=int)
    polys = [Polygon(p) for p in model.magnet_pieces]
    inside = np.stack([shapely.contains_xy(p, x, y) for p in polys])
    dist = np.stack([shapely.distance(p, shapely.points(x, y)) for p in polys])
    piece = np.where(inside.any(axis=0), inside.argmax(axis=0), dist.argmin(axis=0))
    ang = np.zeros(len(idx))
    for k, lb in enumerate(labels):
        sel = piece == k
        if sel.any():
            ang[sel] = _direction_deg(lb.magdir, x[sel], y[sel])
    a = np.radians(ang)
    return idx, np.stack([np.cos(a), np.sin(a)], axis=1), piece


def h_parallel(b: np.ndarray, m_hat: np.ndarray, mu_r: float, hc: float) -> np.ndarray:
    """H along the magnetisation [A/m] of linear magnet elements from their flux density ``b`` (M, 2)."""
    return (b[:, 0] * m_hat[:, 0] + b[:, 1] * m_hat[:, 1]) / (MU0 * mu_r) - hc


def field_at_share(hpar: np.ndarray, area: np.ndarray, share: float) -> float:
    """H_∥ [A/m] below which the share ``share`` of the magnet volume lies (per element its minimum over the positions
    ``hpar`` (P, M)): the knee −H_k passes the tolerated share first in the case with the lower value – the comparison
    of the field current ends of a hybrid excitation (independent of H_k, the temperature and the grade)."""
    h = np.nanmin(np.asarray(hpar, dtype=float), axis=0) if np.ndim(hpar) == 2 else np.asarray(hpar, dtype=float)
    a = np.asarray(area, dtype=float)
    order = np.argsort(h)
    cum = np.cumsum(a[order]) / max(a.sum(), 1e-30)
    k = min(int(np.searchsorted(cum, share, side="left")), len(h) - 1)
    return float(h[order][k])


# ---------------------------------------------------------------------------------------------- results
@dataclass
class DemagCase:
    name: str  # "noload" | "overcurrent" | "short_circuit" | "q_axis"
    i_d: float  # [A] (or A/mm² for current-density excitation)
    i_q: float
    hpar: np.ndarray  # (P positions, M magnet elements) H along the magnetisation [A/m]
    psi_d: float = math.nan  # mean over the positions [Wb]
    psi_q: float = math.nan
    torque: float = math.nan  # [Nm]

    @property
    def label(self) -> str:
        return CASE_LABELS.get(self.name, self.name)

    @property
    def current(self) -> float:
        return math.hypot(self.i_d, self.i_q)


@dataclass
class DemagResult:
    """FEMM solutions of the demagnetisation check (see the module)."""

    base: object  # FemmResult of the first no-load position (mesh for the field view)
    elements: np.ndarray  # (M,) mesh indices of the magnet elements
    areas: np.ndarray  # (M,) [mm²]
    piece: np.ndarray  # (M,) magnet piece (label) of every element
    rotor_angles: np.ndarray  # (P,) rotor positions [deg mech.]
    temp: float  # magnet temperature of the solutions [°C]
    mu_r: float
    hc: float  # [A/m] at the magnet temperature
    i_rated: float
    current_unit: str
    cases: dict = field(default_factory=dict)  # name -> DemagCase
    short_circuit: object | None = None  # ShortCircuitResult
    checks: tuple = ()  # case names the user asked for ("overcurrent", "short_circuit")
    k_oc: float = 1.0
    notes: list[str] = field(default_factory=list)
    fields: object | None = None  # snapshots.FieldSnapshots: the field of every load case at its first position
    # refinement solutions of the critical current: check name -> [DemagCase] along the direction of the check
    ladders: dict = field(default_factory=dict)
    sc_basis: str = ""  # flux data of the short circuit: "fluxmap", "angle_sweep", "own_sweep" or "" (none / manual)
    # hybrid excitation (HESM): the field current of every case – the more demagnetising end of I_f,min … I_f,max –
    # and the H_∥ at the tolerated volume share of both ends [A/m]
    field_current: float | None = None
    field_unit: str = ""
    field_screen: dict = field(default_factory=dict)  # i_f -> H_∥ at the tolerated share (screening case)
    field_noload_psi: dict = field(default_factory=dict)  # i_f -> no-load ψ_d at both ends [Wb]

    @property
    def model(self):
        return self.base.model


@dataclass
class DemagCaseEval:
    name: str
    label: str
    i_d: float
    i_q: float
    margin: np.ndarray  # (M,) ΔH = H_∥ + H_k, minimum over the positions [A/m]; < 0: demagnetised
    min_margin: float  # [A/m]
    worst_xy: tuple[float, float]  # centroid of the element with the smallest margin [mm]
    demag_share: float  # demagnetised share of the magnet volume (0 … 1)
    piece_share: np.ndarray  # (pieces,) demagnetised share per magnet piece
    crit_factor: float  # current factor (on this case's current) at which demagnetisation starts; ∞: never
    temps: np.ndarray  # magnet temperatures of the curve [°C]
    crit_curve: np.ndarray  # critical current [A] over ``temps``
    tolerance: float = 0.01  # accepted demagnetised volume share
    solved: tuple = ()  # currents of the FEMM solutions along this case [A] (0: no load)
    crit_bracket: tuple = (math.nan, math.nan)  # solutions next to the critical current (below, above) [A]
    curve_ratio: np.ndarray | None = None  # per curve point: ratio of the bracketing solutions (∞: extrapolated)

    @property
    def current(self) -> float:
        return math.hypot(self.i_d, self.i_q)

    @property
    def crit_current(self) -> float:
        return self.crit_factor * self.current

    @property
    def safe(self) -> bool:
        """Not more than the tolerated share of the magnet volume demagnetised."""
        return self.demag_share <= self.tolerance

    @property
    def crit_confirmed(self) -> bool:
        """The critical current is bracketed by FEMM solutions within :data:`CRIT_RTOL` (one at or below it, one at
        or above it; 0 or ∞: no load / the field only rises – nothing to confirm; NaN: not determined)."""
        c = self.crit_current
        if math.isnan(c):
            return False
        if not math.isfinite(c) or c <= 0:
            return True
        lo, hi = self.crit_bracket
        return lo > 0 and hi <= lo * (1 + CRIT_RTOL) * (1 + 1e-9)

    @property
    def curve_confirmed(self) -> np.ndarray:
        """Per point of the temperature curve: bracketed by solutions within :data:`CURVE_RATIO`."""
        if self.curve_ratio is None:
            return np.zeros(len(self.temps), dtype=bool)
        return np.asarray(self.curve_ratio) <= CURVE_RATIO * (1 + 1e-9)


@dataclass
class DemagEvaluation:
    data: DemagData
    temp: float  # magnet temperature of the solutions [°C]
    hk: float  # knee field there [A/m]
    cases: list  # [DemagCaseEval] of the requested checks
    notes: list[str] = field(default_factory=list)
    tolerance: float = 0.01
    map_share: np.ndarray | None = None  # (Ni, Ng) demagnetised share over the d-q map (DemagMap)
    map_critical: np.ndarray | None = None  # (Ng,) current per angle at which the share exceeds the tolerance
    sc_share: np.ndarray | None = None  # (K,) demagnetised share after the short circuit per map point
    i_max: float = math.nan  # drive current limit Î_max of the run (reference of the overcurrent case)
    # the critical current was determined (the critical-current analysis ran); False: the check only – the critical
    # current fields of the cases are NaN / empty
    critical: bool = True
    crit_notes: list[str] = field(default_factory=list)  # the notes on the critical current (also in ``notes``)

    @property
    def worst(self) -> DemagCaseEval | None:
        return min(self.cases, key=lambda c: c.min_margin) if self.cases else None

    @property
    def imax_above_critical(self) -> DemagCaseEval | None:
        """The overcurrent case if the drive current limit Î_max lies above its critical current (−i_d): field
        weakening at the current limit demagnetises the magnets."""
        c = next((c for c in self.cases if c.name == "overcurrent"), None)
        return c if c is not None and math.isfinite(self.i_max) and self.i_max > c.crit_current else None


def solved_ladder(res: DemagResult, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The solutions along the current direction of the check ``name``: currents (K,) ascending from 0 (no load) [A]
    and H_∥ (K, positions, elements) – no load, the case itself and its refinement solutions."""
    noload, case = res.cases["noload"], res.cases[name]
    pts = {0.0: noload.hpar}
    for c in [case, *((getattr(res, "ladders", None) or {}).get(name, ()))]:
        if c is not None and c.hpar.shape == noload.hpar.shape and c.current > 0:
            pts[float(c.current)] = c.hpar
    cur = np.array(sorted(pts))
    return cur, np.stack([np.asarray(pts[i], dtype=float) for i in cur])


def demag_results(study) -> tuple[DemagResult | None, bool]:
    """The demagnetisation solutions of a study and whether they carry the critical current: ``(result, critical)`` –
    the critical-current analysis (``study.demag_crit``: the cases and the solutions along them) if it ran, else the
    check (``study.demag``: the cases only), ``(None, False)`` without either."""
    crit = getattr(study, "demag_crit", None)
    if crit is not None:
        return crit, True
    return getattr(study, "demag", None), False


def share_along(res: DemagResult, name: str, hk: float, currents: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Demagnetised share of the magnet volume along the current direction of the case ``name``: ``(currents, share,
    solved currents, share at them)`` – H_∥ piecewise linear in the current between the solutions (as the critical
    current), the curve from no load up to the last solution (no extrapolation)."""
    cur, h = solved_ladder(res, name)
    area = np.asarray(res.areas, dtype=float)
    total = max(area.sum(), 1e-30)
    s_el = element_currents(cur, h, hk)
    if currents is None:
        currents = np.unique(np.concatenate([np.linspace(0.0, float(cur[-1]), 241), cur]))
    order = np.argsort(s_el)
    cum = np.concatenate([[0.0], np.cumsum(area[order])]) / total
    share = cum[np.searchsorted(s_el[order], currents, side="right")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        at = np.array([float(area[np.nanmin(hk_, axis=0) < -hk].sum()) / total for hk_ in h])
    return np.asarray(currents, dtype=float), share, cur, at


def element_currents(cur: np.ndarray, h: np.ndarray, hk: float) -> np.ndarray:
    """Per element the smallest current at which H_∥ reaches −hk at any position: H_∥ piecewise linear in the current
    between the solutions ``h`` (K, positions, elements) at the currents ``cur`` (K, ascending from 0), beyond the last
    one continued along its last segment. 0 if no load already passes the knee, ∞ if never."""
    thr = -hk
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(h[0] <= thr, 0.0, np.inf)
        for j in range(len(cur) - 1):  # the first crossing: segments in order, each within its current interval
            a, b = h[j], h[j + 1]
            s = cur[j] + (thr - a) / (b - a) * (cur[j + 1] - cur[j])
            out = np.where((a > thr) & (b <= thr) & (s < out), s, out)
        if len(cur) >= 2:  # beyond the last solution: along its last segment
            a, b = h[-2], h[-1]
            slope = (b - a) / (cur[-1] - cur[-2])
            s = cur[-1] + (thr - b) / slope
            out = np.where((b > thr) & (slope < 0) & (s < out), s, out)
    return out.min(axis=0)


def _crit_factor(s_el: np.ndarray, area: np.ndarray, tol: float) -> float:
    """Smallest value of ``s_el`` (per element) at which more than the share ``tol`` of the magnet volume is
    demagnetised."""
    order = np.argsort(s_el)
    share = np.cumsum(area[order]) / max(area.sum(), 1e-30)
    k = int(np.searchsorted(share, tol, side="right"))
    return float(s_el[order][k]) if k < len(order) else math.inf


def critical_current(cur: np.ndarray, h: np.ndarray, area: np.ndarray, hk: float, tol: float) -> float:
    """Current [A] along a case at which more than the share ``tol`` of the magnet volume passes the knee −hk."""
    return _crit_factor(element_currents(cur, h, hk), np.asarray(area, dtype=float), tol)


def _bracket(cur: np.ndarray, i: float) -> tuple[float, float]:
    """The solved currents next to ``i`` (below or at it, above or at it; ∞ above the last one)."""
    lo = cur[cur <= i * (1 + 1e-12)]
    hi = cur[cur >= i * (1 - 1e-12)]
    return float(lo.max()) if len(lo) else 0.0, float(hi.min()) if len(hi) else math.inf


def _ratio(cur: np.ndarray, i: float) -> float:
    """Ratio of the solutions bracketing ``i`` (1: solved there; ∞: extrapolated or bracketed by no load)."""
    if not math.isfinite(i) or i <= 0:
        return 1.0
    lo, hi = _bracket(cur, i)
    if min(abs(lo - i), abs(hi - i)) <= CRIT_RTOL * i:
        return 1.0
    return hi / lo if lo > 0 and math.isfinite(hi) else math.inf


def temperature_field(h: np.ndarray, data: DemagData, t_solved: float, temp: float) -> np.ndarray:
    """H_∥ of the solutions ``h`` (no load first) at the magnet temperature ``temp``: the no-load part scales with
    B_r(T) (μr and the saturation of the solved temperature kept), the part of the current stays."""
    br0 = data.br_factor(t_solved)
    return h + (data.br_factor(temp) / br0 - 1.0 if br0 > 0 else 0.0) * h[0]


def curve_temperatures(res: DemagResult, data: DemagData) -> np.ndarray:
    """Magnet temperatures of the critical-current curve: from 20 °C (rising H_cJ, ferrite: from −40 °C) or the solved
    temperature if lower, to 40 K above the maximum working temperature; the solved temperature is a point of it."""
    top = max(res.temp, data.tw_max if math.isfinite(data.tw_max) else res.temp) + 40.0
    low = min(COLD_TEMP, res.temp) if data.alpha_hcj > 0 else min(20.0, res.temp)
    return np.unique(np.append(np.linspace(low, top, 41), res.temp))


def refinement_current(cur: np.ndarray, h: np.ndarray, area: np.ndarray, data: DemagData, t_solved: float,
                       tol: float, cap: float, temps: np.ndarray | None = None, low: float = 0.0) -> float | None:
    """The current to solve next for the critical current of a case, None if it is confirmed: at the magnet
    temperature of the solutions until a solution lies within :data:`CRIT_RTOL` of it; with ``temps`` the worst point
    of the temperature curve until solutions bracket every point within :data:`CURVE_RATIO` (points above ``cap`` or
    below ``low`` are not refined)."""
    if temps is None:
        i = critical_current(cur, h, area, data.hk(t_solved), tol)
        if not math.isfinite(i) or i <= 0:
            return None
        if i > cap:
            return None if np.min(np.abs(cur - cap)) <= CRIT_RTOL * cap else cap
        lo, hi = _bracket(cur, i)
        if lo > 0 and hi <= lo * (1 + CRIT_RTOL) * (1 + 1e-9):
            return None  # bracketed within 1 %: the share passes the tolerance between two solutions
        # secant / regula falsi: solve at the estimate; next to a solution (within 1 %) a solution 1 % beyond it on
        # the side of the estimate closes the bracket (an interpolated point would creep towards it)
        r = 1 + CRIT_RTOL
        if lo <= 0:  # only solutions above it: towards no load the estimate creeps down – at least 10 % below them
            return min(i, hi / 1.1)
        if not math.isfinite(hi):  # only solutions below it (extrapolated): at least 10 % above them
            return max(i, lo * 1.1)
        if hi <= i * r:
            return max(hi / r, lo)
        if lo * r >= i:
            return min(lo * r, hi)
        return i
    worst, target = CURVE_RATIO, None
    for t in temps:
        if data.hcj(t) <= 0:
            continue
        i = critical_current(cur, temperature_field(h, data, t_solved, t), area, data.hk(t), tol)
        if not (low <= i <= cap):
            continue
        r = _ratio(cur, i)
        if r > worst * (1 + 1e-9):
            # between two solutions: their geometric mean (the ratio halves in the logarithm – an interpolated point
            # would creep towards one of them); between no load and the lowest solution: a factor CURVE_RATIO below
            # it (a ladder down to the point); above the highest one: at least a factor CURVE_RATIO above it
            lo, hi = _bracket(cur, i)
            worst, target = r, (max(hi / CURVE_RATIO, low) if lo <= 0 else
                                min(max(i, lo * CURVE_RATIO), cap) if not math.isfinite(hi) else math.sqrt(lo * hi))
    return target


def evaluate_demag(res: DemagResult, data: DemagData, tolerance: float = 0.01,
                   temps: np.ndarray | None = None, dmap: DemagMap | None = None,
                   scmap: ShortCircuitMap | None = None, critical: bool = True) -> DemagEvaluation:
    """Margins, demagnetised shares and critical currents of the requested load cases (live: coercivity data).
    ``tolerance``: demagnetised volume share that is still accepted (single elements at sharp magnet corners carry
    a local field peak of the FE model): a case is safe up to it, the critical current is where it is exceeded.
    ``critical``: with the critical current (the critical-current analysis ran: its solutions along the cases);
    False – the check only: shares and margins of the cases, the critical current fields NaN / empty."""
    hk = data.hk(res.temp)
    if critical:
        temps = curve_temperatures(res, data) if temps is None else np.asarray(temps, dtype=float)
    else:
        temps = np.zeros(0)
    noload = res.cases.get("noload")
    out = []
    area = np.asarray(res.areas, dtype=float)
    n_pieces = int(res.piece.max()) + 1 if len(res.piece) else 0
    valid_t = np.array([data.hcj(t) > 0 for t in temps], dtype=bool)
    for name in res.checks:
        case = res.cases.get(name)
        if case is None:
            continue
        with np.errstate(invalid="ignore"), warnings.catch_warnings():  # (a sample point without a value: NaN)
            warnings.simplefilter("ignore", RuntimeWarning)
            hmin = np.nanmin(case.hpar, axis=0)
        margin = hmin + hk
        k = int(np.nanargmin(margin)) if np.isfinite(margin).any() else 0
        xy = tuple(float(v) for v in res.base.element_centroids[res.elements[k]])
        bad = margin < 0
        piece_share = np.array([area[(res.piece == p) & bad].sum() / max(area[res.piece == p].sum(), 1e-30)
                                for p in range(n_pieces)])
        crit, curve, ratio, solved, brk = math.inf, np.full(len(temps), math.inf), None, (), (math.nan, math.nan)
        if not critical:  # the check: not determined
            crit = math.nan
            solved = tuple(float(i) for i in (0.0, case.current) if noload is not None)
        elif noload is not None and noload.hpar.shape == case.hpar.shape and case.current > 0:
            cur, h = solved_ladder(res, name)
            solved = tuple(float(i) for i in cur)
            crit = critical_current(cur, h, area, hk, tolerance)
            brk = _bracket(cur, crit) if math.isfinite(crit) else (float(cur[-1]), math.inf)
            ratio = np.full(len(temps), math.inf)
            for j, t in enumerate(temps):
                if not valid_t[j]:  # H_cJ(T) ≤ 0: outside the range of the temperature coefficient
                    curve[j] = math.nan
                    continue
                curve[j] = critical_current(cur, temperature_field(h, data, res.temp, t), area, data.hk(t), tolerance)
                ratio[j] = _ratio(cur, curve[j])
        out.append(DemagCaseEval(name=name, label=case.label, i_d=case.i_d, i_q=case.i_q, margin=margin,
                                 min_margin=float(margin[k]), worst_xy=xy,
                                 demag_share=float(area[bad].sum() / max(area.sum(), 1e-30)), piece_share=piece_share,
                                 crit_factor=(crit / case.current if case.current > 0 else
                                              math.inf if critical else math.nan),
                                 temps=temps, crit_curve=curve, tolerance=tolerance, solved=solved,
                                 crit_bracket=brk, curve_ratio=ratio))
    notes, crit_notes = [], []
    u = res.current_unit
    for c in out if critical else ():
        i = c.crit_current
        if not c.crit_confirmed:
            lo, hi = c.crit_bracket
            where = (f"extrapolated beyond the solutions (up to {max(c.solved):.4g} {u})" if not math.isfinite(hi) else
                     f"between no load and the solution at {hi:.4g} {u}" if lo <= 0 else
                     f"between the solutions at {lo:.4g} and {hi:.4g} {u}")
            crit_notes.append(f"{c.label}: the critical current {i:.4g} {u} is not confirmed by a FEMM solution – it "
                              f"is estimated {where} with H_∥ linear in the current. Saturation makes such an estimate "
                              "uncertain, for buried magnets on the unsafe side (up to tens of %): run the critical "
                              "current again – it re-solves the case at the critical current.")
        shown = np.isfinite(c.crit_curve) & (c.crit_curve > 0)
        if c.curve_ratio is not None and np.any(shown & ~c.curve_confirmed):
            crit_notes.append(f"{c.label}: the dashed parts of the critical current over the magnet temperature are not "
                              f"bracketed by solutions within ×{CURVE_RATIO:g} in the current (extrapolated, "
                              "uncertain).")
    i_max = float(getattr(res, "i_rated", math.nan))
    oc = next((c for c in out if c.name == "overcurrent"), None)
    if oc is not None and math.isfinite(i_max) and i_max > oc.crit_current:  # (NaN without the critical current)
        crit_notes.append(f"The drive current limit Î_max = {i_max:.4g} {u} lies above the critical current "
                          f"{oc.crit_current:.4g} {u} (−i_d at {res.temp:g} °C): deep field weakening at the current "
                          "limit demagnetises the magnets – limit the d-axis current or Î_max, or choose a grade with a "
                          "higher H_cJ.")
    if data.hcj(res.temp) <= 0:
        notes.append(f"H_cJ of {data.label or 'the magnets'} reaches zero at {data.hcj_zero_temp:.0f} °C with the "
                     f"linear coefficient α(H_cJ) = {data.alpha_hcj:g} %/K: the magnet temperature {res.temp:g} °C lies "
                     "outside its range of validity – the check has no meaning there (the FEMM solutions keep the "
                     "linear B_r(T)).")
    elif not valid_t.all():
        crit_notes.append(f"H_cJ of {data.label or 'the magnets'} reaches zero at {data.hcj_zero_temp:.0f} °C (linear "
                          f"α(H_cJ) = {data.alpha_hcj:g} %/K): the critical current over the temperature ends there.")
    if data.alpha_hcj > 0 and res.temp > COLD_TEMP:
        notes.append(f"H_cJ of {data.label or 'the magnets'} rises with the temperature (α(H_cJ) = "
                     f"+{data.alpha_hcj:g} %/K, ferrite): the magnets are most at risk when cold"
                     + (f" – the critical current over the temperature runs down to {COLD_TEMP:g} °C" if critical
                        else "")
                     + "; set the magnet temperature to the coldest operating point to check it with the FEMM fields.")
    if math.isfinite(data.tw_max) and res.temp > data.tw_max:
        notes.append(f"Magnet temperature {res.temp:g} °C above the maximum working temperature of {data.label} "
                     f"({data.tw_max:g} °C).")
    ev = DemagEvaluation(data=data, temp=res.temp, hk=hk, cases=out, notes=crit_notes + notes, tolerance=tolerance,
                         i_max=i_max, critical=bool(critical), crit_notes=crit_notes)
    if dmap is not None and dmap.hpar_min.shape[-1] == len(area):
        ev.map_share = demagnetised_share(dmap.hpar_min, area, data.hk(dmap.temp))
        ev.map_critical = map_critical_current(dmap, ev.map_share, tolerance)
    if scmap is not None and scmap.hpar_min.shape[-1] == len(area):
        ev.sc_share = demagnetised_share(scmap.hpar_min, area, data.hk(scmap.temp))
    return ev


# ---------------------------------------------------------------------------------------------- maps
@dataclass
class DemagMap:
    """Demagnetisation over the d-q plane: FEMM solutions on a polar grid of current vectors (I × γ, fixed in the rotor
    frame, over the positions of the check), H_∥ of every magnet element at its worst position."""

    currents: np.ndarray  # (Ni,) current amplitudes, ascending from 0 [A]
    gammas: np.ndarray  # (Ng,) current angles from the q-axis [deg]
    hpar_min: np.ndarray  # (Ni, Ng, M) H_∥ at the worst position [A/m]
    i_rated: float
    current_unit: str
    temp: float  # magnet temperature of the solutions [°C]
    field_current: float | None = None  # hybrid excitation: the field current of the map (that of the check) [A]
    field_unit: str = ""
    field_range: tuple = ()  # hybrid excitation: the ends of the field current range the check chose from [A]

    @property
    def i_d(self) -> np.ndarray:
        return -self.currents[:, None] * np.sin(np.radians(self.gammas))[None, :]

    @property
    def i_q(self) -> np.ndarray:
        return self.currents[:, None] * np.cos(np.radians(self.gammas))[None, :]


@dataclass
class ShortCircuitMap:
    """A three-phase short circuit from operating points of the efficiency map: per point the transient at its speed
    from its current, and the FEMM solution of the most demagnetising instant."""

    speed: np.ndarray  # (K,) [rpm]
    torque: np.ndarray  # (K,) [Nm]
    i_d0: np.ndarray  # (K,) operating point before the fault [A]
    i_q0: np.ndarray
    peak_id: np.ndarray  # (K,) most demagnetising instant of the short circuit [A]
    peak_iq: np.ndarray
    hpar_min: np.ndarray  # (K, M) H_∥ at the worst position [A/m]
    strategy: str  # operating strategy of the efficiency map
    method: str  # short-circuit model: "maps" | "linear" | "manual"
    env_speed: np.ndarray  # speed axis and torque envelope of the efficiency map (for the plot)
    envelope: np.ndarray
    temp: float
    notes: list[str] = field(default_factory=list)

    @property
    def peak_current(self) -> np.ndarray:
        return np.hypot(self.peak_id, self.peak_iq)


def demagnetised_share(hpar_min: np.ndarray, area: np.ndarray, hk: float) -> np.ndarray:
    """Demagnetised share of the magnet volume (0 … 1) of H_∥ arrays (…, M)."""
    a = np.asarray(area, dtype=float)
    return (np.asarray(hpar_min) < -hk) @ a / max(a.sum(), 1e-30)


def map_critical_current(dmap: DemagMap, share: np.ndarray, tolerance: float) -> np.ndarray:
    """Per current angle γ of the map the current at which the demagnetised share exceeds ``tolerance`` (linear
    between the grid currents; ∞ if not within the map)."""
    out = np.full(len(dmap.gammas), np.inf)
    for j in range(len(dmap.gammas)):
        s = share[:, j]
        above = np.flatnonzero(s > tolerance)
        if not len(above):
            continue
        k = int(above[0])
        if k == 0:
            out[j] = 0.0
            continue
        i0, i1, s0, s1 = dmap.currents[k - 1], dmap.currents[k], s[k - 1], s[k]
        out[j] = i0 + (tolerance - s0) / (s1 - s0) * (i1 - i0) if s1 > s0 else i1
    return out
