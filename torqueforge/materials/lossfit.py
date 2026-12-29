"""Iron-loss models fitted to measured specific losses P(B, f) of a soft magnetic material.

All models describe the specific loss at sinusoidal flux density with the peak value B [T] and the frequency
f [Hz] in W/kg. The fits weight the relative error (every measured point counts the same, whether 0.01 W/kg or
500 W/kg); points below ``B_MIN`` are not used.

* ``bertotti_b``: P = k_h(B)·f·B^α + k_c(B)·(f·B)² + k_e(B)·(f·B)^1.5 with coefficients over the flux density
  (table over B, linear between the nodes; α of ``bertotti``). Fitted to **all** measured points (no upper B limit)
  in one least-squares problem with a smoothness penalty (second differences of the coefficients over B) and the
  constraints k ≥ 0 and "every component rises with B" (k_x(B)·B^n non-decreasing), so P(B) rises at every f.
  Above the highest measured B of a frequency the coefficients continue their trend (the smoothness penalty
  extends them linearly); outside the table (below the first / above the last node) they are held constant.
  The tool's default model.
* ``bertotti``: P = k_h·f·B^α + k_c·(f·B)² + k_e·(f·B)^1.5, all four coefficients constant and fitted (k ≥ 0) to the
  points with B ≤ ``b_max`` (1.5 T for Si steel); extrapolated above.
* ``bertotti_classic``: the same, with the classical eddy-current coefficient k_c = π²·σ·d²/(6·ρ_m) from the
  sheet thickness and conductivity; k_h, α, k_e fitted.
* ``steinmetz``: P = k·f^a·B^b (one power law, B ≤ ``b_max``).

``fit_all`` returns a dict ``{model: {coefficients…, "b_max", "f_range", "rms_rel", "max_rel", "n", "rms_out",
"max_out", "n_out"}}`` that is stored as ``loss_models`` in the material file: ``rms_rel`` / ``max_rel`` are the
relative errors in the model's fit range (B ≤ ``b_max``), ``*_out`` those of the measured points above it, where
the model extrapolates (``n_out`` = 0: none). ``evaluate`` evaluates any of them.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import nnls

B_MIN = 0.05  # [T] below: measurement noise dominates the relative error
B_STEP = 0.1  # [T] node spacing of the bertotti_b table
SMOOTH = 0.1  # weight of the smoothness penalty of bertotti_b (chosen by hold-out tests on the database)
ALPHAS = np.round(np.arange(1.5, 3.0001, 0.01), 3)  # grid of the hysteresis exponent
MODELS = ("bertotti", "bertotti_classic", "bertotti_b", "steinmetz")
MODEL_LABELS = {
    "bertotti": "Bertotti (k_h, α, k_c, k_e constant, fitted)",
    "bertotti_classic": "Bertotti (k_c classical from σ, d)",
    "bertotti_b": "Bertotti, coefficients over B (all data points)",
    "steinmetz": "Steinmetz k·f^a·B^b",
}


def classical_kc(conductivity_ms_m: float, thickness_mm: float, density: float) -> float:
    """Classical eddy-current coefficient k_c = π²·σ·d²/(6·ρ_m) [W/kg / (T·Hz)²]."""
    return math.pi**2 * conductivity_ms_m * 1e6 * (thickness_mm * 1e-3) ** 2 / (6.0 * density)


def points(loss_data: list[dict], b_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f, B, P) of all measured points with ``B_MIN`` ≤ B ≤ ``b_max``."""
    f, b, p = [], [], []
    for curve in loss_data:
        for bi, pi in zip(curve["B"], curve["P"], strict=True):
            if B_MIN <= bi <= b_max + 1e-9 and pi > 0:
                f.append(float(curve["f"]))
                b.append(float(bi))
                p.append(float(pi))
    return np.array(f), np.array(b), np.array(p)


def measured_range(loss_data) -> list[tuple[float, float]]:
    """(f, highest measured B) of every measured frequency, ascending in f: above that B every model extrapolates."""
    out: dict[float, float] = {}
    for c in loss_data:
        bb = [b for b, p in zip(c["B"], c["P"], strict=True) if p > 0]
        if bb:
            out[float(c["f"])] = max(out.get(float(c["f"]), 0.0), max(bb))
    return sorted(out.items())


def _stats(p_fit: np.ndarray, p: np.ndarray) -> dict:
    rel = p_fit / p - 1.0
    return {"rms_rel": float(np.sqrt(np.mean(rel**2))), "max_rel": float(np.max(np.abs(rel))), "n": len(p)}


def _bertotti(f, b, p, kc_fixed: float | None = None) -> dict:
    best = None
    for alpha in ALPHAS:
        cols = [f * b**alpha, (f * b) ** 1.5] + ([] if kc_fixed is not None else [(f * b) ** 2])
        a = np.stack(cols, axis=1) / p[:, None]  # relative error: divide by P
        rhs = np.ones_like(p) - (0.0 if kc_fixed is None else kc_fixed * (f * b) ** 2 / p)
        x, res = nnls(a, rhs)
        if best is None or res < best[0]:
            best = (res, float(alpha), x)
    _, alpha, x = best
    k_h, k_e = float(x[0]), float(x[1])
    k_c = float(kc_fixed) if kc_fixed is not None else float(x[2])
    return {"k_h": k_h, "alpha": alpha, "k_c": k_c, "k_e": k_e}


def _lsi(e: np.ndarray, rhs: np.ndarray, g: np.ndarray) -> np.ndarray:
    """min ‖e·x − rhs‖ subject to g·x ≥ 0 – least squares with linear inequalities (Lawson & Hanson: transformed to
    a least-distance problem and solved with NNLS). ``e`` has full column rank; x = 0 is feasible."""
    q, r = np.linalg.qr(e)
    rinv = np.linalg.inv(r)
    x0 = rinv @ (q.T @ rhs)  # unconstrained optimum
    h = -g @ x0  # constraints on y = r·x − qᵀ·rhs: (g·r⁻¹)·y ≥ h
    if np.all(h <= 0.0):
        return x0
    m = np.vstack([(g @ rinv).T, h[None, :]])
    target = np.zeros(m.shape[0])
    target[-1] = 1.0
    u, _ = nnls(m, target, maxiter=50 * m.shape[1])
    res = m @ u - target
    if abs(res[-1]) < 1e-14:  # infeasible – cannot happen, x = 0 is feasible
        return np.zeros(e.shape[1])
    y = -res[:-1] / res[-1]
    return rinv @ (y + q.T @ rhs)


def _bertotti_b(f, b, p, alpha: float) -> dict:
    """Coefficient tables k_h(B), k_c(B), k_e(B) of P = k_h(B)·f·B^α + k_c(B)·(f·B)² + k_e(B)·(f·B)^1.5, linear
    between nodes about ``B_STEP`` apart from the lowest to the highest measured B; fitted to all points (relative
    error) with a smoothness penalty (``SMOOTH``) and the constraints k ≥ 0 and k_x(B)·B^n_x non-decreasing."""
    lo, hi = float(b.min()), float(b.max())
    inner = np.arange(math.ceil(lo / B_STEP), math.floor(hi / B_STEP) + 1) * B_STEP
    inner = inner[(inner > lo + 0.3 * B_STEP) & (inner < hi - 0.3 * B_STEP)]
    nodes = np.round(np.concatenate([[lo], inner, [hi]]), 4)  # the measured range, round values inside
    n = len(nodes)
    j = np.clip(np.searchsorted(nodes, b, side="right") - 1, 0, n - 2)
    t = (b - nodes[j]) / (nodes[j + 1] - nodes[j])
    hat = np.zeros((len(b), n))  # linear interpolation between the nodes
    hat[np.arange(len(b)), j] = 1.0 - t
    hat[np.arange(len(b)), j + 1] = t
    expo = (alpha, 2.0, 1.5)
    terms = (f * b**alpha, (f * b) ** 2, (f * b) ** 1.5)
    gmean = lambda x: float(np.exp(np.mean(np.log(x))))
    scale = [gmean(p) / gmean(x) for x in terms]  # unknowns of order 1
    a = np.hstack([hat * (x * s / p)[:, None] for x, s in zip(terms, scale, strict=True)])
    slope = np.diff(np.eye(n), axis=0) / np.diff(nodes)[:, None] * B_STEP
    d2 = np.diff(slope, axis=0)  # second differences over B (divided: the nodes at the ends are closer)
    reg = np.kron(np.eye(3), d2) if n > 2 else np.zeros((0, 3 * n))
    w = math.sqrt(SMOOTH * len(p) / max(reg.shape[0], 1))
    e = np.vstack([a, w * reg, 1e-6 * np.eye(3 * n)])  # tiny ridge: full column rank
    rhs = np.concatenate([np.ones(len(p)), np.zeros(reg.shape[0] + 3 * n)])
    # constraints: k ≥ 0 at the nodes, and d/dB (k(B)·B^m) = B^(m−1)·(Δk/h·B + m·k(B)) ≥ 0 at both ends of every
    # interval – the bracket is linear in B, so then in the whole interval
    rows = [np.eye(3 * n)]
    step = np.diff(nodes)
    for c, m in enumerate(expo):
        for i in range(n - 1):
            for at, bk in ((i, nodes[i]), (i + 1, nodes[i + 1])):
                row = np.zeros(3 * n)
                row[c * n + i + 1] += bk
                row[c * n + i] -= bk
                row[c * n + at] += m * step[i]
                rows.append(row)
    x = np.maximum(_lsi(e, rhs, np.vstack(rows)), 0.0)  # (round-off)
    tab = {"B": [round(float(v), 4) for v in nodes], "alpha": float(alpha)}
    for c, key in enumerate(("k_h", "k_c", "k_e")):
        tab[key] = [float(v) * scale[c] for v in x[c * n:(c + 1) * n]]
    return tab


def _steinmetz(f, b, p) -> dict:
    a = np.stack([np.ones_like(p), np.log(f), np.log(b)], axis=1)
    x, *_ = np.linalg.lstsq(a, np.log(p), rcond=None)
    return {"k": float(math.exp(x[0])), "a": float(x[1]), "b": float(x[2])}


def evaluate(model: str, coef: dict, b, f):
    """Specific loss [W/kg] of a fitted model at (B [T], f [Hz]) (arrays broadcast)."""
    b, f = np.asarray(b, float), np.asarray(f, float)
    if model in ("bertotti", "bertotti_classic"):
        return coef["k_h"] * f * b ** coef["alpha"] + coef["k_c"] * (f * b) ** 2 + coef["k_e"] * (f * b) ** 1.5
    if model == "bertotti_b":  # coefficients linear between the nodes, constant outside the table
        grid = np.asarray(coef["B"])
        kh, kc, ke = (np.interp(b, grid, np.asarray(coef[k])) for k in ("k_h", "k_c", "k_e"))
        return kh * f * b ** coef.get("alpha", 2.0) + kc * (f * b) ** 2 + ke * (f * b) ** 1.5
    if model == "steinmetz":
        return coef["k"] * f ** coef["a"] * b ** coef["b"]
    raise ValueError(f"Unknown loss model '{model}'.")


def fit_all(loss_data: list[dict], conductivity_ms_m: float, thickness_mm: float, density: float,
            b_max: float = 1.5) -> dict:
    """All loss models fitted to ``loss_data`` (list of ``{"f": Hz, "B": [T], "P": [W/kg]}``): the constant-coefficient
    models to the points up to ``b_max``, ``bertotti_b`` to all points; errors in the fit range and above it."""
    f, b, p = points(loss_data, b_max)
    if len(p) < 4 or len(set(f.tolist())) < 2:
        return {}
    fa, ba, pa = points(loss_data, math.inf)  # every measured point
    kc = classical_kc(conductivity_ms_m, thickness_mm, density) if conductivity_ms_m > 0 and thickness_mm > 0 else None
    fits = {"bertotti": _bertotti(f, b, p), "steinmetz": _steinmetz(f, b, p)}
    if kc is not None:
        fits["bertotti_classic"] = _bertotti(f, b, p, kc_fixed=kc)
    fits["bertotti_b"] = _bertotti_b(fa, ba, pa, fits["bertotti"]["alpha"])
    out = {}
    for name in MODELS:
        if name not in fits:
            continue
        coef = fits[name]
        top = float(ba.max()) if name == "bertotti_b" else float(b_max)
        inside = ba <= top + 1e-9
        stats = _stats(evaluate(name, coef, ba[inside], fa[inside]), pa[inside])
        rest = _stats(evaluate(name, coef, ba[~inside], fa[~inside]), pa[~inside]) if (~inside).any() else None
        out[name] = coef | {"b_max": round(top, 4), "f_range": [float(fa.min()), float(fa.max())]} | stats | {
            "rms_out": rest["rms_rel"] if rest else 0.0, "max_out": rest["max_rel"] if rest else 0.0,
            "n_out": rest["n"] if rest else 0}
    return out
