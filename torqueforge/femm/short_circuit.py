"""Three-phase short circuit (active short circuit of the inverter) of a PM machine at constant speed: the peak current
the magnets have to withstand (demagnetisation check).

With all phase voltages zero the rotor-frame equations (amplitude-invariant dq, motor convention) are

    dψ_d/dt = −R·i_d + ω·ψ_q,        dψ_q/dt = −R·i_q − ω·ψ_d

starting from the operating point before the fault. The ways to get the current:

* **flux maps** – ψ_d(i_d, i_q), ψ_q(i_d, i_q) of the FEMM flux maps (saturation, cross coupling): the equations are
  integrated in time, the currents follow from the fluxes by inverting the maps (Newton); i_q < 0 by the mirror
  symmetry of the rotor, continuous at i_q = 0 (:func:`maps_flux`). Exact where the maps cover the transient; beyond
  them the fluxes are continued linearly from the edge (not conservative: the d-axis saturates further);
* **saturated FEMM characteristics** (:func:`saturated_short_circuit`, "Automatic" without covering flux maps) –
  ψ_d(i_d) through FEMM solutions on the path of the transient (no load, the overcurrent case, the operating point
  before the fault and the peak itself, re-solved at the peak until it changes < 0.5 %), ψ_q(i_q) through q-axis
  solutions, scaled to the operating point before the fault; cross coupling only through these points;
* **linear** – ψ_d = ψ_PM + L_d·i_d, ψ_q = L_q·i_q with constant inductances (from the flux maps, the current angle
  sweep or the demagnetisation solutions themselves). Without resistance the current deviation from the steady state
  −ψ_PM/L_d runs on an ellipse: from no load i_d peaks at −2·ψ_PM/L_d after half a period, from load
      i_d,min = −ψ_PM/L_d − √((i_d0 + ψ_PM/L_d)² + (L_q/L_d·i_q0)²);
  the resistance damps it (integrated like the flux-map case). Not conservative with buried magnets: L_d at −Î is
  larger than on the way to the peak (−25 … −36 % peak current for an IPM);
* **manual** – i_d = −k·Î, i_q = 0 with a factor k given by the user.

Eddy currents in the rotor (magnets, sleeve, iron), which damp the transient, are neglected: conservative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

METHODS = {"auto": "Automatic – flux maps covering it, else saturated FEMM characteristics",
           "maps": "Flux maps (saturation)", "fem": "Saturated FEMM characteristics (re-solved at the peak)",
           "linear": "Linear (L_d, L_q, ψ_PM) – not conservative", "manual": "Manual factor k_SC·Î"}
LINEAR_NOTE = ("Linear model: constant L_d ignores the saturation of the d-axis on the way to the peak – the peak "
               "current is underestimated for buried magnets (−25 … −36 % for an IPM): not conservative. 'Automatic' "
               "takes the saturation into account.")
SAT_RTOL = 0.005  # the saturated characteristics are re-solved at the peak until it changes less than this share
SAT_MAX_ITER = 8
Q_FRACTIONS = (0.25, 0.5, 1.0)  # q-axis solutions of the saturated characteristics [·Î]


@dataclass
class ShortCircuitResult:
    method: str  # "maps" | "linear" | "manual"
    speed_rpm: float
    r_phase: float  # [Ω]
    i_d0: float  # operating point before the fault [A]
    i_q0: float
    peak_id: float  # i_d at its most negative instant (the most demagnetising current) [A]
    peak_iq: float  # i_q at that instant
    peak_abs: float  # largest |i| of the transient [A]
    steady_id: float  # steady short-circuit current (end of the transient) [A]
    steady_iq: float
    t: np.ndarray | None = None  # [s]
    i_d: np.ndarray | None = None  # [A]
    i_q: np.ndarray | None = None
    psi_pm: float = math.nan  # linear parameters used [Wb, H] (saturated characteristics: secants at the peak)
    l_d: float = math.nan
    l_q: float = math.nan
    notes: list[str] = field(default_factory=list)
    solutions: int = 0  # FEMM solutions at the peak (saturated characteristics)
    r_cold: float = math.nan  # resistance of a cold winding [Ω] (a cold winding damps less)
    cold_id: float = math.nan  # peak i_d of the same model with r_cold [A]

    @property
    def peak_current(self) -> float:
        return math.hypot(self.peak_id, self.peak_iq)

    @property
    def label(self) -> str:
        return METHODS.get(self.method, self.method)


def _invert(flux, target: tuple[float, float], guess: tuple[float, float], scale: float) -> tuple[float, float]:
    """Currents (i_d, i_q) with flux(i_d, i_q) = target (Newton with a finite-difference Jacobian, damped: a step
    that does not reduce the flux residual is halved – a full step across a kink of the fluxes could land on a far
    current and stay there)."""
    x = np.array(guess, dtype=float)
    h = 1e-4 * max(scale, 1e-9)
    f = np.array(flux(*x)) - target
    for _ in range(30):
        jd = (np.array(flux(x[0] + h, x[1])) - flux(x[0] - h, x[1])) / (2 * h)
        jq = (np.array(flux(x[0], x[1] + h)) - flux(x[0], x[1] - h)) / (2 * h)
        jac = np.column_stack([jd, jq])
        try:
            dx = np.linalg.solve(jac, f)
        except np.linalg.LinAlgError:
            break
        norm, step = np.hypot(*f), 1.0
        while True:
            x_new = x - step * dx
            f_new = np.array(flux(*x_new)) - target
            if np.hypot(*f_new) < norm or step < 1e-3:
                break
            step *= 0.5
        x, f = x_new, f_new
        if np.hypot(*(step * dx)) < 1e-9 * max(scale, 1.0):
            break
    return float(x[0]), float(x[1])


SC_PERIODS, SC_STEPS_PER_PERIOD = 3.0, 240  # duration and steps of the transient
SC_STEPS = round(SC_PERIODS * SC_STEPS_PER_PERIOD)


def simulate(flux, i0: tuple[float, float], omega: float, r_phase: float, scale: float, periods: float = SC_PERIODS,
             steps_per_period: int = SC_STEPS_PER_PERIOD, stop=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-circuit transient from the currents ``i0`` at the electrical angular speed ``omega`` (RK4 on the fluxes):
    ``(t, i_d, i_q)``. ``flux(i_d, i_q) -> (ψ_d, ψ_q)``; ``scale``: a typical current (Newton tolerances).
    ``stop(i_d, i_q, ψ)``: true ends it before this step (shorter arrays)."""
    period = 2 * math.pi / omega
    dt = period / steps_per_period
    n = round(periods * steps_per_period)
    psi = np.array(flux(*i0), dtype=float)
    cur = np.array(i0, dtype=float)

    def rate(ps, guess):
        i_d, i_q = _invert(flux, ps, guess, scale)
        return np.array([-r_phase * i_d + omega * ps[1], -r_phase * i_q - omega * ps[0]]), (i_d, i_q)

    t, i_d, i_q = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    i_d[0], i_q[0] = cur
    for k in range(n):
        k1, c1 = rate(psi, cur)
        k2, _ = rate(psi + 0.5 * dt * k1, c1)
        k3, _ = rate(psi + 0.5 * dt * k2, c1)
        k4, _ = rate(psi + dt * k3, c1)
        psi = psi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        cur = np.array(_invert(flux, psi, c1, scale))
        if stop is not None and stop(cur[0], cur[1], psi):
            return t[:k + 1], i_d[:k + 1], i_q[:k + 1]
        t[k + 1], i_d[k + 1], i_q[k + 1] = (k + 1) * dt, cur[0], cur[1]
    return t, i_d, i_q


def maps_flux(fm):
    """``(flux(i_d, i_q) -> (ψ_d, ψ_q), inside(i_d, i_q) -> bool)`` of a flux map for any current: currents beyond the
    map continued linearly from its edge with the incremental inductances there (the maps of the torque–speed estimate
    end at Î, a short circuit goes further); negative i_q (the maps cover i_q ≥ 0) by the mirror symmetry of the rotor
    about its d-axis.

    The mirror maps the rotor position θ to −θ: ψ_d(i_d, −i_q; θ) = ψ_d(i_d, i_q; −θ), ψ_q(i_d, −i_q; θ) =
    −ψ_q(i_d, i_q; −θ). A map from a single rotor position (or a mesh that is not symmetric) has ψ_q(i_d, 0) = g(i_d)
    ≠ 0, the part of the fluxes that is odd in θ. Taking that part as independent of i_q (the co-energy part i_q·g(i_d)),
    the mirror is
        ψ_q(i_d, −i_q) = 2·g(i_d) − ψ_q(i_d, i_q),      ψ_d(i_d, −i_q) = ψ_d(i_d, i_q) − 2·i_q·g′(i_d)    (i_q > 0)
    – continuous with a continuous slope at i_q = 0 and reciprocal (∂ψ_d/∂i_q = ∂ψ_q/∂i_d: no energy created). With
    g = 0 (a symmetric map, e.g. fluxes averaged over a rotation) it is the plain mirror (ψ_d even, ψ_q odd). The plain
    mirror of a map with g ≠ 0 made ψ_q jump by 2·g at i_q = 0: a step in i_q(t) where it crossed zero."""
    fd, fq = fm.interpolators()
    ev = lambda d, q: np.array([float(fd(np.array(d), np.array(q))), float(fq(np.array(d), np.array(q)))])
    h = 1e-3 * max(float(fm.max_current), 1e-9)
    if fm.kind == "polar":
        r_max = float(np.max(fm.currents))
        g0, g1 = np.radians(float(np.min(fm.gammas))), np.radians(float(np.max(fm.gammas)))
        evp = lambda r, g: ev(-r * math.sin(g), r * math.cos(g))
        u = lambda g: np.array([-math.sin(g), math.cos(g)])  # direction of the current vector at the angle γ

        def project(d, q):
            """The nearest point of the map (the sector I ≤ I_max, γ0 ≤ γ ≤ γ1): beyond its angle range the
            nearest point of the edge ray, not the point of the same amplitude (whose offset runs along the arc,
            where a linear continuation does not hold – and made the fluxes there not invertible)."""
            r, g = math.hypot(d, q), math.atan2(-d, q)
            if not g0 <= g <= g1:  # the nearer edge ray (angular distance, wrapped)
                dist = lambda e: abs((g - e + math.pi) % (2 * math.pi) - math.pi)
                e = g0 if dist(g0) <= dist(g1) else g1
                r, g = max(r * math.cos(dist(e)), 0.0), e
            r = min(r, r_max)
            return -r * math.sin(g), r * math.cos(g)

        def jacobian(pd, pq):
            """∂(ψ_d, ψ_q)/∂(i_d, i_q) at a point of the map from differences inside it only (the interpolators
            hold the fluxes constant beyond the angle range: a stencil across the edge halved the slope)."""
            r, g = math.hypot(pd, pq), min(max(math.atan2(-pd, pq), g0), g1)
            hr, hg = h, 1e-3 * (g1 - g0)

            def diff(f, x, lo, hi, step):  # central inside, one-sided at the bounds
                a, b = max(x - step, lo), min(x + step, hi)
                return (f(b) - f(a)) / (b - a)

            if r < 10 * h:  # at the origin: the radial slopes along both edge rays (γ undefined there)
                ga, gb = g0 + 0.1 * (g1 - g0), g1 - 0.1 * (g1 - g0)
                dr = [diff(lambda x, e=e: evp(x, e), r, 0.0, r_max, hr) for e in (ga, gb)]
                return np.column_stack(dr) @ np.linalg.inv(np.column_stack([u(ga), u(gb)]))
            d_r = diff(lambda x: evp(x, g), r, 0.0, r_max, hr)
            d_g = diff(lambda x: evp(r, x), g, g0, g1, hg)
            # ψ(r, γ): ∂/∂i_d = −sin γ·∂_r − cos γ/r·∂_γ,  ∂/∂i_q = cos γ·∂_r − sin γ/r·∂_γ
            s, c = math.sin(g), math.cos(g)
            return np.column_stack([-s * d_r - c / r * d_g, c * d_r - s / r * d_g])
    else:
        d_lo, d_hi, q_hi = float(np.min(fm.i_d)), float(np.max(fm.i_d)), float(np.max(fm.i_q))

        def project(d, q):
            return min(max(d, d_lo), d_hi), min(max(q, 0.0), q_hi)

        def jacobian(pd, pq):
            def diff(f, x, lo, hi):
                a, b = max(x - h, lo), min(x + h, hi)
                return (f(b) - f(a)) / (b - a)

            return np.column_stack([diff(lambda x: ev(x, pq), pd, d_lo, d_hi), diff(lambda x: ev(pd, x), pq, 0.0, q_hi)])

    def half(d, q):  # i_q ≥ 0
        pd, pq = project(d, q)
        if abs(pd - d) < 1e-12 and abs(pq - q) < 1e-12:
            return ev(d, q)
        return ev(pd, pq) + jacobian(pd, pq) @ np.array([d - pd, q - pq])

    def flux(d, q):
        if q >= 0:
            psi = half(d, q)
            return float(psi[0]), float(psi[1])
        psi, g = half(d, -q), half(d, 0.0)[1]
        dg = (half(d + h, 0.0)[1] - half(d - h, 0.0)[1]) / (2 * h)  # g′(i_d)
        return float(psi[0] + 2 * q * dg), float(2 * g - psi[1])

    def inside(d, q):
        pd, pq = project(d, q)
        return abs(pd - d) < 1e-9 * max(fm.max_current, 1.0) and abs(pq - q) < 1e-9 * max(fm.max_current, 1.0)

    return flux, inside


def lossmap_flux_map(lm):
    """The fluxes of a loss map (polar grid up to Î, highest field level) as a polar flux map for the short circuit."""
    from .fluxmap import PolarFluxMap

    return PolarFluxMap(model=lm.model, rotor_angle_mech=lm.rotor_angle_mech, current_unit=lm.current_unit,
                        currents=np.asarray(lm.currents), gammas=np.asarray(lm.gammas), psi_d=lm.psi_d[-1],
                        psi_q=lm.psi_q[-1], torque=lm.torque[-1], psi_abc=np.zeros((*lm.torque[-1].shape, 3)),
                        flux_linkage_per_turn=lm.flux_linkage_per_turn, solve_seconds=0.0, i_rated=lm.i_rated)


def corner_index(envelope: np.ndarray) -> int:
    """Index of the corner point of a torque envelope: the highest speed still at (practically) the maximum torque."""
    env = np.asarray(envelope, dtype=float)
    return int(np.flatnonzero(env >= 0.995 * np.nanmax(env))[-1])


def short_circuit_points(em, n_speed: int, n_torque: int) -> list[tuple[float, float, float, float]]:
    """Operating points ``(speed, torque, i_d, i_q)`` of an efficiency map: ``n_speed`` speeds over its range plus the
    corner point (base speed at maximum torque); at each speed the operating point on the envelope and ``n_torque``
    − 1 torques from 0 below it (the nearest cells of the map with an operating point)."""
    ns = len(em.speed_rpm)
    speeds = set(np.round(np.linspace(0, ns - 1, max(2, n_speed))).astype(int).tolist()) | {corner_index(em.envelope)}
    edge = getattr(em, "edge", None) or {}
    out = []
    for j in sorted(speeds):
        env = float(em.envelope[j])
        if not env > 0:
            continue
        valid = np.flatnonzero(np.isfinite(em.data["i_d"][:, j]) & np.isfinite(em.data["i_q"][:, j]))
        rows = []
        for f in np.linspace(0.0, 1.0, max(2, n_torque))[:-1]:
            if not len(valid):
                break
            k = int(valid[int(np.argmin(np.abs(em.torque[valid] - f * env)))])
            if k not in rows and em.torque[k] < env * (1 - 1e-6):
                rows.append(k)
        n = float(em.speed_rpm[j])
        out += [(n, float(em.torque[k]), float(em.data["i_d"][k, j]), float(em.data["i_q"][k, j])) for k in rows]
        e_d, e_q = (float(edge[k][j]) if k in edge else math.nan for k in ("i_d", "i_q"))
        if math.isfinite(e_d) and math.isfinite(e_q):  # the operating point on the envelope itself
            out.append((n, env, e_d, e_q))
        elif len(valid):
            k = int(valid[-1])
            out.append((n, float(em.torque[k]), float(em.data["i_d"][k, j]), float(em.data["i_q"][k, j])))
    return out


def flux_at(basis, linear, i_d: float, i_q: float) -> tuple[float, float]:
    """(ψ_d, ψ_q) at (i_d, i_q): from flux maps or a current angle sweep (``basis``), else the linear model."""
    fm = getattr(basis, "top", basis) if basis is not None else None
    if fm is not None and hasattr(fm, "interpolators"):
        fd, fq = fm.interpolators()
        return float(fd(np.array(i_d), np.array(i_q))), float(fq(np.array(i_d), np.array(i_q)))
    if fm is not None:  # current angle sweep
        cur, g = math.hypot(i_d, i_q), math.atan2(-i_d, i_q)
        psd, psq = fm._fluxes(np.array(cur), np.array(g))
        return float(psd), float(psq)
    psi_pm, l_d, l_q = linear
    return psi_pm + l_d * i_d, l_q * i_q


def base_speed(psi: tuple[float, float], i: tuple[float, float], r_phase: float, v_max: float,
               pole_pairs: int) -> float:
    """Speed [rpm] at which the operating point (i_d, i_q) with the fluxes (ψ_d, ψ_q) reaches the voltage limit v_max
    (phase-winding peak): v² = (R·i_d − ω·ψ_q)² + (R·i_q + ω·ψ_d)². ∞ without flux, 0 if R·|i| alone exceeds it."""
    (psd, psq), (i_d, i_q) = psi, i
    a = psd**2 + psq**2
    b = r_phase * (i_q * psd - i_d * psq)
    c = r_phase**2 * (i_d**2 + i_q**2) - v_max**2
    if c >= 0:
        return 0.0
    if a <= 1e-30:
        return math.inf
    w = (-b + math.sqrt(max(b * b - a * c, 0.0))) / a
    return w / (2 * math.pi * pole_pairs) * 60.0


def linear_flux(psi_pm: float, l_d: float, l_q: float):
    return lambda i_d, i_q: (psi_pm + l_d * i_d, l_q * i_q)


def linear_peak(psi_pm: float, l_d: float, l_q: float, i_d0: float = 0.0, i_q0: float = 0.0) -> float:
    """Most negative i_d of the undamped (R = 0) linear short circuit from (i_d0, i_q0)."""
    ss = -psi_pm / l_d
    return ss - math.hypot(i_d0 - ss, l_q / l_d * i_q0)


def _result(method, t, i_d, i_q, speed, r, i0, **kw) -> ShortCircuitResult:
    k = int(np.argmin(i_d))
    tail = slice(int(0.75 * len(t)), None)  # the last quarter: settling towards the steady short circuit
    return ShortCircuitResult(method=method, speed_rpm=speed, r_phase=r, i_d0=i0[0], i_q0=i0[1], peak_id=float(i_d[k]),
                              peak_iq=float(i_q[k]), peak_abs=float(np.hypot(i_d, i_q).max()),
                              steady_id=float(np.mean(i_d[tail])), steady_iq=float(np.mean(i_q[tail])), t=t, i_d=i_d,
                              i_q=i_q, **kw)


def _cold(res: ShortCircuitResult, flux, omega: float, scale: float, r_cold: float | None, stop=None) -> None:
    """The peak of the same model with the resistance of a cold winding."""
    if r_cold is not None and math.isfinite(r_cold) and abs(r_cold - res.r_phase) > 1e-12:
        _, i_d, _ = simulate(flux, (res.i_d0, res.i_q0), omega, r_cold, scale, stop=stop)
        res.r_cold, res.cold_id = float(r_cold), float(np.min(i_d))


def short_circuit(method: str, *, speed_rpm: float, pole_pairs: int, r_phase: float, i_rated: float,
                  prefault: tuple[float, float] = (0.0, 0.0), maps=None, linear: tuple[float, float, float] | None = None,
                  k_manual: float = 2.0, r_cold: float | None = None,
                  within: bool = False) -> ShortCircuitResult | None:
    """Peak current of a three-phase short circuit. ``method``: "maps", "linear" or "manual" (see the module);
    ``maps``: flux map (``FluxMapResult``, ``PolarFluxMap`` or ``FieldFluxMaps``); ``linear``: (ψ_PM, L_d, L_q);
    ``r_cold``: the resistance of a cold winding – the peak with it as well (``cold_id``); ``within``: None as soon as
    the current leaves the flux maps (the caller has something better than their continuation)."""
    if method == "manual":
        return ShortCircuitResult(method="manual", speed_rpm=speed_rpm, r_phase=r_phase, i_d0=prefault[0],
                                  i_q0=prefault[1], peak_id=-k_manual * i_rated, peak_iq=0.0,
                                  peak_abs=k_manual * i_rated, steady_id=math.nan, steady_iq=math.nan,
                                  notes=[f"Short-circuit peak set by hand: i_d = −{k_manual:g}·Î."])
    omega = speed_rpm / 60.0 * 2 * math.pi * pole_pairs
    if omega <= 0:
        raise ValueError("The short circuit needs a speed > 0.")
    if method == "maps":
        fm = getattr(maps, "top", maps)
        flux, inside = maps_flux(fm)
        # far beyond the map the continued fluxes may belong to no current at all (their inductances at the edge can be
        # negative): the transient ends there instead of going on with currents that do not fit
        tol = 1e-3 * max(np.hypot(*flux(0.0, 0.0)), np.hypot(*flux(*prefault)))
        lost = lambda d, q, psi: np.hypot(*(np.array(flux(d, q)) - psi)) > tol
        gone = lambda d, q: within and not inside(d, abs(q))
        if gone(*prefault):
            return None
        left = []
        t, i_d, i_q = simulate(flux, prefault, omega, r_phase, i_rated,
                               stop=lambda d, q, psi: left.append(True) or True if gone(d, q) else lost(d, q, psi))
        if left:
            return None
        res = _result("maps", t, i_d, i_q, speed_rpm, r_phase, prefault)
        if len(t) < SC_STEPS + 1:
            res.steady_id = res.steady_iq = math.nan
            res.notes.append(f"The fluxes continued beyond the maps fit no current any more after {t[-1] * 1e3:.3g} ms: "
                             "the transient ends there and has no steady short circuit.")
        _cold(res, flux, omega, i_rated, r_cold, lost)
        if not all(inside(d, abs(q)) for d, q in zip(i_d, i_q, strict=True)):
            res.notes.append(f"The short-circuit current (up to {res.peak_abs:.0f} A) leaves the flux maps (up to "
                             f"{fm.max_current:.0f} A): beyond them the fluxes are continued linearly with the "
                             "incremental inductances at the edge of the map: the peak is underestimated (not "
                             "conservative) – extend the map range k (Flux map generation) or use 'Automatic'.")
        return res
    psi_pm, l_d, l_q = linear
    if not (l_d > 0 and l_q > 0):
        raise ValueError("Linear short circuit: L_d and L_q must be positive.")
    t, i_d, i_q = simulate(linear_flux(psi_pm, l_d, l_q), prefault, omega, r_phase, i_rated)
    res = _result("linear", t, i_d, i_q, speed_rpm, r_phase, prefault, psi_pm=psi_pm, l_d=l_d, l_q=l_q)
    _cold(res, linear_flux(psi_pm, l_d, l_q), omega, i_rated, r_cold)
    res.notes.append(f"Linear model: ψ_PM = {psi_pm:.4g} Wb, L_d = {l_d * 1e3:.4g} mH, L_q = {l_q * 1e3:.4g} mH "
                     f"(undamped peak i_d = {linear_peak(psi_pm, l_d, l_q, *prefault):.0f} A).")
    res.notes.append(LINEAR_NOTE)
    return res


def linear_parameters(basis, i_rated: float) -> tuple[float, float, float]:
    """(ψ_PM, L_d, L_q) of a flux map or current angle sweep: L_d apparent at i_d = −Î, L_q at i_q = Î."""
    fm = getattr(basis, "top", basis)
    psi_pm = float(fm.psi_d0)
    if hasattr(fm, "interpolators"):
        fd, fq = fm.interpolators()
        psd = float(fd(np.array(-i_rated), np.array(0.0)))
        psq = float(fq(np.array(0.0), np.array(i_rated)))
    else:  # current angle sweep: γ = 90° (pure −i_d) and γ = 0 (pure i_q), clipped to its range
        g0, g1 = float(fm.gammas.min()), float(fm.gammas.max())
        psd = float(fm._fluxes(np.array(i_rated), np.radians(np.array(min(90.0, g1))))[0])
        psq = float(fm._fluxes(np.array(i_rated), np.radians(np.array(max(0.0, g0))))[1])
    return psi_pm, (psd - psi_pm) / -i_rated, psq / i_rated


def prefault_point(kind: str, basis, i_rated: float, current: float = 0.0, gamma_deg: float = 0.0,
                   linear: tuple[float, float, float] | None = None) -> tuple[float, float]:
    """Operating point before the fault: "noload", "mtpa" (MTPA at ``i_rated``, the drive limit Î_max in the check) or "custom" (current, γ)."""
    if kind == "noload":
        return 0.0, 0.0
    if kind == "custom":
        g = math.radians(gamma_deg)
        return -current * math.sin(g), current * math.cos(g)
    fm = getattr(basis, "top", basis) if basis is not None else None
    if fm is not None:
        p = fm.mtpa_at(i_rated)
        return float(p["i_d"]), float(p["i_q"])
    psi_pm, l_d, l_q = linear  # linear MTPA
    g = np.radians(np.linspace(0.0, 89.9, 1800))
    i_d, i_q = -i_rated * np.sin(g), i_rated * np.cos(g)
    k = int(np.argmax(psi_pm * i_q + (l_d - l_q) * i_d * i_q))
    return float(i_d[k]), float(i_q[k])


# ---------------------------------------------------------------------------------------------- saturated characteristics
def _curve(points: dict[float, float]):
    """Monotone cubic (PCHIP) through ``points`` {x: y}, continued linearly with the end slopes beyond them."""
    from scipy.interpolate import PchipInterpolator

    xs = np.array(sorted(points), dtype=float)
    ys = np.array([points[x] for x in xs], dtype=float)
    if len(xs) == 1:
        return lambda x: ys[0]
    f = PchipInterpolator(xs, ys)
    df = f.derivative()
    (x0, x1), (y0, y1), (s0, s1) = (xs[0], xs[-1]), (ys[0], ys[-1]), (float(df(xs[0])), float(df(xs[-1])))

    def ev(x):
        return y0 + s0 * (x - x0) if x < x0 else (y1 + s1 * (x - x1) if x > x1 else float(f(x)))

    return ev


def _thin(points: list[tuple[float, float]], gap: float) -> dict[float, float]:
    """The points in order of priority, a point dropped within ``gap`` of one already taken."""
    out: dict[float, float] = {}
    for x, y in points:
        if all(abs(x - k) > gap for k in out):
            out[float(x)] = float(y)
    return out


def characteristic_flux(d_points: list[tuple[float, float]], q_points: dict[float, float],
                        prefault: tuple[float, float], psi_prefault: tuple[float, float], scale: float):
    """``flux(i_d, i_q) -> (ψ_d, ψ_q)`` of the saturated characteristics: ψ_d(i_d) a monotone cubic through the FEMM
    solutions on the path of the short circuit – the operating point before the fault (its ψ_d, cross saturation
    included) and ``d_points`` [(i_d, ψ_d)] in order of priority (the latest peak first), points closer than 2 % of
    ``scale`` to a preceding one dropped; ψ_q(i_q) odd, through the q-axis solutions ``q_points`` {i_q > 0: ψ_q},
    scaled to ψ_q of the operating point before the fault (cross saturation by its i_d)."""
    pts = ([(prefault[0], psi_prefault[0])] if any(prefault) else []) + list(d_points)
    fd = _curve(_thin(pts, 0.02 * scale))
    q = {0.0: 0.0} | {float(k): float(v) for k, v in q_points.items() if k > 0}
    q |= {-k: -v for k, v in q.items() if k > 0}
    fq = _curve(q)
    k_q = psi_prefault[1] / fq(prefault[1]) if abs(prefault[1]) > 1e-6 * scale and abs(fq(prefault[1])) > 0 else 1.0
    return lambda i_d, i_q: (fd(i_d), k_q * fq(i_q))


def saturated_short_circuit(solve, *, speed_rpm: float, pole_pairs: int, r_phase: float, i_rated: float,
                            prefault: tuple[float, float], psi_prefault: tuple[float, float],
                            d_points: list[tuple[float, float]], q_points: dict[float, float],
                            rtol: float = SAT_RTOL, max_iter: int = SAT_MAX_ITER,
                            r_cold: float | None = None) -> ShortCircuitResult:
    """Short circuit with the saturated characteristics (:func:`characteristic_flux`), re-solved at the peak:
    ``solve(i_d, i_q) -> (ψ_d, ψ_q)`` is a FEMM solution at a current. The transient of the model gives a peak, the
    solution there joins the d-axis points, until the peak changes less than ``rtol``. The result's peak is the last
    solved current (the demagnetisation case), the transient that of the final model."""
    omega = speed_rpm / 60.0 * 2 * math.pi * pole_pairs
    if omega <= 0:
        raise ValueError("The short circuit needs a speed > 0.")
    peaks: list[tuple[float, float]] = []
    solved: tuple[float, float] | None = None
    change = math.inf
    for _ in range(max_iter + 1):
        flux = characteristic_flux(peaks[::-1] + list(d_points), q_points, prefault, psi_prefault, i_rated)
        t, i_d, i_q = simulate(flux, prefault, omega, r_phase, i_rated)
        k = int(np.argmin(i_d))
        new = (float(i_d[k]), float(i_q[k]))
        if solved is not None:
            change = abs(new[0] - solved[0]) / max(abs(new[0]), 1e-12)
            if change <= rtol:
                break
        if len(peaks) >= max_iter:
            break
        psi = solve(*new)
        peaks.append((new[0], float(psi[0])))
        solved = new
    res = _result("fem", t, i_d, i_q, speed_rpm, r_phase, prefault)
    res.peak_id, res.peak_iq = solved
    res.solutions = len(peaks)
    res.psi_pm = float(dict(d_points).get(0.0, math.nan))  # (no load: one of the d-axis points)
    res.l_d = (peaks[-1][1] - res.psi_pm) / solved[0] if solved[0] else math.nan
    res.l_q = flux(0.0, i_rated)[1] / i_rated
    _cold(res, flux, omega, i_rated, r_cold)
    res.notes.append(
        f"Saturated FEMM characteristics: ψ_d(i_d) through FEMM solutions on the path (no load, −k_OC·Î, the "
        f"operating point before the fault, the peak – re-solved {len(peaks)}× until it changed by "
        f"{100 * change:.2g} %), ψ_q(i_q) through q-axis solutions at {', '.join(f'{f:g}' for f in Q_FRACTIONS)}·Î "
        "scaled to the operating point; cross coupling only through these points (typically within ±2 % of a flux-map "
        "simulation covering the short circuit).")
    if change > rtol:
        res.notes.append(f"The peak did not settle within {max_iter} FEMM solutions (last change "
                         f"{100 * change:.2g} %).")
    return res

