"""Flux maps ψ_d(i_d, i_q), ψ_q(i_d, i_q) at a fixed rotor position, and everything derived from
them: MTPA trajectory, apparent inductances and the torque-speed estimate.

Conventions (rotor frame, amplitude-invariant): d-axis = centre of the first rotor pole; a current
vector of amplitude I and angle γ from the q-axis has i_d = -I sin γ, i_q = I cos γ (γ > 0: field
weakening). Torque from the fluxes: T = 1.5·p·(ψ_d·i_q - ψ_q·i_d).

Two grids in the motoring quadrant are available:

- Cartesian (``FluxMapResult``): i_d ∈ [-I_max, 0] × i_q ∈ [0, I_max]; the corner (0, 0) is the
  no-load point.
- Polar (``PolarFluxMap``): I ∈ [0, I_max] × γ ∈ [0°, 90°]; I = 0 is solved once. The grid follows
  the current circle, so it is used for the torque-speed estimate.

Between the grid points the fluxes are interpolated with bicubic splines (lower order for fewer
than four points per axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..winding import phase_voltage_limit
from .model import FemmModel


def _spline(x, y, z):
    from scipy.interpolate import RectBivariateSpline

    return RectBivariateSpline(x, y, z, kx=min(3, len(x) - 1), ky=min(3, len(y) - 1))


def grid_derivatives(x: np.ndarray, y: np.ndarray, z: np.ndarray, xe=None, ye=None) -> tuple[np.ndarray, np.ndarray]:
    """∂z/∂x and ∂z/∂y of the spline of ``z`` on the grid x × y (the interpolation of the flux maps), at the points
    (``xe``, ``ye``) – default: the grid points. ``z`` may carry more axes after the first two (positions, field levels):
    every slice gets its own spline. Differential inductances: x, y = i_d, i_q and z = ψ_d or ψ_q."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    if xe is None:
        xe, ye = np.meshgrid(x, y, indexing="ij")
    xe, ye = np.asarray(xe, float), np.asarray(ye, float)
    rest = z.shape[2:]
    flat = z.reshape(len(x), len(y), -1)
    dx = np.empty(xe.shape + (flat.shape[-1],))
    dy = np.empty_like(dx)
    for k in range(flat.shape[-1]):
        s = _spline(x, y, flat[..., k])
        dx[..., k], dy[..., k] = s.ev(xe, ye, dx=1), s.ev(xe, ye, dy=1)
    return dx.reshape(xe.shape + rest), dy.reshape(xe.shape + rest)


def theta_derivative(theta_deg: np.ndarray, z: np.ndarray, period_deg: float) -> np.ndarray:
    """∂z/∂θ_el [per rad el.] along the last axis of ``z`` (values at the positions ``theta_deg``, equally spaced over
    one period ``period_deg`` without the end point): the derivative of the periodic cubic spline through them."""
    from scipy.interpolate import CubicSpline

    theta = np.asarray(theta_deg, float)
    z = np.asarray(z, float)
    if len(theta) < 3:
        return np.zeros_like(z)
    t = np.radians(np.append(theta, theta[0] + period_deg))
    zz = np.concatenate([z, z[..., :1]], axis=-1)  # periodic: the first value again one period on
    return CubicSpline(t, zz, axis=-1, bc_type="periodic").derivative()(np.radians(theta))


def _surface(name, x, y, data, px, py, to_dq, n):
    """Spline surface of ``data`` given on the axes x × y (skipped for fewer than two points)."""
    if len(x) < 2 or len(y) < 2:
        return name, None, None, None, px, py, data
    s = _spline(x, y, data)
    xx, yy = np.meshgrid(np.linspace(x[0], x[-1], n), np.linspace(y[0], y[-1], n), indexing="ij")
    dd, qq = to_dq(xx, yy)
    return name, dd, qq, s.ev(xx, yy), px, py, data


def _l_d_at(psi_d, i_d: float, i_q: float, current: float) -> float:
    """Apparent d inductance at the operating point (i_d, i_q) with the cross coupling separated:
    L_d = (ψ_d(i_d, i_q) − ψ_d(0, i_q)) / i_d – the magnet (field) flux at the same i_q, ψ_d = ψ_PM(i_q) + L_d·i_d.
    Referring to the no-load flux ψ_d0 instead would divide the change of ψ_d by i_q (cross saturation) by i_d, which
    is near 0 at an MTPA point of a surface-magnet or field-wound machine (L_d off by a factor of 10 or negative). At
    i_d = 0 the limit, the slope ∂ψ_d/∂i_d of the interpolated fluxes (secant over 10⁻⁴·Î towards −i_d). ``psi_d``:
    ψ_d(i_d, i_q) of the map (arrays)."""
    if not current > 0:
        return math.nan
    d = float(i_d) if abs(i_d) > 1e-4 * current else -1e-4 * current
    return float((psi_d(d, float(i_q)) - psi_d(0.0, float(i_q))) / d)


class _FluxMap:
    """Quantities shared by both grids. Subclasses provide ``grid``, ``psi_d0``/``psi_q0``,
    ``torque0``, ``max_current``, ``interpolators``, ``fine_grid``, ``inductance_surfaces``,
    ``label`` and ``coverage_notes``."""

    model: FemmModel
    psi_d: np.ndarray
    psi_q: np.ndarray
    i_rated: float

    @property
    def torque_dq(self) -> np.ndarray:
        d, q = self.grid
        return 1.5 * self.model.pole_pairs * (self.psi_d * q - self.psi_q * d)

    @property
    def L_d(self) -> np.ndarray:
        """Apparent d inductance (ψ_d - ψ_d0)/i_d [H] at the grid points; NaN at i_d ≈ 0."""
        d, _ = self.grid
        out = np.full(d.shape, np.nan)
        ok = np.abs(d) > 1e-9 * max(1.0, self.max_current)
        out[ok] = (self.psi_d[ok] - self.psi_d0) / d[ok]
        return out

    @property
    def L_q(self) -> np.ndarray:
        """Apparent q inductance (ψ_q - ψ_q0)/i_q [H] at the grid points; NaN at i_q ≈ 0."""
        _, q = self.grid
        out = np.full(q.shape, np.nan)
        ok = q > 1e-9 * max(1.0, self.max_current)
        out[ok] = (self.psi_q[ok] - self.psi_q0) / q[ok]
        return out

    def differential_inductances(self, i_d=None, i_q=None) -> dict[str, np.ndarray]:
        """Differential (incremental) inductances L_dd = ∂ψ_d/∂i_d, L_dq = ∂ψ_d/∂i_q, L_qd = ∂ψ_q/∂i_d,
        L_qq = ∂ψ_q/∂i_q [H] – the derivatives of the splines the map is interpolated with – at the points (i_d, i_q),
        default the grid points. A polar map: the derivatives along Î and γ by the chain rule (i_d = −Î sin γ,
        i_q = Î cos γ); NaN at Î = 0, where the polar coordinates are singular."""
        if i_d is None:
            i_d, i_q = self.grid
        i_d, i_q = np.asarray(i_d, float), np.asarray(i_q, float)
        if self.kind == "dq":
            (ldd, ldq), (lqd, lqq) = (grid_derivatives(self.i_d, self.i_q, z, i_d, i_q)
                                      for z in (self.psi_d, self.psi_q))
            return {"L_dd": ldd, "L_dq": ldq, "L_qd": lqd, "L_qq": lqq}
        g = np.radians(self.gammas)
        amp, gam = np.hypot(i_d, i_q), np.arctan2(-i_d, i_q)
        s, c = np.sin(gam), np.cos(gam)
        out = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(amp > 1e-9 * max(1.0, self.max_current), 1.0 / amp, np.nan)
            for name, z in (("d", self.psi_d), ("q", self.psi_q)):
                d_amp, d_gam = grid_derivatives(self.currents, g, z, amp, np.clip(gam, g[0], g[-1]))
                out[f"L_{name}d"] = -s * d_amp - c * inv * d_gam  # ∂Î/∂i_d = −sin γ, ∂γ/∂i_d = −cos γ / Î
                out[f"L_{name}q"] = c * d_amp - s * inv * d_gam  # ∂Î/∂i_q = cos γ, ∂γ/∂i_q = −sin γ / Î
        return out

    @property
    def gamma_span(self) -> tuple[float, float]:
        """Current angles γ [° el.] the map covers (−90° … 90° for maps with i_d > 0, else 0° … 90°)."""
        return 0.0, 90.0

    @property
    def rotor_note(self) -> str:
        span = getattr(self, "rotor_span_el", 0.0)
        if span > 0:
            return f"Fluxes averaged over a rotation of {span:g}° el."
        return f"Fluxes from a single rotor position ({self.rotor_angle_mech:g}° mech.)."

    def polar_grid(self, i_max: float | None = None, n_current: int = 121, step_deg: float = 0.05):
        """Fluxes and torque on a fine polar grid (I ∈ [0, i_max], γ over ``gamma_span``) – 2D arrays."""
        i_max = self.i_rated if i_max is None else i_max
        g0, g1 = self.gamma_span
        ii, gg = np.meshgrid(np.linspace(0.0, i_max, n_current), np.radians(np.arange(g0, g1 + 1e-9, step_deg)),
                             indexing="ij")
        i_d, i_q = -ii * np.sin(gg), ii * np.cos(gg)
        fd, fq = self.interpolators()
        psd, psq = fd(i_d, i_q), fq(i_d, i_q)
        t = 1.5 * self.model.pole_pairs * (psd * i_q - psq * i_d)
        return ii, gg, i_d, i_q, psd, psq, t

    def mtpa(self, n_current: int = 41) -> dict[str, np.ndarray]:
        """Maximum torque per ampere trajectory for currents 0 … I_rated."""
        ii, gg, i_d, i_q, psd, psq, t = self.polar_grid(n_current=n_current)
        k = np.argmax(t, axis=1)
        r = np.arange(len(k))
        return {"current": ii[r, k], "gamma": np.degrees(gg[r, k]), "i_d": i_d[r, k], "i_q": i_q[r, k],
                "torque": t[r, k], "psi_d": psd[r, k], "psi_q": psq[r, k]}

    def mtpa_at(self, current: float) -> dict[str, float]:
        """MTPA operating point at one current amplitude (with L_d, L_q and cos φ there)."""
        g0, g1 = self.gamma_span
        g = np.radians(np.arange(g0, g1 + 1e-9, 0.05))
        i_d, i_q = -current * np.sin(g), current * np.cos(g)
        fd, fq = self.interpolators()
        psd, psq = fd(i_d, i_q), fq(i_d, i_q)
        t = 1.5 * self.model.pole_pairs * (psd * i_q - psq * i_d)
        k = int(np.argmax(t))
        ld = _l_d_at(lambda d, q: fd(np.asarray(d, dtype=float), np.asarray(q, dtype=float)), i_d[k], i_q[k], current)
        lq = (psq[k] - self.psi_q0) / i_q[k] if abs(i_q[k]) > 1e-6 * current else math.nan
        pf = math.cos(math.atan2(psd[k], -psq[k]) - math.atan2(i_q[k], i_d[k]))
        return {"current": current, "gamma": math.degrees(g[k]), "torque": float(t[k]),
                "kt": float(t[k] / current) if current else math.nan, "i_d": float(i_d[k]), "i_q": float(i_q[k]),
                "psi_d": float(psd[k]), "psi_q": float(psq[k]), "L_d": float(ld), "L_q": float(lq),
                "power_factor": pf}

    def characteristic_current(self) -> float:
        """ψ_d0 / L_d with L_d at the strongest field weakening of the map (i_d = -I_max, i_q = 0)."""
        i = self.max_current
        fd, _ = self.interpolators()
        ld = (float(fd(np.array(-i), np.array(0.0))) - self.psi_d0) / -i
        if abs(self.psi_d0) < 1e-9 or ld <= 0:
            return math.nan
        return float(self.psi_d0 / ld)


@dataclass
class FluxMapResult(_FluxMap):
    """Flux map on the Cartesian grid i_d × i_q."""

    model: FemmModel
    rotor_angle_mech: float
    current_unit: str  # "A" or "A/mm²" (current-density excitation)
    i_d: np.ndarray  # (Nd,) ascending, from -I_max to I_max, with i_d = 0
    i_q: np.ndarray  # (Nq,) ascending, from 0 to I_max
    psi_d: np.ndarray  # (Nd, Nq)
    psi_q: np.ndarray  # (Nd, Nq)
    torque: np.ndarray  # (Nd, Nq) FEMM air-gap torque at this rotor position [Nm]
    psi_abc: np.ndarray  # (Nd, Nq, 3)
    flux_linkage_per_turn: bool
    solve_seconds: float
    i_rated: float  # current amplitude of the excitation (current limit of the torque-speed estimate)
    field_current: float | None = None  # EESM: field current I_f (or J_f) of this map
    field_unit: str = ""
    rotor_span_el: float = 0.0  # 0: fixed rotor position, else averaged over this rotation [° el.]
    fields: object | None = None  # snapshots.FieldSnapshots: fields of characteristic points (Fields tab)
    # averaged over a rotation: the values at every position (None: fixed rotor position)
    theta_el: np.ndarray | None = None  # (Np,) d-axis angle from the phase-A axis of every position [° el.]
    psi_d_pos: np.ndarray | None = None  # (Nd, Nq, Np) [Wb]
    psi_q_pos: np.ndarray | None = None  # (Nd, Nq, Np) [Wb]
    torque_pos: np.ndarray | None = None  # (Nd, Nq, Np) FEMM air-gap torque [Nm]
    # a field winding (EESM, HESM; read for the simulation model): its flux linkage [Wb], the mean / at every position
    psi_f: np.ndarray | None = None  # (Nd, Nq)
    psi_f_pos: np.ndarray | None = None  # (Nd, Nq, Np)

    kind = "dq"

    @property
    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.i_d, self.i_q, indexing="ij")

    @property
    def _d0(self) -> int:
        """Index of i_d = 0."""
        return int(np.argmin(np.abs(self.i_d)))

    @property
    def psi_d0(self) -> float:
        """No-load (excitation) flux: magnets or field winding."""
        return float(self.psi_d[self._d0, 0])

    @property
    def psi_q0(self) -> float:
        return float(self.psi_q[self._d0, 0])

    @property
    def torque0(self) -> float:
        return float(self.torque[self._d0, 0])

    @property
    def max_current(self) -> float:
        return float(max(-self.i_d.min(), self.i_d.max(), self.i_q.max()))

    @property
    def gamma_span(self) -> tuple[float, float]:
        return (-90.0 if self.i_d.max() > 1e-9 * max(1.0, self.max_current) else 0.0), 90.0

    @property
    def label(self) -> str:
        return f"i_d × i_q {len(self.i_d)} × {len(self.i_q)}"

    def grid_description(self) -> str:
        return (f"{self.label} (i_d = {self.i_d.min():.4g} … {self.i_d.max():.4g} / i_q = 0 … {self.i_q.max():.4g} "
                f"{self.current_unit})")

    def interpolators(self):
        """Callables ψ_d(i_d, i_q), ψ_q(i_d, i_q) (vectorised, arguments of equal shape)."""
        sd, sq = _spline(self.i_d, self.i_q, self.psi_d), _spline(self.i_d, self.i_q, self.psi_q)
        return (lambda d, q: sd.ev(d, q)), (lambda d, q: sq.ev(d, q))

    def fine_grid(self, n: int = 41):
        return np.meshgrid(np.linspace(self.i_d.min(), self.i_d.max(), n),
                           np.linspace(self.i_q.min(), self.i_q.max(), n), indexing="ij")

    def inductance_surfaces(self, n: int = 41):
        """(name, i_d, i_q, L fine, i_d points, i_q points, L points) for L_d and L_q. The inductances
        are interpolated from the grid points (undefined at i_d = 0 resp. i_q = 0, left out):
        dividing interpolated fluxes by a small current would amplify the spline wiggles."""
        gd, gq = self.grid
        same = lambda x, y: (x, y)
        d = np.flatnonzero(np.arange(len(self.i_d)) != self._d0)  # L_d is undefined at i_d = 0
        return [_surface("L_d", self.i_d[d], self.i_q, self.L_d[d, :], gd[d, :], gq[d, :], same, n),
                _surface("L_q", self.i_d, self.i_q[1:], self.L_q[:, 1:], gd[:, 1:], gq[:, 1:], same, n)]

    def coverage_notes(self, i_max: float) -> list[str]:
        if self.i_d.min() > -i_max * (1 - 1e-9) or self.i_q.max() < i_max * (1 - 1e-9):
            return ["The flux map does not cover the full current circle: points outside are extrapolated."]
        return []


@dataclass
class PolarFluxMap(_FluxMap):
    """Flux map on the polar grid current amplitude I × current angle γ (row I = 0: no load)."""

    model: FemmModel
    rotor_angle_mech: float
    current_unit: str
    currents: np.ndarray  # (Ni,) ascending, starting at 0
    gammas: np.ndarray  # (Ng,) [deg] ascending, from the q-axis
    psi_d: np.ndarray  # (Ni, Ng)
    psi_q: np.ndarray
    torque: np.ndarray  # (Ni, Ng) FEMM air-gap torque [Nm]
    psi_abc: np.ndarray  # (Ni, Ng, 3)
    flux_linkage_per_turn: bool
    solve_seconds: float
    i_rated: float
    field_current: float | None = None
    field_unit: str = ""
    rotor_span_el: float = 0.0  # 0: fixed rotor position, else averaged over this rotation [° el.]
    fields: object | None = None  # snapshots.FieldSnapshots: fields of characteristic points (Fields tab)
    # averaged over a rotation: the values at every position (None: fixed rotor position)
    theta_el: np.ndarray | None = None  # (Np,) d-axis angle from the phase-A axis of every position [° el.]
    psi_d_pos: np.ndarray | None = None  # (Ni, Ng, Np) [Wb]
    psi_q_pos: np.ndarray | None = None  # (Ni, Ng, Np) [Wb]
    torque_pos: np.ndarray | None = None  # (Ni, Ng, Np) FEMM air-gap torque [Nm]
    # a field winding (EESM, HESM; read for the simulation model): its flux linkage [Wb], the mean / at every position
    psi_f: np.ndarray | None = None  # (Ni, Ng)
    psi_f_pos: np.ndarray | None = None  # (Ni, Ng, Np)

    kind = "polar"

    @staticmethod
    def _to_dq(i, g_rad):
        return -i * np.sin(g_rad), i * np.cos(g_rad)

    @property
    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        ii, gg = np.meshgrid(self.currents, np.radians(self.gammas), indexing="ij")
        return self._to_dq(ii, gg)

    @property
    def psi_d0(self) -> float:
        return float(self.psi_d[0, 0])

    @property
    def psi_q0(self) -> float:
        return float(self.psi_q[0, 0])

    @property
    def torque0(self) -> float:
        return float(self.torque[0, 0])

    @property
    def max_current(self) -> float:
        return float(self.currents.max())

    @property
    def gamma_span(self) -> tuple[float, float]:
        return float(self.gammas.min()), float(self.gammas.max())

    @property
    def label(self) -> str:
        return f"polar Î × γ {len(self.currents)} × {len(self.gammas)}"

    def grid_description(self) -> str:
        return (f"{self.label} (Î = 0 … {self.currents.max():.4g} {self.current_unit}, "
                f"γ = {self.gammas.min():g} … {self.gammas.max():g}°)")

    def interpolators(self):
        """Callables ψ_d(i_d, i_q), ψ_q(i_d, i_q); the polar spline is evaluated at (|i|, γ)."""
        g = np.radians(self.gammas)
        sd, sq = _spline(self.currents, g, self.psi_d), _spline(self.currents, g, self.psi_q)

        def polar(d, q):
            return np.hypot(d, q), np.clip(np.arctan2(-np.asarray(d), q), g[0], g[-1])

        return (lambda d, q: sd.ev(*polar(d, q))), (lambda d, q: sq.ev(*polar(d, q)))

    def fine_grid(self, n: int = 41):
        ii, gg = np.meshgrid(np.linspace(0.0, self.currents.max(), n),
                             np.radians(np.linspace(self.gammas.min(), self.gammas.max(), n)), indexing="ij")
        return self._to_dq(ii, gg)

    def inductance_surfaces(self, n: int = 41):
        """As ``FluxMapResult.inductance_surfaces``; left out: I = 0, γ = 0 (L_d) and γ = ±90° (L_q)."""
        gd, gq = self.grid
        g = np.radians(self.gammas)
        d = np.flatnonzero(np.abs(np.sin(g)) > 1e-9)  # i_d ≠ 0
        q = np.flatnonzero(np.cos(g) > 1e-9)  # i_q > 0
        return [_surface("L_d", self.currents[1:], g[d], self.L_d[1:][:, d], gd[1:][:, d], gq[1:][:, d], self._to_dq, n),
                _surface("L_q", self.currents[1:], g[q], self.L_q[1:][:, q], gd[1:][:, q], gq[1:][:, q], self._to_dq,
                         n)]

    def coverage_notes(self, i_max: float) -> list[str]:
        notes = []
        if self.currents.max() < i_max * (1 - 1e-9):
            notes.append("The flux map ends below Î_max: higher currents are extrapolated.")
        if self.gammas.min() > 1 or self.gammas.max() < 89:
            notes.append(f"The flux map covers γ = {self.gammas.min():g} … {self.gammas.max():g}° only.")
        return notes


@dataclass
class CurrentAngleSweep:
    """Fast basis of the torque-speed estimate: current angle γ swept at constant amplitude Î_max (``i_rated``, the
    drive limit; plus the no-load point). Below Î_max the fluxes are interpolated linearly between no load and
    Î_max."""

    model: FemmModel
    rotor_angle_mech: float
    current_unit: str
    gammas: np.ndarray  # (G,) [deg], ascending
    psi_d: np.ndarray  # (G,) at Î_max
    psi_q: np.ndarray
    torque: np.ndarray  # (G,) FEMM air-gap torque [Nm]
    psi_abc: np.ndarray  # (G, 3)
    psi_d0: float  # no load
    psi_q0: float
    torque0: float
    flux_linkage_per_turn: bool
    solve_seconds: float
    i_rated: float
    field_current: float | None = None
    field_unit: str = ""
    source: str = ""  # "": solved by FEMM; "flux maps": interpolated from the flux maps (angle_sweep_from_maps)
    fields: object | None = None  # snapshots.FieldSnapshots: fields of characteristic points (Fields tab)
    # HESM (or a field current range not starting at 0): the sweeps at every field level i_f = I_f,min … I_f,max as
    # FieldFluxMaps (this sweep is the one at the strongest excitation); the torque–speed estimate optimises i_f over
    # them. None: one level (EESM: I_f,max)
    field_levels: object | None = None

    @property
    def i_d(self) -> np.ndarray:
        return -self.i_rated * np.sin(np.radians(self.gammas))

    @property
    def i_q(self) -> np.ndarray:
        return self.i_rated * np.cos(np.radians(self.gammas))

    @property
    def torque_dq(self) -> np.ndarray:
        return 1.5 * self.model.pole_pairs * (self.psi_d * self.i_q - self.psi_q * self.i_d)

    def _fluxes(self, current, g):
        """ψ_d, ψ_q at amplitude ``current`` and angle ``g`` [rad] (arrays of equal shape)."""
        from scipy.interpolate import CubicSpline

        gs = np.radians(self.gammas)
        along = (lambda y: CubicSpline(gs, y)(g)) if len(gs) >= 4 else (lambda y: np.interp(g, gs, y))
        x = np.asarray(current) / self.i_rated
        return (self.psi_d0 + x * (along(self.psi_d) - self.psi_d0),
                self.psi_q0 + x * (along(self.psi_q) - self.psi_q0))

    def interpolators(self):
        """``(ψ_d(i_d, i_q), ψ_q(i_d, i_q))`` of the sweep (as the flux maps give them): along γ the splines of the
        swept angles, in the current linear between no load and Î_max – the same fluxes as :meth:`_fluxes` (the
        splines built once)."""
        from scipy.interpolate import CubicSpline

        gs = np.radians(self.gammas)
        along = ((lambda y: CubicSpline(gs, y)) if len(gs) >= 4
                 else (lambda y: (lambda g: np.interp(g, gs, y))))
        sd, sq = along(self.psi_d), along(self.psi_q)

        def make(spline, y0):
            def f(i_d, i_q):
                i_d, i_q = np.asarray(i_d, dtype=float), np.asarray(i_q, dtype=float)
                x = np.hypot(i_d, i_q) / self.i_rated
                return y0 + x * (spline(np.arctan2(-i_d, i_q)) - y0)
            return f

        return make(sd, self.psi_d0), make(sq, self.psi_q0)

    def polar_grid(self, i_max: float | None = None, n_current: int = 121, step_deg: float = 0.05):
        i_max = self.i_rated if i_max is None else i_max
        g0, g1 = float(self.gammas.min()), float(self.gammas.max())
        ii, gg = np.meshgrid(np.linspace(0.0, i_max, n_current),
                             np.radians(np.linspace(g0, g1, int((g1 - g0) / step_deg) + 1)), indexing="ij")
        i_d, i_q = -ii * np.sin(gg), ii * np.cos(gg)
        psd, psq = self._fluxes(ii, gg)
        t = 1.5 * self.model.pole_pairs * (psd * i_q - psq * i_d)
        return ii, gg, i_d, i_q, psd, psq, t

    def mtpa_at(self, current: float | None = None) -> dict[str, float]:
        current = self.i_rated if current is None else current
        g0, g1 = float(self.gammas.min()), float(self.gammas.max())
        g = np.radians(np.linspace(g0, g1, int((g1 - g0) / 0.05) + 1))
        i_d, i_q = -current * np.sin(g), current * np.cos(g)
        psd, psq = self._fluxes(np.full(g.shape, current), g)
        t = 1.5 * self.model.pole_pairs * (psd * i_q - psq * i_d)
        k = int(np.argmax(t))
        ld = (_l_d_at(lambda d, q: self._fluxes(np.hypot(d, q), np.arctan2(-np.asarray(d), q))[0], i_d[k], i_q[k],
                      current) if g0 <= 1e-9 else math.nan)  # needs i_d = 0 (γ = 0) in the swept range
        lq = (psq[k] - self.psi_q0) / i_q[k] if abs(i_q[k]) > 1e-6 * current else math.nan
        pf = math.cos(math.atan2(psd[k], -psq[k]) - math.atan2(i_q[k], i_d[k]))
        return {"current": current, "gamma": math.degrees(g[k]), "torque": float(t[k]),
                "kt": float(t[k] / current) if current else math.nan, "i_d": float(i_d[k]), "i_q": float(i_q[k]),
                "psi_d": float(psd[k]), "psi_q": float(psq[k]), "L_d": float(ld), "L_q": float(lq),
                "power_factor": pf}

    def coverage_notes(self, i_max: float) -> list[str]:
        notes = [("Fast method: current angle swept at Î_max only; partial-load fluxes (MTPV region) are "
                  "interpolated linearly towards no load.")]
        if self.gammas.max() < 89:
            notes.append(f"The swept angles end at γ = {self.gammas.max():g}°: deeper field weakening is not covered.")
        if self.gammas.min() > 0.5:
            notes.append(f"The swept angles start at γ = {self.gammas.min():g}°: an MTPA angle below it is not found.")
        return notes


def angle_sweep_from_maps(fm, current: float | None = None, n: int = 91) -> CurrentAngleSweep:
    """Torque and ψ_d, ψ_q over the current angle γ at ``current`` (default Î_max), interpolated from flux maps (EESM: the
    map of the highest field current) – the current angle sweep of the torque–speed estimates that use flux maps."""
    fm = getattr(fm, "top", fm)
    current = fm.i_rated if current is None else current
    g0, g1 = fm.gamma_span
    gammas = np.linspace(g0, g1, n)
    g = np.radians(gammas)
    i_d, i_q = -current * np.sin(g), current * np.cos(g)
    fd, fq = fm.interpolators()
    if fm.kind == "polar":  # the FEMM torque on the map's own axes
        torque = _spline(fm.currents, np.radians(fm.gammas), fm.torque).ev(np.full(n, current), g)
    else:
        torque = _spline(fm.i_d, fm.i_q, fm.torque).ev(i_d, i_q)
    return CurrentAngleSweep(
        model=fm.model, rotor_angle_mech=fm.rotor_angle_mech, current_unit=fm.current_unit, gammas=gammas,
        psi_d=fd(i_d, i_q), psi_q=fq(i_d, i_q), torque=torque, psi_abc=np.zeros((n, 3)), psi_d0=float(fm.psi_d0),
        psi_q0=float(fm.psi_q0), torque0=float(fm.torque0), flux_linkage_per_turn=fm.flux_linkage_per_turn,
        solve_seconds=0.0, i_rated=float(current), field_current=getattr(fm, "field_current", None),
        field_unit=getattr(fm, "field_unit", ""), source="flux maps")


def is_flux_map(basis) -> bool:
    """Whether ``basis`` (or its strongest field level ``top``) is a flux map that covers i_d and i_q – not a current
    angle sweep, which has interpolators too (the fast basis of a HESM over its field levels)."""
    top = getattr(basis, "top", basis)
    return basis is not None and hasattr(top, "interpolators") and not isinstance(top, CurrentAngleSweep)


@dataclass
class FieldFluxMaps:
    """EESM / HESM flux maps: one 2D map (polar or Cartesian) per field current level, i.e. ψ_d, ψ_q and the
    torque as functions of (i_d, i_q, i_f). Between the levels the fluxes are interpolated with splines
    along i_f, over the field current range I_f,min … I_f,max (default 0 … I_f,max; a HESM may have I_f,min < 0).
    The detailed 2D results (MTPA, inductances, …) are taken at the strongest excitation (``top``). Also the fast basis of a HESM: the current angle sweeps per field level (``maps`` of
    :class:`CurrentAngleSweep`)."""

    maps: list  # [PolarFluxMap | FluxMapResult | CurrentAngleSweep], one per level, ascending field current
    i_f: np.ndarray  # (Nf,) field current (or field current density) of each level
    field_unit: str  # "A" or "A/mm²"
    fields: object | None = None  # snapshots.FieldSnapshots (at the strongest excitation)

    @property
    def top(self):
        """Map at the strongest excitation: the level with the largest no-load ψ_d – the highest field current
        (I_f,max; equal: the higher level)."""
        k = max(range(len(self.maps)), key=lambda j: (float(self.maps[j].psi_d0), j))
        return self.maps[k]

    @property
    def kind(self) -> str:
        return self.top.kind

    @property
    def model(self) -> FemmModel:
        return self.top.model

    @property
    def rotor_angle_mech(self) -> float:
        return self.top.rotor_angle_mech

    @property
    def current_unit(self) -> str:
        return self.top.current_unit

    @property
    def i_rated(self) -> float:
        return self.top.i_rated

    @property
    def flux_linkage_per_turn(self) -> bool:
        return self.top.flux_linkage_per_turn

    @property
    def solve_seconds(self) -> float:
        return float(sum(m.solve_seconds for m in self.maps))

    @property
    def gamma_span(self) -> tuple[float, float]:
        return self.top.gamma_span

    @property
    def rotor_note(self) -> str:
        return self.top.rotor_note

    @property
    def label(self) -> str:
        return f"{self.top.label} × i_f {len(self.i_f)}"

    def grid_description(self) -> str:
        return (f"{self.top.grid_description()} × {len(self.i_f)} field levels "
                f"(i_f = {self.i_f.min():.4g} … {self.i_f.max():.4g} {self.field_unit})")

    def mtpa_at(self, current: float) -> dict[str, float]:
        """MTPA at the highest field current."""
        return self.top.mtpa_at(current)

    def field_curves(self) -> dict[str, np.ndarray]:
        """No-load flux, MTPA torque and angle at Î_max for every field level."""
        r = [m.mtpa_at(m.i_rated) for m in self.maps]
        return {"i_f": self.i_f, "psi_d0": np.array([m.psi_d0 for m in self.maps]),
                "torque": np.array([x["torque"] for x in r]), "gamma": np.array([x["gamma"] for x in r]),
                "power_factor": np.array([x["power_factor"] for x in r])}

    def polar_grids(self, i_max: float, n_levels: int = 41, n_current: int = 121, step_deg: float = 0.05):
        """Yield ``(i_f, polar grid)`` on ``n_levels`` field currents between the lowest and the highest
        level (fluxes interpolated along i_f; spline order ≤ 3)."""
        from scipy.interpolate import make_interp_spline

        grids = [m.polar_grid(i_max, n_current, step_deg) for m in self.maps]
        ii, gg, i_d, i_q = grids[0][:4]
        if len(self.maps) == 1:
            yield float(self.i_f[0]), grids[0]
            return
        k = min(3, len(self.maps) - 1)
        sd = make_interp_spline(self.i_f, np.stack([g[4] for g in grids]), k=k, axis=0)
        sq = make_interp_spline(self.i_f, np.stack([g[5] for g in grids]), k=k, axis=0)
        p = self.model.pole_pairs
        for f in np.linspace(self.i_f.min(), self.i_f.max(), n_levels):
            psd, psq = sd(f), sq(f)
            yield float(f), (ii, gg, i_d, i_q, psd, psq, 1.5 * p * (psd * i_q - psq * i_d))

    def local_fluxes(self, i_f: np.ndarray, current: np.ndarray, gamma: np.ndarray):
        """ψ_d, ψ_q on the grid i_f (F,) × points (current, gamma [rad], both (P,)): (F, P) each. Exact
        evaluation of the 2D splines of every level and the spline along i_f (no field-level grid)."""
        from scipy.interpolate import make_interp_spline

        i_d, i_q = -current * np.sin(gamma), current * np.cos(gamma)
        levels = [m.interpolators() for m in self.maps]
        psd = np.stack([fd(i_d, i_q) for fd, _ in levels])
        psq = np.stack([fq(i_d, i_q) for _, fq in levels])
        if len(self.maps) == 1:
            return np.repeat(psd, len(i_f), axis=0), np.repeat(psq, len(i_f), axis=0)
        k = min(3, len(self.maps) - 1)
        return (make_interp_spline(self.i_f, psd, k=k, axis=0)(i_f),
                make_interp_spline(self.i_f, psq, k=k, axis=0)(i_f))

    def coverage_notes(self, i_max: float) -> list[str]:
        note = (f"Field current optimised within i_f = {self.i_f.min():.4g} … {self.i_f.max():.4g} "
                f"{self.field_unit} (field copper losses not considered)"
                + (" – a negative field current also weakens the magnet flux." if self.i_f.min() < 0 else "."))
        if isinstance(self.top, CurrentAngleSweep):
            note += (f" Fast method: {len(self.i_f)} swept field levels, the fluxes between them interpolated along "
                     "i_f by splines.")
        return [*self.top.coverage_notes(i_max), note]


@dataclass
class TorqueSpeedResult:
    speed_rpm: np.ndarray
    torque: np.ndarray  # [Nm] (NaN where no operating point exists)
    power: np.ndarray  # mechanical (air-gap) power [W]
    current: np.ndarray  # amplitude [A]
    gamma: np.ndarray  # [deg]
    voltage: np.ndarray  # phase voltage amplitude [V]
    power_factor: np.ndarray
    v_max: float
    i_max: float
    r_phase: float
    base_speed: float
    base_torque: float
    max_power: float
    speed_at_max_power: float
    max_speed: float  # highest speed with positive torque (≤ requested range)
    notes: list[str] = field(default_factory=list)
    method: str = ""
    field_current: np.ndarray | None = None  # EESM: field current along the curve
    field_unit: str = ""
    connection: str = "star"  # of the phase windings: sets the voltage limit (v_max: phase-winding peak)


def _best_per_speed(ii, i_d, i_q, psd, psq, t, omega_all, r_phase, v_max):
    """Index, torque and voltage of the highest-torque point within the voltage limit at each speed.

    With v² = ω²|ψ|² + 2ωR·(i_q ψ_d − i_d ψ_q) + R²I² and i_q ψ_d − i_d ψ_q = T/(1.5p) > 0, the voltage
    of every motoring point grows with ω, so each point has a highest feasible speed ω_max. The best
    point at speed ω is the highest torque among the points with ω_max ≥ ω: a running maximum over
    the points sorted by ω_max (exact on the grid, independent of the number of speeds).
    """
    n = len(omega_all)
    best = np.zeros(n, dtype=int)
    torque = np.full(n, -np.inf)
    tp = i_q * psd - i_d * psq
    a = psd**2 + psq**2
    c = r_phase**2 * ii**2 - v_max**2 * (1 + 1e-9) ** 2
    idx = np.flatnonzero((t > 0) & (c <= 0))  # motoring points within the voltage limit at standstill
    if idx.size == 0:
        return best, torque, np.zeros(n)
    b_ = 2 * r_phase * tp[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(a[idx] > 0, (-b_ + np.sqrt(b_**2 - 4 * a[idx] * c[idx])) / (2 * a[idx]), np.inf)
    order = np.argsort(-w, kind="stable")  # highest feasible speed first
    ts = t[idx][order]
    run = np.maximum.accumulate(ts)
    rec = np.maximum.accumulate(np.where(ts >= run, np.arange(len(ts)), 0))  # position of the running max
    count = np.searchsorted(-w[order], -omega_all, side="right")  # points still feasible at each speed
    has = count > 0
    best[has] = idx[order[rec[count[has] - 1]]]
    torque[has] = t[best[has]]
    vb = np.hypot(r_phase * i_d[best] - omega_all * psq[best], r_phase * i_q[best] + omega_all * psd[best])
    return best, torque, vb

def _flux_function(fm):
    """``flux(current, gamma, i_f)`` → ψ_d, ψ_q of the torque-speed basis at points (current, γ [rad]) of equal
    shape (R, G); ``i_f`` (R,) is the field current per row (EESM field maps, else ignored)."""
    if isinstance(fm, CurrentAngleSweep):
        return lambda i, g, i_f: fm._fluxes(i, g)
    if isinstance(fm, FieldFluxMaps):
        from scipy.interpolate import make_interp_spline

        levels = [m.interpolators() for m in fm.maps]
        # weights of the levels in the spline along i_f: ψ(i_f) = Σ_l w_l(i_f)·ψ_l
        weight = (make_interp_spline(fm.i_f, np.eye(len(levels)), k=min(3, len(levels) - 1))
                  if len(levels) > 1 else (lambda f: np.ones((len(f), 1))))

        def flux(i, g, i_f):
            i_d, i_q = -i * np.sin(g), i * np.cos(g)
            w = weight(np.asarray(i_f, dtype=float))  # (R, L)
            psd = np.einsum("rl,lrg->rg", w, np.stack([fd(i_d, i_q) for fd, _ in levels]))
            psq = np.einsum("rl,lrg->rg", w, np.stack([fq(i_d, i_q) for _, fq in levels]))
            return psd, psq

        return flux
    fd, fq = fm.interpolators()
    return lambda i, g, i_f: (fd(-i * np.sin(g), i * np.cos(g)), fq(-i * np.sin(g), i * np.cos(g)))


_GOLDEN = (math.sqrt(5) - 1) / 2


def field_level_steps(i_f, per_max: int) -> int:
    """Interpolated field levels over the range of ``i_f`` (min … max) with ``per_max`` steps per I_f,max (the
    highest level): 0 … I_f,max gives per_max + 1, −I_f,max … I_f,max 2·per_max + 1."""
    i_f = np.asarray(i_f, dtype=float)
    hi, lo = float(np.nanmax(i_f)), float(np.nanmin(i_f))
    if not (hi > 0 and np.isfinite(lo)):
        return per_max + 1
    return max(2, round(per_max * (hi - lo) / hi)) + 1


def _golden_max(f, a: np.ndarray, b: np.ndarray, iterations: int) -> dict:
    """Golden-section search for the maximum of ``f(x)`` (x per row, (R,)) on [a, b] row by row; ``f`` returns
    a dict of (R,) arrays with the objective under "t". Returns the best point evaluated."""
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    rc, rd = f(c), f(d)
    for _ in range(iterations):
        left = rc["t"] >= rd["t"]  # maximum in [a, d]: d moves to c, a new c is probed (else mirrored)
        a, b = np.where(left, a, c), np.where(left, d, b)
        keep = {k: np.where(left, rc[k], rd[k]) for k in rc}
        probe = f(np.where(left, b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)))
        c, d = np.where(left, probe["x"], d), np.where(left, c, probe["x"])
        rc = {k: np.where(left, probe[k], keep[k]) for k in rc}
        rd = {k: np.where(left, keep[k], probe[k]) for k in rd}
    return {k: np.where(rc["t"] >= rd["t"], rc[k], rd[k]) for k in rc}


def _continuous_current(fm, sel: dict, torque: np.ndarray, vb: np.ndarray, omega_all: np.ndarray, r_phase: float,
                        v_max: float, i_max: float, g_range: tuple[float, float],
                        f_range: tuple[float, float, float] | None = None) -> None:
    """The grid search takes the current from fixed levels (Î/120), γ from a 0.05° grid and the EESM field
    current from 41 levels. Where the voltage limit binds, the current then stays on one level while γ rises
    to keep the voltage down, until the next lower level is better: γ runs in a saw tooth and I (i_f) in steps.
    Here all of them are continuous: at every speed and angle γ the highest current within Î and the voltage
    limit (bracketed by 11 levels, regula falsi to the limit on the basis' own splines), the best
    γ by golden section around the best of a 0.5° grid, and for EESM field maps (``f_range`` = lowest, highest
    field current, coarse level spacing) the field current by golden section within two coarse levels of the
    grid optimum, each candidate with its own best γ and current. Keeps a grid point where it is better."""
    p = fm.model.pole_pairs
    rows = np.flatnonzero(np.isfinite(torque) & (torque > 0))
    if rows.size == 0:
        return
    flux = _flux_function(fm)
    lim = (v_max * (1 + 1e-9)) ** 2
    g_lo, g_hi = g_range

    def at(i, g, f, w):
        psd, psq = flux(i, g, f)
        i_d, i_q = -i * np.sin(g), i * np.cos(g)
        return (r_phase * i_d - w * psq) ** 2 + (r_phase * i_q + w * psd) ** 2, psd, psq, i_d, i_q

    levels = np.linspace(0.0, i_max, 11)

    def point(g, f, w, iterations=12):
        """Highest feasible current at the angles ``g`` (R, G), field currents ``f`` (R,) and speeds ``w`` (R, 1);
        torque −inf where no current fits under the voltage limit. Along γ the voltage is convex in I, so the
        feasible currents form one interval: its upper end lies above the highest feasible of 11 levels. If no
        level is feasible (strong excitation at high speed: a narrow interval around the voltage minimum), the
        minimum is found first by golden section. Then regula falsi to the limit."""
        v2 = lambda i: at(i, g, f, w)[0] - lim
        n_r, n_g, n_l = *g.shape, len(levels)
        scan = (at(np.broadcast_to(levels, (n_r, n_g, n_l)).reshape(n_r, -1), np.repeat(g, n_l, axis=1), f, w)[0]
                .reshape(n_r, n_g, n_l) - lim)
        feas = scan <= 0
        k = np.where(feas.any(axis=2), n_l - 1 - np.argmax(feas[:, :, ::-1], axis=2), -1)  # highest feasible level
        kk = np.clip(k, 0, n_l - 2)[..., None]
        lo, hi = levels[kk[..., 0]], levels[kk[..., 0] + 1]
        flo = np.take_along_axis(scan, kk, axis=2)[..., 0]
        fhi = np.take_along_axis(scan, kk + 1, axis=2)[..., 0]
        need = k < 0
        if need.any():  # minimum of the voltage along I (to 0.1 % of Î: a start for the regula falsi)
            a, b = np.zeros(g.shape), np.full(g.shape, i_max)
            c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
            fc, fd = v2(c), v2(d)
            for _ in range(14):
                left = fc <= fd
                a, b = np.where(left, a, c), np.where(left, d, b)
                x = np.where(left, b - _GOLDEN * (b - a), a + _GOLDEN * (b - a))
                fx = v2(x)
                c, d, fc, fd = (np.where(left, x, d), np.where(left, c, x), np.where(left, fx, fd),
                                np.where(left, fc, fx))
            lo, flo = np.where(need, np.where(fc <= fd, c, d), lo), np.where(need, np.minimum(fc, fd), flo)
            hi, fhi = np.where(need, i_max, hi), np.where(need, scan[..., -1], fhi)
        none = need & (flo > 0)
        side = np.zeros(g.shape)
        for _ in range(iterations):  # Illinois: regula falsi that halves a stale end; lo stays feasible
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(fhi > flo, (lo * fhi - hi * flo) / (fhi - flo), lo)
            fx = v2(x)
            ok = fx <= 0
            lo, flo = np.where(ok, x, lo), np.where(ok, fx, flo)
            hi, fhi = np.where(ok, hi, x), np.where(ok, fhi, fx)
            fhi = np.where(ok & (side > 0), 0.5 * fhi, fhi)
            flo = np.where(~ok & (side < 0), 0.5 * flo, flo)
            side = np.where(ok, 1.0, -1.0)
        i = np.where(k == n_l - 1, i_max, lo)
        v2_i, psd, psq, i_d, i_q = at(i, g, f, w)
        t = np.where(none | (v2_i > lim), -np.inf, 1.5 * p * (psd * i_q - psq * i_d))
        return {"ii": i, "gg": g, "i_d": i_d, "i_q": i_q, "psd": psd, "psq": psq, "t": t, "v": np.sqrt(v2_i)}

    def best_gamma(f, w, center=None, iterations=12):
        """Best point at the field currents ``f`` (R,) and speeds ``w`` (R, 1): γ by golden section within ±4°
        of ``center`` or, without one, within ±0.5° of the best of a 0.5° grid over the whole range."""
        if center is None:
            n = max(2, round(np.degrees(g_hi - g_lo) / 0.5) + 1)
            grid = np.broadcast_to(np.linspace(g_lo, g_hi, n), (len(f), n))
            center, half = grid[np.arange(len(f)), np.argmax(point(grid, f, w, 5)["t"], axis=1)], math.radians(0.5)
        else:
            half = math.radians(4.0)

        def at_gamma(g):
            res = {k: v[:, 0] for k, v in point(g[:, None], f, w, iterations).items()}
            return res | {"x": g, "i_f": f}

        # γ to ~1e-5°: at the corner of current and voltage limit the torque changes fast with γ, and the field
        # current search compares torques that differ only in the 6th digit
        n_golden = 24 if half < math.radians(1.0) else 30
        return _golden_max(at_gamma, np.clip(center - half, g_lo, g_hi), np.clip(center + half, g_lo, g_hi), n_golden)

    w = omega_all[rows][:, None]
    res = best_gamma(sel["i_f"][rows], w)
    if f_range is not None:  # field current: golden section where the voltage limits (else full field)
        f_lo, f_hi, df = f_range
        sub = np.flatnonzero(res["v"] >= v_max * (1 - 1e-6))
        f0 = sel["i_f"][rows[sub]]
        edge = np.flatnonzero((f0 >= f_hi - 1e-9 * max(abs(f_hi), 1.0)) | (f0 <= f_lo + 1e-9 * max(abs(f_hi), 1.0)))
        if edge.size:  # at a bound of the field current: searched only if a step inwards gains torque
            step = np.where(f0[edge] >= f_hi - 1e-9 * max(abs(f_hi), 1.0), -df / 50, df / 50)
            probe = best_gamma(f0[edge] + step, w[sub[edge]], res["gg"][sub[edge]])
            sub = np.delete(sub, edge[probe["t"] <= res["t"][sub[edge]]])
        if sub.size:
            f0, g_sub = sel["i_f"][rows[sub]], res["gg"][sub]
            cand = _golden_max(lambda f: best_gamma(f, w[sub], g_sub) | {"x": f},
                               np.clip(f0 - 2 * df, f_lo, f_hi), np.clip(f0 + 2 * df, f_lo, f_hi), 11)
            better = cand["t"] >= res["t"][sub]
            for k in res:
                res[k][sub[better]] = cand[k][better]
    better = res["t"] >= torque[rows] - 1e-9 * np.abs(torque[rows])
    j = rows[better]
    torque[j], vb[j] = res["t"][better], res["v"][better]
    for name in ("ii", "gg", "i_d", "i_q", "psd", "psq", "i_f"):
        sel[name][j] = res[name][better]


def _id_zero_column(grid):
    """The γ = 0 column of a fine polar grid as the constant-flux operating line: i_d = 0 exactly, i_q = I."""
    ii, gg, _i_d, _i_q, psd, psq, t = grid
    k = int(np.argmin(np.abs(gg[0])))
    col = lambda a: a[:, k:k + 1]
    ii0 = col(ii)
    return ii0, np.zeros_like(ii0), np.zeros_like(ii0), ii0.copy(), col(psd), col(psq), col(t)


def torque_speed(fm: FluxMapResult | PolarFluxMap | FieldFluxMaps | CurrentAngleSweep, u_dc: float,
                 r_phase: float = 0.0, n_max: float = 10000.0, n_points: int = 301,
                 connection: str = "star", strategy: str = "mtpa") -> TorqueSpeedResult:
    """Maximum torque over speed within the current limit Î_max (the drive limit: the reference current ``i_rated``
    of the flux data, the excitation amplitude of a phase winding) and the voltage limit (SVPWM: phase-winding amplitude U_dc/√3 in star, U_dc in delta).

    The flux map (accurate) or the constant-current angle sweep (fast) is evaluated on a fine polar
    grid inside the current circle; at each speed the point with the highest torque whose voltage
    |R·i + jω·ψ| stays within the limit is chosen. MTPA, field weakening and MTPV follow from this
    search; no regime is prescribed. EESM flux maps over several field currents add i_f as a third
    free variable (I_f,min … I_f,max, default 0 … I_f,max; a HESM may have I_f,min < 0 – also the fast method of a
    HESM, from its sweeps per field level, ``CurrentAngleSweep.field_levels``). The grid optimum is then refined with continuous
    current, γ and i_f (``_continuous_current``), so the curves have no steps of the grid.

    ``strategy="cf"``: constant flux – i_d = 0 is kept (γ = 0, no field weakening); above base speed the current
    falls so that the voltage stays at its limit.
    """
    if strategy not in ("mtpa", "cf"):
        raise ValueError(f"Unknown torque–speed strategy '{strategy}' (mtpa or cf).")
    cf = strategy == "cf"
    if fm.current_unit != "A":
        raise ValueError("The torque-speed estimate needs 'Turns & phase current' excitation (absolute fluxes).")
    p = fm.model.pole_pairs
    v_max = phase_voltage_limit(u_dc, connection)
    i_max = fm.i_rated
    speed = np.linspace(0.0, n_max, n_points)
    omega_all = speed / 60 * 2 * math.pi * p
    # fast method of a HESM (or a range not starting at 0): the sweeps of every field level are the basis
    levels = getattr(fm, "field_levels", None) if isinstance(fm, CurrentAngleSweep) else None
    basis = levels if levels is not None else fm
    # 41 levels over 0 … I_f,max; another range I_f,min … I_f,max with the same step (−I_f,max … I_f,max: 81)
    n_levels = field_level_steps(basis.i_f, 40) if isinstance(basis, FieldFluxMaps) else 41
    if isinstance(basis, FieldFluxMaps):
        candidates = basis.polar_grids(i_max, n_levels)
        field_unit = basis.field_unit
    else:
        candidates = [(fm.field_current, fm.polar_grid(i_max))]
        field_unit = fm.field_unit

    names = ("ii", "gg", "i_d", "i_q", "psd", "psq")
    sel = {k: np.full(len(speed), np.nan) for k in (*names, "i_f")}
    torque = np.full(len(speed), -np.inf)
    vb = np.zeros(len(speed))
    g_range = (math.inf, -math.inf)  # angles of the polar grid [rad]
    for i_f, grid in candidates:
        g_lo, g_hi = float(grid[1].min()), float(grid[1].max())
        if cf:
            if g_lo > 1e-9 or g_hi < -1e-9:
                raise ValueError(f"Constant flux needs γ = 0 (i_d = 0); the basis covers γ = {math.degrees(g_lo):g} … "
                                 f"{math.degrees(g_hi):g}° only.")
            grid = _id_zero_column(grid)
        g_range = (0.0, 0.0) if cf else (min(g_range[0], g_lo), max(g_range[1], g_hi))
        arrays = [a.ravel() for a in grid]
        b, tq, v = _best_per_speed(arrays[0], *arrays[2:], omega_all, r_phase, v_max)
        better = tq > torque
        torque[better], vb[better] = tq[better], v[better]
        for name, arr in zip(names, arrays[:6], strict=True):
            sel[name][better] = arr[b[better]]
        sel["i_f"][better] = np.nan if i_f is None else i_f
    f_range = None
    if isinstance(basis, FieldFluxMaps) and len(basis.maps) > 1:  # continuous field current instead of 41 levels
        f_lo, f_hi = float(basis.i_f.min()), float(basis.i_f.max())
        f_range = (f_lo, f_hi, (f_hi - f_lo) / (n_levels - 1))
    _continuous_current(basis, sel, torque, vb, omega_all, r_phase, v_max, i_max, g_range, f_range)
    ok = np.isfinite(torque) & (torque > 0)
    torque = np.where(ok, torque, np.nan)
    pick = lambda name: np.where(ok, sel[name], np.nan)
    v_d = r_phase * sel["i_d"] - omega_all * sel["psq"]
    v_q = r_phase * sel["i_q"] + omega_all * sel["psd"]
    pf = np.cos(np.arctan2(v_q, v_d) - np.arctan2(sel["i_q"], sel["i_d"]))
    power = torque * speed / 60 * 2 * math.pi

    base = math.nan
    if ok[0]:  # speed at which the MTPA point (zero-speed optimum) reaches the voltage limit
        psd0, psq0, id0, iq0, i0 = (sel[k][0] for k in ("psd", "psq", "i_d", "i_q", "ii"))
        a_ = psd0**2 + psq0**2
        b_ = 2 * r_phase * (iq0 * psd0 - id0 * psq0)
        c_ = r_phase**2 * i0**2 - v_max**2
        base = (-b_ + math.sqrt(max(b_**2 - 4 * a_ * c_, 0.0))) / (2 * a_) / (2 * math.pi * p) * 60
    k_pmax = int(np.nanargmax(power)) if ok.any() else 0
    notes = basis.coverage_notes(i_max)
    if cf:
        notes.insert(0, "Constant flux: i_d = 0 at every speed (no field weakening) – above base speed the current "
                        "drops to stay within the voltage limit.")
    if isinstance(fm, CurrentAngleSweep) and fm.field_current is not None and levels is None:
        notes.append(f"Field current kept at its maximum I_f = {fm.field_current:.4g} {fm.field_unit}.")
    if r_phase == 0:
        notes.append("Phase resistance neglected (R_s = 0).")
    rotor = (fm.rotor_note if hasattr(fm, "rotor_note")
             else f"Fluxes from a single rotor position ({fm.rotor_angle_mech:g}° mech.).")
    # the R_s·I drop enters the voltage limit; the iron and eddy-current losses do not
    losses = ("R_s·I drop included, iron and magnet losses neglected" if r_phase > 0
              else "losses neglected")
    notes.append(f"{rotor} 2D model without end-winding leakage; voltage = fundamental only, {losses}.")
    has_field = isinstance(basis, FieldFluxMaps) or fm.field_current is not None
    fast = (f"fast – current angle sweep at Î_max ({len(fm.gammas)} angles"
            + (f" × {len(levels.i_f)} field levels" if levels is not None else "") + ")"
            if isinstance(fm, CurrentAngleSweep) else "")
    return TorqueSpeedResult(
        speed_rpm=speed, torque=torque, power=power, current=pick("ii"), gamma=np.degrees(pick("gg")),
        voltage=np.where(ok, vb, np.nan), power_factor=np.where(ok, pf, np.nan), v_max=v_max, i_max=i_max,
        r_phase=r_phase, base_speed=float(base), base_torque=float(torque[0]) if ok[0] else math.nan,
        max_power=float(power[k_pmax]) if ok.any() else math.nan,
        speed_at_max_power=float(speed[k_pmax]) if ok.any() else math.nan,
        max_speed=float(speed[np.flatnonzero(ok)[-1]]) if ok.any() else 0.0,
        notes=notes,
        connection=connection,
        method=(fast if isinstance(fm, CurrentAngleSweep) else f"flux maps ({fm.label})")
        + (", constant flux (i_d = 0)" if cf else ""),
        field_current=pick("i_f") if has_field else None,
        field_unit=field_unit,
    )