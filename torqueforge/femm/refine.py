"""Continuous refinement of the operating points of the efficiency maps.

The efficiency map first chooses every operating point among discrete candidates (iso-torque points of a fine
(I, γ) grid per field level). Where the optimum lies between them – between two field levels of an EESM, at the
voltage limit in field weakening – the choice jumps from cell to cell, and quantities such as the current angle,
the load angle or the power factor come out noisy although the losses barely differ.

Here every cell is refined on the smooth model the loss map provides: bicubic splines over (I, γ) per computed field
level and a spline along i_f (the same model the fine grids are sampled from). The torque is held exactly (the
current is solved by Newton for given γ and i_f); γ and i_f are optimised continuously by a constrained Newton
method (SQP): inside the voltage limit Newton on ∇J = 0, on the limit Newton on the optimality conditions
∇J + λ∇V = 0, V = V_max. Derivatives by central differences on the splines. A refined point replaces the discrete
one only where it stays within the voltage and current limits and is not worse.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import RectBivariateSpline, make_interp_spline

_LOSS_NAMES = ("st0", "st1", "st2", "ro0", "ro1", "ro2", "pm", "sl", "wd")


class Surrogate:
    """The loss map as smooth functions of (I, γ, i_f): flux linkages, torque and the loss integrals."""

    names = ("psi_d", "psi_q", "torque", *_LOSS_NAMES)

    def __init__(self, lm, magnet=None, sleeve=None, wedge=None, ac=None):
        self.i_f = np.asarray(lm.i_f, dtype=float)
        g = np.radians(lm.gammas)
        kx, ky = min(3, len(lm.currents) - 1), min(3, len(g) - 1)
        self.kx = kx
        s_st = lm.integrals[..., :2, :].sum(axis=3)  # stator teeth + yoke: (Nf, Ni, Ng, 3)
        s_rot = lm.integrals[..., 2, :]
        s_pm = lm.magnet_s(magnet)
        s_pm = np.zeros(lm.torque.shape) if s_pm is None else s_pm
        s_sl = lm.sleeve_losses(60.0 / lm.model.pole_pairs, sleeve)  # at f_1 = 1 Hz: P = f_1²·S
        s_wd = lm.wedge_losses(60.0 / lm.model.pole_pairs, wedge)
        self.splines = []
        # the AC losses of the stator winding (AcMapData): AC excess / f_1² per frequency column
        self.ac_names = () if ac is None else tuple(f"ac{m}" for m in range(ac.s.shape[-1]))
        self.names = (*type(self).names, *self.ac_names)
        for fi in range(len(self.i_f)):
            data = [lm.psi_d[fi], lm.psi_q[fi], lm.torque[fi], *np.moveaxis(s_st[fi], -1, 0),
                    *np.moveaxis(s_rot[fi], -1, 0), s_pm[fi], s_sl[fi], s_wd[fi],
                    *(() if ac is None else tuple(np.moveaxis(np.asarray(ac.s[fi], float), -1, 0)))]
            self.splines.append({nm: RectBivariateSpline(lm.currents, g, d, kx=kx, ky=ky)
                                 for nm, d in zip(self.names, data, strict=True)})
        self.i_hi = float(lm.currents.max())
        self.g_lo, self.g_hi = float(g.min()), float(g.max())
        self.f_lo, self.f_hi = float(self.i_f.min()), float(self.i_f.max())
        n = len(self.i_f)
        self.field = bool(lm.has_field) and n > 1
        self._basis = make_interp_spline(self.i_f, np.eye(n), k=min(3, n - 1)) if self.field else None

    def eval(self, I, g, f, names, dI: bool = False) -> dict:
        """``names`` at (I [A], γ [rad], i_f) (``dI``: their derivative with respect to I)."""
        if dI and self.kx < 2:  # linear in I (two currents): the spline has no derivative there – a difference
            h = 1e-6 * max(self.i_hi, 1.0)
            up, dn = self.eval(I + h, g, f, names), self.eval(I - h, g, f, names)
            return {nm: (up[nm] - dn[nm]) / (2 * h) for nm in names}
        I, g = np.clip(I, 0.0, self.i_hi), np.clip(g, self.g_lo, self.g_hi)
        w = self._basis(np.clip(f, self.f_lo, self.f_hi)) if self.field else None
        out = {}
        for nm in names:
            vals = [s[nm].ev(I, g, dx=1 if dI else 0) for s in self.splines]
            out[nm] = vals[0] if w is None else sum(w[:, k] * v for k, v in enumerate(vals))
        return out


class Cells:
    """The cells to refine (speed, torque) with the loss coefficients and the limits of one strategy."""

    def __init__(self, sur: Surrogate, omega, f1, torque, strategy: str, r_phase, c_field, scale_st, scale_rot,
                 c_pm, k_rotor, v_max, i_max, r_volt=None, ac=None):
        self.sur, self.omega, self.f1, self.torque, self.strategy = sur, omega, f1, torque, strategy
        self.ac = ac  # AC losses of the stator winding (AcMapData) – part of the copper loss in every objective
        self.r_v = r_phase if r_volt is None else r_volt  # resistance in the voltage equation (generator: −R)
        self.r, self.c_field, self.s_st, self.s_rot, self.c_pm, self.k_rotor = (r_phase, c_field, scale_st, scale_rot,
                                                                                 c_pm, k_rotor)
        self.v_max, self.i_max = v_max, i_max
        self.iron = strategy in ("me", "weighted")  # the objective contains the speed-dependent losses

    def current(self, g, f, I0, iters: int = 8):
        """Current that gives the cell torque at (γ, i_f): Newton from ``I0``; NaN where it is not reached."""
        I = np.clip(I0, 0.0, self.i_max)
        for _ in range(iters):
            t = self.sur.eval(I, g, f, ("torque",))["torque"]
            dt = self.sur.eval(I, g, f, ("torque",), dI=True)["torque"]
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(np.abs(dt) > 1e-12, (t - self.torque) / dt, 0.0)
            I = np.clip(I - step, 0.0, self.i_max)
        t = self.sur.eval(I, g, f, ("torque",))["torque"]
        miss = np.abs(t - self.torque) > 1e-6 * max(1.0, float(np.max(np.abs(self.torque), initial=1.0)))
        return np.where(miss, np.nan, I)

    def evaluate(self, g, f, I0):
        """(I, voltage, objective) of the operating points at (γ, i_f) with the cell torques."""
        I = self.current(g, f, I0)
        Iz = np.nan_to_num(I)
        q = self.sur.eval(Iz, g, f, ("psi_d", "psi_q", *(_LOSS_NAMES if self.iron else ()), *self.sur.ac_names))
        i_d, i_q = -Iz * np.sin(g), Iz * np.cos(g)
        v = np.hypot(self.r_v * i_d - self.omega * q["psi_q"], self.r_v * i_q + self.omega * q["psi_d"])
        p_cu, p_f = 1.5 * self.r * Iz**2, self.c_field * f**2
        if self.ac is not None:  # AC excess of the stator winding at f_1 (frequency columns, calibration)
            s_ac = np.clip(np.stack([q[nm] for nm in self.sur.ac_names], -1), 0.0, None)
            f1 = np.asarray(self.f1, float)
            p_cu = p_cu + f1**2 * np.sum(s_ac * self.ac.weights(f1), axis=-1) * self.ac.factor(f1, Iz)
        if not self.iron:
            J = p_cu + p_f
        else:
            fac = (self.f1, self.f1**2, self.f1**1.5)  # hysteresis, eddy current, excess
            s_st, s_rot = np.broadcast_to(self.s_st, (3,)), np.broadcast_to(self.s_rot, (3,))  # per component
            fe_s = sum(np.clip(q[f"st{k}"], 0.0, None) * fac[k] * s_st[k] for k in range(3))
            fe_r = (sum(np.clip(q[f"ro{k}"], 0.0, None) * fac[k] * s_rot[k] for k in range(3))
                    + (self.c_pm * np.clip(q["pm"], 0.0, None) + np.clip(q["sl"], 0.0, None)
                       + np.clip(q["wd"], 0.0, None)) * self.f1**2)
            J = p_cu + p_f + fe_s + fe_r if self.strategy == "me" else (p_cu + fe_s) + self.k_rotor * (p_f + fe_r)
        return I, v, np.where(np.isfinite(I), J, np.nan)

    def feasible(self, I, v) -> np.ndarray:
        return np.isfinite(I) & (v <= self.v_max * (1 + 1e-9)) & (I <= self.i_max * (1 + 1e-9))


def refine(cells: Cells, g0, f0, I0, iters: int = 8, h_g: float = 2e-4, h_f: float = 2e-4,
           max_dg: float = math.radians(2.0), max_df: float = 0.3):
    """Constrained Newton (SQP) for (γ, i_f) of every cell from the discrete optimum (γ0, i_f0, I0). Returns
    ``(γ, i_f, I, improved)``: the refined point where it is feasible and not worse, else the start."""
    sur = cells.sur
    n = len(g0)
    g, f = np.asarray(g0, dtype=float).copy(), np.asarray(f0, dtype=float).copy()
    I_c = np.nan_to_num(np.asarray(I0, dtype=float))
    lam = np.zeros(n)
    stencil = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
    for _ in range(iters):
        J, V = [], []
        for a, b in stencil:
            gg = np.clip(g + a * h_g, sur.g_lo, sur.g_hi)
            ff = np.clip(f + b * h_f, sur.f_lo, sur.f_hi) if sur.field else f
            _, v, j = cells.evaluate(gg, ff, I_c)
            J.append(j)
            V.append(v)
        J, V = np.array(J), np.array(V)

        def derivatives(Y):
            grad = np.stack([(Y[1] - Y[2]) / (2 * h_g), (Y[3] - Y[4]) / (2 * h_f)], -1)
            hess = np.empty((n, 2, 2))
            hess[:, 0, 0] = (Y[1] - 2 * Y[0] + Y[2]) / h_g**2
            hess[:, 1, 1] = (Y[3] - 2 * Y[0] + Y[4]) / h_f**2
            hess[:, 0, 1] = hess[:, 1, 0] = (Y[5] + Y[6] - Y[7] - Y[8]) / (4 * h_g * h_f)
            if not sur.field:  # one variable: the field current stays
                grad[:, 1] = 0.0
                hess[:, 0, 1] = hess[:, 1, 0] = 0.0
                hess[:, 1, 1] = 1.0
            return grad, hess

        gJ, HJ = derivatives(J)
        gV, HV = derivatives(V)
        ok = np.isfinite(J).all(0) & np.isfinite(V).all(0)
        gJ, HJ, gV, HV = (np.where(ok.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0.0) for x in (gJ, HJ, gV, HV))
        # inside the limit: Newton step on the objective (gradient step where it is not convex)
        det = HJ[:, 0, 0] * HJ[:, 1, 1] - HJ[:, 0, 1] ** 2
        convex = (HJ[:, 0, 0] > 0) & (det > 1e-18)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_int = -np.stack([(HJ[:, 1, 1] * gJ[:, 0] - HJ[:, 0, 1] * gJ[:, 1]) / det,
                               (HJ[:, 0, 0] * gJ[:, 1] - HJ[:, 0, 1] * gJ[:, 0]) / det], -1)
        diag = np.maximum(np.abs(np.diagonal(HJ, axis1=1, axis2=2)), 1e-9)
        d_int = np.where(convex[:, None], d_int, -gJ / diag)
        # on the limit: Newton on the KKT conditions (Hessian of the Lagrangian, linearised voltage)
        K = np.zeros((n, 3, 3))
        K[:, :2, :2] = HJ + lam[:, None, None] * HV
        K[:, :2, 2] = K[:, 2, :2] = gV
        K += np.eye(3)[None] * 1e-12
        rhs = np.concatenate([-gJ, (cells.v_max * (1 - 1e-7) - V[0])[:, None]], -1)
        sol = np.full((n, 3), np.nan)
        solvable = np.abs(np.linalg.det(K)) > 1e-30
        if solvable.any():
            sol[solvable] = np.linalg.solve(K[solvable], rhs[solvable][..., None])[..., 0]
        on_limit = (V[0] + (gV * d_int).sum(-1) > cells.v_max) | (V[0] > cells.v_max * (1 - 1e-4))
        use_kkt = on_limit & np.isfinite(sol).all(-1)
        d = np.where(use_kkt[:, None], sol[:, :2], d_int)
        lam = np.where(use_kkt, np.maximum(sol[:, 2], 0.0), 0.0)
        # trust region
        scale = np.minimum(1.0, np.minimum(max_dg / np.maximum(np.abs(d[:, 0]), 1e-15),
                                           max_df / np.maximum(np.abs(d[:, 1]), 1e-15)))
        d = np.where((ok & np.isfinite(d).all(-1))[:, None], d * scale[:, None], 0.0)
        g = np.clip(g + d[:, 0], sur.g_lo, sur.g_hi)
        if sur.field:
            f = np.clip(f + d[:, 1], sur.f_lo, sur.f_hi)
        I_new = cells.current(g, f, I_c)
        I_c = np.where(np.isfinite(I_new), I_new, I_c)
    # keep the refined point where it is feasible and not worse than the start (both on the same model)
    I1, v1, J1 = cells.evaluate(g, f, I_c)
    I0r, v0r, J0r = cells.evaluate(np.asarray(g0, dtype=float), np.asarray(f0, dtype=float),
                                   np.nan_to_num(np.asarray(I0, dtype=float)))
    start_ok = cells.feasible(I0r, v0r) & np.isfinite(J0r)
    better = cells.feasible(I1, v1) & np.isfinite(J1) & (~start_ok | (J1 <= J0r * (1 + 1e-9) + 1e-12))
    return (np.where(better, g, g0), np.where(better, f, f0), np.where(better, I1, np.where(start_ok, I0r, I0)),
            better)
