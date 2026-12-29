"""Circuit of the resolved stator conductors in the time stepping (eddy currents in the conductors, σ > 0).

Conductor j has its unknown v_j (:mod:`.fe2d`): ∂E/∂v_j = ∫_j J dA is its net current, and c·v_j its voltage per
metre (J = σ(−∂A/∂t + c·v_j)). It carries ``f_j·i_p`` of its path p (``ResolvedWinding.frac``). The path voltage
is U_p = rd·c·y_p + R_p·i_p + L_p·di_p/dt with y = Fᵀv (F_{j,p} = f_j; rd = repeats·depth – every sector holds the
same share of the path) and the end winding R_p, L_p; di/dt = c·(i − î) (BDF2 / backward Euler).

The path currents are not unknowns of the field problem. The incremental energy is extended by

    − iᵀy − ½ iᵀD i + gᵀi,   D = (R + c·L)/(rd·c),   g = L·î/rd (+ u/(rd·c) per path of a voltage-fed phase),

maximised over i subject to E·i = r (current feed: the paths of a phase add up to the phase current; voltage
feed, star: the phase currents add up to zero; delta: no constraint). Its stationarity is exactly the circuit
(equal voltage of the paths of a phase, the given voltages). The maximum φ(y) is a convex quadratic of y – the
energy stays convex in (A, v), Newton's method and its line search are unchanged – with the Hessian F·P·Fᵀ of
rank ≤ number of paths, solved with the Sherman–Morrison–Woodbury formula:

    i*(y) = P(g − y) + D⁻¹EᵀK r,   φ = ½hᵀPh + rᵀK E D⁻¹ h − ½ rᵀK r,   h = g − y,
    K = (E D⁻¹ Eᵀ)⁻¹,   P = D⁻¹ − D⁻¹ Eᵀ K E D⁻¹,   ∂φ/∂y = −i*.

Equivalent paths with current feed: one path per phase, P = 0 – the conductor currents are given (a linear term).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class PathCircuit:
    """The circuit term of one time step (``setup`` per step, then ``energy`` / ``currents`` per Newton iterate)."""

    def __init__(self, wnd, unknowns: np.ndarray, n_v: int, rd: float):
        self.wnd = wnd
        self.rd = float(rd)
        self.n_paths = wnd.n_paths
        self.F = sp.csr_matrix((wnd.frac, (np.asarray(unknowns), wnd.path)), shape=(n_v, wnd.n_paths))
        self.E_phase = wnd.path_incidence()
        self.r_end, self.l_end = wnd.end_impedance()

    def setup(self, c: float, i_hat: np.ndarray, kind: str, currents=None, voltages=None,
              connection: str = "star") -> None:
        """Step data: ``c`` (1/Δt or 3/(2Δt)), ``i_hat`` path currents of the history (BDF2 / BE), the feed."""
        n = self.n_paths
        z = self.r_end + c * self.l_end
        fixed = kind == "current" and self.wnd.lumped
        if np.any(z <= 0) and not fixed:
            raise ValueError("The circuit of the resolved conductors needs an end-winding resistance or inductance "
                             "> 0 (parallel paths 'layers' or voltage feed).")
        if fixed:
            z = np.where(z > 0, z, 1.0)  # D does not enter: P = 0, i = r
        self.c = c
        self.i_hat = np.asarray(i_hat, float)
        self.z = z
        d_inv = self.rd * c / z
        g = self.l_end * self.i_hat / self.rd
        if kind == "current":
            e = self.E_phase
            r = np.asarray(currents, float)
        else:
            g = g + self.E_phase.T @ np.asarray(voltages, float) / (self.rd * c)
            if connection == "delta":
                e = np.zeros((0, n))
                r = np.zeros(0)
            else:
                e = np.ones((1, n))
                r = np.zeros(1)
        self.g = g
        if len(r):
            ed = e * d_inv
            k = np.linalg.inv(ed @ e.T)
            p = np.diag(d_inv) - ed.T @ k @ ed
            self.i0 = p @ g + ed.T @ (k @ r)
            self._lin = ed.T @ (k @ r)  # D⁻¹EᵀK r
            self._const = -0.5 * float(r @ k @ r)
        else:
            p = np.diag(d_inv)
            self.i0 = p @ g
            self._lin = np.zeros(n)
            self._const = 0.0
        p = 0.5 * (p + p.T)
        self.P = p
        w, q = np.linalg.eigh(p)
        keep = w > 1e-12 * max(float(np.max(np.abs(d_inv))), 1e-300)
        self.Q, self.S = q[:, keep], w[keep]

    def y(self, v: np.ndarray) -> np.ndarray:
        return self.F.T @ v

    def currents(self, v: np.ndarray) -> np.ndarray:
        """Path currents i*(y) [A]."""
        return self.P @ (self.g - self.y(v)) + self._lin

    def energy(self, v: np.ndarray) -> tuple[float, np.ndarray]:
        """(φ, ∂φ/∂v)."""
        h = self.g - self.y(v)
        phi = 0.5 * float(h @ self.P @ h) + float(self._lin @ h) + self._const
        return phi, -(self.F @ (self.P @ h + self._lin))

    def low_rank(self, n_x: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(W, S) of the Hessian term W·diag(S)·Wᵀ in the unknowns [x, v] (None: rank 0)."""
        if not len(self.S):
            return None
        w = np.zeros((n_x + self.F.shape[0], len(self.S)))
        w[n_x:] = self.F @ self.Q
        return w, self.S

    def voltages(self, v: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Path voltages U_p [V] (active part + end winding)."""
        return self.rd * self.c * self.y(v) + self.z * i - self.c * self.l_end * self.i_hat

    def active_power(self, v: np.ndarray, i: np.ndarray) -> float:
        """Σ_p i_p·rd·c·y_p [W]: what the conductors take from the circuit (whole machine)."""
        return float(self.rd * self.c * (i @ self.y(v)))
