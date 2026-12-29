"""Time stepping of the 2D machine model: rotor at constant speed, current or voltage feed, eddy currents.

Per time step t_n the rotor is at φ_n = φ_0 + n·Δφ (mechanical) and the incremental energy of :mod:`.fe2d` is
minimised by Newton's method (warm start from the previous step, step length halved while the energy rises). The
first step after the magnetostatic start solution is backward Euler, the following ones BDF2 (second order,
L-stable).

**Current feed** (as the multistatic rotation): i_k(t) = Î·cos(φ_i + p·(φ − φ_0) − k·120°), the coil sides carry
J = N·i/(a·A_side) (turns) or the current density of the Operating Point.

**Voltage feed** (turns excitation): the phase currents are unknowns of the circuit

    u_k = R·i_k + dψ_k/dt + L_end·di_k/dt,      i = C·ξ   (star: i_a + i_b + i_c = 0; delta: C = 1),

with ψ = repeats·depth·Qᵀ·A. Eliminating ξ adds the convex term (c·rd/(2(R + c·L)))·yᵀPy − yᵀCG⁻¹b/(R + c·L)
(y = QᵀA, P = C·G⁻¹·Cᵀ, G = CᵀC, b = Cᵀ(u + c·ψ̂ + c·L·î)) to the energy: its Hessian is the sparse field matrix
plus a matrix of rank ≤ 3, solved exactly with the Sherman–Morrison–Woodbury formula (no dense coil block).

The result of a run is one record per time step (torque, ψ, currents, voltages, eddy-current power) and the full
fields of the output positions of the last (steady-state) period.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from torqueforge.waveform import waveform_of

from .fe2d import MU0, Assembler, SymmetricSolver
from .machine import KINDS, MM, Machine

PHASE_SHIFT = np.array([0.0, 120.0, 240.0])


@dataclass
class Feed:
    """Excitation of the stator winding."""

    kind: str = "current"  # "current" | "voltage"
    scale: float = 1.0  # of the Operating Point current amplitude (current feed; 0: open circuit)
    voltage_peak: float = 0.0  # phase voltage amplitude [V] (voltage feed)
    voltage_angle_deg: float = 0.0  # of the phase-A voltage relative to the phase-A current reference [° el.]
    r_phase: float = 0.0  # phase resistance [Ω]
    l_end: float = 0.0  # end-winding (leakage) inductance per phase [H]
    connection: str = "star"


@dataclass
class StepRecord:
    t: float
    rotor_angle: float  # [deg mech.]
    torque: float
    psi: np.ndarray  # (3,) [Wb]
    psi_field: float
    currents: np.ndarray  # (3,) [A] or [A/mm²]
    voltages: np.ndarray  # (3,) [V] (current feed: the voltage R·i + dψ/dt + L·di/dt the currents need)
    dpsi_dt: np.ndarray  # (3,) [V]
    eddy_power: np.ndarray  # (len(KINDS),) [W] whole machine
    newton: int
    paths: np.ndarray | None = None  # path currents [A] (resolved conductors with eddy currents)
    p_in: float = math.nan  # power the resolved conductors take from the circuit [W] (whole machine)


@dataclass
class OutputStep:
    """Full fields of one output position (float32 per element, element frame)."""

    a_nodes: np.ndarray
    b_vec: np.ndarray
    a_el: np.ndarray
    h_vec: np.ndarray
    mu: np.ndarray
    j_el: np.ndarray  # source + eddy current density [A/mm²]


@dataclass
class PeriodData:
    records: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    j_cond: list = field(default_factory=list)  # eddy current density per conductor element and time step [A/m²]
    p_cond: np.ndarray | None = None  # summed dissipation per conductor element ∫J²/σ dA [W/m] (sum over steps)
    probe: list = field(default_factory=list)  # A [Wb/m] at ``Simulator.probe`` nodes per time step (float64)
    states: list = field(default_factory=list)  # full A per time step (``Simulator.keep_states``)


class Simulator:
    """Time stepping of a :class:`Machine` with its conductors."""

    def __init__(self, mach: Machine, cond, *, speed_rpm: float, step_deg: float, feed: Feed,
                 newton_tol: float = 1e-11, newton_maxit: int = 40, prefer_pardiso: bool = True,
                 copper_unknowns: np.ndarray | None = None, source_override: Callable[[int], np.ndarray] | None = None,
                 probe: np.ndarray | None = None, warm: list | None = None, keep_states: bool = False):
        """``copper_unknowns``: conductor unknown of every resolved stator conductor (eddy currents in the
        conductors, the circuit of :mod:`.circuit`). ``source_override(n)``: nodal load of the stator currents at
        step n instead of the coil currents (resolved conductors without σ, :mod:`.ac_losses`). ``probe``: nodes
        whose A is kept for every time step. ``warm``: A of an earlier run per step (index n mod its length) – the
        Newton start of step n instead of the previous step (same result, fewer iterations). ``keep_states``: the
        full A of every step of the period is kept (``PeriodData.states``)."""
        if speed_rpm <= 0:
            raise ValueError("The transient solver needs a speed > 0 (Operating Point tab).")
        self.mach, self.cond, self.feed = mach, cond, feed
        self.model = mach.model
        self.asm = Assembler(mach.geo, mach.mats, cond)
        self.step_deg = float(step_deg)
        self.omega = speed_rpm / 60.0 * 2 * math.pi  # [rad/s] mechanical
        self.dt = math.radians(self.step_deg) / self.omega
        self.p = self.model.pole_pairs
        exc = self.model.excitation
        self.turns_mode = exc.get("mode", "turns_current") == "turns_current"
        self.phi0 = float(exc.get("phase_angle", 0.0))
        self.amplitude = float(exc["current_peak"] if self.turns_mode else exc["J_peak"])
        self.j_outer = float(exc.get("J_peak_outer", 0.0))
        self.current_unit = "A" if self.turns_mode else "A/mm²"
        # the current waveform of the single operating point (None: sinusoidal, torqueforge.waveform)
        self.wave = waveform_of(exc.get("waveform"))
        self.rd = mach.repeats * mach.depth_m
        self.newton_tol, self.newton_maxit = newton_tol, newton_maxit
        self.prefer_pardiso = prefer_pardiso
        fe = self.model.field_excitation
        self.field_current = float(fe["value"]) if fe and fe.get("unit") == "A" else None
        coils = mach.coils
        tri = mach.tri
        self.coil_el = np.flatnonzero(coils.phase >= 0)
        f_field = mach.geo.area * coils.field_j / 3.0
        self.f_field = np.bincount(tri.ravel(), weights=np.repeat(f_field, 3), minlength=mach.n_nodes)
        if feed.connection == "delta":
            self.C = np.eye(3)
        else:
            self.C = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        self.G_inv = np.linalg.inv(self.C.T @ self.C)
        # state
        self.n = 0
        self.a_hist: list[np.ndarray] = []  # [A_n, A_{n−1}] (full nodal vectors)
        self.i_hist: list[np.ndarray] = []
        self.psi_hist: list[np.ndarray] = []
        self.v = np.zeros(cond.n_unknowns)
        self.levels = 0  # time levels computed by time stepping (BDF2 needs two)
        self.e_ref = None
        self.band_el = np.concatenate([np.r_[b.rotor_strip, b.stator_strip] for b in mach.bands])
        self.newton_total = 0
        self.solve_seconds = 0.0
        self.pc = None
        if copper_unknowns is not None and len(copper_unknowns):
            from .circuit import PathCircuit

            self.pc = PathCircuit(mach.winding, copper_unknowns, cond.n_unknowns, self.rd)
        self.ip_hist: list[np.ndarray] = []
        self.source_override = source_override
        self.probe = None if probe is None else np.asarray(probe, dtype=np.int64)
        self.warm = warm if warm else None
        self.keep_states = keep_states

    # ------------------------------------------------------------------------------------------ excitation
    def rotor_angle(self, n: int) -> float:
        return self.model.rotor_angle_deg + n * self.step_deg

    def phase_el(self, n: int) -> float:
        """Electrical phase of the current reference at step n [deg]."""
        return self.phi0 + n * self.step_deg * self.p

    def given_currents(self, n: int) -> np.ndarray:
        if self.wave is not None:
            return self.feed.scale * self.amplitude * np.asarray(self.wave.factors(self.phase_el(n)))
        return self.feed.scale * self.amplitude * np.cos(np.radians(self.phase_el(n) - PHASE_SHIFT))

    def given_voltages(self, n: int) -> np.ndarray:
        f = self.feed
        return f.voltage_peak * np.cos(np.radians(self.phase_el(n) + f.voltage_angle_deg - PHASE_SHIFT))

    def coil_j(self, currents: np.ndarray) -> np.ndarray:
        """Source current density per element [A/m²] for the phase currents (or densities) ``currents``."""
        c = self.mach.coils
        j = np.zeros(self.mach.n_elements)
        e = self.coil_el
        ph = c.phase[e]
        if self.turns_mode:
            turns = c.turns[e] if c.turns is not None else self.model.turns_per_side
            j[e] = c.sign[e] * turns * currents[ph] / (self.model.parallel_paths * c.area_m2[e])
        else:
            peak = np.where(c.outer[e], self.j_outer / max(self.amplitude, 1e-300), 1.0)
            j[e] = c.sign[e] * currents[ph] * peak * 1e6
        return j

    def load(self, j_el: np.ndarray) -> np.ndarray:
        w = self.mach.geo.area * j_el / 3.0
        return np.bincount(self.mach.tri.ravel(), weights=np.repeat(w, 3), minlength=self.mach.n_nodes)

    def source(self, n: int, currents: np.ndarray, *, start: bool = False) -> np.ndarray:
        """Nodal load of the stator and field currents at step n: the override, else the coil currents (resolved
        conductors with eddy currents: none after the start – their currents enter through the circuit)."""
        if self.source_override is not None:
            return self.source_override(n) + self.f_field
        if self.pc is not None and not start:
            return self.f_field
        return self.load(self.coil_j(currents)) + self.f_field

    def paths_of(self, phase_currents: np.ndarray) -> np.ndarray:
        """Path currents of equally shared phase currents (start of the transient)."""
        w = self.mach.winding
        if w is None:
            return np.zeros(0)
        share = 1.0 if w.lumped else 1.0 / w.parallel_paths
        return np.asarray(phase_currents, float)[w.path_phase] * share

    # ------------------------------------------------------------------------------------------ evaluation
    def psi(self, a_full: np.ndarray) -> np.ndarray:
        return self.rd * (self.mach.coils.q_psi.T @ a_full)

    def psi_field(self, a_full: np.ndarray) -> float:
        fp = self.mach.coils.field_psi
        return float("nan") if fp is None else float(self.rd * (fp @ a_full))

    def torque(self, a_full: np.ndarray) -> float:
        """Arkkio torque over the AGE bands (both strips; B_r·B_θ·r is invariant under the rotation of the rotor
        frame): T = repeats·depth/(μ0 (r_o − r_i)) ∫ r B_r B_θ dA, 3-point rule per triangle."""
        mach = self.mach
        total = 0.0
        for band in mach.bands:
            el = np.r_[band.rotor_strip, band.stator_strip]
            tri = mach.tri[el]
            b = mach.geo.b_vectors(a_full[tri], el)
            p = mach.geo.nodes[tri]
            mids = 0.5 * (p + np.roll(p, -1, axis=1))  # edge midpoints (exact for quadratics)
            x, y = mids[..., 0], mids[..., 1]
            bx, by = b[:, 0:1], b[:, 1:2]
            integrand = (bx * x + by * y) * (-bx * y + by * x) / np.hypot(x, y)
            val = float(np.sum(mach.geo.area[el] * integrand.sum(axis=1) / 3.0))
            sign = 1.0 if band.rotor_inside else -1.0
            total += sign * val / (MU0 * (band.r_out - band.r_in) * MM)
        return mach.repeats * mach.depth_m * total

    # ------------------------------------------------------------------------------------------ Newton
    def _solve(self, n: int, c: float, a_hat, f_source, a_start, v_start, circuit=None, pc=None):
        """Minimise the incremental energy of step n. ``circuit``: (b, factor) of the voltage feed, else None;
        ``pc``: the :class:`~.circuit.PathCircuit` of resolved conductors. Returns (A_full, v, ξ or None, steps)."""
        mach, asm = self.mach, self.asm
        dm = mach.dofs_at(self.rotor_angle(n))
        x = dm.restrict(a_start)
        n_v = self.cond.n_unknowns if c > 0 else 0
        v = v_start.copy() if n_v else np.zeros(0)
        z = np.concatenate([x, v])
        n_x = dm.n
        w_mat = s_mat = None
        q_red = None
        if circuit is not None:
            q_red = np.zeros((n_x, 3))
            free = np.flatnonzero(dm.dof >= 0)
            np.add.at(q_red, dm.dof[free], dm.sign[free, None] * mach.coils.q_psi[free])
            w_mat = np.zeros((n_x + n_v, self.C.shape[1]))
            w_mat[:n_x] = q_red @ self.C
            s_mat = circuit[1] * self.rd * c * self.G_inv  # S = c·rd/(R + cL)·G⁻¹
        if pc is not None:
            lr = pc.low_rank(n_x)
            if lr is not None:
                w_mat, s_mat = lr[0], np.diag(lr[1])

        def energy(zz, hessian):
            xx, vv = zz[:n_x], zz[n_x:]
            e, g, h = asm.evaluate(dm, xx, vv, a_dir=None, f_source=f_source, c=c, a_hat=a_hat, hessian=hessian)
            if circuit is not None:
                b, factor = circuit
                y = q_red.T @ xx
                P = self.C @ self.G_inv @ self.C.T
                e += 0.5 * c * self.rd * factor * float(y @ P @ y) - factor * float(y @ (self.C @ self.G_inv @ b))
                gy = c * self.rd * factor * (P @ y) - factor * (self.C @ self.G_inv @ b)
                g = g.copy()
                g[:n_x] += q_red @ gy
            if pc is not None:
                phi, gv = pc.energy(vv)
                e += phi
                g = g.copy()
                g[n_x:] += gv
            return e, g, h

        steps = 0
        e_cur, g, h = energy(z, True)
        solver = None
        try:
            while True:
                steps += 1
                # the pattern stays the same within the step: analysed once, refactored every iteration
                if solver is None:
                    solver = SymmetricSolver(h, self.prefer_pardiso)
                else:
                    solver.refactor(h)
                dz = solver.solve(g)
                if w_mat is not None:  # Woodbury: (H + W S Wᵀ)⁻¹ g
                    zw = solver.solve(w_mat)
                    inner = np.linalg.inv(s_mat) + w_mat.T @ zw
                    dz = dz - zw @ np.linalg.solve(inner, w_mat.T @ dz)
                err = abs(float(dz @ g))
                if self.e_ref is None:
                    self.e_ref = err if err > 0 else 1.0
                tau = 1.0
                z_new = z - dz
                e_new, _, _ = energy(z_new, False)
                while e_new > e_cur + 1e-12 * abs(e_cur) and tau > 1e-4:
                    tau *= 0.5
                    z_new = z - tau * dz
                    e_new, _, _ = energy(z_new, False)
                z = z_new
                if not mach.mats.nonlinear or err <= self.newton_tol * self.e_ref or steps >= self.newton_maxit:
                    break
                e_cur, g, h = energy(z, True)
        finally:
            if solver is not None:
                solver.release()
        a_full = dm.expand(z[:n_x])
        xi = None
        if circuit is not None:
            b, factor = circuit
            y = mach.coils.q_psi.T @ a_full
            xi = self.G_inv @ (b - c * self.rd * (self.C.T @ y)) * factor
        return a_full, z[n_x:], xi, steps

    # ------------------------------------------------------------------------------------------ stepping
    def start(self) -> StepRecord:
        """Magnetostatic solution at t = 0 (no eddy currents: the start of the transient)."""
        t0 = time.perf_counter()
        i0 = self.given_currents(0)
        f = self.source(0, i0, start=True)
        a, _, _, steps = self._solve(0, 0.0, None, f, self._start_guess(0, np.zeros(self.mach.n_nodes)), np.zeros(0))
        self.a_hist = [a]
        self.i_hist = [i0]
        self.ip_hist = [self.paths_of(i0)]
        self.psi_hist = [self.psi(a)]
        self.v = np.zeros(self.cond.n_unknowns)
        self.n = 0
        self.levels = 1
        self.solve_seconds += time.perf_counter() - t0
        self.newton_total += steps
        u0 = self.given_voltages(0) if self.feed.kind == "voltage" else np.full(3, np.nan)
        zero = np.zeros(len(self.cond))
        rec = self._record(a, i0, u0, np.zeros(3), zero, zero, steps, 0.0)
        if self.pc is not None:
            rec.paths = self.ip_hist[0].copy()
        self.last = {"a_hat": a, "c": 0.0, "j": zero, "p": zero, "i": i0, "record": rec,
                     "probe": None if self.probe is None else a[self.probe].copy(),
                     "state": a if self.keep_states else None}
        return self.last["record"]

    def _start_guess(self, n: int, default: np.ndarray) -> np.ndarray:
        return self.warm[n % len(self.warm)] if self.warm is not None else default

    def step(self) -> StepRecord:
        """Advance one time step; the new state is ``self.last``."""
        t0 = time.perf_counter()
        n = self.n + 1
        bdf2 = self.levels >= 2
        if bdf2:
            c = 1.5 / self.dt
            a_hat = (4.0 * self.a_hist[0] - self.a_hist[1]) / 3.0
            psi_hat = (4.0 * self.psi_hist[0] - self.psi_hist[1]) / 3.0
            i_hat = (4.0 * self.i_hist[0] - self.i_hist[1]) / 3.0
        else:
            c = 1.0 / self.dt
            a_hat, psi_hat, i_hat = self.a_hist[0], self.psi_hist[0], self.i_hist[0]
        feed = self.feed
        circuit = None
        if self.pc is not None:
            return self._step_paths(n, c, a_hat, psi_hat, i_hat, bdf2, t0)
        if feed.kind == "voltage":
            if not self.turns_mode:
                raise ValueError("Voltage feed needs a current excitation in A (turns and current).")
            if feed.r_phase + c * feed.l_end <= 0:
                raise ValueError("Voltage feed needs a phase resistance or an end-winding inductance > 0.")
            u = self.given_voltages(n)
            factor = 1.0 / (feed.r_phase + c * feed.l_end)
            b = self.C.T @ (u + c * psi_hat + c * feed.l_end * i_hat)
            circuit = (b, factor)
            f = self.f_field
        else:
            i_n = self.given_currents(n)
            f = self.source(n, i_n)
        a, v, xi, steps = self._solve(n, c, a_hat, f, self._start_guess(n, self.a_hist[0]), self.v, circuit)
        psi = self.psi(a)
        if circuit is not None:
            i_n = self.C @ xi
            u = self.given_voltages(n)
        dpsi = c * (psi - psi_hat)
        if circuit is None:
            u = feed.r_phase * i_n + dpsi + feed.l_end * c * (i_n - i_hat) if self.turns_mode else np.full(3, np.nan)
        j_c, p_c = self.asm.conductor_fields(a, a_hat, v, c)
        self.a_hist = [a, self.a_hist[0]]
        self.i_hist = [i_n, self.i_hist[0]]
        self.psi_hist = [psi, self.psi_hist[0]]
        self.v = v if len(v) else self.v
        self.n = n
        self.levels += 1
        self.solve_seconds += time.perf_counter() - t0
        self.newton_total += steps
        rec = self._record(a, i_n, u, dpsi, j_c, p_c, steps, n * self.dt)
        self.last = {"a_hat": a_hat, "c": c, "j": j_c, "p": p_c, "i": i_n, "record": rec,
                     "probe": None if self.probe is None else a[self.probe].copy(),
                     "state": a if self.keep_states else None}
        return rec

    def _step_paths(self, n, c, a_hat, psi_hat, i_hat, bdf2, t0) -> StepRecord:
        """A time step with resolved conductors carrying eddy currents: the path currents follow the circuit."""
        feed, pc = self.feed, self.pc
        ip_hat = (4.0 * self.ip_hist[0] - self.ip_hist[1]) / 3.0 if bdf2 else self.ip_hist[0]
        if feed.kind == "voltage":
            pc.setup(c, ip_hat, "voltage", voltages=self.given_voltages(n), connection=feed.connection)
        else:
            pc.setup(c, ip_hat, "current", currents=self.given_currents(n))
        f = self.source(n, np.zeros(3))
        a, v, _, steps = self._solve(n, c, a_hat, f, self._start_guess(n, self.a_hist[0]), self.v, None, pc)
        ip = pc.currents(v)
        i_n = pc.E_phase @ ip
        u_p = pc.voltages(v, ip)
        cnt = pc.E_phase.sum(axis=1)
        u = (pc.E_phase @ u_p) / np.maximum(cnt, 1)
        psi = self.psi(a)
        dpsi = c * (psi - psi_hat)
        j_c, p_c = self.asm.conductor_fields(a, a_hat, v, c)
        self.a_hist = [a, self.a_hist[0]]
        self.i_hist = [i_n, self.i_hist[0]]
        self.psi_hist = [psi, self.psi_hist[0]]
        self.ip_hist = [ip, self.ip_hist[0]]
        self.v = v
        self.n = n
        self.levels += 1
        self.solve_seconds += time.perf_counter() - t0
        self.newton_total += steps
        rec = self._record(a, i_n, u, dpsi, j_c, p_c, steps, n * self.dt)
        rec.paths = ip
        rec.p_in = pc.active_power(v, ip)
        self.last = {"a_hat": a_hat, "c": c, "j": j_c, "p": p_c, "i": i_n, "record": rec,
                     "probe": None if self.probe is None else a[self.probe].copy(),
                     "state": a if self.keep_states else None}
        return rec

    def current_output(self) -> OutputStep:
        """Full fields of the current state."""
        last = self.last
        return self.output_fields(self.a_hist[0], last["i"], last["a_hat"], self.v, last["c"])

    def _record(self, a, i, u, dpsi, j_c, p_c, steps, t) -> StepRecord:
        cond = self.cond
        power = np.zeros(len(cond.kinds) if cond.kinds else len(KINDS))
        if len(cond):
            power = np.bincount(cond.kind, weights=p_c, minlength=len(power)) * self.mach.depth_m * self.mach.repeats
        return StepRecord(t=t, rotor_angle=self.rotor_angle(self.n), torque=self.torque(a), psi=self.psi(a),
                          psi_field=self.psi_field(a), currents=np.asarray(i, float), voltages=np.asarray(u, float),
                          dpsi_dt=np.asarray(dpsi, float), eddy_power=power, newton=steps)

    def output_fields(self, a, i, a_hat, v, c) -> OutputStep:
        mach = self.mach
        a_el = a[mach.tri]
        bvec = mach.geo.b_vectors(a_el)
        h = mach.mats.h_vectors(bvec)
        b = np.hypot(bvec[:, 0], bvec[:, 1])
        hm = np.hypot(h[:, 0], h[:, 1])
        mu = np.where(hm > 0, b / (MU0 * np.maximum(hm, 1e-300)), 1.0 / (MU0 * mach.mats.nu))
        lin = mach.mats.curve < 0
        mu[lin] = 1.0 / (MU0 * mach.mats.nu[lin])
        j = (self.coil_j(i) if self.pc is None or c <= 0 else np.zeros(mach.n_elements)) + mach.coils.field_j
        if self.source_override is not None:
            j = mach.coils.field_j.copy()  # (the conductor currents of the override are not element values here)
        if len(self.cond) and c > 0:
            jc, _ = self.asm.conductor_fields(a, a_hat, v, c)
            j[self.cond.elements] += jc
        return OutputStep(a.astype(np.float32), bvec.astype(np.float32), a_el.mean(axis=1).astype(np.float32),
                          h.astype(np.float32), mu.astype(np.float32), (j * 1e-6).astype(np.float32))

    def gap_field(self, a_full: np.ndarray, n_points: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(angle [deg], B_r, B_θ) along the sliding radius of the first band (stator side) – the AGE field."""
        mach = self.mach
        band = mach.bands[0]
        theta = mach.sector_deg
        n_points = n_points or max(91, int(theta * 4) + 1)
        ang = np.linspace(0.0, theta, n_points)
        r = band.r_s * (1 + 1e-6 if band.rotor_inside else 1 - 1e-6) * MM
        el = band.stator_strip
        pts = np.stack([r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))], axis=1)
        p = mach.geo.nodes[mach.tri[el]]
        bvec = mach.geo.b_vectors(a_full[mach.tri[el]], el)
        idx = _locate(p, pts)
        b = bvec[idx]
        th = np.radians(ang)
        br = b[:, 0] * np.cos(th) + b[:, 1] * np.sin(th)
        bt = -b[:, 0] * np.sin(th) + b[:, 1] * np.cos(th)
        return ang, br, bt


def _locate(tri_xy: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Index of the triangle (rows of ``tri_xy`` (M, 3, 2)) containing each point (nearest centroid as fallback)."""
    out = np.empty(len(pts), dtype=np.int64)
    a, b, c = tri_xy[:, 0], tri_xy[:, 1], tri_xy[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    cen = tri_xy.mean(axis=1)
    for k, q in enumerate(pts):
        l1 = ((b[:, 0] - q[0]) * (c[:, 1] - q[1]) - (c[:, 0] - q[0]) * (b[:, 1] - q[1])) / det
        l2 = ((c[:, 0] - q[0]) * (a[:, 1] - q[1]) - (a[:, 0] - q[0]) * (c[:, 1] - q[1])) / det
        l3 = 1.0 - l1 - l2
        inside = np.flatnonzero((l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9))
        out[k] = inside[0] if len(inside) else int(np.argmin(np.hypot(cen[:, 0] - q[0], cen[:, 1] - q[1])))
    return out


# ---------------------------------------------------------------------------------------------- periods
@dataclass
class RunLog:
    periods: float = 0.0  # electrical periods stepped
    change: list = field(default_factory=list)  # period-to-period change after every period
    converged: bool = False
    seconds: float = 0.0


def period_change(prev: list[StepRecord], cur: list[StepRecord], flip: bool = False) -> float:
    """Largest relative change of torque, flux linkages, currents and eddy-current power between two periods
    (``flip``: two half periods of a half-wave symmetric machine – ψ and the currents change sign)."""
    def rel(x0, x1, floor):
        x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
        scale = max(float(np.nanmax(np.abs(x1))) if x1.size else 0.0, floor)
        return float(np.nanmax(np.abs(x1 - x0))) / scale if x1.size else 0.0

    sg = -1.0 if flip else 1.0
    out = rel([r.torque for r in prev], [r.torque for r in cur], 1e-3)
    out = max(out, rel([sg * r.psi for r in prev], [r.psi for r in cur], 1e-6))
    out = max(out, rel([sg * r.currents for r in prev], [r.currents for r in cur], 1e-6))
    out = max(out, rel([r.eddy_power.sum() for r in prev], [r.eddy_power.sum() for r in cur], 1e-3))
    return out


def _merge(a: PeriodData, b: PeriodData) -> PeriodData:
    return PeriodData(a.records + b.records, a.outputs + b.outputs, a.j_cond + b.j_cond,
                      (a.p_cond if a.p_cond is not None else 0.0) + (b.p_cond if b.p_cond is not None else 0.0),
                      a.probe + b.probe, a.states + b.states)


def run_periods(sim: Simulator, positions: int, substeps: int, *, min_periods: int, max_periods: int, tol: float,
                half_wave: bool = False, progress: Callable[[str], None] | None = None,
                should_stop: Callable[[], bool] | None = None, label: str = "transient",
                log: RunLog | None = None) -> tuple[PeriodData, RunLog]:
    """Step electrical periods until the period-to-period change is below ``tol`` (at least ``min_periods``, at
    most ``max_periods``). ``half_wave``: the field of the machine is half-wave symmetric – the steady state is
    checked every half period (ψ and the currents of two consecutive halves are opposite), which is exact and
    saves up to half the periods. Returns the last full period (records of all its states, fields at its
    ``positions``)."""
    say = progress or (lambda _m: None)
    stop = should_stop or (lambda: False)
    log = log or RunLog()
    t0 = time.perf_counter()
    per = positions * substeps
    half = bool(half_wave) and positions % 2 == 0
    chunk = per // 2 if half else per
    n_chunks = 2 * max_periods if half else max_periods
    min_chunks = max(2 * min_periods - 1, 2) if half else min_periods
    prev = cur = None
    done = 0
    for _ in range(n_chunks):
        cur = PeriodData()
        for s in range(chunk):
            if stop():
                raise InterruptedError("Stopped.")
            # the chunk holds the states n_start … n_start + chunk − 1; output positions every ``substeps`` states
            last = sim.last
            cur.records.append(last["record"])
            cur.j_cond.append(np.asarray(last["j"], np.float32))
            cur.p_cond = np.array(last["p"], float) if cur.p_cond is None else cur.p_cond + last["p"]
            if last.get("probe") is not None:
                cur.probe.append(last["probe"])
            if last.get("state") is not None:
                cur.states.append(last["state"])
            if s % substeps == 0:
                cur.outputs.append(sim.current_output())
            sim.step()
            if s % max(1, chunk // 4) == 0:
                say(f"{label}: period {log.periods + done / (2 if half else 1) + 1:.4g}, step {s + 1}/{chunk}")
        done += 1
        if prev is not None:
            ch = period_change(prev.records, cur.records, flip=half)
            log.change.append(ch)
            say(f"{label}: {'half ' if half else ''}period {done} – change {100 * ch:.3f} %")
            if ch <= tol and done >= min_chunks:
                log.converged = True
                break
        last_prev, prev = prev, cur
    log.periods += done / (2 if half else 1)
    log.seconds += time.perf_counter() - t0
    if half:
        cur = _merge(prev if prev is not cur else last_prev, cur) if done >= 2 else cur
    return _align(cur, per, substeps, sim.dt), log


def _align(period: PeriodData, per: int, substeps: int, dt: float) -> PeriodData:
    """The states of a steady-state period cyclically shifted to start at a whole period (step n ≡ 0 mod ``per``):
    the output positions then begin at the start position of the rotation (0° el.), as in the multistatic sweep."""
    if len(period.records) != per:
        return period
    n0 = round(period.records[0].t / dt) % per
    i = (per - n0) % per
    if i == 0 or i % substeps:
        return period
    k = i // substeps
    return PeriodData(period.records[i:] + period.records[:i], period.outputs[k:] + period.outputs[:k],
                      period.j_cond[i:] + period.j_cond[:i], period.p_cond,
                      period.probe[i:] + period.probe[:i] if period.probe else [],
                      period.states[i:] + period.states[:i] if period.states else [])


def fundamental(values: np.ndarray, phases_deg: np.ndarray) -> complex:
    """Phasor X with x(t) ≈ Re(X·e^{jθ(t)}) over one period of samples ``values`` at the phases ``phases_deg``."""
    th = np.radians(np.asarray(phases_deg, float))
    return complex(2.0 / len(values) * np.sum(np.asarray(values, float) * np.exp(-1j * th)))
