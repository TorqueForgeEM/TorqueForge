"""Lumped thermal network: nodes with heat capacities, conductances (also full symmetric blocks from the reduced
cross-section FE model), directed advection (coolant flow), fixed-temperature nodes (ambient, coolant inlets) and
heat sources – constant or linear in the node temperature (the copper losses P = P_ref·(1 + α·(T − T_ref)) at a
given current, which is exact for the linear resistivity).

Steady state: one linear solve. Transient: the network is linear between two samples, so the step is exact
(matrix exponential, no time-step error): with the capacities C and the matrix M of the heat balance
C·dT/dt = −M·T + s, the state after h with s constant is T(h) = T* + e^(−C⁻¹M·h)·(T(0) − T*), T* = M⁻¹s. Nodes
without capacity are eliminated exactly (static condensation) before the step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Network:
    names: list[str] = field(default_factory=list)
    cap: list[float] = field(default_factory=list)  # [J/K]
    fixed_names: list[str] = field(default_factory=list)
    fixed_temp: list[float] = field(default_factory=list)  # [°C]
    links: list[tuple[str, str, float, str]] = field(default_factory=list)  # (a, b, G [W/K], label)
    blocks: list[tuple[list[str], np.ndarray, str]] = field(default_factory=list)
    flows: list[tuple[str, str, float, str]] = field(default_factory=list)  # (from, to, ṁ·c_p [W/K], label)
    p_const: dict[str, float] = field(default_factory=dict)  # [W]
    p_lin: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (P at 0 °C, dP/dT)
    groups: dict[str, str] = field(default_factory=dict)  # node -> group (for plots / reports)
    # (node, controlling node) -> (P at 0 °C, dP/dT): a source at one node following the temperature of another
    p_ctrl: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)

    # ------------------------------------------------------------------ building
    def node(self, name: str, cap: float = 0.0, group: str = "") -> str:
        if name in self.names:
            self.cap[self.names.index(name)] += float(cap)
        elif name in self.fixed_names:
            raise ValueError(f"'{name}' is a fixed-temperature node")
        else:
            self.names.append(name)
            self.cap.append(float(cap))
        if group:
            self.groups[name] = group
        return name

    def fixed(self, name: str, temp: float, group: str = "boundary") -> str:
        if name in self.fixed_names:
            self.fixed_temp[self.fixed_names.index(name)] = float(temp)
        else:
            self.fixed_names.append(name)
            self.fixed_temp.append(float(temp))
        self.groups[name] = group
        return name

    def link(self, a: str, b: str, g: float, label: str = "") -> None:
        if g is None or not np.isfinite(g):
            raise ValueError(f"thermal conductance {a}–{b}: {g}")
        if g != 0:  # (negative: the −R/6 branch of a Mellor T-element)
            self.links.append((a, b, float(g), label))

    def resistance(self, a: str, b: str, r: float, label: str = "") -> None:
        if r is not None and np.isfinite(r) and r != 0:
            self.link(a, b, 1.0 / r, label)

    def block(self, names: list[str], g: np.ndarray, label: str = "") -> None:
        """A symmetric conductance block among ``names`` (rows sum to zero): Q_i = Σ_j G_ij·T_j."""
        g = np.asarray(g, float)
        if g.shape != (len(names), len(names)):
            raise ValueError("block: shape")
        self.blocks.append((list(names), g, label))

    def flow(self, src: str, dst: str, mcp: float, label: str = "") -> None:
        """Advection: the stream leaves ``src`` and mixes into ``dst`` (upwind cell): +ṁc_p·(T_src − T_dst) at dst."""
        if mcp > 0:
            self.flows.append((src, dst, float(mcp), label))

    def source(self, name: str, p: float) -> None:
        self.p_const[name] = self.p_const.get(name, 0.0) + float(p)

    def linear_source(self, name: str, p_ref: float, alpha: float, t_ref: float) -> None:
        """P = p_ref·(1 + α·(T − t_ref)) – a copper loss at a fixed current with the resistance R(T)."""
        a0, a1 = self.p_lin.get(name, (0.0, 0.0))
        self.p_lin[name] = (a0 + p_ref * (1.0 - alpha * t_ref), a1 + p_ref * alpha)

    def controlled_source(self, name: str, ctrl: str, p_ref: float, alpha: float, t_ref: float) -> None:
        """P = p_ref·(1 + α·(T_ctrl − t_ref)) at ``name`` – e.g. a copper loss whose resistance follows the
        temperature of the winding node ``ctrl`` (the sources of a loss redistribution in the cross-section)."""
        a0, a1 = self.p_ctrl.get((name, ctrl), (0.0, 0.0))
        self.p_ctrl[(name, ctrl)] = (a0 + p_ref * (1.0 - alpha * t_ref), a1 + p_ref * alpha)

    def source_at(self, name: str, temps: dict[str, float]) -> float:
        """The heat of all sources at ``name`` at the temperatures ``temps`` [W]."""
        p = self.p_const.get(name, 0.0)
        a0, a1 = self.p_lin.get(name, (0.0, 0.0))
        p += a0 + a1 * temps.get(name, 0.0)
        p += sum(b0 + b1 * temps.get(c, 0.0) for (n, c), (b0, b1) in self.p_ctrl.items() if n == name)
        return p

    # ------------------------------------------------------------------ assembly
    def _index(self) -> dict[str, tuple[bool, int]]:
        idx = {n: (False, i) for i, n in enumerate(self.names)}
        idx |= {n: (True, i) for i, n in enumerate(self.fixed_names)}
        return idx

    def assemble(self) -> tuple[np.ndarray, np.ndarray]:
        """``(M, s)`` of the heat balance 0 = −M·T + s (+ C·dT/dt) of the free nodes."""
        n = len(self.names)
        m = np.zeros((n, n))
        s = np.zeros(n)
        idx = self._index()
        tf = np.asarray(self.fixed_temp, float)

        def get(name):
            try:
                return idx[name]
            except KeyError:
                raise KeyError(f"thermal network: unknown node '{name}'") from None

        for a, b, g, _ in self.links:
            (fa, ia), (fb, ib) = get(a), get(b)
            if not fa:
                m[ia, ia] += g
                if fb:
                    s[ia] += g * tf[ib]
                else:
                    m[ia, ib] -= g
            if not fb:
                m[ib, ib] += g
                if fa:
                    s[ib] += g * tf[ia]
                else:
                    m[ib, ia] -= g
        for names, g, _ in self.blocks:
            ids = [get(nm) for nm in names]
            for r, (fr, ir) in enumerate(ids):
                if fr:
                    continue
                for c, (fc, ic) in enumerate(ids):
                    # heat into node r: Q_r = Σ_c G_rc·T_c → balance −Σ_c G_rc·T_c, i.e. M_rc += G_rc
                    if fc:
                        s[ir] -= g[r, c] * tf[ic]
                    else:
                        m[ir, ic] += g[r, c]
        for a, b, mcp, _ in self.flows:
            (fa, ia), (fb, ib) = get(a), get(b)
            if fb:
                continue  # into a fixed node (outlet to the sink)
            m[ib, ib] += mcp
            if fa:
                s[ib] += mcp * tf[ia]
            else:
                m[ib, ia] -= mcp
        for name, p in self.p_const.items():
            f, i = get(name)
            if not f:
                s[i] += p
        for name, (a0, a1) in self.p_lin.items():
            f, i = get(name)
            if not f:
                s[i] += a0
                m[i, i] -= a1
        for (name, ctrl), (a0, a1) in self.p_ctrl.items():
            (f, i), (fc, ic) = get(name), get(ctrl)
            if f:
                continue
            s[i] += a0
            if fc:
                s[i] += a1 * tf[ic]
            else:
                m[i, ic] -= a1
        return m, s

    # ------------------------------------------------------------------ solutions
    def steady(self) -> dict[str, float]:
        m, s = self.assemble()
        t = np.linalg.solve(m, s)
        return dict(zip(self.names, t.tolist(), strict=True)) | dict(zip(self.fixed_names, self.fixed_temp,
                                                                         strict=True))

    def vector(self, temps: dict[str, float], default: float = 20.0) -> np.ndarray:
        return np.array([float(temps.get(n, default)) for n in self.names])

    def step(self, temps: dict[str, float], h: float) -> dict[str, float]:
        """The state after ``h`` seconds with the sources and boundaries of this network kept constant (exact)."""
        from scipy.linalg import expm

        m, s = self.assemble()
        c = np.asarray(self.cap, float)
        t0 = self.vector(temps)
        dyn = c > 0
        if dyn.all():
            t_star = np.linalg.solve(m, s)
            a = -m / c[:, None]
            t1 = t_star + expm(a * h) @ (t0 - t_star)
        else:
            d, q = np.flatnonzero(dyn), np.flatnonzero(~dyn)
            mqq_inv_mqd = np.linalg.solve(m[np.ix_(q, q)], m[np.ix_(q, d)])
            mqq_inv_sq = np.linalg.solve(m[np.ix_(q, q)], s[q])
            m_red = m[np.ix_(d, d)] - m[np.ix_(d, q)] @ mqq_inv_mqd
            s_red = s[d] - m[np.ix_(d, q)] @ mqq_inv_sq
            t_star = np.linalg.solve(m_red, s_red)
            td = t_star + expm(-m_red / c[d][:, None] * h) @ (t0[d] - t_star)
            t1 = np.empty(len(c))
            t1[d] = td
            t1[q] = mqq_inv_sq - mqq_inv_mqd @ td
        return dict(zip(self.names, t1.tolist(), strict=True)) | dict(zip(self.fixed_names, self.fixed_temp,
                                                                          strict=True))

    def heat_flows(self, temps: dict[str, float]) -> list[tuple[str, str, float, str]]:
        """Heat flow through every link a → b [W] (positive from a to b) at ``temps``."""
        return [(a, b, g * (temps[a] - temps[b]), lab) for a, b, g, lab in self.links]

    def balance(self, temps: dict[str, float]) -> float:
        """Residual of the steady energy balance (sources − heat leaving through fixed nodes and outlets) [W]."""
        m, s = self.assemble()
        t = self.vector(temps)
        return float(np.abs(s - m @ t).max()) if len(t) else 0.0

    def total_source(self, temps: dict[str, float]) -> float:
        p = sum(self.p_const.values())
        p += sum(a0 + a1 * temps.get(n, 0.0) for n, (a0, a1) in self.p_lin.items())
        p += sum(a0 + a1 * temps.get(c, 0.0) for (_, c), (a0, a1) in self.p_ctrl.items())
        return p
