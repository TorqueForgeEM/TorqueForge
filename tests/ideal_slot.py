"""Reference of the AC-loss tests: conductors in an ideal slot (Dowell / Lammeraner – exact).

A rectangular slot of width b with infinitely permeable walls (side walls and bottom: H_t = 0, the natural
boundary condition of the A-formulation) open at the top (A = 0 there: the field leaves the slot normal to the
opening is zero – B_n = 0 – and the tangential field follows from Ampère's law). ``m`` conductors of height h fill
the slot width (porosity 1), separated by insulation layers of thickness g, all in series with the current
I(t) = Î·cos(ωt). The field is one-dimensional, and the loss of layer k (counted from the slot bottom, k − 1
conductors below it) is exactly

    P_k / P_DC = Δ·[φ1(Δ) + 2k(k − 1)·φ2(Δ)],   Δ = h/δ,
    φ1 = (sinh 2Δ + sin 2Δ)/(cosh 2Δ − cos 2Δ),  φ2 = (sinh Δ − sin Δ)/(cosh Δ + cos Δ).

Checked are both formulations of :mod:`torqueforge_transient.ac_losses`: the frequency-domain slot solver of the
submodels (B, B+) and the time stepping of the transient method (C: BDF2 with the conductor current constraint of
:mod:`torqueforge_transient.fe2d`).
"""

from __future__ import annotations

import math

import numpy as np

from torqueforge_transient.ac_losses import SlotSolver, _bar_losses, make_slot_system
from torqueforge_transient.fe2d import MU0, Assembler, Conductors, ElementMaterials, Geometry, SymmetricSolver, dof_map
from torqueforge_transient.fe2d import NU0 as _NU0

SIGMA = 5.8e7  # [S/m]
B_MM, H_MM, G_MM = 4.0, 2.0, 0.3  # slot width, conductor height, insulation layer


def dowell(delta_ratio: float, k: int) -> float:
    d = delta_ratio
    phi1 = (math.sinh(2 * d) + math.sin(2 * d)) / (math.cosh(2 * d) - math.cos(2 * d))
    phi2 = (math.sinh(d) - math.sin(d)) / (math.cosh(d) + math.cos(d))
    return d * (phi1 + 2 * k * (k - 1) * phi2)


def freq_of(delta_ratio: float) -> float:
    delta = H_MM * 1e-3 / delta_ratio
    return 1.0 / (math.pi * MU0 * SIGMA * delta**2)


def _mesh(m: int, h_cond: float):
    """Netgen mesh of the slot: (nodes [m], triangles, conductor index per element (−1 insulation), top nodes)."""
    from netgen import occ

    faces = []
    y = 0.0
    for k in range(m):
        gap = occ.Rectangle(B_MM, G_MM).Face().Move((-B_MM / 2, y, 0))
        gap.name, gap.maxh = "ins", 2 * h_cond
        faces.append(gap)
        y += G_MM
        c = occ.Rectangle(B_MM, H_MM).Face().Move((-B_MM / 2, y, 0))
        c.name, c.maxh = f"c{k}", h_cond
        faces.append(c)
        y += H_MM
    top = occ.Rectangle(B_MM, G_MM).Face().Move((-B_MM / 2, y, 0))
    top.name, top.maxh = "ins", 2 * h_cond
    faces.append(top)
    y += G_MM
    ngm = occ.OCCGeometry(occ.Glue(faces), dim=2).GenerateMesh(maxh=2 * h_cond)
    nodes = np.array([[p[0], p[1]] for p in ngm.Points()]) * 1e-3
    tri, cond = [], []
    for el in ngm.Elements2D():
        t = [v.nr - 1 for v in el.vertices]
        p = nodes[t]
        det = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        tri.append(t if det > 0 else [t[0], t[2], t[1]])
        name = ngm.GetMaterial(el.index)
        cond.append(int(name[1:]) if name.startswith("c") else -1)
    top_nodes = np.abs(nodes[:, 1] - y * 1e-3) < 1e-9
    return nodes, np.array(tri), np.array(cond), top_nodes


def frequency_domain(delta_ratio: float, m: int = 6, per_delta: float = 6.0) -> dict:
    """Per-layer loss factors of the slot solver (B, B+) against Dowell."""
    f = freq_of(delta_ratio)
    delta_mm = H_MM / delta_ratio
    nodes, tri, cond, top = _mesh(m, min(H_MM / 8, delta_mm / per_delta))
    geo = Geometry(nodes, tri)
    areas = np.array([geo.area[cond == k].sum() for k in range(m)])
    s = make_slot_system(geo, tri, np.arange(len(tri)), cond, SIGMA, top, areas)
    om = 2 * math.pi * f
    sol = SlotSolver(s, om)
    i_hat = 1.0
    zero = np.zeros(len(s.nodes), complex)  # no outer field: δA is the whole field
    a, w = sol.solve(zero, zero, np.full(m, i_hat, complex))
    p = _bar_losses(s, a, w, om, SIGMA)
    p_dc = 0.5 * i_hat**2 / (SIGMA * areas)
    fem = p / p_dc
    ref = np.array([dowell(delta_ratio, k + 1) for k in range(m)])
    return {"delta_ratio": delta_ratio, "f_hz": f, "fem": fem, "dowell": ref, "elements": len(tri),
            "total_rel": float(fem.sum() / ref.sum() - 1.0)}


def time_domain(delta_ratio: float, steps: int, m: int = 6, periods: int = 6, per_delta: float = 6.0) -> dict:
    """Total loss of the BDF2 time stepping (method C) over its last period against Dowell."""
    f = freq_of(delta_ratio)
    delta_mm = H_MM / delta_ratio
    nodes, tri, cond, top = _mesh(m, min(H_MM / 8, delta_mm / per_delta))
    geo = Geometry(nodes, tri)
    n_el = len(tri)
    mats = ElementMaterials(np.full(n_el, _NU0), np.full(n_el, -1), [], np.zeros((n_el, 2)))
    el = np.flatnonzero(cond >= 0)
    cnd = Conductors(el, np.full(len(el), SIGMA), cond[el], np.ones(len(el)), m, np.zeros(len(el), int), ("copper",))
    asm = Assembler(geo, mats, cnd)
    dm = dof_map(np.arange(len(nodes)), np.ones(len(nodes)), np.flatnonzero(top))
    om = 2 * math.pi * f
    dt = 1.0 / (f * steps)
    zero = np.zeros(len(nodes))
    hist = [zero.copy()]
    x, v = np.zeros(dm.n), np.zeros(m)
    losses = []
    solver = None
    for n in range(1, steps * periods + 1):
        if len(hist) >= 2:
            c, a_hat = 1.5 / dt, (4 * hist[0] - hist[1]) / 3
        else:
            c, a_hat = 1.0 / dt, hist[0]
        i_n = math.cos(om * n * dt)
        _, g, h = asm.evaluate(dm, x, v, a_dir=None, f_source=zero, c=c, a_hat=a_hat)
        g[dm.n:] -= i_n  # the net current of every conductor: ∂E/∂v_j = ∫J = I(t)
        if solver is None:
            solver = SymmetricSolver(h)
        elif len(hist) == 2 and n == 2:
            solver.release()
            solver = SymmetricSolver(h)  # BDF2 factor from the second step on
        dz = solver.solve(g)
        x, v = x - dz[:dm.n], v - dz[dm.n:]
        a_full = dm.expand(x)
        _, p = asm.conductor_fields(a_full, a_hat, v, c)
        losses.append(float(p.sum()))
        hist = [a_full, hist[0]]
    solver.release()
    areas = np.array([geo.area[cond == k].sum() for k in range(m)])
    p_fem = float(np.mean(losses[-steps:]))
    p_dc = 0.5 / SIGMA * float(np.sum(1.0 / areas))
    ref = sum(dowell(delta_ratio, k + 1) for k in range(m)) / m  # equal layers: P/P_DC of the slot = mean factor
    return {"delta_ratio": delta_ratio, "steps": steps, "fem": p_fem / p_dc, "dowell": ref,
            "rel": (p_fem / p_dc) / ref - 1.0}
