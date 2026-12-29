"""Heat flows inside the cross-section (the detail view of the network): between its regions, the internal nodes of
the analytic network and the ports (the surfaces), at the operating point.

* Analytic section: the flows of its blocks, exactly – a block of a region (its mean first, then its faces) gives
  every face the heat ``−(G·T)`` of that face; a two-node block the heat ``G·ΔT`` between its two nodes.
* FE section: the heat crossing the interfaces of the regions in the FE solution (:func:`fe_flow_operator`, stored
  with the section as a linear operator on the network's variables, so that it costs nothing at evaluation).
"""

from __future__ import annotations

import numpy as np

# regions of the section without a node of their own, shown as small nodes of the detail view
JUNCTIONS = ("yoke_teeth", "sleeve_face", "slot_air", "rotor_air")


def fe_flow_operator(fe, elem_region: np.ndarray, roles_all: list[str], regions: list[str], ports: list[str],
                     u: np.ndarray, iface_edges: list, port_radii: dict) -> tuple[list, np.ndarray, dict]:
    """Interface heat flows of an FE section as a linear operator on ``x = [region heats, port temperatures]`` (the
    columns of the unit fields ``u``, sector, per metre). Returns ``(pairs, F, t_junction)``: ``F[k] · x`` the heat
    from ``pairs[k][0]`` into ``pairs[k][1]`` [W/m, sector], ``t_junction[role] · x`` the mean temperature of the
    air regions without a node (slot openings, rotor air).

    Every *owner* (the elements of a role, a port with the skin of its arc) gives the heat ``φ = load − K·u`` into
    every DOF it touches (the nodal residual of its elements: exact and conservative, Σφ = 0 at a free DOF). At a
    DOF shared by n owners the heat from A to B is ``(φ_A − φ_B)/n`` – antisymmetric, linear, and summed over B
    exactly ``φ_A``; with two owners it is the residual itself. A contact layer (liner, magnet bond) gives its heat
    at the DOFs of its far side as the owner of the near side. Slot fill counts as winding."""

    n = fe.n
    m_cols = u.shape[1]
    r_idx = {r: j for j, r in enumerate(regions)}
    gap_ports = [p for p in ("stator_gap", "rotor_gap") if p in port_radii]

    # owner of every element
    xy = fe.xy * 1e3
    cen = xy[fe.tri].mean(axis=1)
    rc = np.hypot(cen[:, 0], cen[:, 1])
    owner = []
    for e, ri in enumerate(elem_region):
        role = roles_all[int(ri)]
        if role == "slot_fill":
            role = "winding"
        elif role == "skin":
            role = min(gap_ports, key=lambda p: abs(port_radii[p] - rc[e])) if gap_ports else "skin"
        owner.append(role)
    owner = np.asarray(owner)
    names = list(dict.fromkeys(owner.tolist()))
    for p in ports:
        if p not in names:
            names.append(p)
    k_e = np.asarray(fe.k_elem, float)
    p_ = fe.xy[fe.tri]
    b = np.stack([p_[:, 1, 1] - p_[:, 2, 1], p_[:, 2, 1] - p_[:, 0, 1], p_[:, 0, 1] - p_[:, 1, 1]], 1)
    c = np.stack([p_[:, 2, 0] - p_[:, 1, 0], p_[:, 0, 0] - p_[:, 2, 0], p_[:, 1, 0] - p_[:, 0, 0]], 1)
    ke = k_e[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (
        4 * fe.area)[:, None, None]
    tmat = fe.T
    phi: dict[str, np.ndarray] = {}
    touch: dict[str, np.ndarray] = {}
    for o in names:
        sel = np.flatnonzero(owner == o)
        f = np.zeros((n, m_cols))
        t = np.zeros(n)
        if len(sel):
            tri = fe.tri[sel]
            ku = np.einsum("eij,ejk->eik", ke[sel], u[tri])  # (E, 3, M): heat from each node into the element
            np.add.at(f, tri.ravel(), -ku.reshape(-1, m_cols))
            if o in r_idx:  # its unit heat, spread as the network's load (area/3 per node)
                a = fe.area[sel]
                np.add.at(f[:, r_idx[o]], tri.ravel(), np.repeat(a / 3.0, 3) / max(float(a.sum()), 1e-30))
            t[tri.ravel()] = 1.0
        phi[o], touch[o] = f, t
    if iface_edges:  # contact layers: their heat at the far side's DOFs, as from the near side's owner
        m4 = np.array([[2, 1, -2, -1], [1, 2, -1, -2], [-2, -1, 2, 1], [-1, -2, 1, 2]], float) / 6.0
        for a1, b1, a2, b2, h, ln, ri in iface_edges:
            ids = [a1, b1, a2, b2]
            q = (h * ln * m4) @ u[ids]  # (4, M): heat from each DOF into the layer
            o = "winding" if ri == "slot_fill" else ri
            if o not in phi:
                continue
            phi[o][a1] -= q[0]
            phi[o][b1] -= q[1]
            touch[o][a1] = touch[o][b1] = 1.0
    # periodicity: slave DOFs onto their masters
    for o in names:
        phi[o] = np.asarray(tmat.T @ phi[o])
        touch[o] = (np.asarray(tmat.T @ touch[o]).ravel() > 0).astype(float)
    # ports: the reaction at their DOFs (with the skin of their arc as one owner)
    for p in ports:
        d = fe.port_dofs.get(p)
        if d is None:
            continue
        phi[p][d] = -sum(phi[o][d] for o in names if o != p)
        touch[p][d] = 1.0
    cnt = sum(touch[o] for o in names)
    inv = np.where(cnt > 1, 1.0 / np.maximum(cnt, 1.0), 0.0)
    pairs, rows = [], []
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            wgt = touch[a] * touch[bname] * inv
            if not wgt.any():
                continue
            pairs.append((a, bname))
            rows.append(wgt @ (phi[a] - phi[bname]))
    f_op = np.array(rows) if rows else np.zeros((0, m_cols))
    t_j = {}
    for role in ("slot_air", "rotor_air"):
        sel = np.flatnonzero(owner == role)
        if len(sel):
            a = fe.area[sel]
            w = np.zeros(n)
            np.add.at(w, fe.tri[sel].ravel(), np.repeat(a / 3.0, 3) / float(a.sum()))
            t_j[role] = w @ u
    return pairs, f_op, t_j


def _base(name: str) -> tuple[str, str]:
    head, _, tail = name.rpartition(".")
    return (head, tail) if tail.isdigit() else (name, "")


def section_flows(net, temps: dict, sec) -> tuple[dict, dict, str]:
    """The heat flows inside the cross-section at the operating point, summed over the axial slices: ``(nodes,
    flows, kind)`` – ``nodes`` name -> mean temperature over the slices [°C], ``flows`` (a, b) -> heat from a to b
    [W] (one key per pair, positive or negative), ``kind`` "analytic" / "FE" / "" (an FE section stored without its
    flow operator: re-solve it)."""
    flows: dict[tuple[str, str], float] = {}
    t_acc: dict[str, list[float]] = {}

    def add(a, b, q):
        if a == b or q == 0:
            return
        key, s = ((a, b), 1.0) if a < b else ((b, a), -1.0)
        flows[key] = flows.get(key, 0.0) + s * q

    def note_t(name):
        base, sl = _base(name)
        if sl and name in temps:
            t_acc.setdefault(base, []).append(float(temps[name]))

    analytic = [blk for blk in net.blocks if blk[2] == "cross-section (analytic)"]
    if analytic:
        for nm, g, _ in analytic:
            t = np.array([temps[x] for x in nm])
            q = g @ t  # heat out of every node into the block
            for x in nm:
                note_t(x)
            if len(nm) == 2:
                add(_base(nm[0])[0], _base(nm[1])[0], float(q[0]))
            else:
                for j in range(1, len(nm)):
                    add(_base(nm[0])[0], _base(nm[j])[0], float(-q[j]))
        nodes = {k: float(np.mean(v)) for k, v in t_acc.items()}
        return nodes, flows, "analytic"
    fe_blocks = [blk for blk in net.blocks if blk[2] == "cross-section (FE)"]
    pairs = getattr(sec, "flow_pairs", None)
    f_op = getattr(sec, "flow_op", None)
    if not fe_blocks or not pairs or f_op is None:
        nodes = {}
        for nm, _, _ in fe_blocks:
            for x in nm:
                note_t(x)
        return {k: float(np.mean(v)) for k, v in t_acc.items()}, {}, ""
    n_r = len(sec.regions)
    t_j = getattr(sec, "flow_t_junction", {}) or {}
    for nm, g, _ in fe_blocks:
        t = np.array([temps[x] for x in nm])
        i0 = int(np.argmax(np.abs(np.diag(sec.G))))
        ls = float(g[i0, i0] / sec.G[i0, i0])  # (the block is G · slice length)
        q = (g @ t) / max(ls, 1e-30)  # region heats into the section [W/m]
        x = np.concatenate([q[:n_r], t[n_r:]])
        for name in nm:
            note_t(name)
        for (a, b), row in zip(pairs, f_op, strict=True):
            add(a, b, float(row @ x) * ls)
        for role, row in t_j.items():
            t_acc.setdefault(role, []).append(float(row @ x))
    nodes = {k: float(np.mean(v)) for k, v in t_acc.items()}
    return nodes, flows, "FE"
