"""AC winding losses from the FEMM solutions of the multistatic analyses – no field run of their own.

The methods A and B need the field of the machine without conductor eddy currents at the nodes of the slot submodels
over one electrical period (:class:`~.ac_multistatic.WindingField`). FEMM has solved that field already at every rotor
position of the rotation, the open circuit and every loss-map point – with the coil sides homogenised. Here FEMM's A_z
is taken on the **outline** of every submodel (the slot with its opening and wedge: iron walls, bore, sector edges) and
the inside is solved again with the conductors drawn, each carrying its current uniformly (linear, ν0 throughout: a
Poisson problem per slot, one sparse LU for all positions). Inside the slot this is the problem of the own field run;
outside it is FEMM's field – its mesh, its rotor positions, the slot current spread over the whole coil side (the same
total current).

* :class:`FemmEdge` – FEMM's nodes on the outlines and the FEMM edges along them (A_z is linear along every edge of its
  triangles), from FEMM's mesh and the sketch; :meth:`FemmEdge.values` – A_z there at every position from FEMM's
  element values (A_z at the centroid and B: exact on the linear triangles). The loss map keeps these values per point.
* :class:`FemmSource` – the outline values of FEMM on the nodes of the AC mesh (linear along FEMM's edges) and the
  inside of the slots: the :class:`~.ac_multistatic.WindingField` of a rotation or a loss-map point.

The rotor positions of the FEMM analysis set the resolved harmonics (up to N/2 − 1 for N positions per period).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import ac_losses as acl
from .fe2d import NU0

EDGE_TOLERANCE_MM = 0.2  # largest distance of an AC-mesh node from FEMM's outline of its slot


@dataclass
class FemmMesh:
    """FEMM's mesh as solved (rotor at its drawn position, coordinates in mm)."""

    nodes_mm: np.ndarray  # (N, 2)
    tri: np.ndarray  # (M, 3) 0-based
    groups: np.ndarray  # (M,)

    @classmethod
    def of(cls, base) -> FemmMesh:
        """From a :class:`~torqueforge.femm.runner.FemmResult` (``nodes_unrotated``, ``elements``, ``element_groups``)."""
        nodes = base.nodes_unrotated if base.nodes_unrotated is not None else base.nodes
        return cls(np.asarray(nodes, float), np.asarray(base.elements, np.int64), np.asarray(base.element_groups))


def _magnetic(model, material_name: str, cache: dict) -> bool:
    """The material of a region is magnetic (as the AC mesh decides: nonlinear or ν < ν0/2)."""
    from torqueforge3d.fem.materials import material

    if material_name not in cache:
        spec = (model.materials.get(material_name, {"library": "Air"}) if material_name != "Air"
                else {"library": "Air"})
        m = material(spec)
        cache[material_name] = bool(m.nonlinear or m.nu < 0.5 * NU0)
    return cache[material_name]


def zone_polygons(model) -> list:
    """The outline of every slot submodel of the sketch: the slot (both coil sides) with the non-magnetic stator
    regions that touch it (opening, wedge) – the same regions as :func:`~.ac_losses.sub_domains` takes."""
    from shapely.ops import unary_union

    from torqueforge3d.layout import STATOR, regions_2d

    from .ac_winding import _coil_regions

    regs = regions_2d(model)
    sides = _coil_regions(model, regs)
    coil = {id(v[1]) for v in sides.values()}
    cache: dict = {}
    cand = [r for r in regs if id(r) not in coil and r.part == STATOR and not _magnetic(model, r.material, cache)]
    out = []
    for s, o in sorted({(k[0], k[1]) for k in sides}):
        slot = unary_union([sides[(s, o, "left")][1].polygon, sides[(s, o, "right")][1].polygon])
        extra = [r.polygon for r in cand if r.polygon.distance(slot) < 1e-6]
        out.append(unary_union([slot, *extra]))
    return out


@dataclass
class FemmEdge:
    """FEMM's nodes on the outlines of the slot submodels and the FEMM edges along them."""

    node_ids: np.ndarray  # (n,) FEMM node indices
    nodes_mm: np.ndarray  # (n, 2)
    element: np.ndarray  # (n,) a FEMM element of the slot at every node (its values give A_z at the node)
    offset_m: np.ndarray  # (n, 2) node − centroid of that element [m]
    segments: np.ndarray  # (s, 2) local node indices of the FEMM edges along the outlines

    @classmethod
    def of(cls, model, mesh: FemmMesh) -> FemmEdge:
        import shapely
        from shapely.ops import unary_union

        from torqueforge.femm.model import ROTOR_GROUPS

        zone = unary_union(zone_polygons(model))
        xy, tri = mesh.nodes_mm, mesh.tri
        cent = xy[tri].mean(axis=1)
        inside = shapely.contains_xy(zone, cent[:, 0], cent[:, 1]) & ~np.isin(mesh.groups, ROTOR_GROUPS)
        if not np.any(inside):
            raise ValueError("AC losses from FEMM: no FEMM element lies in the slots.")
        zt = tri[inside]
        edges = np.sort(np.concatenate([zt[:, [0, 1]], zt[:, [1, 2]], zt[:, [2, 0]]]), axis=1)
        uniq, count = np.unique(edges, axis=0, return_counts=True)
        outline = uniq[count == 1]  # edges of one slot element only: the outlines
        ids = np.unique(outline)
        el_of = np.full(len(xy), -1)
        zel = np.flatnonzero(inside)
        el_of[tri[zel].ravel()] = np.repeat(zel, 3)
        el = el_of[ids]
        return cls(ids, xy[ids].copy(), el, (xy[ids] - cent[el]) * 1e-3, np.searchsorted(ids, outline))

    def values(self, a_el, b_el) -> np.ndarray:
        """(N, n) A_z at the outline nodes for N positions from FEMM's element values: ``a_el`` (N, M) A_z at the
        centroids, ``b_el`` (N, M, 2) (B_x, B_y); A(node) = A_e + ∇A_e·(node − c_e), ∇A = (−B_y, B_x)."""
        e = self.element
        a = np.asarray(a_el, float)[:, e]
        b = np.asarray(b_el, float)[:, e]
        return a - b[:, :, 1] * self.offset_m[None, :, 0] + b[:, :, 0] * self.offset_m[None, :, 1]


def sweep_edge_values(sw, edge: FemmEdge | None = None) -> tuple[FemmEdge, np.ndarray]:
    """``(edge, values)`` of a full-period rotation (``SweepResult``): the outline values at every position."""
    if not sw.a_steps or any(a is None for a in sw.a_steps):
        raise ValueError("The vector potential A_z is missing in these FEMM results – run the "
                         "analysis again for the AC losses from FEMM.")
    if edge is None:
        edge = FemmEdge.of(sw.model, FemmMesh.of(sw.base))
    a = np.stack([np.asarray(x, float)[edge.element] for x in sw.a_steps])
    b = np.stack([np.asarray(x, float)[edge.element] for x in sw.b_vec_steps])
    off = edge.offset_m
    return edge, a - b[:, :, 1] * off[None, :, 0] + b[:, :, 0] * off[None, :, 1]


class EdgeMap:
    """The outline values on FEMM's nodes → the outline nodes of the AC mesh: linear along the FEMM edge nearest to
    each point (A_z is linear along it)."""

    def __init__(self, edge: FemmEdge, points_mm: np.ndarray):
        from scipy.spatial import cKDTree

        pts = np.asarray(points_mm, float)
        p0 = edge.nodes_mm[edge.segments[:, 0]]
        p1 = edge.nodes_mm[edge.segments[:, 1]]
        k = min(12, len(p0))
        _, cand = cKDTree(0.5 * (p0 + p1)).query(pts, k=k)
        cand = np.atleast_2d(cand).reshape(len(pts), k)
        a, d = p0[cand], (p1 - p0)[cand]  # (P, k, 2)
        t = np.clip(np.einsum("pkd,pkd->pk", pts[:, None] - a, d) / np.maximum(np.einsum("pkd,pkd->pk", d, d),
                                                                             1e-300), 0.0, 1.0)
        dist = np.linalg.norm(a + t[..., None] * d - pts[:, None], axis=-1)
        best = np.argmin(dist, axis=1)
        rows = np.arange(len(pts))
        seg = cand[rows, best]
        self.i0, self.i1 = edge.segments[seg, 0], edge.segments[seg, 1]
        self.t = t[rows, best]
        self.distance_mm = dist[rows, best]
        if len(pts) and float(self.distance_mm.max()) > EDGE_TOLERANCE_MM:
            raise ValueError(f"AC losses from FEMM: the slot outline of the AC mesh is {self.distance_mm.max():.3g} mm "
                             "off FEMM's – the two meshes do not belong to the same geometry.")

    def __call__(self, values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, float)
        return (1.0 - self.t) * v[:, self.i0] + self.t * v[:, self.i1]


FILL_DENSE_BYTES = 4e8  # dense outline responses of one slot (SlotFill.fill) at most


class SlotFill:
    """The inside of every slot submodel of ``mach`` from A_z on its outline and the phase currents: −ν0ΔA = J with
    each conductor carrying its current uniformly (what the own field run has)."""

    def __init__(self, mach):
        from scipy.sparse.linalg import splu

        w = mach.winding
        self.mach = mach
        self.probe = acl.probe_nodes(mach)
        pos = np.full(mach.n_nodes, -1)
        pos[self.probe] = np.arange(len(self.probe))
        on_edge = np.zeros(mach.n_nodes, bool)  # sector edges and the outer boundary: FEMM's values as well
        on_edge[np.asarray(mach.dirichlet, bool)] = True
        for a, b in mach.side_pairs:
            on_edge[a] = on_edge[b] = True
        share = w.frac if w.lumped else w.frac / w.parallel_paths
        self.slots = []
        edge_nodes = []
        for dom in acl.sub_domains(mach):
            inside = np.zeros(mach.n_elements, bool)
            inside[dom] = True
            tri = mach.tri[dom]
            nodes, loc = np.unique(tri, return_inverse=True)
            loc = loc.reshape(tri.shape)
            n = len(nodes)
            touch = np.zeros(mach.n_nodes, bool)
            touch[mach.tri[~inside].ravel()] = True
            bnd = touch[nodes] | on_edge[nodes]
            grad = mach.geo.grad[dom]
            ke = NU0 * mach.geo.area[dom, None, None] * np.einsum("mid,mjd->mij", grad, grad)
            rows = np.repeat(loc[:, :, None], 3, axis=2).ravel()
            cols = np.repeat(loc[:, None, :], 3, axis=1).ravel()
            k_mat = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(n, n))
            il, bl = np.flatnonzero(~bnd), np.flatnonzero(bnd)
            unit = np.zeros((n, 3))  # nodal load ∫Jλ dA per ampere of each phase current
            cond = w.cond_of_element[dom]
            for k in np.flatnonzero(cond >= 0):
                j = cond[k]
                np.add.at(unit[:, w.phase[j]], loc[k], share[j] * mach.geo.area[dom[k]] / 3.0 / w.area[j])
            self.slots.append({"il": il, "bl": bl, "nodes": nodes, "lu": splu(k_mat[il][:, il].tocsc()),
                               "kib": k_mat[il][:, bl].tocsr(), "unit": unit[il]})
            edge_nodes.append(nodes[bl])
        self.edge = np.unique(np.concatenate(edge_nodes))
        epos = np.full(mach.n_nodes, -1)
        epos[self.edge] = np.arange(len(self.edge))
        for s in self.slots:
            s["edge_index"] = epos[s["nodes"][s["bl"]]]
            s["probe_b"] = pos[s["nodes"][s["bl"]]]
            s["probe_i"] = pos[s["nodes"][s["il"]]]

    @property
    def edge_points_mm(self) -> np.ndarray:
        return self.mach.nodes_mm[self.edge]

    def fill(self, a_edge: np.ndarray, currents: np.ndarray) -> np.ndarray:
        """(N, n_probe) A_z at the submodel nodes from (N, n_edge) A_z on the outlines and (N, 3) phase currents.

        The inside is linear in both: with many calls (the loss-map points) once per slot the dense responses to
        every outline node and phase current (K_ii⁻¹ K_ib, K_ii⁻¹ F) – then a matrix product per call instead of
        the sparse solves (the same values to rounding)."""
        a_edge = np.asarray(a_edge, float)
        cur = np.asarray(currents, float)
        out = np.zeros((len(a_edge), len(self.probe)))
        self._calls = getattr(self, "_calls", 0) + 1
        for s in self.slots:
            ab = a_edge[:, s["edge_index"]]  # (N, nb)
            out[:, s["probe_b"]] = ab
            if self._calls > 2 and "resp_b" not in s and len(s["il"]) * (len(s["bl"]) + 3) * 8 <= FILL_DENSE_BYTES:
                s["resp_b"] = s["lu"].solve(np.ascontiguousarray(s["kib"].toarray()))  # (ni, nb)
                s["resp_u"] = s["lu"].solve(np.ascontiguousarray(s["unit"]))  # (ni, 3)
            if "resp_b" in s:
                out[:, s["probe_i"]] = cur @ s["resp_u"].T - ab @ s["resp_b"].T
            else:
                rhs = s["unit"] @ cur.T - s["kib"] @ ab.T  # (ni, N)
                out[:, s["probe_i"]] = s["lu"].solve(rhs).T
        return out


class FemmSource:
    """FEMM's solutions of one model as the field of the AC methods: built once per pair of meshes (the outline map
    and the slot LUs), then :meth:`field` per rotation / loss-map point."""

    def __init__(self, mach, edge: FemmEdge):
        self.mach = mach
        self.edge = edge
        self.fill = SlotFill(mach)
        self.map = EdgeMap(edge, self.fill.edge_points_mm)

    def field(self, edge_values, currents, torque=None, psi=None):
        """The :class:`~.ac_multistatic.WindingField` of N rotor positions equally spaced over one electrical period
        from FEMM's outline values ``edge_values`` (N, n) (:meth:`FemmEdge.values`) and the phase currents (N, 3)."""
        from .ac_multistatic import WindingField

        ev = np.asarray(edge_values, float)
        cur = np.asarray(currents, float)
        n = len(ev)
        a_nodes = self.fill.fill(self.map(ev), cur)
        theta = np.arange(n) * 2 * math.pi / n
        tq = np.zeros(n) if torque is None else np.asarray(torque, float)
        ps = np.zeros((n, 3)) if psi is None else np.asarray(psi, float)
        return WindingField(theta, a_nodes, cur, self.fill.probe, tq, ps, 0.0)


def half_wave_completed(values: np.ndarray, positions: int) -> np.ndarray:
    """Outline values of the solved first half of a half-wave symmetric period completed to ``positions``: the
    stator field changes sign (the slots are stator)."""
    v = np.asarray(values, float)
    if len(v) >= positions:
        return v
    if 2 * len(v) != positions:
        raise ValueError(f"{len(v)} solved positions do not give a period of {positions}.")
    return np.concatenate([v, -v])
