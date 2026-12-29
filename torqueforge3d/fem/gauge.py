"""Tree gauge for the lowest-order H(curl) vector potential.

The edge unknowns of A contain the gradients ∇φ – the null space of curl, which do not change B. Fixing the unknowns
on the edges of a spanning tree of the mesh graph to zero removes exactly these: every φ on the vertices is determined
by its differences along the tree edges, which are then zero, and φ = 0 on the Dirichlet boundary (n × A = 0 there,
its edges fixed already). The system becomes regular without a regularisation term and about a quarter smaller (one
unknown less per mesh vertex); B = curl A is the same.

Graph: the mesh vertices, periodic partners identified (the point identifications of the mesh – also anti-periodic
ones: the value on a slave edge is ± that of its master), all vertices on the Dirichlet boundary merged into one root
node; its edges: the free unknowns of the (periodic) space. A breadth-first tree from the root.
"""

from __future__ import annotations

import ngsolve as ngs
import numpy as np


def free_mask(fes) -> np.ndarray:
    """The free unknowns of a space as a boolean array."""
    v = ngs.BaseVector(fes.ndof)
    v[:] = 1.0
    return (ngs.Projector(fes.FreeDofs(), True) * v).Evaluate().FV().NumPy() != 0


def edge_vertices(msh) -> np.ndarray:
    """The two vertices of every edge (edges, 2), smaller number first, in the order of the lowest-order H(curl) unknowns:
    NGSolve numbers the edges by their vertices. That is checked on a sample; should it not hold, they come from the discrete
    gradient (the same, but slow)."""
    el = msh.ngmesh.Elements3D().NumPy()
    if len(el) and np.all(el["type"] == el["type"][0]) and el["nodes"].shape[1] >= 6 and len(msh[ngs.ElementId(0)].vertices) == 6:
        v = el["nodes"][:, :6].astype(np.int64) - 1
        i, j = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2]), np.array([1, 2, 0, 4, 5, 3, 3, 4, 5])  # the edges of a prism
        key = np.unique(np.minimum(v[:, i], v[:, j]) * msh.nv + np.maximum(v[:, i], v[:, j]))
        if len(key) == msh.nedge:
            out = np.stack([key // msh.nv, key % msh.nv], 1)
            some = np.unique(np.linspace(0, len(key) - 1, 200).astype(int))
            if all(sorted(q.nr for q in msh[ngs.NodeId(ngs.EDGE, int(k))].vertices) == out[k].tolist() for k in some):
                return out
    rows, cols, _vals = ngs.HCurl(msh, order=0).CreateGradient()[0].COO()  # rows: edges, columns: vertices (±1)
    return np.sort(np.asarray(cols, np.int64)[np.argsort(np.asarray(rows), kind="stable")].reshape(-1, 2), axis=1)


def tree_dofs(msh, fes, dirichlet: str, base=None) -> np.ndarray:
    """The unknowns of ``fes`` (lowest-order H(curl), possibly ``Periodic``) on the edges of a spanning tree. ``base``: the
    space without the periodic identification, if at hand."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_tree, connected_components

    nv = msh.nv
    base = base or ngs.HCurl(msh, order=0, dirichlet=dirichlet)
    va, vb = edge_vertices(msh).T
    dof = np.arange(len(va))
    node = np.arange(nv, dtype=np.int64)
    ids = msh.ngmesh.GetIdentifications()
    if ids:
        pairs = np.array([(int(p.nr) - 1, int(q.nr) - 1) for p, q, *_ in ids], dtype=np.int64)
        adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(nv, nv))
        node = connected_components(adj, directed=False)[1].astype(np.int64)
    dfree = free_mask(base)
    on_dirichlet = np.zeros(nv, bool)
    on_dirichlet[va[~dfree[dof]]] = True
    on_dirichlet[vb[~dfree[dof]]] = True
    root = int(node.max()) + 1
    qa = np.where(on_dirichlet[va], root, node[va])
    qb = np.where(on_dirichlet[vb], root, node[vb])
    free = free_mask(fes)
    sel = free[dof] & (qa != qb)
    lo, hi, d = np.minimum(qa, qb)[sel], np.maximum(qa, qb)[sel], dof[sel]
    n = root + 1
    key = lo * n + hi
    uk, first = np.unique(key, return_index=True)  # one edge per pair of graph nodes
    adj = coo_matrix((np.ones(len(uk)), (lo[first], hi[first])), shape=(n, n)).tocsr()
    tree = breadth_first_tree(adj + adj.T, root, directed=False).tocoo()
    tk = np.minimum(tree.row, tree.col).astype(np.int64) * n + np.maximum(tree.row, tree.col).astype(np.int64)
    return d[first[np.searchsorted(uk, tk)]]


def bitarray(mask: np.ndarray):
    """NGSolve BitArray of a boolean mask."""
    out = ngs.BitArray(len(mask))
    out.Clear()
    for i in np.flatnonzero(mask):
        out.Set(int(i))
    return out
