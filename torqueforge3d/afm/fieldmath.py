"""Smooth field pictures from element-wise FEM results (2.5D slices and the 3D prism model).

FEM results of first order are constant per element (B) – drawn as they are, or sampled at the nearest element, the
picture is grainy where the elements are coarse. Here, as in FEMM's own smoothed plots, the element values are
averaged onto the mesh nodes (weighted with the element areas / volumes) and interpolated linearly inside each element
– but separately per region (material group): at an interface of iron and air every side keeps its own value, so the
jump of B stays sharp instead of being smeared over an element.
"""

from __future__ import annotations

import numpy as np


def corner_average(cells: np.ndarray, groups: np.ndarray | None, values: np.ndarray,
                   weights: np.ndarray) -> np.ndarray:
    """Values at the corners of every cell: the weighted mean of ``values`` over the cells of the same group that
    share the corner node.

    cells: (M, c) node numbers of the cell corners; groups: (M,) region of each cell (None: one region);
    values: (M, k) per cell; weights: (M,) area or volume. Returns (M, c, k) float32."""
    cells = np.asarray(cells, dtype=np.int64)
    m, c = cells.shape
    values = np.asarray(values, dtype=np.float64).reshape(m, -1)
    if groups is None:
        key = cells.ravel()
    else:
        _, g = np.unique(np.asarray(groups), return_inverse=True)
        key = (cells * (int(g.max()) + 1) + g.reshape(-1, 1)).ravel()
    uk, inv = np.unique(key, return_inverse=True)
    w = np.repeat(np.maximum(np.asarray(weights, dtype=np.float64), 1e-30), c)
    wsum = np.bincount(inv, w, len(uk))
    out = np.empty((m * c, values.shape[1]), dtype=np.float32)
    rep = np.repeat(values, c, axis=0)
    for j in range(values.shape[1]):
        out[:, j] = (np.bincount(inv, w * rep[:, j], len(uk)) / wsum)[inv]
    return out.reshape(m, c, -1)


def locate(pts: np.ndarray, tris: np.ndarray, query: np.ndarray, k: int = 12,
           chunk: int = 60_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangle of a 2D mesh containing each query point and its barycentric coordinates.

    Candidates are the ``k`` triangles with the nearest centroids; the one the point lies deepest in is taken (for a
    point outside all candidates: the nearest, coordinates clipped). Returns (triangle (n,), λ (n, 3), inside (n,))."""
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    query = np.asarray(query, dtype=np.float64).reshape(-1, 2)
    corners = pts[tris]  # (M, 3, 2)
    tree = cKDTree(corners.mean(axis=1))
    k = max(1, min(k, len(tris)))
    n = len(query)
    tri = np.zeros(n, dtype=np.int64)
    lam = np.zeros((n, 3))
    inside = np.zeros(n, dtype=bool)
    for s in range(0, n, chunk):
        q = query[s:s + chunk]
        _, cand = tree.query(q, k=k)
        cand = cand.reshape(len(q), k)
        a, b, c = corners[cand, 0], corners[cand, 1], corners[cand, 2]  # (n, k, 2)
        v0, v1, v2 = b - a, c - a, q[:, None, :] - a
        den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
        den = np.where(np.abs(den) < 1e-300, 1e-300, den)
        l1 = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den
        l2 = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
        ll = np.stack([1.0 - l1 - l2, l1, l2], axis=-1)  # (n, k, 3)
        depth = ll.min(axis=-1)
        best = np.argmax(depth, axis=1)
        rows = np.arange(len(q))
        tri[s:s + len(q)] = cand[rows, best]
        lb = np.clip(ll[rows, best], 0.0, None)
        lam[s:s + len(q)] = lb / np.maximum(lb.sum(axis=1, keepdims=True), 1e-300)
        inside[s:s + len(q)] = depth[rows, best] >= -1e-6
    return tri, lam, inside
