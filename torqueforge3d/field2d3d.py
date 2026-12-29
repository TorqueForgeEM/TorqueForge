"""A field of the 2D results (the Fields tab of Results) on the 3D model of a radial-flux machine.

The field views of the results show a 2D field – the flux density of a solution, a loss density, the utilisation of
the magnets … – on the mesh of the cross-section: one value per element (:class:`torqueforge.gui.field_view.FieldData`,
the rotor turned to its position). :class:`SectionField` evaluates such a field at points of the 3D model:

* **along the axis** the field of the cross-section holds over the whole active length (the 2D model: no axial
  change; a skewed rotor shows the field of the chosen slice, see below); the parts beyond the active length (end
  windings, housing, …) have no value (grey);
* **stator and rotor separately** – the elements of the rotor (``ROTOR_GROUPS``) are turned back by the rotor angle of
  the field into the rest position of the 3D model, so that a point of a rotor body finds the element of its own
  material (the 3D view turns the rotor bodies to the rotor position, :meth:`torqueforge3d.gui.View3D.set_rotor_angle`);
  the stator elements are looked up where they are;
* **skewed rotor** – a rotor body of an axial segment is turned by its skew angle in the 3D model: the point is turned
  back by it (the field of the chosen slice on every segment, at the segment's own position).

Every value is the value of the element that holds the point (piecewise constant, as the 2D view draws it); a point
in no element (beyond a small tolerance, e.g. a field of one sector and a point in another one) is NaN (grey).
"""

from __future__ import annotations

import hashlib
from typing import ClassVar

import numpy as np

TOL_MM = 0.5  # a point outside the mesh but this close to an element takes its value (arc discretisation)
NODE_TOL_MM = 1e-6  # nodes this close are the same mesh (the rotor turned back to rest: rounding only)


def _rot(xy: np.ndarray, deg) -> np.ndarray:
    """Points (m, 2) turned by ``deg`` (scalar or (m,)) [deg] counter-clockwise about the axis."""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.column_stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])


class _Locator:
    """Element of a set of triangles at points (matplotlib's trapezoid map, the nearest element centre as fallback
    and within :data:`TOL_MM` beyond the mesh)."""

    def __init__(self, nodes: np.ndarray, tri: np.ndarray):
        from matplotlib.tri import Triangulation
        from scipy.spatial import cKDTree

        key = np.round(nodes / 1e-6).astype(np.int64)  # (coinciding nodes of neighbouring copies: one point)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        xy = nodes[first]
        t = inv.reshape(-1)[tri]
        self._finder = None
        if len(t):
            try:
                self._finder = Triangulation(xy[:, 0], xy[:, 1], t).get_trifinder()
            except Exception:  # noqa: BLE001 – an invalid triangulation: the nearest element centre everywhere
                self._finder = None
        self._corners = xy[t] if len(t) else np.zeros((0, 3, 2))
        cent = self._corners.mean(axis=1)
        self._tree = cKDTree(cent) if len(cent) else None
        # (the farthest a point within the tolerance can be from the centre of its element)
        self._reach = float(np.linalg.norm(self._corners - cent[:, None, :], axis=2).max()) + TOL_MM if len(cent) \
            else 0.0

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        """Element index (in the given triangles) at every point, −1: none (farther than :data:`TOL_MM` from every
        element)."""
        out = np.full(len(xy), -1)
        if not len(xy) or self._tree is None:
            return out
        if self._finder is not None:
            out = np.asarray(self._finder(xy[:, 0], xy[:, 1]), int)
        miss = np.flatnonzero(out < 0)
        if len(miss):  # the nearest of the elements with the closest centres, if it is within the tolerance
            k = min(6, len(self._corners))
            d0, _i = self._tree.query(xy[miss], k=1, distance_upper_bound=self._reach)
            miss = miss[np.isfinite(d0)]  # (points far from the mesh: none near enough)
        if len(miss):
            _d, cand = self._tree.query(xy[miss], k=k)
            cand = cand.reshape(len(miss), k)
            dist = np.stack([_tri_distance(xy[miss], self._corners[cand[:, j]]) for j in range(k)], axis=1)
            best = np.argmin(dist, axis=1)
            ok = dist[np.arange(len(miss)), best] <= TOL_MM
            out[miss[ok]] = cand[np.arange(len(miss)), best][ok]
        return out


def _tri_distance(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Distance of the points p (m, 2) to the triangles tri (m, 3, 2) (0 inside)."""
    def seg(a, b):
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0.0, 1.0)
        return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def cross(u, v, w):
        return (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0])

    s1, s2, s3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    d = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    return np.where(inside, 0.0, d)


def _digest(*arrays) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class SectionField:
    """The field ``fd`` (a :class:`FieldData` of the field views) in the coordinates of the 3D model: the rotor at
    rest (see the module text). ``rotor_groups``: the FEMM groups of the rotor elements (``ROTOR_GROUPS``)."""

    _locators: ClassVar[dict] = {}  # (part, connectivity digest) -> [(nodes, _Locator)] (every frame of an animation)

    def __init__(self, fd, rotor_groups):
        self.values = np.asarray(fd.values, float)
        nodes = np.asarray(fd.nodes, float)
        el = np.asarray(fd.elements, int)
        self.rotor_angle = float(getattr(fd, "rotor_angle_deg", 0.0) or 0.0)
        groups = getattr(fd, "groups", None)
        # without groups (e.g. the stresses of the rotor): one mesh for every point, nothing turned
        self.split = groups is not None and len(groups) == len(el)
        rotor = np.isin(np.asarray(groups), list(rotor_groups)) if self.split else np.zeros(len(el), bool)
        if not self.split:
            self.rotor_angle = 0.0
        self.parts = {}
        for part, sel in (("stator", ~rotor), ("rotor", rotor)):
            idx = np.flatnonzero(sel)
            used = np.unique(el[idx]) if len(idx) else np.zeros(0, int)
            pos = nodes[used]
            if part == "rotor" and self.rotor_angle:
                pos = _rot(pos, -self.rotor_angle)  # back to the rest position of the 3D model
            remap = np.full(len(nodes), -1)
            remap[used] = np.arange(len(used))
            tri = remap[el[idx]]
            # the same mesh in every frame of a rotation: the rotor turned back to rest differs only by rounding
            # (~1e-14 mm) – the connectivity is compared exactly, the nodes within NODE_TOL_MM (a digest of rounded
            # nodes missed it whenever one of the many nodes lay on a rounding boundary: a new locator every frame)
            key = (part, _digest(tri, idx))
            loc = None
            for cand_pos, cand in self._locators.get(key, ()):
                if cand_pos.shape == pos.shape and (not len(pos) or np.abs(cand_pos - pos).max() <= NODE_TOL_MM):
                    loc = cand
                    break
            if loc is None:
                if sum(len(v) for v in self._locators.values()) > 8:  # (a few meshes: those last shown)
                    self._locators.clear()
                loc = _Locator(pos, tri)
                self._locators.setdefault(key, []).append((pos, loc))
            self.parts[part] = (loc, idx)

    @property
    def mesh_key(self) -> tuple:
        """Identifies the meshes the points are looked up in (the same in every frame of an animation)."""
        return tuple(id(self.parts[p][0]) for p in ("stator", "rotor"))

    def index(self, pts: np.ndarray, rotor: np.ndarray, turn: np.ndarray | None = None) -> np.ndarray:
        """Element of the field (index into its values, −1: none) at the points ``pts`` (m, 3) [mm] of the 3D model
        at rest; ``rotor`` (m,): the point lies in a rotor body; ``turn`` (m,) [deg]: the skew angle of its body."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        rotor = np.asarray(rotor, bool).reshape(-1) if self.split else np.zeros(len(pts), bool)
        out = np.full(len(pts), -1)
        for part, sel in (("stator", ~rotor), ("rotor", rotor)):
            if not sel.any():
                continue
            loc, idx = self.parts[part]
            xy = pts[sel, :2]
            if turn is not None and part == "rotor":
                t = np.asarray(turn, float).reshape(-1)[sel]
                if np.any(t):
                    xy = _rot(xy, -t)
            k = loc(xy)
            out[np.flatnonzero(sel)] = np.where(k >= 0, idx[np.maximum(k, 0)] if len(idx) else -1, -1)
        return out

    def take(self, index: np.ndarray) -> np.ndarray:
        """Values at the elements ``index`` (−1: NaN)."""
        index = np.asarray(index, int)
        out = np.full(index.shape, np.nan)
        ok = index >= 0
        out[ok] = self.values[index[ok]]
        return out

    def at(self, pts: np.ndarray, rotor: np.ndarray, turn: np.ndarray | None = None) -> np.ndarray:
        """Values at the points (see :meth:`index`). NaN: no value."""
        return self.take(self.index(pts, rotor, turn))


def body_points(mesh, depth: float = 0.05) -> np.ndarray:
    """(3·n_body, 3) points at the corners of every triangle of the cross-section bodies (all sector copies – a field
    of the results need not repeat from copy to copy): moved slightly into the triangle and ``depth`` into its body
    (as :func:`torqueforge3d.surface.field_points`)."""
    n = mesh.bodies_end
    tri = mesh.triangles[:n]
    c = tri.mean(axis=1, keepdims=True)
    return (tri + 0.02 * (c - tri) + depth * mesh.inward[:n, None, :]).reshape(-1, 3)


def rotor_units(mesh) -> np.ndarray:
    """(units,) bool: the unit turns with the rotor."""
    return np.array([bool(getattr(u, "rotor", False)) for u in mesh.units], bool)


_INDEX: dict = {}  # (mesh, meshes of the field) -> (mesh, element of every corner point) (animation frames)
_INDEX_KEEP = 4  # meshes kept: hiding / showing components goes back and forth between a few
_RNG_W = np.array([0.7548776662466927, 0.5698402909980532, 0.3247179572447460])  # (point hash weights)


class _PointIndex:
    """The element of every corner point of a mesh, findable by the point: a mesh with components hidden or shown
    again consists of the same triangles (same points, same rotor flag and skew angle) – their elements are taken over
    exactly (matched by a hash, then compared coordinate by coordinate), only new points are looked up."""

    def __init__(self, pts: np.ndarray, rot: np.ndarray, turn: np.ndarray, index: np.ndarray):
        self.pts, self.rot, self.turn, self.index = pts, rot, turn, index
        h = pts @ _RNG_W
        self.order = np.argsort(h, kind="stable")
        self.h = h[self.order]

    def match(self, pts: np.ndarray, rot: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(found (m,) bool, element (m,)) of the points ``pts`` that are points of this mesh (equal in every
        coordinate, rotor flag and skew angle)."""
        h = pts @ _RNG_W
        k = np.clip(np.searchsorted(self.h, h), 0, max(len(self.h) - 1, 0))
        if not len(self.h):
            return np.zeros(len(pts), bool), np.full(len(pts), -1)
        j = self.order[k]
        ok = ((self.h[k] == h) & np.all(self.pts[j] == pts, axis=1) & (self.rot[j] == rot)
              & (self.turn[j] == turn))
        return ok, np.where(ok, self.index[j], -1)


def surface_values(field: SectionField, mesh) -> np.ndarray:
    """(n_body, 3) values at the corners of the triangles of the cross-section bodies."""
    n = mesh.bodies_end
    if not n:
        return np.zeros((0, 3))
    key = (id(mesh), field.mesh_key)
    hit = _INDEX.get(key)
    if hit is None or hit[0] is not mesh:
        rot = np.repeat(rotor_units(mesh)[mesh.unit[:n]], 3)
        turn = np.repeat(mesh.turn[:n] if len(mesh.turn) >= n else np.zeros(n), 3)
        pts = body_points(mesh)
        index = np.full(len(pts), -1)
        todo = np.ones(len(pts), bool)
        for (_mid, mkey), (_m, known) in reversed(list(_INDEX.items())):  # (the meshes of the same field first)
            if mkey != field.mesh_key or not todo.any():
                continue
            sel = np.flatnonzero(todo)
            ok, elem = known.match(pts[sel], rot[sel], turn[sel])
            index[sel[ok]] = elem[ok]
            todo[sel[ok]] = False
        if todo.any():
            index[todo] = field.index(pts[todo], rot[todo], turn[todo])
        if len(_INDEX) >= _INDEX_KEEP:
            _INDEX.pop(next(iter(_INDEX)))
        hit = _INDEX[key] = (mesh, _PointIndex(pts, rot, turn, index))
    return field.take(hit[1].index).reshape(n, 3)


def colors(mesh, values: np.ndarray, lo: float, hi: float, cmap: str) -> np.ndarray:
    """(n, 3, 4) shaded RGBA per triangle corner: the bodies from ``values`` (n_body, 3), the parts beyond grey
    (NaN: grey as well)."""
    from matplotlib import colormaps

    n_b = mesh.bodies_end
    v = np.full((len(mesh.triangles), 3), np.nan)
    v[:n_b] = np.asarray(values, float).reshape(-1, 3)
    rgba = colormaps[cmap](np.clip((np.nan_to_num(v, nan=lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0))
    rgba[np.isnan(v)] = (0.6, 0.6, 0.6, 1.0)
    rgba[..., :3] *= mesh.shade[:, None, None]
    return rgba


def face_values(field: SectionField, mesh):
    """The field on the cut faces: callable(solid index, points (m, 3) at rest) -> values; the parts beyond the
    active length have none (NaN)."""
    rot = rotor_units(mesh)

    def values(si: int, pts: np.ndarray) -> np.ndarray:
        s = mesh.solids[si]
        pts = np.asarray(pts, float).reshape(-1, 3)
        if s.source >= 0:
            return np.full(len(pts), np.nan)
        r = bool(rot[s.unit]) if s.unit < len(rot) else False
        return field.at(pts, np.full(len(pts), r), np.full(len(pts), s.skew) if s.skew else None)

    return values
