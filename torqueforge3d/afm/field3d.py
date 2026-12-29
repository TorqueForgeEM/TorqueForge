"""The flux density of a 3D (NGSolve) solution of an axial-flux machine on cut surfaces (no Qt here).

The solution (:meth:`.fem3d.AfmSolution.element_field`) is B per prism. As for the 2.5D pictures
(:mod:`.fieldmath`) it is averaged onto the prism corners per domain (sharp jumps at material interfaces, smooth
inside) and interpolated inside every prism: linearly over its triangle and along z.

Cuts in the three directions of the machine (cylindrical coordinates, the natural ones of a sector model):

* **axial** – the plane z = const: the triangles of the 2D mesh at that height (exact);
* **circumferential** – the half-plane θ = const (an r–z section): where the ray at θ crosses the triangles, extruded
  over the prism layers;
* **radial** – the cylinder r = const (the unrolled 2.5D slice): where the circle of radius r crosses the triangles,
  the arcs extruded over the prism layers.

Every cut is a set of triangles in 3D [mm] with B (B_x, B_y, B_z) at their corners and the kind of region they lie in
(:data:`AIR_KIND` … :data:`SOLID_KIND`), so the view can leave out the surrounding air.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .fieldmath import corner_average, locate

AIR_KIND, GAP_KIND, COIL_KIND, SOLID_KIND = 0, 1, 2, 3
ARC_STEP_MM = 0.5  # arcs of the radial cut: chords of at most this length


def _kind(name: str) -> int:
    head = name.split("/")[0]
    return {"air": AIR_KIND, "gap": GAP_KIND, "coil": COIL_KIND}.get(head, SOLID_KIND)


@dataclass
class Cut:
    """Triangles of a cut: ``xyz`` (m, 3, 3) [mm], ``b`` (m, 3, 3) B at the corners [T], ``kind`` (m,); the mesh on
    the cut (where it crosses the element faces): ``mesh`` (k, 2, 3) line segments [mm], ``mesh_kind`` (k,).
    ``dom`` (m,), ``mesh_dom`` (k,): the domain number (1-based index into the domains of the solution) of the solved
    part that each triangle / segment lies in – or, below the mid-plane of a mirror-symmetric model, the mirror image
    of (see :mod:`.components`)."""

    xyz: np.ndarray
    b: np.ndarray
    kind: np.ndarray
    mesh: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    mesh_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    dom: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    mesh_dom: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))

    @staticmethod
    def empty() -> Cut:
        return Cut(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int8))


def components(b: np.ndarray, xyz: np.ndarray) -> dict[str, np.ndarray]:
    """|B|, B_z, B_r, B_θ at points ``xyz`` (…, 3) from B (…, 3)."""
    th = np.arctan2(xyz[..., 1], xyz[..., 0])
    c, s = np.cos(th), np.sin(th)
    return {"bmag": np.linalg.norm(b, axis=-1), "bz": b[..., 2], "br": c * b[..., 0] + s * b[..., 1],
            "bt": -s * b[..., 0] + c * b[..., 1]}


class Field3d:
    """B of one 3D solution (the dict of :meth:`.fem3d.AfmSolution.element_field`) at points and on cuts."""

    def __init__(self, f: dict):
        self.pts = np.asarray(f["pts"], dtype=np.float64)
        self.tris = np.asarray(f["tris"], dtype=np.int64)
        self.levels = np.asarray(f["levels"], dtype=np.float64)
        self.rotor_angle = float(f.get("rotor_angle", 0.0))
        owner = np.asarray(f["owner"], dtype=np.int64)
        dom = np.asarray(f["dom"], dtype=np.int64)
        b = np.asarray(f["B"], dtype=np.float32)
        nl, nt = b.shape[:2]
        n2 = len(self.pts)
        self.nl, self.nt = nl, nt
        self.domains = list(f["domains"])
        kinds = np.array([AIR_KIND] + [_kind(n) for n in self.domains], dtype=np.int8)  # domain numbers are 1-based
        self.domain_kind = kinds
        groups = dom[owner]  # (nl, nt)
        self.groups = groups  # domain number of every prism
        self.kind = kinds[groups]
        k = np.arange(nl)[:, None, None]
        cells = np.concatenate([self.tris[None] + k * n2, self.tris[None] + (k + 1) * n2], axis=2).reshape(-1, 6)
        p = self.pts[self.tris]
        area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                            - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))
        vol = (area[None, :] * np.diff(self.levels)[:, None]).ravel()
        self._cells, self._vol = cells, vol
        self.corner = corner_average(cells, groups.ravel(), b.reshape(-1, 3), vol).reshape(nl, nt, 6, 3)
        r = np.hypot(self.pts[:, 0], self.pts[:, 1])
        self.r_range = (float(r.min()), float(r.max()))
        ang = np.degrees(np.arctan2(self.pts[:, 1], self.pts[:, 0]))
        self.full = float(ang.max() - ang.min()) > 300.0
        self.theta_range = (0.0, 360.0) if self.full else (float(max(ang.min(), 0.0)), float(ang.max()))
        # symmetry of the solved part (for the whole machine): axial mirror (+1 / −1 / 0) and the sector copies
        self.mirror = int(f.get("mirror", 0))
        self.sector_deg = float(f.get("sector_deg", self.theta_range[1] - self.theta_range[0]))
        self.antiperiodic = bool(f.get("antiperiodic", False))
        self.repeats = int(f.get("repeats", 1)) if not self.full else 1
        z0, z1 = float(self.levels[0]), float(self.levels[-1])
        self.z_range = (-z1, z1) if self.mirror else (z0, z1)
        # a position from the winding symmetry: the solved field turned by ``turn`` [deg] about the axis, × sign
        self.turn = float(f.get("turn_deg", 0.0) or 0.0)
        self.field_sign = int(f.get("field_sign", 1) or 1)
        self._cache: dict = {}  # body surfaces (shared by the turned copies)

    def with_turn(self, turn_deg: float, field_sign: int, rotor_angle: float | None = None) -> Field3d:
        """The same solution as the field of another rotor position (winding symmetry): turned by ``turn_deg`` about
        the axis and multiplied by ``field_sign`` – shares the arrays (and the body surfaces) of this one."""
        import copy

        out = copy.copy(self)
        out.turn, out.field_sign = float(turn_deg), int(field_sign)
        out.rotor_angle = self.rotor_angle if rotor_angle is None else float(rotor_angle)
        return out

    def prism_centres(self) -> np.ndarray:
        """Centres (nl·nt, 3) [mm] of the prisms of the solved part, where they are in the machine (turned with a
        position from the winding symmetry)."""
        c2 = self.pts[self.tris].mean(axis=1)
        zc = 0.5 * (self.levels[:-1] + self.levels[1:])
        xyz = np.concatenate([np.broadcast_to(c2, (self.nl, self.nt, 2)),
                              np.broadcast_to(zc[:, None, None], (self.nl, self.nt, 1))], axis=2).reshape(-1, 3)
        if self.turn:
            xyz[:, :2] = _rot2(xyz[:, :2], self.turn)
        return xyz

    def with_prism_magnitude(self, values: np.ndarray) -> Field3d:
        """A copy of this field whose |B| is ``values`` (nl·nt,) per prism – averaged onto the corners per domain as
        the solution itself (stored as the vector (value, 0, 0): the surfaces and cuts show it as |B|)."""
        import copy

        out = copy.copy(self)
        vec = np.zeros((len(values), 3))
        vec[:, 0] = np.nan_to_num(values)
        out.corner = corner_average(self._cells, self.groups.ravel(), vec, self._vol).reshape(self.nl, self.nt, 6, 3)
        out._cache = {}
        return out

    @property
    def whole_theta(self) -> tuple[float, float]:
        """θ range of the whole machine [deg]."""
        return (0.0, 360.0) if (self.full or self.repeats > 1) else self.theta_range

    # ---------------------------------------------------------------- helpers
    def _layer(self, z) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        k = np.clip(np.searchsorted(self.levels, z, side="right") - 1, 0, self.nl - 1)
        w = np.clip((z - self.levels[k]) / (self.levels[k + 1] - self.levels[k]), 0.0, 1.0)
        return k, w

    def _value(self, k, t, lam, w) -> np.ndarray:
        """B at barycentric ``lam`` (…, 3) in triangle ``t`` of prism layer ``k`` at the height fraction ``w``."""
        c = self.corner[k, t]  # (…, 6, 3)
        bot = np.einsum("...i,...ij->...j", lam, c[..., :3, :])
        top = np.einsum("...i,...ij->...j", lam, c[..., 3:, :])
        w = np.asarray(w)[..., None]
        return (1.0 - w) * bot + w * top

    def at(self, xyz: np.ndarray, with_domain: bool = False) -> tuple:
        """B (n, 3) [T] at points (n, 3) [mm] anywhere in the machine (NaN outside the model) and the kind of region
        there (-1 outside): points of another sector or of the mirrored half are mapped onto the solved part.
        ``with_domain``: also the domain number there (0 outside, see :class:`Cut`)."""
        xyz = np.array(xyz, dtype=np.float64).reshape(-1, 3)
        if self.turn:  # a turned field: look up the solved field at the points turned back
            xyz[:, :2] = _rot2(xyz[:, :2], -self.turn)
        k = np.zeros(len(xyz), dtype=int)
        if not self.full:
            th = np.mod(np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), 360.0)
            k = np.floor((th - self.theta_range[0]) / self.sector_deg + 1e-12).astype(int)
            k = np.where((th >= self.theta_range[0] - 1e-9) & (th <= self.theta_range[1] + 1e-9), 0, k)
            xyz[:, :2] = _rot2(xyz[:, :2], -k * self.sector_deg)
        low = (xyz[:, 2] < 0) if self.mirror else np.zeros(len(xyz), bool)
        xyz[low, 2] *= -1
        b, kind, dom = self._at_base(xyz)
        b[low, :2] *= -self.mirror
        b[low, 2] *= self.mirror
        b[:, :2] = _rot2(b[:, :2], k * self.sector_deg)
        if self.antiperiodic:
            b *= np.where(k % 2 == 1, -1.0, 1.0)[:, None]
        if self.turn:
            b[:, :2] = _rot2(b[:, :2], self.turn)
        return (b * self.field_sign, kind, dom) if with_domain else (b * self.field_sign, kind)

    def magnitude_at(self, xyz: np.ndarray) -> np.ndarray:
        """|B| (n,) [T] at points (n, 3) [mm] (:meth:`at`; NaN outside the model)."""
        return np.linalg.norm(self.at(xyz)[0], axis=1)

    def _at_base(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`at` inside the solved part (B, kind, domain number)."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        t, lam, inside = locate(self.pts, self.tris, xyz[:, :2])
        k, w = self._layer(xyz[:, 2])
        inside &= (xyz[:, 2] >= self.levels[0] - 1e-9) & (xyz[:, 2] <= self.levels[-1] + 1e-9)
        b = self._value(k, t, lam, w)
        b[~inside] = np.nan
        kind = np.where(inside, self.kind[k, t], -1).astype(np.int8)
        dom = np.where(inside, self.groups[k, t], 0).astype(np.int32)
        return b, kind, dom

    # ---------------------------------------------------------------- body surfaces
    def surface(self, shown: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_surface` of the solved part, computed once per ``shown`` (shared with :meth:`with_turn` copies).
        ``shown``: bool per domain number (0 … len(domains)) – the bodies drawn (default: every solid body); the
        surface then closes where a hidden body touches a shown one."""
        key = None if shown is None else np.asarray(shown, dtype=bool).tobytes()
        if ("surface", key) not in self._cache:
            solid = self.kind >= COIL_KIND if shown is None else np.asarray(shown, dtype=bool)[self.groups]
            self._cache[("surface", key)] = self._surface(solid)
        tri, b, self.surface_mesh = self._cache[("surface", key)]
        return tri, b

    def solid_domains(self) -> np.ndarray:
        """Bool per domain number: a solid body (iron, magnet, coil)."""
        return self.domain_kind >= COIL_KIND

    def _surface(self, solid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The surfaces of the bodies ``solid`` (nl, nt) – by default the irons, magnets and coils – from the prism
        mesh: the faces between a prism of a body and one outside (or the end of the domain), each with B of its body
        side at the corners – the field just inside the body, interpolated like the solution. Returns (triangles
        (m, 3, 3) [mm], B (m, 3, 3), the element edges on these faces (k, 2, 3))."""
        lv = self.levels
        n2 = len(self.pts)
        xyz, bb, lines = [], [], []
        # horizontal faces at the levels: solid below xor solid above
        lo_side = np.vstack([np.zeros((1, self.nt), bool), solid])  # the prism below level k
        hi_side = np.vstack([solid, np.zeros((1, self.nt), bool)])  # the prism above level k
        for k in range(self.nl + 1):
            low = lo_side[k]
            high = hi_side[k]
            for sel, layer, corners in ((low & ~high, k - 1, slice(3, 6)), (high & ~low, k, slice(0, 3))):
                t = np.flatnonzero(sel)
                if not len(t):
                    continue
                p = np.concatenate([self.pts[self.tris[t]], np.full((len(t), 3, 1), lv[k])], axis=2)
                xyz.append(p)
                lines.append(np.stack([p, p[:, [1, 2, 0]]], axis=2).reshape(-1, 2, 3))
                bb.append(self.corner[layer, t][:, corners])
        # vertical faces: 2D edges between a solid and a non-solid triangle (or the boundary of the 2D mesh)
        e_nodes = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        e_tri = np.tile(np.arange(self.nt), 3)
        e_loc = np.repeat(np.arange(3), self.nt)
        key = np.sort(e_nodes, axis=1) @ np.array([n2, 1], dtype=np.int64)
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        first = np.r_[True, key_s[1:] != key_s[:-1]]
        grp = np.cumsum(first) - 1
        cnt = np.bincount(grp)
        # partner of every edge (-1 on the boundary)
        partner = np.full(len(key), -1)
        pairs = np.flatnonzero(cnt[grp] == 2)
        a_idx = order[pairs[first[pairs]]]
        b_idx = order[pairs[~first[pairs]]]
        partner[a_idx] = e_tri[b_idx]
        partner[b_idx] = e_tri[a_idx]
        for k in range(self.nl):
            mine = solid[k, e_tri]
            other = np.where(partner >= 0, solid[k, np.maximum(partner, 0)], False)
            sel = np.flatnonzero(mine & ~other)
            if not len(sel):
                continue
            t, loc = e_tri[sel], e_loc[sel]
            i0, i1 = loc, (loc + 1) % 3
            p0 = self.pts[self.tris[t, i0]]
            p1 = self.pts[self.tris[t, i1]]
            c = self.corner[k, t]  # (m, 6, 3)
            r = np.arange(len(t))
            b00, b10 = c[r, i0], c[r, i1]  # bottom
            b01, b11 = c[r, 3 + i0], c[r, 3 + i1]  # top
            z0 = np.full((len(t), 1), lv[k])
            z1 = np.full((len(t), 1), lv[k + 1])
            q00, q10 = np.hstack([p0, z0]), np.hstack([p1, z0])
            q01, q11 = np.hstack([p0, z1]), np.hstack([p1, z1])
            xyz += [np.stack([q00, q10, q11], axis=1), np.stack([q00, q11, q01], axis=1)]
            lines += [np.stack([q00, q10], axis=1), np.stack([q01, q11], axis=1), np.stack([q00, q01], axis=1),
                      np.stack([q10, q11], axis=1)]
            bb += [np.stack([b00, b10, b11], axis=1), np.stack([b00, b11, b01], axis=1)]
        seg = np.concatenate(lines) if lines else np.zeros((0, 2, 3))  # the element edges on it
        if not xyz:
            return np.zeros((0, 3, 3)), np.zeros((0, 3, 3), dtype=np.float32), seg
        return np.concatenate(xyz), np.concatenate(bb).astype(np.float32), seg

    # ---------------------------------------------------------------- cuts
    def cut_z(self, z: float) -> Cut:
        """The plane z = const."""
        z = float(np.clip(z, *self.z_range))
        k, w = self._layer(z)
        c = self.corner[int(k)]
        b = (1.0 - float(w)) * c[:, :3] + float(w) * c[:, 3:]
        xyz = np.concatenate([self.pts[self.tris], np.full((self.nt, 3, 1), z)], axis=2)
        kind = self.kind[int(k)].copy()
        dom = self.groups[int(k)].astype(np.int32)
        mesh = np.stack([xyz, xyz[:, [1, 2, 0]]], axis=2).reshape(-1, 2, 3)
        return Cut(xyz, b, kind, mesh, np.repeat(kind, 3), dom, np.repeat(dom, 3))

    def _extrude(self, t: np.ndarray, lam0: np.ndarray, lam1: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> Cut:
        """Quads over all prism layers between the points ``p0``/``p1`` (m, 2) with barycentric coordinates
        ``lam0``/``lam1`` (m, 3) in the triangles ``t`` (m,): two triangles per quad and layer."""
        m = len(t)
        if not m:
            return Cut.empty()
        nl = self.nl
        c = self.corner[:, t]  # (nl, m, 6, 3)
        v = {}
        for name, lam in (("0", lam0), ("1", lam1)):
            v["b" + name] = np.einsum("mi,lmij->lmj", lam, c[:, :, :3])
            v["t" + name] = np.einsum("mi,lmij->lmj", lam, c[:, :, 3:])
        zb = np.broadcast_to(self.levels[:-1, None], (nl, m))
        zt = np.broadcast_to(self.levels[1:, None], (nl, m))

        def pt(p, z):
            return np.concatenate([np.broadcast_to(p, (nl, m, 2)), z[..., None]], axis=-1)

        a, b_, cc, d = pt(p0, zb), pt(p1, zb), pt(p1, zt), pt(p0, zt)
        xyz = np.concatenate([np.stack([a, b_, cc], axis=2), np.stack([a, cc, d], axis=2)]).reshape(-1, 3, 3)
        bb = np.concatenate([np.stack([v["b0"], v["b1"], v["t1"]], axis=2),
                             np.stack([v["b0"], v["t1"], v["t0"]], axis=2)]).reshape(-1, 3, 3)
        kind = np.concatenate([self.kind[:, t], self.kind[:, t]]).reshape(-1)
        dom = np.concatenate([self.groups[:, t], self.groups[:, t]]).reshape(-1).astype(np.int32)
        return Cut(xyz, bb, kind, dom=dom)

    def _cut_lines(self, t: np.ndarray, paths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The mesh on an extruded cut: in every prism layer the vertical edges at both ends of the path of each
        crossed triangle and the path at the bottom and top of the layer. ``paths`` (m, q, 2) [mm]. Returns the
        segments, their kind and domain."""
        m, q = paths.shape[:2]
        if not m:
            return np.zeros((0, 2, 3)), np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int32)
        nl = self.nl
        zb = np.broadcast_to(self.levels[:-1, None, None, None], (nl, m, q, 1))
        zt = np.broadcast_to(self.levels[1:, None, None, None], (nl, m, q, 1))
        pb = np.concatenate([np.broadcast_to(paths, (nl, m, q, 2)), zb], axis=-1)  # (nl, m, q, 3)
        pt = np.concatenate([np.broadcast_to(paths, (nl, m, q, 2)), zt], axis=-1)
        kind = self.kind[:, t]  # (nl, m)
        dom = self.groups[:, t].astype(np.int32)
        segs, kinds, doms = [], [], []
        for j in (0, q - 1):  # vertical edges at the ends
            segs.append(np.stack([pb[:, :, j], pt[:, :, j]], axis=2).reshape(-1, 2, 3))
            kinds.append(kind.reshape(-1))
            doms.append(dom.reshape(-1))
        for pp in (pb, pt):  # the path at the bottom and the top of the layer
            segs.append(np.stack([pp[:, :, :-1], pp[:, :, 1:]], axis=3).reshape(-1, 2, 3))
            kinds.append(np.repeat(kind.reshape(-1), q - 1))
            doms.append(np.repeat(dom.reshape(-1), q - 1))
        return np.concatenate(segs), np.concatenate(kinds), np.concatenate(doms)

    def cut_theta(self, theta_deg: float) -> Cut:
        """The half-plane θ = const (r–z section)."""
        lo, hi = self.theta_range
        th = math.radians(float(np.clip(theta_deg, lo + 1e-6, hi - 1e-6)))
        c, s = math.cos(th), math.sin(th)
        p = self.pts[self.tris]  # (t, 3, 2)
        xr = c * p[..., 0] + s * p[..., 1]  # along the ray
        yr = -s * p[..., 0] + c * p[..., 1]  # across it
        pos = yr >= 0.0
        rows, cols_s, cols_l = [], [], []
        for e in range(3):
            a, b = e, (e + 1) % 3
            cross = pos[:, a] != pos[:, b]
            idx = np.flatnonzero(cross)
            sp = yr[idx, a] / (yr[idx, a] - yr[idx, b])
            rows.append(idx)
            cols_s.append(sp)
            cols_l.append(np.full(len(idx), e))
        idx, sp, edge = np.concatenate(rows), np.concatenate(cols_s), np.concatenate(cols_l)
        order = np.lexsort((edge, idx))
        idx, sp, edge = idx[order], sp[order], edge[order]
        if len(idx) % 2 or (len(idx) and not np.all(idx[0::2] == idx[1::2])):  # every crossed triangle: 2 edges
            uniq, cnt = np.unique(idx, return_counts=True)
            keep = np.isin(idx, uniq[cnt == 2])
            idx, sp, edge = idx[keep], sp[keep], edge[keep]
        t = idx[0::2]
        lam = np.zeros((len(idx), 3))
        rr = np.arange(len(idx))
        lam[rr, edge] = 1.0 - sp
        lam[rr, (edge + 1) % 3] = sp
        r = np.einsum("ni,ni->n", lam, xr[idx])
        ok = (r[0::2] > 0) & (r[1::2] > 0)  # the ray, not the opposite half of the line
        t, l0, l1, r0, r1 = t[ok], lam[0::2][ok], lam[1::2][ok], r[0::2][ok], r[1::2][ok]
        d = np.array([c, s])
        cut = self._extrude(t, l0, l1, r0[:, None] * d, r1[:, None] * d)
        cut.mesh, cut.mesh_kind, cut.mesh_dom = self._cut_lines(t, np.stack([r0[:, None] * d, r1[:, None] * d],
                                                                             axis=1))
        return cut

    def cut_r(self, radius: float) -> Cut:
        """The cylinder r = const (the unrolled slice at that radius)."""
        r = float(np.clip(radius, self.r_range[0] + 1e-6, self.r_range[1] - 1e-6))
        p = self.pts[self.tris]
        hits = []  # (triangle, edge, s, angle)
        for e in range(3):
            a, b = p[:, e], p[:, (e + 1) % 3]
            d = b - a
            qa = (d * d).sum(1)
            qb = 2 * (a * d).sum(1)
            qc = (a * a).sum(1) - r * r
            disc = qb * qb - 4 * qa * qc
            good = disc >= 0
            sq = np.sqrt(np.where(good, disc, 0.0))
            for sgn in (-1.0, 1.0):
                sp = (-qb + sgn * sq) / (2 * np.maximum(qa, 1e-300))
                sel = np.flatnonzero(good & (sp >= 0) & (sp < 1) & ((sgn > 0) | (sq > 0)))
                xy = a[sel] + sp[sel, None] * d[sel]
                hits.append((sel, np.full(len(sel), e), sp[sel], np.arctan2(xy[:, 1], xy[:, 0])))
        idx = np.concatenate([h[0] for h in hits])
        edge = np.concatenate([h[1] for h in hits])
        sp = np.concatenate([h[2] for h in hits])
        ang = np.concatenate([h[3] for h in hits])
        if self.full:
            ang = np.mod(ang, 2 * np.pi)
        order = np.lexsort((ang, idx))
        idx, edge, sp, ang = idx[order], edge[order], sp[order], ang[order]
        lam = np.zeros((len(idx), 3))
        rr = np.arange(len(idx))
        lam[rr, edge] = 1.0 - sp
        lam[rr, (edge + 1) % 3] = sp
        segs_t, segs_l0, segs_l1, segs_a0, segs_a1 = [], [], [], [], []
        starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
        ends = np.r_[starts[1:], len(idx)]
        for s0, s1 in zip(starts, ends, strict=True):
            n = s1 - s0
            if n < 2:
                continue
            a_seg = ang[s0:s1]
            if self.full and a_seg[-1] - a_seg[0] > np.pi:  # the triangle straddles θ = 0
                a_seg = np.where(a_seg > np.pi, a_seg - 2 * np.pi, a_seg)
                o = np.argsort(a_seg)
                a_seg = a_seg[o]
                lam_seg = lam[s0:s1][o]
            else:
                lam_seg = lam[s0:s1]
            for j in range(0, n - 1, 2):
                segs_t.append(idx[s0])
                segs_l0.append(lam_seg[j])
                segs_l1.append(lam_seg[j + 1])
                segs_a0.append(a_seg[j])
                segs_a1.append(a_seg[j + 1])
        if not segs_t:
            return Cut.empty()
        t = np.array(segs_t)
        l0, l1 = np.array(segs_l0), np.array(segs_l1)
        a0, a1 = np.array(segs_a0), np.array(segs_a1)
        n_sub = np.maximum(1, np.ceil(r * np.abs(a1 - a0) / ARC_STEP_MM).astype(int))
        rep = np.repeat(np.arange(len(t)), n_sub)
        j = np.arange(len(rep)) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
        f0 = (j / n_sub[rep])[:, None]
        f1 = ((j + 1) / n_sub[rep])[:, None]
        lam0 = l0[rep] + f0 * (l1[rep] - l0[rep])
        lam1 = l0[rep] + f1 * (l1[rep] - l0[rep])
        ang0 = a0[rep] + f0[:, 0] * (a1[rep] - a0[rep])
        ang1 = a0[rep] + f1[:, 0] * (a1[rep] - a0[rep])
        p0 = r * np.column_stack([np.cos(ang0), np.sin(ang0)])
        p1 = r * np.column_stack([np.cos(ang1), np.sin(ang1)])
        cut = self._extrude(t[rep], lam0, lam1, p0, p1)
        q = int(min(max(n_sub.max(), 1), 16)) + 1  # the arcs of the mesh lines: q points each
        aa = a0[:, None] + np.linspace(0.0, 1.0, q)[None, :] * (a1 - a0)[:, None]
        cut.mesh, cut.mesh_kind, cut.mesh_dom = self._cut_lines(t, r * np.stack([np.cos(aa), np.sin(aa)], axis=-1))
        return cut

    # ---------------------------------------------------------------- arrows
    def arrows(self, which: str, value: float, n: int = 28, z_range: tuple | None = None,
               whole: bool = False, with_domain: bool = False) -> tuple:
        """Sample points on a cut (``which``: "z", "theta" or "r" at ``value``) for arrows of the in-plane flux
        density: points (k, 3) [mm], the in-plane B (k, 3) [T] and the kind of region (k,) – with ``with_domain``
        also the domain number (k,); ``whole``: around the whole machine."""
        z0, z1 = z_range or self.z_range
        r0, r1 = self.r_range
        a0, a1 = (math.radians(v) for v in (self.whole_theta if whole else self.theta_range))
        if whole and which != "theta":
            n = int(n * min(max(self.repeats, 1), 4) ** 0.5)
        if which == "z":
            rr, aa = np.meshgrid(np.linspace(r0, r1, n + 2)[1:-1], np.linspace(a0, a1, int(n * 1.5) + 2)[1:-1])
            xyz = np.column_stack([(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel(), np.full(rr.size, value)])
        elif which == "theta":
            th = math.radians(value)
            rr, zz = np.meshgrid(np.linspace(r0, r1, n + 2)[1:-1], np.linspace(z0, z1, n + 2)[1:-1])
            xyz = np.column_stack([(rr * math.cos(th)).ravel(), (rr * math.sin(th)).ravel(), zz.ravel()])
        else:
            aa, zz = np.meshgrid(np.linspace(a0, a1, int(n * 1.5) + 2)[1:-1], np.linspace(z0, z1, n + 2)[1:-1])
            xyz = np.column_stack([(value * np.cos(aa)).ravel(), (value * np.sin(aa)).ravel(), zz.ravel()])
        b, kind, dom = self.at(xyz, with_domain=True)
        th = np.arctan2(xyz[:, 1], xyz[:, 0])
        er = np.column_stack([np.cos(th), np.sin(th), np.zeros(len(th))])
        et = np.column_stack([-np.sin(th), np.cos(th), np.zeros(len(th))])
        if which == "z":
            b = b * np.array([1.0, 1.0, 0.0])
        elif which == "theta":
            b = (b * er).sum(1)[:, None] * er + b[:, 2:3] * np.array([0.0, 0.0, 1.0])
        else:
            b = (b * et).sum(1)[:, None] * et + b[:, 2:3] * np.array([0.0, 0.0, 1.0])
        return (xyz, b, kind, dom) if with_domain else (xyz, b, kind)


def slab_range(f: Field3d, model) -> tuple[float, float]:
    """z range of the discs (without the end air) of the AFM ``model``, as the default extent of the views."""
    try:
        return float(model.layers[1].z0), float(model.layers[-2].z1)
    except (AttributeError, IndexError):
        return f.z_range


# ------------------------------------------------------------------------------------------------ model surface, clipping
def refine(xyz: np.ndarray, corner: np.ndarray | None = None, h: float = 1.5,
           max_steps: int = 14, only=None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Triangles ``xyz`` (m, 3, 3) split at the middle of their longest edge until no edge is longer than ``h`` [mm]
    (smooth field colours on large faces, clean edges at a cut). ``corner`` (m, 3, k): values at the corners,
    interpolated linearly. ``only`` (triangles -> mask): the triangles worth splitting further, e.g. those a cut still
    crosses. Returns (triangles, corner values, index of the original triangle of each)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    parent = np.arange(len(xyz))
    for _ in range(max_steps):
        if not len(xyz):
            break
        edges = np.linalg.norm(xyz[:, [1, 2, 0]] - xyz, axis=2)  # edge i: corner i -> i + 1
        i = np.argmax(edges, axis=1)
        sel = np.flatnonzero(edges[np.arange(len(xyz)), i] > h)
        if only is not None and len(sel):
            sel = sel[only(xyz[sel])]
        if not len(sel):
            break
        keep = np.ones(len(xyz), bool)
        keep[sel] = False
        k = i[sel]
        rows = np.arange(len(sel))
        order = np.stack([k, (k + 1) % 3, (k + 2) % 3], axis=1)
        new = [xyz[keep]]
        cnew = [corner[keep]] if corner is not None else None
        for arr, out in ((xyz, new), (corner, cnew)):
            if arr is None:
                continue
            t = arr[sel][rows[:, None], order]  # (s, 3, …) with the longest edge first
            mid = 0.5 * (t[:, 0] + t[:, 1])
            out.append(np.stack([t[:, 0], mid, t[:, 2]], axis=1))
            out.append(np.stack([mid, t[:, 1], t[:, 2]], axis=1))
        xyz = np.concatenate(new)
        corner = np.concatenate(cnew) if corner is not None else None
        parent = np.concatenate([parent[keep], parent[sel], parent[sel]])
    return xyz, corner, parent


def coordinate(key: str, pts: np.ndarray, full: bool = False) -> np.ndarray:
    """z [mm], θ [deg] or r [mm] of points (…, 3)."""
    if key == "z":
        return pts[..., 2]
    if key == "r":
        return np.hypot(pts[..., 0], pts[..., 1])
    th = np.degrees(np.arctan2(pts[..., 1], pts[..., 0]))
    return np.mod(th, 360.0) if full else th


def kept(pts: np.ndarray, cuts: dict, full: bool = False, skip: str | None = None) -> np.ndarray:
    """Points (n, 3) on the kept side of every cut (``cuts``: key -> (value, invert); not invert: the side below z,
    below θ, inside r). ``skip``: a cut not to apply (its own cut face)."""
    keep = np.ones(len(pts), bool)
    for key, (value, invert) in cuts.items():
        if key == skip:
            continue
        below = coordinate(key, pts, full) <= value
        keep &= ~below if invert else below
    return keep


def clip(xyz: np.ndarray, b: np.ndarray, cuts: dict, full: bool = False, h: float = 1.0,
         skip: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The triangles ``xyz`` (with B ``b`` at the corners) on the kept side of the ``cuts`` (see :func:`kept`); the
    triangles that a cut crosses are refined to ``h`` first, so that the cut edge is clean."""
    if not cuts or not len(xyz):
        return xyz, b
    cross = np.zeros(len(xyz), bool)
    for key, (value, _inv) in cuts.items():
        if key == skip:
            continue
        c = coordinate(key, xyz, full)
        cross |= (c.min(axis=1) < value) & (c.max(axis=1) > value)
    fine, b_fine, _parent = refine(xyz[cross], b[cross], h)
    xyz = np.concatenate([xyz[~cross], fine])
    b = np.concatenate([b[~cross], b_fine])
    keep = kept(xyz.mean(axis=1), cuts, full, skip=skip)
    return xyz[keep], b[keep]


def period_magnitude_stats(fields: list, points: np.ndarray, rotor: np.ndarray,
                           pitch_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(mean, largest) |B| over one electrical period at ``points`` (n, 3) [mm] given where they are at the first
    position;
    ``fields``: the fields of rotor positions equally spaced over half an electrical period (end point excluded),
    each with ``magnitude_at`` and ``rotor_angle`` [deg mech.]; ``rotor`` (n,): the points that move with the rotor.

    Half a period on, the field reverses (B → −B at every point of the stator frame, rotor one pole pitch
    ``pitch_deg`` on), so |B| over the half period is that of the whole period. Stator and air points keep their
    place; a rotor point is followed: at position i it is turned by the rotor angle travelled, and its second half
    period is the field of position i one pole pitch further on. Points that fall outside the model (NaN) at a
    position are left out (NaN where never inside)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rotor = np.asarray(rotor, dtype=bool)
    total, count = np.zeros(len(pts)), np.zeros(len(pts))
    peak = np.full(len(pts), np.nan)
    a0 = float(fields[0].rotor_angle)

    def add(f, mask, turn, weight):
        if not mask.any():
            return
        p = pts[mask].copy()
        if turn:
            p[:, :2] = _rot2(p[:, :2], turn)
        mag = f.magnitude_at(p)
        ok = np.isfinite(mag)
        idx = np.flatnonzero(mask)[ok]
        total[idx] += weight * mag[ok]
        count[idx] += weight
        peak[idx] = np.fmax(peak[idx], mag[ok])

    for f in fields:
        add(f, ~rotor, 0.0, 1.0)
        delta = float(f.rotor_angle) - a0
        for extra in (0.0, pitch_deg):
            add(f, rotor, delta + extra, 0.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1e-30), np.nan), peak


def _rot2(xy: np.ndarray, deg) -> np.ndarray:
    """2D points (n, 2) turned by ``deg`` (scalar or (n,)) about the axis."""
    a = np.radians(np.broadcast_to(np.asarray(deg, dtype=float), (len(xy),)))
    c, s_ = np.cos(a), np.sin(a)
    return np.column_stack([c * xy[:, 0] - s_ * xy[:, 1], s_ * xy[:, 0] + c * xy[:, 1]])


def _turn(xyz: np.ndarray, b: np.ndarray | None, deg: float, sign: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Points (…, 3) and vectors (…, 3) turned by ``deg`` about the axis, the vectors times ``sign``."""
    shape = xyz.shape
    x = xyz.reshape(-1, 3).copy()
    x[:, :2] = _rot2(x[:, :2], deg)
    if b is None:
        return x.reshape(shape), None
    v = b.reshape(-1, 3).astype(np.float64).copy()
    v[:, :2] = _rot2(v[:, :2], deg)
    return x.reshape(shape), (sign * v).reshape(b.shape)


def _mirrored(xyz: np.ndarray, b: np.ndarray | None, s: int) -> tuple[np.ndarray, np.ndarray | None]:
    """The mirror image about z = 0: z → −z; B_z · s, B_r and B_θ · −s."""
    x = xyz.copy()
    x[..., 2] *= -1
    if b is None:
        return x, None
    v = b.astype(np.float64).copy()
    v[..., :2] *= -s
    v[..., 2] *= s
    return x, v


class Machine:
    """The field of a :class:`Field3d` in the whole machine: the solved part (one sector, possibly the upper half)
    with its mirror image and – with ``whole`` – its copies around the axis (anti-periodic: B reversed in every other
    copy). A position from the winding symmetry (``turn_deg``, ``field_sign`` of the field dict) shows the solved field
    turned: in the sector view cut back to the sector. Triangles / segments come back in the shapes of
    :class:`Field3d`."""

    def __init__(self, f: Field3d):
        self.f = f

    @property
    def turned(self) -> bool:
        return bool(self.f.turn) or self.f.field_sign != 1

    def _placements(self, whole: bool, sectors=None) -> list[tuple[float, float]]:
        """(angle [deg], sign) of the copies of the solved part: the sector itself (turned with the field) or all
        sectors; a turned field in the sector view: the two copies that cover the sector."""
        f = self.f
        a = -1.0 if f.antiperiodic else 1.0
        if f.full or f.repeats <= 1:
            return [(f.turn, float(f.field_sign))]
        if whole:
            ks = range(f.repeats) if sectors is None else sectors
            return [(f.turn + k * f.sector_deg, f.field_sign * a ** k) for k in ks]
        if sectors is not None:
            return [(f.turn + k * f.sector_deg, f.field_sign * a ** k) for k in sectors]
        if not f.turn:
            return [(0.0, float(f.field_sign))]
        k0 = math.floor(f.turn / f.sector_deg + 1e-12)
        return [(f.turn - k * f.sector_deg, f.field_sign * a ** k) for k in (k0, k0 + 1)]

    def _window(self, xyz, b, kind, whole: bool, h: float | None = None):
        """Triangles of a turned field cut back to the sector (sector view); others unchanged."""
        f = self.f
        if whole or f.full or f.repeats <= 1 or not f.turn or not len(xyz):
            return xyz, b, kind
        lo, hi = f.theta_range
        th = np.mod(np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])), 360.0)
        if b is None and kind is None or xyz.ndim == 3 and xyz.shape[1] == 2:  # segments: keep by the mid point
            mid = th.mean(axis=-1) if xyz.ndim == 3 else th
            keep = (mid >= lo) & (mid <= hi)
            return xyz[keep], None if b is None else b[keep], None if kind is None else kind[keep]
        if kind is not None:  # cut faces: keep whole triangles by their centroid (they are small)
            c = np.mod(np.degrees(np.arctan2(xyz[..., 1].mean(-1), xyz[..., 0].mean(-1))), 360.0)
            keep = (c >= lo) & (c <= hi)
            return xyz[keep], None if b is None else b[keep], kind[keep]
        h = h or 1.0
        for value, invert in ((hi, False), (lo, True)):
            xyz, b = clip(xyz, b, {"theta": (value, invert)}, True, h)
        return xyz, b, kind

    def _copies(self, xyz, b, kind, whole: bool, sectors=None, mirror: bool = True, h: float | None = None):
        """The solved part's triangles (xyz (m, 3, 3), b or None, kind or None) mirrored and copied."""
        f = self.f
        parts = [(xyz, b, kind)]
        if f.mirror and mirror:
            mx, mb = _mirrored(xyz, b, f.mirror)
            parts.append((mx, mb, kind))
        out = []
        for ang, sign in self._placements(whole, sectors):
            for x, v, kd in parts:
                tx, tv = _turn(x, v, ang, sign) if (ang or sign != 1.0) else (x, v)
                out.append((tx, tv, kd))
        xs = np.concatenate([o[0] for o in out]) if out else xyz
        bs = None if b is None else np.concatenate([o[1] for o in out])
        ks_ = None if kind is None else np.concatenate([o[2] for o in out])
        if sectors is None:
            xs, bs, ks_ = self._window(xs, bs, ks_, whole, h)
        return xs, bs, ks_

    def surface(self, whole: bool = False, h: float | None = None,
                shown: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(triangles, B at the corners, mesh segments) of the body surfaces. ``shown``: (solved part, mirrored half)
        bool per domain number – the bodies drawn (:meth:`Field3d.surface`; default: all solid bodies)."""
        f = self.f
        up, low = shown if shown is not None else (None, None)
        tri, b = f.surface(up)
        seg = f.surface_mesh
        if f.mirror:  # the mirrored half: its own bodies (another disc of the stack)
            tri_m, b_m = f.surface(low)
            seg_m = f.surface_mesh
            tri_m, b_m = _mirrored(tri_m, b_m, f.mirror)
            seg_m, _ = _mirrored(seg_m, None, f.mirror)
            tri, b = np.concatenate([tri, tri_m]), np.concatenate([b, b_m.astype(b.dtype)])
            seg = np.concatenate([seg, seg_m])
        tri, b, _ = self._copies(tri, b, None, whole, mirror=False, h=h)
        seg, _, _ = self._copies(seg, None, None, whole, mirror=False)
        return tri, b, seg

    def cut(self, key: str, value: float, whole: bool = False) -> Cut:
        """A cut through the machine (see :class:`Field3d`): the plane z, the half-plane θ (anywhere around the axis
        with ``whole``) or the cylinder r."""
        f = self.f
        if key == "z":  # only one side of the mid-plane
            low = f.mirror and value < 0
            cut = f.cut_z(-value if low else value)
            xyz, b, mesh = cut.xyz, cut.b, cut.mesh
            if low:
                xyz, b = _mirrored(xyz, b, f.mirror)
                mesh, _ = _mirrored(mesh, None, f.mirror)
            xyz, b, tags = self._copies(xyz, b, _tags(cut.kind, cut.dom), whole, mirror=False)
            mesh, _, mt = self._copies(mesh, None, _tags(cut.mesh_kind, cut.mesh_dom), whole, mirror=False)
            return _tagged(xyz, b, tags, mesh, mt)
        if key == "theta":
            th = float(value) - f.turn  # the half-plane of the solved field
            k = 0
            if not f.full:
                k = math.floor((th - f.theta_range[0]) / f.sector_deg + 1e-12)
                th -= k * f.sector_deg
            if f.full:
                th %= 360.0
            cut = f.cut_theta(th)
            sectors = [k] if (f.turn or whole) and not f.full else None
            if sectors is not None and whole:
                sectors = [k % max(f.repeats, 1)]
            xyz, b, tags = self._copies(cut.xyz, cut.b, _tags(cut.kind, cut.dom), whole, sectors)
            mesh, _, mt = self._copies(cut.mesh, None, _tags(cut.mesh_kind, cut.mesh_dom), whole, sectors)
            return _tagged(xyz, b, tags, mesh, mt)
        cut = f.cut_r(value)
        xyz, b, tags = self._copies(cut.xyz, cut.b, _tags(cut.kind, cut.dom), whole)
        mesh, _, mt = self._copies(cut.mesh, None, _tags(cut.mesh_kind, cut.mesh_dom), whole)
        return _tagged(xyz, b, tags, mesh, mt)


def _tags(kind: np.ndarray, dom: np.ndarray) -> np.ndarray:
    """(kind, domain) per triangle as one (m, 2) array (carried through the copies like the kind alone)."""
    dom = dom if len(dom) == len(kind) else np.zeros(len(kind), dtype=np.int32)
    return np.column_stack([np.asarray(kind, dtype=np.int32), np.asarray(dom, dtype=np.int32)])


def _tagged(xyz, b, tags, mesh, mesh_tags) -> Cut:
    tags = np.asarray(tags).reshape(-1, 2)
    mesh_tags = np.asarray(mesh_tags).reshape(-1, 2)
    return Cut(xyz, b, tags[:, 0].astype(np.int8), mesh, mesh_tags[:, 0].astype(np.int8),
               tags[:, 1].astype(np.int32), mesh_tags[:, 1].astype(np.int32))
