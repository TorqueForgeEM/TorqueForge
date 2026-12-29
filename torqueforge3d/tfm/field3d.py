"""The flux density of a 3D TFM solution on the body surfaces and on cuts (no Qt here) – the counterpart of
:mod:`torqueforge3d.afm.field3d` for the prism mesh of the TFM (a 2D mesh on the cylinder surface (u, z), extruded
along the radius; parallel-sided cores: the points of every level moved along θ).

The solution (:meth:`.fem3d.TfmSolution.element_field`) is B per prism. As for the AFM it is averaged onto the prism
corners per domain (sharp jumps at material interfaces, smooth inside). Inside a prism the field is interpolated
linearly on the three tetrahedra of the prism (a conforming split: every quadrilateral face is divided along the
diagonal from its corner with the lowest node number).

Cuts in the three directions of the machine – the same as for the AFM, through the prism corners in 3D:

* **axial** – the plane z = const;
* **circumferential** – the half-plane θ = const (an r–z section through the cores);
* **radial** – the cylinder r = const (e.g. the middle of the air gap: the unrolled air-gap surface).

Every cut is a set of triangles in 3D [mm] with B at their corners, the kind of region (:data:`AIR_KIND` …) and the
domain, and the lines where it crosses the prism faces (the mesh on the cut). The solved part (one pole pair, the upper
half of a mirror-symmetric UI / U machine) is completed by its mirror image (B_z even, B_r and B_θ odd) and, for the
whole machine, by its copies around the axis (periodic: one pole pair is a period).
"""

from __future__ import annotations

import math

import numpy as np

from torqueforge3d.afm.field3d import AIR_KIND, COIL_KIND, Cut, _kind, _mirrored, _turn
from torqueforge3d.afm.fieldmath import corner_average

# the six edges of a tetrahedron (local corners 0 … 3)
TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# prism faces as rings of local corners (0 … 2 bottom, 3 … 5 top)
PRISM_FACES = ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))


def _tet_table() -> dict[int, list[tuple[int, int, int]]]:
    """Sign pattern (bit i: corner i positive) -> triangles of the iso-surface as triples of edge numbers."""
    edge = {frozenset(e): i for i, e in enumerate(TET_EDGES)}
    out = {}
    for pat in range(16):
        pos = [i for i in range(4) if pat >> i & 1]
        neg = [i for i in range(4) if not pat >> i & 1]
        if len(pos) in (0, 4):
            out[pat] = []
        elif len(pos) in (1, 3):
            v, others = (pos[0], neg) if len(pos) == 1 else (neg[0], pos)
            out[pat] = [tuple(edge[frozenset((v, o))] for o in others)]
        else:
            a, b = pos
            c, d = neg
            q = [edge[frozenset((a, c))], edge[frozenset((a, d))], edge[frozenset((b, d))], edge[frozenset((b, c))]]
            out[pat] = [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return out


TET_TABLE = _tet_table()


class TfmField3d:
    """B of one 3D TFM solution at the corners of its prisms, its body surfaces and cuts (module docstring)."""

    def __init__(self, f: dict):
        self.tris = np.asarray(f["tris"], dtype=np.int64)
        nodes = np.asarray(f["nodes"], dtype=np.float64)  # (levels, n2, 3)
        self.n_lev, self.n2 = nodes.shape[:2]
        self.nodes = nodes.reshape(-1, 3)
        b = np.asarray(f["B"], dtype=np.float32)
        self.nl, self.nt = b.shape[:2]
        owner = np.asarray(f["owner"], dtype=np.int64)
        dom = np.asarray(f["dom"], dtype=np.int64)
        self.domains = list(f["domains"])
        self.domain_kind = np.array([AIR_KIND] + [_kind(n) for n in self.domains], dtype=np.int8)
        self.groups = dom[owner]  # (nl, nt) domain number of every prism
        self.kind = self.domain_kind[self.groups]
        self.rotor_angle = float(f.get("rotor_angle", 0.0))
        self.mirror = int(f.get("mirror", 0))
        self.glide = float(f.get("glide_deg", 0.0))  # claw pole: the mirror image turned by this angle (a glide)
        self.repeats = int(f.get("repeats", 1))
        self.sector_deg = float(f.get("sector_deg", 360.0))
        self.full = False
        self.antiperiodic = False
        self.turn, self.field_sign = 0.0, 1
        k = np.arange(self.nl)[:, None, None]
        self.cells = np.concatenate([self.tris[None] + k * self.n2, self.tris[None] + (k + 1) * self.n2],
                                    axis=2).reshape(-1, 6)  # (nl·nt, 6) global node numbers
        p = self.nodes[self.cells]
        vol = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]))
        self.corner = corner_average(self.cells, self.groups.ravel(), b.reshape(-1, 3), vol)  # (nl·nt, 6, 3)
        r = np.hypot(self.nodes[:, 0], self.nodes[:, 1])
        self.r_range = (float(r.min()), float(r.max()))
        z1 = float(self.nodes[:, 2].max())
        self.z_range = (-z1, z1) if self.mirror else (float(self.nodes[:, 2].min()), z1)
        u0, u1 = f.get("u_range", (None, None))
        r_g = float(f.get("r_g", 1.0))
        if u0 is not None:
            self.theta_range = (math.degrees(u0 / r_g), math.degrees(u1 / r_g))
        else:
            ang = np.degrees(np.arctan2(self.nodes[:, 1], self.nodes[:, 0]))
            self.theta_range = (float(ang.min()), float(ang.max()))
        # conforming tetrahedra: local corners of each prism ordered by the node numbers of its triangle
        order = np.argsort(self.tris, axis=1)
        s0, s1, s2 = order[:, 0], order[:, 1], order[:, 2]
        tets = np.stack([np.stack([s0, s1, s2, s2 + 3], 1), np.stack([s0, s1, s1 + 3, s2 + 3], 1),
                         np.stack([s0, s0 + 3, s1 + 3, s2 + 3], 1)], axis=1)  # (nt, 3, 4) local corners
        self.tet_local = np.broadcast_to(tets[None], (self.nl, self.nt, 3, 4)).reshape(-1, 3, 4)
        self._cache: dict = {}

    @property
    def whole_theta(self) -> tuple[float, float]:
        return (0.0, 360.0)

    def solid_domains(self) -> np.ndarray:
        return self.domain_kind >= COIL_KIND

    # ---------------------------------------------------------------- body surfaces
    def _surface_part(self, solid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Faces between a prism of the bodies ``solid`` (nl, nt) and one outside: (triangles (m, 3, 3) [mm], B at
        their corners, the element edges on them (k, 2, 3))."""
        nl, nt, n2 = self.nl, self.nt, self.n2
        X = self.nodes
        corner = self.corner.reshape(nl, nt, 6, 3)
        xyz, bb, lines = [], [], []
        lo_side = np.vstack([np.zeros((1, nt), bool), solid])
        hi_side = np.vstack([solid, np.zeros((1, nt), bool)])
        for k in range(nl + 1):  # the faces on the levels (constant r)
            for sel, layer, cs in ((lo_side[k] & ~hi_side[k], k - 1, slice(3, 6)),
                                   (hi_side[k] & ~lo_side[k], k, slice(0, 3))):
                t = np.flatnonzero(sel)
                if not len(t):
                    continue
                q = X[self.tris[t] + k * n2]
                xyz.append(q)
                lines.append(np.stack([q, q[:, [1, 2, 0]]], axis=2).reshape(-1, 2, 3))
                bb.append(corner[layer, t][:, cs])
        e_nodes = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        e_tri = np.tile(np.arange(nt), 3)
        e_loc = np.repeat(np.arange(3), nt)
        key = np.sort(e_nodes, axis=1) @ np.array([n2, 1], dtype=np.int64)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.r_[True, ks[1:] != ks[:-1]]
        grp = np.cumsum(first) - 1
        cnt = np.bincount(grp)
        partner = np.full(len(key), -1)
        pairs = np.flatnonzero(cnt[grp] == 2)
        a_idx, b_idx = order[pairs[first[pairs]]], order[pairs[~first[pairs]]]
        partner[a_idx], partner[b_idx] = e_tri[b_idx], e_tri[a_idx]
        for k in range(nl):  # the faces across the levels
            mine = solid[k, e_tri]
            other = np.where(partner >= 0, solid[k, np.maximum(partner, 0)], False)
            sel = np.flatnonzero(mine & ~other)
            if not len(sel):
                continue
            t, loc = e_tri[sel], e_loc[sel]
            i0, i1 = loc, (loc + 1) % 3
            n0, n1 = self.tris[t, i0], self.tris[t, i1]
            q00, q10 = X[n0 + k * n2], X[n1 + k * n2]
            q01, q11 = X[n0 + (k + 1) * n2], X[n1 + (k + 1) * n2]
            c = corner[k, t]
            r_ = np.arange(len(t))
            b00, b10, b01, b11 = c[r_, i0], c[r_, i1], c[r_, 3 + i0], c[r_, 3 + i1]
            xyz += [np.stack([q00, q10, q11], 1), np.stack([q00, q11, q01], 1)]
            bb += [np.stack([b00, b10, b11], 1), np.stack([b00, b11, b01], 1)]
            lines += [np.stack([q00, q10], 1), np.stack([q01, q11], 1), np.stack([q00, q01], 1),
                      np.stack([q10, q11], 1)]
        seg = np.concatenate(lines) if lines else np.zeros((0, 2, 3))
        if not xyz:
            return np.zeros((0, 3, 3)), np.zeros((0, 3, 3), np.float32), seg
        return np.concatenate(xyz), np.concatenate(bb).astype(np.float32), seg

    def _surface_of(self, shown) -> tuple:
        key = (None if shown is None else np.asarray(shown, bool).tobytes())
        if key not in self._cache:
            solid = (self.kind >= COIL_KIND) if shown is None else np.asarray(shown, bool)[self.groups]
            self._cache[key] = self._surface_part(solid)
        return self._cache[key]

    def surface(self, whole: bool = False, shown=None) -> tuple:
        """(triangles, B at the corners, mesh segments) of the body surfaces of the solved part with its mirror
        image (and, ``whole``, its copies around the axis). ``shown``: bool per domain number (default: every solid
        body), or (solved part, mirrored half) – the bodies drawn; the surface closes where a hidden body touches a
        shown one."""
        up, low = shown if isinstance(shown, tuple) else (shown, shown)
        tri, b, seg = self._surface_of(up)
        if self.mirror:  # the mirrored half: its own bodies (e.g. the other magnet row)
            tri_m, b_m, seg_m = self._surface_of(low)
            parts = self._mirror_parts(tri_m, b_m, whole)
            segs = self._mirror_parts(seg_m, None, whole)
            tri = np.concatenate([tri] + [x for x, _v in parts])
            b = np.concatenate([b] + [np.asarray(v, np.float32) for _x, v in parts])
            seg = np.concatenate([seg] + [x for x, _v in segs])
        return self._copies(tri, b, whole, mirror=False) + (self._copies(seg, None, whole, mirror=False)[0],)

    # ---------------------------------------------------------------- copies
    def _mirror_parts(self, xyz: np.ndarray, b: np.ndarray | None, whole: bool) -> list:
        """The mirrored half from the solved one: [(points, B), …] – the mirror image (B_z even, B_r, B_θ odd); for
        a glide symmetry (claw pole) turned by the glide angle (one pole pitch) – in the sector view both ways, so
        that the sector is complete."""
        x, v = _mirrored(xyz, b, self.mirror)
        if not self.glide:
            return [(x, v)]
        angles = [self.glide] if whole else [self.glide, self.glide - self.sector_deg]
        return [_turn(x, v, a, 1.0) for a in angles]

    def _placements(self, whole: bool) -> list[float]:
        return [k * self.sector_deg for k in range(self.repeats)] if whole else [0.0]

    def _copies(self, xyz: np.ndarray, b: np.ndarray | None, whole: bool, mirror: bool = True, tags=None):
        parts = [(xyz, b, tags)]
        if self.mirror and mirror:
            parts += [(mx, mb, tags) for mx, mb in self._mirror_parts(xyz, b, whole)]
        out = []
        for ang in self._placements(whole):
            for x, v, tg in parts:
                tx, tv = _turn(x, v, ang, 1.0) if ang else (x, v)
                out.append((tx, tv, tg))
        xs = np.concatenate([o[0] for o in out]) if out else xyz
        bs = None if b is None else np.concatenate([o[1] for o in out]).astype(np.float32)
        ts = None if tags is None else np.concatenate([o[2] for o in out])
        return (xs, bs) if tags is None else (xs, bs, ts)

    # ---------------------------------------------------------------- cuts
    def _phi(self, key: str, value: float) -> np.ndarray:
        X = self.nodes
        if key == "z":
            return X[:, 2] - value
        if key == "r":
            return np.hypot(X[:, 0], X[:, 1]) - value
        th = np.arctan2(X[:, 1], X[:, 0]) - math.radians(value)
        return (th + math.pi) % (2 * math.pi) - math.pi

    def _cut_solved(self, key: str, value: float) -> Cut:
        """The iso-surface φ = 0 of the solved part (marching tetrahedra), with the mesh lines on it."""
        phi_n = self._phi(key, value)
        phi = phi_n[self.cells]  # (P, 6)
        crosses = (phi.min(axis=1) <= 0) & (phi.max(axis=1) > 0)
        if key == "theta":  # not across the far side (the wrap of the angle)
            crosses &= (phi.max(axis=1) - phi.min(axis=1)) < math.pi
        prisms = np.flatnonzero(crosses)
        if not len(prisms):
            return Cut.empty()
        X = self.nodes[self.cells[prisms]]  # (m, 6, 3)
        C = self.corner[prisms]  # (m, 6, 3)
        F = phi[prisms]
        F = np.where(F == 0, 1e-12, F)
        kind = self.kind.ravel()[prisms]
        dom = self.groups.ravel()[prisms].astype(np.int32)
        tl = self.tet_local[prisms]  # (m, 3, 4)
        tris_x, tris_b, tris_k, tris_d = [], [], [], []
        rows = np.repeat(np.arange(len(prisms)), 3)
        tl = tl.reshape(-1, 4)
        tx = X[rows[:, None], tl]  # (m·3, 4, 3)
        tb = C[rows[:, None], tl]
        tf = F[rows[:, None], tl]
        pat = (tf > 0).astype(int) @ np.array([1, 2, 4, 8])
        for pt, tri_edges in TET_TABLE.items():
            if not tri_edges:
                continue
            sel = np.flatnonzero(pat == pt)
            if not len(sel):
                continue
            ex, eb = [], []
            for i, j in TET_EDGES:
                fi, fj = tf[sel, i], tf[sel, j]
                t = (fi / np.where(np.abs(fi - fj) < 1e-30, 1e-30, fi - fj))[:, None]
                ex.append(tx[sel, i] + t * (tx[sel, j] - tx[sel, i]))
                eb.append(tb[sel, i] + t * (tb[sel, j] - tb[sel, i]))
            for e0, e1, e2 in tri_edges:
                tris_x.append(np.stack([ex[e0], ex[e1], ex[e2]], axis=1))
                tris_b.append(np.stack([eb[e0], eb[e1], eb[e2]], axis=1))
                tris_k.append(kind[rows[sel]])
                tris_d.append(dom[rows[sel]])
        if not tris_x:
            return Cut.empty()
        # the mesh on the cut: where it crosses the prism faces
        segs, seg_k, seg_d = [], [], []
        for ring in PRISM_FACES:
            pts = []
            for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
                fa, fb = F[:, a], F[:, b]
                hit = (fa > 0) != (fb > 0)
                t = (fa / np.where(np.abs(fa - fb) < 1e-30, 1e-30, fa - fb))[:, None]
                pts.append((hit, X[:, a] + t * (X[:, b] - X[:, a])))
            hits = np.stack([h for h, _ in pts], axis=1)
            two = np.flatnonzero(hits.sum(axis=1) == 2)
            if not len(two):
                continue
            pp = np.stack([p for _, p in pts], axis=1)[two]  # (s, edges, 3)
            idx = np.argsort(~hits[two], axis=1, kind="stable")[:, :2]
            r_ = np.arange(len(two))[:, None]
            segs.append(pp[r_, idx])
            seg_k.append(kind[two])
            seg_d.append(dom[two])
        mesh = np.concatenate(segs) if segs else np.zeros((0, 2, 3))
        return Cut(np.concatenate(tris_x), np.concatenate(tris_b).astype(np.float32),
                   np.concatenate(tris_k).astype(np.int8), mesh,
                   np.concatenate(seg_k).astype(np.int8) if segs else np.zeros(0, np.int8),
                   np.concatenate(tris_d), np.concatenate(seg_d) if segs else np.zeros(0, np.int32))

    def cut(self, key: str, value: float, whole: bool = False) -> Cut:
        """A cut through the machine: the plane z, the half-plane θ [deg] (anywhere around the axis with ``whole``)
        or the cylinder r [mm]."""
        import dataclasses

        ck = (key, round(float(value), 9), bool(whole))
        if self._cache.get("cut_key") == ck:  # a copy: the views replace its arrays
            return dataclasses.replace(self._cache["cut"])
        if key == "z":
            low = self.mirror and value < 0
            c = self._cut_solved("z", -value if low else value)
            if low:
                parts = self._mirror_parts(c.xyz, c.b, whole)
                mesh = np.concatenate([x for x, _v in self._mirror_parts(c.mesh, None, whole)])
                n = len(parts)
                c = Cut(np.concatenate([x for x, _v in parts]), np.concatenate([v for _x, v in parts]).astype(np.float32),
                        np.tile(c.kind, n), mesh, np.tile(c.mesh_kind, n), np.tile(c.dom, n), np.tile(c.mesh_dom, n))
            out = self._assemble(c.xyz, c.b, c, c.mesh, whole, mirror=False)
        elif key == "theta":
            th = float(value)
            k = math.floor((th - self.theta_range[0]) / self.sector_deg + 1e-12)
            c = self._cut_solved("theta", th - k * self.sector_deg)
            if self.mirror and self.glide:  # the half-plane below z = 0: the glide image of the one a pitch before
                t2 = th - k * self.sector_deg - self.glide
                t2 -= math.floor((t2 - self.theta_range[0]) / self.sector_deg + 1e-12) * self.sector_deg
                lo = self._cut_solved("theta", t2)
                turn_lo = th - k * self.sector_deg - t2
                lx, lb = _mirrored(lo.xyz, lo.b, self.mirror)
                lx, lb = _turn(lx, lb, turn_lo, 1.0)
                lm, _ = _turn(_mirrored(lo.mesh, None, self.mirror)[0], None, turn_lo, 1.0)
                c = Cut(np.concatenate([c.xyz, lx]), np.concatenate([c.b, np.asarray(lb, np.float32)]),
                        np.concatenate([c.kind, lo.kind]), np.concatenate([c.mesh, lm]),
                        np.concatenate([c.mesh_kind, lo.mesh_kind]), np.concatenate([c.dom, lo.dom]),
                        np.concatenate([c.mesh_dom, lo.mesh_dom]))
                out = self._assemble(c.xyz, c.b, c, c.mesh, False, mirror=False, turn=k * self.sector_deg)
            else:
                out = self._assemble(c.xyz, c.b, c, c.mesh, False, turn=k * self.sector_deg)
        else:
            c = self._cut_solved("r", value)
            out = self._assemble(c.xyz, c.b, c, c.mesh, whole)
        self._cache["cut_key"], self._cache["cut"] = ck, out
        return dataclasses.replace(out)

    def _assemble(self, xyz, b, c: Cut, mesh, whole: bool, mirror: bool = True, turn: float = 0.0) -> Cut:
        tags = np.column_stack([c.kind.astype(np.int32), c.dom.astype(np.int32)])
        mtags = np.column_stack([c.mesh_kind.astype(np.int32), c.mesh_dom.astype(np.int32)])
        xs, bs, ts = self._copies(xyz, b, whole, mirror, tags)
        ms, _, mt = self._copies(mesh, None, whole, mirror, mtags)
        if turn:
            xs, bs = _turn(xs, bs, turn, 1.0)
            ms, _ = _turn(ms, None, turn, 1.0)
        return Cut(xs, np.asarray(bs, np.float32), ts[:, 0].astype(np.int8), ms, mt[:, 0].astype(np.int8),
                   ts[:, 1].astype(np.int32), mt[:, 1].astype(np.int32))

    # ---------------------------------------------------------------- arrows
    def arrows(self, which: str, value: float, n: int = 28, z_range: tuple | None = None, whole: bool = False,
               with_domain: bool = False) -> tuple:
        """Points on a cut with the in-plane flux density for arrows: the cut triangles binned on a grid of about
        n × 1.5 n cells (area-weighted centroid and B per cell). Returns (points (k, 3), B (k, 3), kind (k,)[,
        domain (k,)])."""
        c = self.cut(which, value, whole)
        if not len(c.xyz):
            e = np.zeros((0, 3))
            out = (e, e, np.zeros(0, np.int8))
            return out + (np.zeros(0, np.int32),) if with_domain else out
        cen = c.xyz.mean(axis=1)
        bm = c.b.astype(np.float64).mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(c.xyz[:, 1] - c.xyz[:, 0], c.xyz[:, 2] - c.xyz[:, 0]), axis=1)
        zr = z_range or self.z_range
        ok = (cen[:, 2] >= zr[0] - 1e-9) & (cen[:, 2] <= zr[1] + 1e-9) if which != "z" else np.ones(len(cen), bool)
        cen, bm, area, kind, dom = cen[ok], bm[ok], area[ok], c.kind[ok], c.dom[ok]
        r = np.hypot(cen[:, 0], cen[:, 1])
        th = np.unwrap(np.arctan2(cen[:, 1], cen[:, 0])) if len(cen) else np.zeros(0)
        a, b_ = {"z": (r, r * th), "theta": (r, cen[:, 2]), "r": (r * th, cen[:, 2])}[which]
        na, nb = (n, int(1.5 * n)) if which != "theta" else (n, n)
        if which == "r":
            na, nb = int(1.5 * n), n

        def bins(x, m):
            lo, hi = (float(x.min()), float(x.max())) if len(x) else (0.0, 1.0)
            return np.clip(((x - lo) / max(hi - lo, 1e-9) * m).astype(int), 0, m - 1)

        cell = bins(a, na) * nb + bins(b_, nb)
        w = np.maximum(area, 1e-12)
        uc, inv = np.unique(cell, return_inverse=True)
        ws = np.bincount(inv, w, len(uc))
        pts = np.column_stack([np.bincount(inv, w * cen[:, j], len(uc)) / ws for j in range(3)])
        bb = np.column_stack([np.bincount(inv, w * bm[:, j], len(uc)) / ws for j in range(3)])
        big = np.zeros(len(uc), dtype=int)
        order = np.lexsort((w, inv))
        big[inv[order]] = order  # the largest triangle of every cell (last in the sort)
        k_out, d_out = kind[big], dom[big]
        ph = np.arctan2(pts[:, 1], pts[:, 0])
        er = np.column_stack([np.cos(ph), np.sin(ph), np.zeros(len(ph))])
        et = np.column_stack([-np.sin(ph), np.cos(ph), np.zeros(len(ph))])
        ez = np.array([0.0, 0.0, 1.0])
        if which == "z":
            bb = bb * np.array([1.0, 1.0, 0.0])
        elif which == "theta":
            bb = (bb * er).sum(1)[:, None] * er + bb[:, 2:3] * ez
        else:
            bb = (bb * et).sum(1)[:, None] * et + bb[:, 2:3] * ez
        return (pts, bb, k_out, d_out) if with_domain else (pts, bb, k_out)

    # ---------------------------------------------------------------- |B| at points, the mean over a period
    def prism_centres(self) -> np.ndarray:
        """Centres (nl·nt, 3) [mm] of the prisms of the solved part (the mean of their corners)."""
        return self.nodes[self.cells].mean(axis=1)

    def magnitude_at(self, xyz: np.ndarray) -> np.ndarray:
        """|B| (n,) [T] at points (n, 3) [mm] anywhere in the machine (NaN outside the solved radii and heights):
        points of another pole pair are mapped onto the solved one (one pole pair is a period), points below the
        mid-plane of a half model onto their mirror image (claw pole: turned back by the glide angle). Inside a
        prism layer the point is located in the cross-section (u, z) halfway between its two levels – exact at the
        prism centres – and |B| interpolated linearly over the triangle and along the radius."""
        from torqueforge3d.afm.fieldmath import locate

        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        th = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        z = xyz[:, 2].copy()
        if self.mirror:
            low = z < 0
            z[low] *= -1
            th[low] -= self.glide
        th0, sec = self.theta_range[0], self.sector_deg
        th = np.mod(th - th0, sec)  # [0, sector) from the start of the solved pole pair
        lev = self.nodes.reshape(self.n_lev, self.n2, 3)
        r_lev = np.hypot(lev[:, 0, 0], lev[:, 0, 1])
        k = np.clip(np.searchsorted(r_lev, r, side="right") - 1, 0, self.nl - 1)
        w = np.clip((r - r_lev[k]) / (r_lev[k + 1] - r_lev[k]), 0.0, 1.0)
        out = np.full(len(xyz), np.nan)
        ok = (r >= r_lev[0] - 1e-9) & (r <= r_lev[-1] + 1e-9)
        if self.mirror:
            ok &= z <= self.z_range[1] + 1e-9
        else:
            ok &= (z >= self.z_range[0] - 1e-9) & (z <= self.z_range[1] + 1e-9)
        corner = self.corner.reshape(self.nl, self.nt, 6, 3)
        node_th = np.mod(np.degrees(np.arctan2(lev[..., 1], lev[..., 0])) - th0 + 1e-6, 360.0) - 1e-6
        r_g = 0.5 * (r_lev[0] + r_lev[-1])
        for layer in np.unique(k[ok]):
            sel = np.flatnonzero(ok & (k == layer))
            mid_u = np.radians(0.5 * (node_th[layer] + node_th[layer + 1])) * r_g  # arc length [mm] at r_g
            mid_z = 0.5 * (lev[layer, :, 2] + lev[layer + 1, :, 2])
            t, lam, inside = locate(np.column_stack([mid_u, mid_z]), self.tris,
                                    np.column_stack([np.radians(th[sel]) * r_g, z[sel]]))
            c = corner[layer, t]  # (n, 6, 3)
            bot = np.einsum("ni,nij->nj", lam, c[:, :3])
            top = np.einsum("ni,nij->nj", lam, c[:, 3:])
            b = (1.0 - w[sel, None]) * bot + w[sel, None] * top
            out[sel] = np.where(inside, np.linalg.norm(b, axis=1), np.nan)
        return out

    def with_prism_magnitude(self, values: np.ndarray) -> TfmField3d:
        """A copy of this field whose |B| is ``values`` (nl·nt,) per prism, averaged onto the corners per domain as
        the solution itself (stored as the vector (value, 0, 0): the surfaces and cuts show it as |B|)."""
        import copy

        p = self.nodes[self.cells]
        vol = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]))
        vec = np.zeros((len(values), 3))
        vec[:, 0] = np.nan_to_num(values)
        out = copy.copy(self)
        out.corner = corner_average(self.cells, self.groups.ravel(), vec, vol)
        out._cache = {}
        return out

    # ---------------------------------------------------------------- statistics
    def prism_values(self) -> tuple[np.ndarray, np.ndarray]:
        """(prism centres (P, 3) [mm], B (P, 3)) – the mean of the corners."""
        return self.nodes[self.cells].mean(axis=1), self.corner.mean(axis=1)
